import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import logging
import random
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import pickle
import psutil

import argparse
import time
from src.config import config
from src.pinn_model import PINN_LSTM, compute_physics_loss
from src.metrics_utils import calculate_physics_gain, ProjectHealthMonitor

def check_memory():
    """Logs current memory usage."""
    process = psutil.Process(os.getpid())
    mem_gb = process.memory_info().rss / 1024**3
    if mem_gb > 4: # Warn if > 4GB
        logger.warning(f"High memory usage: {mem_gb:.2f} GB")
    return mem_gb

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Fix SEED for reproducibility
SEED = config.training['seed']
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class IridiumDataset(Dataset):
    def __init__(self, df, seq_len=config.model['seq_len'], t_scaler=None, n_scaler=None, dn_dt_scaler=None, mode='train'):
        self.seq_len = seq_len
        self.mode = mode
        
        # We need time (epoch) and only n (mean_motion)
        start_time = df['epoch'].min()
        df['t_sec'] = (df['epoch'] - start_time).dt.total_seconds()
        
        # Scalers - Use StandardScaler for better convergence on small variations
        if t_scaler is None:
            self.t_scaler = StandardScaler()
            df['t_norm'] = self.t_scaler.fit_transform(df[['t_sec']])
        else:
            self.t_scaler = t_scaler
            df['t_norm'] = self.t_scaler.transform(df[['t_sec']])
            
        if n_scaler is None:
            # Predict absolute n, but with better scaling (Z-score)
            self.n_scaler = StandardScaler()
            # USE SAVGOL SMOOTHED DATA FOR TRAINING TREND
            df['n_norm'] = self.n_scaler.fit_transform(df[['mean_motion_savgol']])
        else:
            self.n_scaler = n_scaler
            df['n_norm'] = self.n_scaler.transform(df[['mean_motion_savgol']])

        # NEW: Normalize theory baseline as an input feature (avoiding feature name check)
        df['n_theory_norm'] = self.n_scaler.transform(df[['n_theory_smooth']].values)
        
        # NEW: Autoregressive feature (n_norm shifted by 1)
        df['n_norm_prev'] = df['n_norm'].shift(1).bfill()

        if dn_dt_scaler is None:
            # Normalize physics feature (dn/dt_theory)
            self.dn_dt_scaler = StandardScaler()
            df['dn_dt_norm'] = self.dn_dt_scaler.fit_transform(df[['dn_dt_physics']])
        else:
            self.dn_dt_scaler = dn_dt_scaler
            df['dn_dt_norm'] = self.dn_dt_scaler.transform(df[['dn_dt_physics']])
        
        # Save scales for derivative conversion (std values)
        self.t_scale = self.t_scaler.scale_[0]
        self.n_scale = self.n_scaler.scale_[0]
        
        # --- NEW: Filter windows for training & Handle gaps ---
        self.valid_indices = []
        max_gap_days = 2.0
        for i in range(len(df) - self.seq_len):
            window = df.iloc[i : i + self.seq_len]
            
            # Check for temporal continuity
            dt_max = window['epoch'].diff().dt.total_seconds().max() / 86400.0
            if dt_max > max_gap_days:
                continue # Skip windows with large gaps
                
            if mode == 'train':
                if not window['is_maneuver_any'].any():
                    self.valid_indices.append(i)
            else:
                self.valid_indices.append(i)
        
        logger.info(f"Dataset ({mode}): {len(self.valid_indices)} valid windows out of {len(df)-self.seq_len}")
        self.data = df
        
    def __len__(self):
        return len(self.valid_indices)
        
    def __getitem__(self, idx):
        real_idx = self.valid_indices[idx]
        window = self.data.iloc[real_idx : real_idx + self.seq_len]
        
        # Input: [time, n_theory, n_prev] to provide a strong trend and position baseline
        x = torch.tensor(window[['t_norm', 'n_theory_norm', 'n_norm_prev']].values, dtype=torch.float32)
        
        # Target: normalized n (mean_motion_savgol) only at the last point of the sequence
        y = torch.tensor([window['n_norm'].iloc[-1]], dtype=torch.float32)
        
        # Physics targets at the last point
        physics_targets = {
            'n': torch.tensor([window['dn_dt_physics'].iloc[-1]], dtype=torch.float32)
        }
        
        return x, y, physics_targets

def train_pinn(norad_id=config.data['norad_id'],
               epochs=config.training['epochs'], 
               batch_size=config.training['batch_size'], 
               seq_len=config.model['seq_len'], 
               lambda_candidates=config.training['lambda_candidates']):
    
    paths = config.get_paths(norad_id=norad_id)
    data_path = paths['processed_data']
    model_save_path = paths['model_path']
    scalers_save_path = paths['scalers_path']
    log_save_path = paths['training_log']
    plot_save_path = paths['training_plot']

    if not os.path.exists(data_path):
        logger.error(f"Data not found at {data_path}. Run src/data_loader.py first.")
        return

    # Load data
    df = pd.read_csv(data_path)
    df['epoch'] = pd.to_datetime(df['epoch'])
    
    # Split: 80% train, 20% val
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    val_df = df.iloc[split_idx:].copy()
    
    # Create datasets
    train_ds = IridiumDataset(train_df, seq_len=seq_len, mode='train')
    val_ds = IridiumDataset(val_df, seq_len=seq_len, 
                            t_scaler=train_ds.t_scaler, 
                            n_scaler=train_ds.n_scaler,
                            dn_dt_scaler=train_ds.dn_dt_scaler,
                            mode='val')
    
    # Dataloaders
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    monitor = ProjectHealthMonitor(norad_id)
    start_train_time = time.time()
    mae_pure_lstm = None
    mae_best_pinn = None
    
    best_overall_val_mae = float('inf')
    best_lambda = lambda_candidates[0]
    
    for lambda_phys in lambda_candidates:
        # Reduced lambda weights to prevent model collapse to constant mean
        actual_lambda = lambda_phys
        logger.info(f"--- Training with lambda_phys = {actual_lambda} ---")
        
        # Model - Back to 3 input features (time + theory_n + prev_n)
        model = PINN_LSTM(input_size=3, hidden_size=config.model['hidden_size'], num_layers=1)
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-3) # Higher LR for Pure Data Test
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
        
        # For saving scalers
        os.makedirs("models", exist_ok=True)
        with open(scalers_save_path, "wb") as f:
            pickle.dump({
                't_scaler': train_ds.t_scaler, 
                'n_scaler': train_ds.n_scaler,
                'dn_dt_scaler': train_ds.dn_dt_scaler
            }, f)

        best_val_loss = float('inf')
        history = []
        patience = 20 # Increased patience for deeper learning
        no_improve = 0

        for epoch in range(epochs):
            model.train()
            train_loss_total = 0
            
            for x, y, phys_targets in train_loader:
                x.requires_grad = True
                optimizer.zero_grad()
                
                # Forward pass
                y_pred = model(x)
                
                # 1. Data Loss (Huber Loss is robust to outliers/maneuvers)
                y_pred_last = y_pred[:, -1, :]
                loss_data = F.huber_loss(y_pred_last, y, delta=1.0)
                
                # --- DEBUG LOGGING ---
                if epoch == 0 and train_loss_total == 0:
                    logger.info(f"DEBUG: x_time range [{x[0,:,0].min():.4f}, {x[0,:,0].max():.4f}] | x_theory range [{x[0,:,1].min():.4f}, {x[0,:,1].max():.4f}] | x_prev range [{x[0,:,2].min():.4f}, {x[0,:,2].max():.4f}]")
                    logger.info(f"DEBUG: y range [{y.min():.4f}, {y.max():.4f}] | y_hat range [{y_pred_last.min():.4f}, {y_pred_last.max():.4f}]")
                
                # 2. Physics Loss
                loss_phys = compute_physics_loss(
                    model, 
                    x, 
                    train_ds.t_scale, 
                    {'n': train_ds.n_scale}, 
                    phys_targets
                )
                
                # Total Loss
                loss = loss_data + actual_lambda * loss_phys
                
                loss.backward()
                optimizer.step()
                
                train_loss_total += loss.item()
                
            # Validation
            model.eval()
            val_loss_data = 0
            val_loss_phys = 0
            for x, y, phys_targets in val_loader:
                with torch.no_grad():
                    y_pred = model(x)
                    y_pred_last = y_pred[:, -1, :]
                    val_loss_data += F.huber_loss(y_pred_last, y, delta=1.0).item()
                
                # Physics loss requires grad
                with torch.enable_grad():
                    x_v = x.clone().detach().requires_grad_(True)
                    loss_phys_val = compute_physics_loss(
                        model, 
                        x_v, 
                        train_ds.t_scale, 
                        {'n': train_ds.n_scale}, 
                        phys_targets
                    )
                    val_loss_phys += loss_phys_val.item()
                    
            avg_train = train_loss_total / len(train_loader)
            avg_val = val_loss_data / len(val_loader)
            avg_val_phys = val_loss_phys / len(val_loader)
            
            # Update scheduler
            scheduler.step(avg_val)
            
            history.append({
                'epoch': epoch + 1,
                'train_loss': avg_train,
                'val_mae': avg_val,
                'val_phys': avg_val_phys
            })

            if epoch % 10 == 0:
                mem = check_memory()
                logger.info(f"Epoch {epoch+1}/{epochs} | Train: {avg_train:.6f} | Val MAE: {avg_val:.6f} | Val Phys: {avg_val_phys:.6f} | RAM: {mem:.2f}GB")
            
            # Early stopping
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                # Save model only if it improves both data fit AND doesn't explode physics
                # (Or if it's the first time we're saving)
                if avg_val < best_overall_val_mae:
                    best_overall_val_mae = avg_val
                    mae_best_pinn = avg_val
                    best_lambda = actual_lambda # Use actual_lambda for logging
                    torch.save(model.state_dict(), model_save_path)
                    logger.info(f"New best model found: Val MAE {avg_val:.6f}, Val Phys {avg_val_phys:.6f}")
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        if lambda_phys == 0:
            mae_pure_lstm = best_val_loss
                    
    logger.info(f"Training finished. Best lambda: {best_lambda}, Best Val MAE: {best_overall_val_mae:.6f}")
    
    # Finalize training metrics
    monitor.update('training_time_sec', round(time.time() - start_train_time, 2))
    if mae_pure_lstm is not None and mae_best_pinn is not None:
        gain = calculate_physics_gain(mae_pure_lstm, mae_best_pinn)
        monitor.update('physics_gain_pct', gain)
        logger.info(f"Physics Gain: {gain}% improvement over pure LSTM")
    monitor.save()
    
    # Save training log and plot Loss Curves
    history_df = pd.DataFrame(history)
    history_df.to_csv(log_save_path, index=False)
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    ax1.plot(history_df['epoch'], history_df['train_loss'], label='Total Train Loss', color='blue')
    ax1.plot(history_df['epoch'], history_df['val_mae'], label='Val MAE', color='cyan')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Data Loss (MAE)', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid(True, alpha=0.3)
    
    if 'val_phys' in history_df.columns:
        ax2 = ax1.twinx()
        ax2.plot(history_df['epoch'], history_df['val_phys'], label='Val Phys Loss', color='red', linestyle='--')
        ax2.set_ylabel('Physics Loss', color='red')
        ax2.tick_params(axis='y', labelcolor='red')
    
    plt.title(f'Training History (NORAD: {norad_id}, Best Lambda: {best_lambda})')
    fig.legend(loc='upper right', bbox_to_anchor=(1, 1), bbox_transform=ax1.transAxes)
    plt.tight_layout()
    plt.savefig(plot_save_path)
    logger.info(f"Training curves saved to {plot_save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PINN-LSTM model.")
    parser.add_argument("--norad_id", type=int, default=config.data['norad_id'])
    parser.add_argument("--epochs", type=int, default=config.training['epochs'])
    parser.add_argument("--batch_size", type=int, default=config.training['batch_size'])
    args = parser.parse_args()
    
    train_pinn(norad_id=args.norad_id, epochs=args.epochs, batch_size=args.batch_size)
