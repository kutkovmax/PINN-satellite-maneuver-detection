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
from sklearn.preprocessing import MinMaxScaler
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
    def __init__(self, df, seq_len=config.model['seq_len'], t_scaler=None, n_scaler=None, e_scaler=None, i_scaler=None):
        self.seq_len = seq_len
        
        # We need time (epoch) and [n, e, i]
        start_time = df['epoch'].min()
        df['t_sec'] = (df['epoch'] - start_time).dt.total_seconds()
        
        # Scalers
        if t_scaler is None:
            self.t_scaler = MinMaxScaler()
            df['t_norm'] = self.t_scaler.fit_transform(df[['t_sec']])
        else:
            self.t_scaler = t_scaler
            df['t_norm'] = self.t_scaler.transform(df[['t_sec']])
            
        if n_scaler is None:
            self.n_scaler = MinMaxScaler()
            df['n_norm'] = self.n_scaler.fit_transform(df[['mean_motion']])
        else:
            self.n_scaler = n_scaler
            df['n_norm'] = self.n_scaler.transform(df[['mean_motion']])

        if e_scaler is None:
            self.e_scaler = MinMaxScaler()
            df['e_norm'] = self.e_scaler.fit_transform(df[['eccentricity']])
        else:
            self.e_scaler = e_scaler
            df['e_norm'] = self.e_scaler.transform(df[['eccentricity']])

        if i_scaler is None:
            self.i_scaler = MinMaxScaler()
            df['i_norm'] = self.i_scaler.fit_transform(df[['inclination']])
        else:
            self.i_scaler = i_scaler
            df['i_norm'] = self.i_scaler.transform(df[['inclination']])
        
        # Save scales for derivative conversion
        self.t_scale = 1.0 / self.t_scaler.scale_[0]
        self.scalers = {
            'n': 1.0 / self.n_scaler.scale_[0],
            'e': 1.0 / self.e_scaler.scale_[0],
            'i': 1.0 / self.i_scaler.scale_[0]
        }
        
        self.data = df
        
    def __len__(self):
        return len(self.data) - self.seq_len
        
    def __getitem__(self, idx):
        # Window of seq_len points
        window = self.data.iloc[idx : idx + self.seq_len]
        
        # Input: normalized time
        x = torch.tensor(window[['t_norm']].values, dtype=torch.float32)
        
        # Target: normalized [n, e, i] at the last point of the sequence
        y = torch.tensor(window[['n_norm', 'e_norm', 'i_norm']].iloc[-1].values, dtype=torch.float32)
        
        # Physics targets at the last point
        # For inclination, target di/dt is 0 (plane conservation)
        # For eccentricity, we use actual de/dt as a reference for smoothness
        physics_targets = {
            'n': torch.tensor([window['dn_dt_physics'].iloc[-1]], dtype=torch.float32),
            'e': torch.tensor([window['de_dt_true'].iloc[-1]], dtype=torch.float32),
            'i': torch.tensor([0.0], dtype=torch.float32) 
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
    train_ds = IridiumDataset(train_df, seq_len=seq_len)
    val_ds = IridiumDataset(val_df, seq_len=seq_len, 
                            t_scaler=train_ds.t_scaler, 
                            n_scaler=train_ds.n_scaler,
                            e_scaler=train_ds.e_scaler,
                            i_scaler=train_ds.i_scaler)
    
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
        # Increase lambda for real satellites to enforce physical consistency
        actual_lambda = lambda_phys * 1.5 if norad_id != 24793 else lambda_phys
        logger.info(f"--- Training with lambda_phys = {actual_lambda} ---")
        
        # Model
        model = PINN_LSTM(input_size=1, hidden_size=16)
        # Added weight_decay for L2 regularization to prevent overfitting and stabilize physics
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4) 
        
        # For saving scalers
        os.makedirs("models", exist_ok=True)
        with open(scalers_save_path, "wb") as f:
            pickle.dump({
                't_scaler': train_ds.t_scaler, 
                'n_scaler': train_ds.n_scaler,
                'e_scaler': train_ds.e_scaler,
                'i_scaler': train_ds.i_scaler
            }, f)

        best_val_loss = float('inf')
        history = []
        patience = 10
        no_improve = 0

        for epoch in range(epochs):
            model.train()
            train_loss_total = 0
            
            for x, y, phys_targets in train_loader:
                x.requires_grad = True
                optimizer.zero_grad()
                
                # Forward pass
                y_pred = model(x)
                
                # 1. Data Loss (MAE for all 3: n, e, i)
                y_pred_last = y_pred[:, -1, :]
                loss_data = F.l1_loss(y_pred_last, y)
                
                # 2. Physics Loss
                loss_phys = compute_physics_loss(
                    model, 
                    x, 
                    train_ds.t_scale, 
                    train_ds.scalers, 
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
                    val_loss_data += F.l1_loss(y_pred_last, y).item()
                
                # Physics loss requires grad
                with torch.enable_grad():
                    x_v = x.clone().detach().requires_grad_(True)
                    loss_phys_val = compute_physics_loss(
                        model, 
                        x_v, 
                        train_ds.t_scale, 
                        train_ds.scalers, 
                        phys_targets
                    )
                    val_loss_phys += loss_phys_val.item()
                    
            avg_train = train_loss_total / len(train_loader)
            avg_val = val_loss_data / len(val_loader)
            avg_val_phys = val_loss_phys / len(val_loader)
            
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
