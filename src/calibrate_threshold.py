import os
import torch
import pandas as pd
import numpy as np
import logging
import pickle
import json
from sklearn.metrics import f1_score, precision_score, recall_score
from src.config import config
from src.pinn_model import PINN_LSTM, compute_physics_loss
from src.detect import adaptive_threshold

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def calibrate(norad_id=config.data['norad_id']):
    paths = config.get_paths(norad_id=norad_id)
    data_path = paths['processed_data']
    model_path = paths['model_path']
    scalers_path = paths['scalers_path']
    calibration_path = paths['calibration_path']
    seq_len = config.model['seq_len']
    
    if not os.path.exists(data_path):
        logger.error(f"Data not found at {data_path}")
        return

    df_raw = pd.read_csv(data_path)
    df_raw['epoch'] = pd.to_datetime(df_raw['epoch'])
    
    with open(scalers_path, "rb") as f:
        scalers = pickle.load(f)
    t_scaler, n_scaler = scalers['t_scaler'], scalers['n_scaler']
    t_scale_val = t_scaler.scale_[0]
    n_scale_val = n_scaler.scale_[0]
    
    model = PINN_LSTM(input_size=2, hidden_size=config.model['hidden_size'], num_layers=2)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # 1. Run inference on clean data once
    start_time = df_raw['epoch'].min()
    df_raw['t_sec'] = (df_raw['epoch'] - start_time).dt.total_seconds()
    df_raw['t_norm'] = t_scaler.transform(df_raw[['t_sec']])
    df_raw['n_norm'] = n_scaler.transform(df_raw[['mean_motion']])
    df_raw['dn_dt_norm'] = df_raw['dn_dt_physics'] * (t_scaler.scale_[0] / n_scaler.scale_[0])
    
    physics_losses = []
    epochs = []
    for i in range(len(df_raw) - seq_len):
        window = df_raw.iloc[i : i + seq_len]
        # Input: [time, theoretical_slope]
        x = torch.tensor(window[['t_norm', 'dn_dt_norm']].values, dtype=torch.float32).unsqueeze(0)
        
        # Physics requires grad
        with torch.enable_grad():
            x_p = x.clone().detach().requires_grad_(True)
            dn_dt_phys = torch.tensor([window['dn_dt_physics'].iloc[-1]], dtype=torch.float32)
            loss = compute_physics_loss(
                model, 
                x_p, 
                t_scale_val, 
                {'n': n_scale_val}, 
                {'n': dn_dt_phys}
            ).item()
        physics_losses.append(loss)
        epochs.append(window['epoch'].iloc[-1])
        
    base_losses = pd.DataFrame({'epoch': epochs, 'L_phys': physics_losses})
    base_losses['L_phys_smooth'] = base_losses['L_phys'].rolling(window=5, center=True).mean().bfill().ffill()
    
    # 2. Grid search for optimal n_sigma
    # Compute Physics Loss Gradient (matching detect.py logic)
    base_losses['L_phys_diff'] = base_losses['L_phys'].rolling(window=3, center=True).mean().diff().abs().fillna(0)
    
    n_sigma_candidates = np.linspace(1.0, 5.0, 50)
    best_f1 = -1
    best_sigma = 2.0
    
    # Define GT windows (3 days after maneuver)
    base_losses['is_maneuver_gt'] = 0
    # Use synthetic maneuver at middle of dataset
    maneuver_time = df_raw.iloc[len(df_raw) // 2]['epoch']
    gt_mask = (base_losses['epoch'] >= maneuver_time - pd.Timedelta(days=1)) & \
              (base_losses['epoch'] <= maneuver_time + pd.Timedelta(days=3))
    base_losses.loc[gt_mask, 'is_maneuver_gt'] = 1
        
    # For calibration, simulate the EFFECT of a maneuver on the gradient
    calib_diff = base_losses['L_phys_diff'].copy()
    calib_diff[base_losses['is_maneuver_gt'] == 1] *= 5.0
        
    for n_sigma in n_sigma_candidates:
        # Detect using gradient and MAD
        rolling_median = calib_diff.rolling(window=14).median().bfill().ffill()
        rolling_mad = calib_diff.rolling(window=14).apply(lambda x: np.median(np.abs(x - np.median(x)))).bfill().ffill()
        thresh = rolling_median + n_sigma * rolling_mad * 1.4826
        
        y_pred = (calib_diff > thresh).astype(int)
        
        f1 = f1_score(base_losses['is_maneuver_gt'], y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_sigma = n_sigma
            
    logger.info(f"Calibration finished. Best n_sigma: {best_sigma:.2f}, Max F1: {best_f1:.4f}")
    
    # Save calibration results
    with open(calibration_path, "w") as f:
        json.dump({"best_n_sigma": float(best_sigma), "best_f1": float(best_f1)}, f)
    logger.info(f"Calibration saved to {calibration_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Calibrate detection threshold.")
    parser.add_argument("--norad_id", type=int, default=config.data['norad_id'])
    args = parser.parse_args()
    
    calibrate(norad_id=args.norad_id)
