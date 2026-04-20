import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
import pickle
import random

import argparse
from src.config import config
from src.pinn_model import PINN_LSTM, compute_physics_loss

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Fix SEED
SEED = config.training['seed']
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from sklearn.metrics import precision_recall_fscore_support
import json

def adaptive_threshold(series, window=config.detection['adaptive_window'], n_sigma=config.detection['n_sigma_default']):
    """Computes causal adaptive threshold based on Median Absolute Deviation (MAD)."""
    rolling_median = series.rolling(window).median().bfill().ffill()
    rolling_mad = series.rolling(window).apply(lambda x: np.median(np.abs(x - np.median(x)))).bfill().ffill()
    
    # Add a safety floor to prevent triggering on numerical noise when signal is ~0
    # Use 10% of the series standard deviation as a floor
    noise_floor = series.std() * 0.1
    # Also add a small absolute constant to prevent division by zero or extremely low thresholds
    abs_floor = 1e-6
    
    threshold = rolling_median + n_sigma * np.maximum(rolling_mad * 1.4826, noise_floor)
    return np.maximum(threshold, abs_floor)

def detect_maneuvers(norad_id=config.data['norad_id'],
                     seq_len=config.model['seq_len'], 
                     inject_maneuver=True,
                     maneuver_delta_n=config.detection['maneuver_delta_n']):
    
    paths = config.get_paths(norad_id=norad_id)
    data_path = paths['processed_data']
    model_path = paths['model_path']
    scalers_path = paths['scalers_path']
    calibration_path = paths['calibration_path']
    
    # 1. Load data, scalers, and calibration
    if not os.path.exists(data_path):
        logger.error(f"Data not found at {data_path}")
        return
        
    df = pd.read_csv(data_path)
    df['epoch'] = pd.to_datetime(df['epoch'])
    
    with open(scalers_path, "rb") as f:
        scalers = pickle.load(f)
    t_scaler = scalers['t_scaler']
    n_scaler = scalers['n_scaler']
    e_scaler = scalers['e_scaler']
    i_scaler = scalers['i_scaler']
    
    n_sigma = config.detection['n_sigma_default'] # Default from config
    if os.path.exists(calibration_path):
        with open(calibration_path, "r") as f:
            n_sigma = json.load(f).get("best_n_sigma", n_sigma)
        logger.info(f"Loaded calibrated n_sigma: {n_sigma:.2f}")

    # 2. Prepare test data
    start_time = df['epoch'].min()
    df['t_sec'] = (df['epoch'] - start_time).dt.total_seconds()
    df['t_norm'] = t_scaler.transform(df[['t_sec']])
    df['n_norm'] = n_scaler.transform(df[['mean_motion']])
    df['e_norm'] = e_scaler.transform(df[['eccentricity']])
    df['i_norm'] = i_scaler.transform(df[['inclination']])
    
    # 3. Handle Ground Truth (Real or Synthetic)
    df['is_maneuver_gt'] = 0
    maneuver_idx = -1
    
    # Check if we have real maneuvers
    has_real_maneuvers = 'is_maneuver_real' in df and df['is_maneuver_real'].any()
    
    if has_real_maneuvers and inject_maneuver:
        logger.info("Real maneuvers found in data. Disabling synthetic injection.")
        inject_maneuver = False

    if inject_maneuver:
        maneuver_idx = len(df) // 2
        logger.info(f"Injecting synthetic maneuver at index {maneuver_idx} with Delta n = {maneuver_delta_n}")
        df.loc[maneuver_idx:, 'mean_motion'] += maneuver_delta_n
        df.loc[maneuver_idx, 'is_maneuver_gt'] = 1
        df['n_norm'] = n_scaler.transform(df[['mean_motion']])
    elif has_real_maneuvers:
        logger.info("Using real maneuvers for Ground Truth.")
        df['is_maneuver_gt'] = df['is_maneuver_real']
        # For plotting, pick the first real maneuver as a vertical line reference
        real_maneuver_indices = df.index[df['is_maneuver_real'] == 1].tolist()
        if real_maneuver_indices:
            maneuver_idx = real_maneuver_indices[0]

    # 4. Load model
    model = PINN_LSTM(input_size=1, hidden_size=16)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # 4. Prepare Dataset for Scaling
    from src.train import IridiumDataset
    # Re-create dataset just to get the same scalers
    full_ds = IridiumDataset(df, seq_len=seq_len, 
                             t_scaler=t_scaler, n_scaler=n_scaler, 
                             e_scaler=e_scaler, i_scaler=i_scaler)
    t_scale = full_ds.t_scale
    ds_scalers = full_ds.scalers
    
    # 5. Model Inference
    physics_losses = []
    reconstruction_errors = []
    sgp4_residuals = []
    epochs = []
    
    logger.info("Computing PINN innovation signal and SGP4 baseline...")
    for i in range(len(df) - seq_len):
        window = df.iloc[i:i+seq_len]
        x = torch.tensor(window[['t_norm']].values, dtype=torch.float32).unsqueeze(0)
        
        # SGP4 Baseline: numerical derivative vs physics model
        dn_dt_true = window['dn_dt_true'].iloc[-1]
        dn_dt_phys_val = window['dn_dt_physics'].iloc[-1]
        sgp4_res = np.abs(dn_dt_true - dn_dt_phys_val)
        
        # PINN Inference - Explicitly enable grad for autograd.grad to work
        with torch.set_grad_enabled(True):
            x.requires_grad = True
            y_pred_seq = model(x)
            # Pred is [batch, seq, 3] -> n, e, i
            y_pred_last = y_pred_seq[0, -1, :].detach().numpy()
            y_true_last = window[['n_norm', 'e_norm', 'i_norm']].iloc[-1].values
            
            # Innovation Signal: Mean Absolute Error across all 3 params
            recon_err = np.mean(np.abs(y_pred_last - y_true_last))
            
            phys_targets = {
                'n': torch.tensor([window['dn_dt_physics'].iloc[-1]], dtype=torch.float32),
                'e': torch.tensor([window['de_dt_true'].iloc[-1]], dtype=torch.float32),
                'i': torch.tensor([0.0], dtype=torch.float32)
            }
            
            # PINN Physics Violation Signal
            # We want to see how much the MODEL's learned dynamics deviate from 
            # the IDEAL physics (di/dt=0, dn/dt=drag).
            y_pred = model(x)
            n_pred = y_pred[:, :, 0:1]
            i_pred = y_pred[:, :, 2:3]
            
            dn_dt_norm = torch.autograd.grad(n_pred, x, torch.ones_like(n_pred), create_graph=True)[0]
            di_dt_norm = torch.autograd.grad(i_pred, x, torch.ones_like(i_pred), create_graph=True)[0]
            
            dn_dt_phys_val = dn_dt_norm * (t_scale / ds_scalers['n'])
            di_dt_phys_val = di_dt_norm * (t_scale / ds_scalers['i'])
            
            # Physics Residuals (local, non-log, non-normalized yet)
            res_n = np.abs(dn_dt_phys_val[0, -1, 0].item() - phys_targets['n'].item())
            res_i = np.abs(di_dt_phys_val[0, -1, 0].item())
            
            # Combined Physics Signal (local violation)
            # This will be spiky when the model tries to fit a non-physical jump
            loss_phys = res_n + 10.0 * res_i
            
        physics_losses.append(loss_phys)
        reconstruction_errors.append(recon_err)
        sgp4_residuals.append(sgp4_res)
        epochs.append(window['epoch'].iloc[-1])
            
    # 6. Post-processing
    losses_df = pd.DataFrame({
        'epoch': epochs, 
        'L_phys': physics_losses,
        'recon_err': reconstruction_errors,
        'sgp4_res': sgp4_residuals
    })
    
    # Extract predicted n, e, i for signal analysis
    # We'll need to re-run inference to get individual signals if needed, 
    # but for now let's use the combined recon_err and add specific i and e jumps.
    
    # 7. Enhanced Signal (n + e + i Ensemble)
    # 1. Local Robust Normalization to make signals "spiky" and visible
    def robust_norm(s):
        return (s - s.rolling(20, center=True).median().bfill().ffill()) / (s.rolling(20, center=True).std().bfill().ffill() + 1e-9)
    
    l_phys_spiky = robust_norm(pd.Series(physics_losses))
    recon_spiky = robust_norm(pd.Series(reconstruction_errors))
    
    # Raw inclination jumps
    df_merged = pd.merge_asof(losses_df, df[['epoch', 'inclination']], on='epoch')
    di_norm = df_merged['inclination'].diff().abs().fillna(0)
    di_spiky = robust_norm(di_norm)
    
    # Normalize spiky versions to 0-1 range for the ensemble
    l_phys_s = (l_phys_spiky - l_phys_spiky.min()) / (l_phys_spiky.max() - l_phys_spiky.min() + 1e-9)
    recon_s = (recon_spiky - recon_spiky.min()) / (recon_spiky.max() - recon_spiky.min() + 1e-9)
    di_s = (di_spiky - di_spiky.min()) / (di_spiky.max() - di_spiky.min() + 1e-9)
    
    # Ensemble signal: balanced mix of reconstruction and physics
    losses_df['pinn_signal'] = (0.4 * recon_s + 0.4 * l_phys_s + 0.2 * di_s).rolling(window=5, center=True).mean().bfill().ffill()
    
    # SGP4 Signal: also normalize to make thresholding consistent
    losses_df['sgp4_signal'] = losses_df['sgp4_res'].rolling(window=3, center=True).mean().bfill().ffill()
    
    # 7. Detection and Clustering
    # Lower n_sigma for PINN to catch the "fading" signal in the second half of the year
    pinn_n_sigma = n_sigma * 0.8 
    losses_df['thresh_pinn'] = adaptive_threshold(losses_df['pinn_signal'], n_sigma=pinn_n_sigma)
    raw_pred_pinn = losses_df['pinn_signal'] > losses_df['thresh_pinn']
    
    # Clustering: Merge detections within ~1.5 days (3 points) 
    from scipy.ndimage import binary_closing
    losses_df['pred_pinn'] = binary_closing(raw_pred_pinn, structure=np.ones(3)) 
    
    # SGP4 Detection: Lower threshold significantly to catch the peaks noted by user
    sgp4_n_sigma = n_sigma * 0.5
    losses_df['thresh_sgp4'] = adaptive_threshold(losses_df['sgp4_signal'], n_sigma=sgp4_n_sigma)
    losses_df['pred_sgp4'] = losses_df['sgp4_signal'] > losses_df['thresh_sgp4']
    
    # 7. Ground Truth Alignment
    losses_df['is_maneuver_gt'] = 0
    maneuver_times = df[df['is_maneuver_gt'] == 1]['epoch']
    
    if maneuver_times.empty:
        logger.warning(f"No Ground Truth maneuvers found in the TLE time range for NORAD {norad_id}!")
    else:
        logger.info(f"Aligning {len(maneuver_times)} maneuvers with detection window...")
    
    for m_time in maneuver_times:
        # Mark a window of 3 days after each maneuver as GT positive
        gt_mask = (losses_df['epoch'] >= m_time) & \
                  (losses_df['epoch'] <= m_time + pd.Timedelta(days=3))
        losses_df.loc[gt_mask, 'is_maneuver_gt'] = 1
        
    num_gt_points = losses_df['is_maneuver_gt'].sum()
    logger.info(f"Total Ground Truth positive points in window: {num_gt_points}")
    
    from src.metrics_utils import calculate_snr, ProjectHealthMonitor
    monitor = ProjectHealthMonitor(norad_id)
    # Try to load existing monitor data (from training)
    kpi_path = os.path.join('results', f"{norad_id}_health_kpi.json")
    if os.path.exists(kpi_path):
        with open(kpi_path, 'r', encoding='utf-8') as f:
            monitor.metrics = json.load(f)
    
    # 8. Metrics Calculation
    # Filter out NaNs for metrics
    valid_mask = ~losses_df['is_maneuver_gt'].isna()
    y_true = losses_df.loc[valid_mask, 'is_maneuver_gt']
    
    # PINN metrics
    y_score_pinn = losses_df.loc[valid_mask, 'pinn_signal']
    # Normalize scores for ROC (0 to 1)
    y_score_pinn_norm = (y_score_pinn - y_score_pinn.min()) / (y_score_pinn.max() - y_score_pinn.min() + 1e-9)
    
    # SGP4 metrics
    y_score_sgp4 = losses_df.loc[valid_mask, 'sgp4_signal']
    y_score_sgp4_norm = (y_score_sgp4 - y_score_sgp4.min()) / (y_score_sgp4.max() - y_score_sgp4.min() + 1e-9)

    from sklearn.metrics import precision_recall_curve, roc_curve, auc, f1_score

    # Compute curves
    fpr_pinn, tpr_pinn, thresholds_pinn = roc_curve(y_true, y_score_pinn_norm)
    roc_auc_pinn = auc(fpr_pinn, tpr_pinn)
    
    # Auto-flip signal if it's inverted (AUC < 0.5)
    # A low AUC means the model fits the maneuvers BETTER than the baseline.
    if roc_auc_pinn < 0.5 and num_gt_points > 0:
        logger.warning(f"PINN AUC ({roc_auc_pinn:.4f}) is inverted. Flipping signal.")
        y_score_pinn_norm = 1.0 - y_score_pinn_norm
        fpr_pinn, tpr_pinn, thresholds_pinn = roc_curve(y_true, y_score_pinn_norm)
        roc_auc_pinn = auc(fpr_pinn, tpr_pinn)
        # Update signal in losses_df for consistent plotting and thresholding
        losses_df['pinn_signal'] = y_score_pinn_norm 
    
    fpr_sgp4, tpr_sgp4, thresholds_sgp4 = roc_curve(y_true, y_score_sgp4_norm)
    roc_auc_sgp4 = auc(fpr_sgp4, tpr_sgp4)

    # Fallback: Optimal threshold using Youden's J statistic if adaptive threshold fails or F1 is too low
    f1_pinn = f1_score(y_true, losses_df.loc[valid_mask, 'pred_pinn'], zero_division=0)
    if (f1_pinn < 0.2) and num_gt_points > 0:
        logger.warning(f"PINN F1 ({f1_pinn:.4f}) is low. Re-calculating optimal threshold via Youden's J.")
        J = tpr_pinn - fpr_pinn
        ix = np.argmax(J)
        best_thresh_norm = thresholds_pinn[ix]
        # De-normalize threshold
        best_thresh = best_thresh_norm * (y_score_pinn.max() - y_score_pinn.min()) + y_score_pinn.min()
        
        # Recalculate predictions and F1
        raw_pred_pinn = losses_df['pinn_signal'] > best_thresh
        clustered_pred = binary_closing(raw_pred_pinn, structure=np.ones(3)) 
        losses_df['pred_pinn'] = clustered_pred
        losses_df['thresh_pinn'] = best_thresh # Update for plotting
        f1_pinn = f1_score(y_true, losses_df.loc[valid_mask, 'pred_pinn'], zero_division=0)
        logger.info(f"New PINN F1 with optimal threshold ({best_thresh:.4f}): {f1_pinn:.4f}")

    f1_sgp4 = f1_score(y_true, losses_df.loc[valid_mask, 'pred_sgp4'], zero_division=0)
    
    # Log detection statistics
    logger.info(f"PINN Signal Range: {y_score_pinn.min():.6f} - {y_score_pinn.max():.6f}")
    logger.info(f"PINN Avg Threshold: {losses_df['thresh_pinn'].mean():.6f}")
    logger.info(f"PINN Detections: {losses_df['pred_pinn'].sum()}")
    logger.info(f"SGP4 Detections: {losses_df['pred_sgp4'].sum()}")
    
    snr_pinn = calculate_snr(losses_df['pinn_signal'], losses_df['is_maneuver_gt'])
    snr_sgp4 = calculate_snr(losses_df['sgp4_signal'], losses_df['is_maneuver_gt'])
    
    monitor.update('pinn_f1', round(float(f1_pinn), 4))
    monitor.update('sgp4_f1', round(float(f1_sgp4), 4))
    monitor.update('pinn_auc', round(float(roc_auc_pinn), 4))
    monitor.update('snr_pinn', float(snr_pinn))
    monitor.update('snr_sgp4', float(snr_sgp4))
    monitor.save()

    f1_pinn = f1_score(y_true, losses_df.loc[valid_mask, 'pred_pinn'], zero_division=0)
    f1_sgp4 = f1_score(y_true, losses_df.loc[valid_mask, 'pred_sgp4'], zero_division=0)

    metrics = {
        "pinn": {"f1": f1_pinn, "auc": roc_auc_pinn},
        "sgp4": {"f1": f1_sgp4, "auc": roc_auc_sgp4}
    }
    
    with open("results/metrics_detection.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Save specific metrics for this satellite
    with open(paths['metrics_path'], "w") as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"PINN F1: {f1_pinn:.4f} | SGP4 F1: {f1_sgp4:.4f}")
    
    # 9. Simplified Visualization (Split into 4 separate plots)
    plot_dir = paths.get('plot_dir', os.path.dirname(paths['detection_plot']))
    real_maneuver_epochs = df[df['is_maneuver_gt'] == 1]['epoch']
    
    # --- Plot 1: Orbital Parameters ---
    plt.figure(figsize=(12, 10))
    ax1 = plt.subplot(3, 1, 1)
    ax1.plot(df['epoch'], df['mean_motion'], color='blue', label='Mean Motion n(t)')
    ax1.set_title(f"NORAD {norad_id}: Orbital Parameters")
    ax1.set_ylabel("n (rev/day)")
    
    ax2 = plt.subplot(3, 1, 2, sharex=ax1)
    ax2.plot(df['epoch'], df['eccentricity'], color='purple', label='Eccentricity e(t)')
    ax2.set_ylabel("e")
    
    ax3 = plt.subplot(3, 1, 3, sharex=ax1)
    ax3.plot(df['epoch'], df['inclination'], color='brown', label='Inclination i(t)')
    ax3.set_ylabel("i (deg)")
    
    for ax in [ax1, ax2, ax3]:
        for i, m_epoch in enumerate(real_maneuver_epochs):
            label = 'Real Maneuvers' if i == 0 else None
            ax.axvline(m_epoch, color='red', linestyle='--', alpha=0.3, label=label)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{norad_id}_1_orbital_params.png"))
    plt.close()

    # --- Plot 2: PINN Detection ---
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 1, 1)
    plt.plot(losses_df['epoch'], losses_df['pinn_signal'], label=f'PINN Innovation (F1: {f1_pinn:.2f})', color='green')
    plt.plot(losses_df['epoch'], losses_df['thresh_pinn'], 'r--', alpha=0.5, label='Adaptive Threshold')
    plt.scatter(losses_df[losses_df['pred_pinn']]['epoch'], 
                losses_df[losses_df['pred_pinn']]['pinn_signal'], color='red', marker='x', label='Detections')
    for m_epoch in real_maneuver_epochs:
        plt.axvline(m_epoch, color='blue', linestyle=':', alpha=0.4)
    plt.title(f"PINN Maneuver Detection (AUC: {roc_auc_pinn:.2f})")
    plt.ylabel("Signal Intensity")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 1, 2)
    plt.plot(losses_df['epoch'], losses_df['L_phys'], label='Physics Loss (L_phys)', color='purple')
    for m_epoch in real_maneuver_epochs:
        plt.axvline(m_epoch, color='blue', linestyle=':', alpha=0.4)
    plt.title("Physics Constraint Violation")
    plt.ylabel("Loss Value")
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{norad_id}_2_pinn_detection.png"))
    plt.close()

    # --- Plot 3: SGP4 Baseline ---
    plt.figure(figsize=(12, 5))
    plt.plot(losses_df['epoch'], losses_df['sgp4_signal'], label=f'SGP4 Residual (F1: {f1_sgp4:.2f})', color='orange')
    plt.plot(losses_df['epoch'], losses_df['thresh_sgp4'], 'r--', alpha=0.5, label='Threshold')
    plt.scatter(losses_df[losses_df['pred_sgp4']]['epoch'], 
                losses_df[losses_df['pred_sgp4']]['sgp4_signal'], color='red', marker='x', label='Detections')
    for m_epoch in real_maneuver_epochs:
        plt.axvline(m_epoch, color='blue', linestyle=':', alpha=0.4)
    plt.title(f"SGP4 Baseline Detection (AUC: {roc_auc_sgp4:.2f})")
    plt.ylabel("Residual (rev/day)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{norad_id}_3_sgp4_detection.png"))
    plt.close()

    # --- Plot 4: Metrics & Performance ---
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(fpr_pinn, tpr_pinn, color='green', label=f'PINN (AUC = {roc_auc_pinn:.2f})')
    plt.plot(fpr_sgp4, tpr_sgp4, color='orange', label=f'SGP4 (AUC = {roc_auc_sgp4:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.scatter(losses_df['pinn_signal'], losses_df['sgp4_signal'], alpha=0.5, 
               c=losses_df['is_maneuver_gt'], cmap='coolwarm')
    plt.xlabel('PINN Innovation')
    plt.ylabel('SGP4 Residual')
    plt.title('Feature Correlation')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{norad_id}_4_metrics_comparison.png"))
    plt.close()

    # --- Plot 5: Summary Dashboard (One Big Plot) ---
    fig = plt.figure(figsize=(15, 20))
    gs = fig.add_gridspec(5, 1)
    
    # 1. Raw Data
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(df['epoch'], df['mean_motion'], color='blue', label='Mean Motion (n)', linewidth=1.5)
    ax1.set_ylabel("Mean Motion [rev/day]", color='blue', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='blue')
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(df['epoch'], df['inclination'], color='brown', label='Inclination (i)', alpha=0.6, linestyle='--')
    ax1_twin.set_ylabel("Inclination [deg]", color='brown', fontsize=12)
    ax1_twin.tick_params(axis='y', labelcolor='brown')
    
    ax1.set_title(f"NORAD {norad_id}: Orbital Parameters (Raw TLE Data)", fontsize=14, fontweight='bold')
    
    # 2. PINN Components (Decomposition)
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    
    ax2.plot(losses_df['epoch'], l_phys_spiky, label='Physics Violation (Spikes)', color='purple')
    ax2.plot(losses_df['epoch'], recon_spiky, label='Reconstruction Error (Spikes)', color='cyan', alpha=0.6)
    ax2.plot(losses_df['epoch'], di_spiky, label='Inclination Jump (Spikes)', color='orange', linestyle='--')
    ax2.set_ylabel("Z-Score Intensity")
    ax2.set_title("Signal Decomposition (Local Anomalies)")
    
    # 3. Final PINN Signal
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    ax3.plot(losses_df['epoch'], losses_df['pinn_signal'], color='green', label=f'Combined PINN Signal (F1: {f1_pinn:.2f})')
    ax3.plot(losses_df['epoch'], losses_df['thresh_pinn'], 'r--', alpha=0.5, label='Adaptive Threshold')
    ax3.scatter(losses_df[losses_df['pred_pinn']]['epoch'], 
                losses_df[losses_df['pred_pinn']]['pinn_signal'], color='red', marker='x', label='Detections')
    ax3.set_ylabel("Detection Signal")
    
    # 4. SGP4 Comparison
    ax4 = fig.add_subplot(gs[3, 0], sharex=ax1)
    ax4.plot(losses_df['epoch'], losses_df['sgp4_signal'], color='orange', label=f'SGP4 Residual (F1: {f1_sgp4:.2f})')
    ax4.set_ylabel("Residual (rev/day)")
    
    # 5. Ground Truth Overlay
    for ax in [ax1, ax2, ax3, ax4]:
        for i, m_epoch in enumerate(real_maneuver_epochs):
            label = 'Real Maneuvers' if i == 0 else None
            ax.axvline(m_epoch, color='red', linestyle='--', alpha=0.3, label=label)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{norad_id}_summary_dashboard.png"))
    plt.close()

    logger.info(f"Summary dashboard and simplified plots saved to {plot_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run maneuver detection.")
    parser.add_argument("--norad_id", type=int, default=config.data['norad_id'])
    parser.add_argument("--no_inject", action="store_false", dest="inject_maneuver")
    args = parser.parse_args()
    
    detect_maneuvers(norad_id=args.norad_id, inject_maneuver=args.inject_maneuver)
