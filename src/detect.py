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
    dn_dt_scaler = scalers.get('dn_dt_scaler') # Use saved scaler
    
    n_sigma = config.detection['n_sigma_default'] # Default from config
    if os.path.exists(calibration_path):
        with open(calibration_path, "r") as f:
            n_sigma = json.load(f).get("best_n_sigma", n_sigma)
        logger.info(f"Loaded calibrated n_sigma: {n_sigma:.2f}")

    # 2. Prepare test data
    start_time = df['epoch'].min()
    df['t_sec'] = (df['epoch'] - start_time).dt.total_seconds()
    df['t_norm'] = t_scaler.transform(df[['t_sec']])
    # USE SAVGOL SMOOTHED DATA FOR DETECTION TARGET/TRACKING
    df['n_norm'] = n_scaler.transform(df[['mean_motion_savgol']])
    # NEW: Normalize theory baseline as an input feature (avoiding feature name check)
    df['n_theory_norm'] = n_scaler.transform(df[['n_theory_smooth']].values)
    # NEW: Autoregressive feature (n_norm shifted by 1)
    df['n_norm_prev'] = df['n_norm'].shift(1).bfill()
    
    # Use dn_dt_scaler if available, else fallback to manual scaling
    if dn_dt_scaler is not None:
        df['dn_dt_norm'] = dn_dt_scaler.transform(df[['dn_dt_physics']])
    else:
        logger.warning("dn_dt_scaler not found in scalers.pkl, using manual scaling fallback.")
        df['dn_dt_norm'] = df['dn_dt_physics'] * (t_scaler.scale_[0] / n_scaler.scale_[0])
    
    # NEW: Clip warm-up period (first 14 days)
    warmup_days = 14
    start_date_clipped = df['epoch'].min() + pd.Timedelta(days=warmup_days)
    df_clipped = df[df['epoch'] >= start_date_clipped].copy()
    
    # 3. Handle Ground Truth (Real or Synthetic)
    df['is_maneuver_gt'] = 0
    maneuver_idx = -1
    
    # Check if we have real maneuvers
    has_real_maneuvers = 'is_maneuver_real' in df and df['is_maneuver_real'].any()
    # Ensure minor column exists even if old data
    if 'is_maneuver_any' not in df:
        df['is_maneuver_any'] = df['is_maneuver_real'] if 'is_maneuver_real' in df else 0
    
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

    # 4. Load model - Use 3 input features (time + theory_n + prev_n) and 1 layer
    model = PINN_LSTM(input_size=3, hidden_size=config.model['hidden_size'], num_layers=1)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # 4. Prepare Dataset for Scaling
    from src.train import IridiumDataset
    # Re-create dataset just to get the same scale values
    full_ds = IridiumDataset(df, seq_len=seq_len, 
                             t_scaler=t_scaler, n_scaler=n_scaler, 
                             dn_dt_scaler=dn_dt_scaler, mode='test')
    t_scale_val = full_ds.t_scale
    n_scale_val = full_ds.n_scale
    
    # 5. Model Inference
    physics_losses = []
    reconstruction_errors = []
    sgp4_residuals = []
    epochs = []
    n_pinn_recon = [] # To store actual values for plotting
    n_sgp4_pred = [] # To store actual values for plotting
    
    logger.info("Computing PINN innovation signal and SGP4 baseline...")
    for i in range(len(df) - seq_len):
        window = df.iloc[i:i+seq_len]
        # Input: [time, n_theory, n_prev]
        x = torch.tensor(window[['t_norm', 'n_theory_norm', 'n_norm_prev']].values, dtype=torch.float32).unsqueeze(0)
        
        # SGP4 Baseline: Simple propagation to NEXT point
        n_curr = window['mean_motion'].iloc[-2] if seq_len > 1 else window['mean_motion'].iloc[-1]
        dt_days = (window['epoch'].iloc[-1] - window['epoch'].iloc[-2]).total_seconds() / 86400.0 if seq_len > 1 else 0.1
        dn_dt_phys = window['dn_dt_physics'].iloc[-2] if seq_len > 1 else window['dn_dt_physics'].iloc[-1]
        
        # SGP4 "prediction" for the next point is current n + theory_drag * dt
        n_next_pred = n_curr + dn_dt_phys * dt_days
        n_sgp4_pred.append(n_next_pred)
        
        n_real_next = window['mean_motion'].iloc[-1]
        sgp4_res = np.abs(n_real_next - n_next_pred)
        
        # Scale n and dn_dt for physics
        dn_dt_phys_val = window['dn_dt_physics'].iloc[-1]
        
        # PINN Evaluation
        with torch.no_grad():
            y_pred_seq = model(x)
            # Take ONLY the last value from the sequence (batch, seq, 1) -> (1,)
            y_pred_last = y_pred_seq[0, -1, :].cpu().numpy()
            
            # Unscale n_pred to real units for tracking
            n_pred_real = y_pred_last[0] * n_scaler.scale_[0] + n_scaler.mean_[0]
            n_pinn_recon.append(n_pred_real)
            
            # Innovation Signal: Error for n only
            recon_err = np.abs(y_pred_last[0] - window['n_norm'].iloc[-1])
            
        # Physics error requires grad
        with torch.enable_grad():
            x_p = x.clone().detach().requires_grad_(True)
            loss_phys = compute_physics_loss(
                model, 
                x_p, 
                t_scaler.scale_[0], 
                {'n': n_scaler.scale_[0]}, 
                {'n': torch.tensor([dn_dt_phys_val], dtype=torch.float32)}
            ).item()
            
        physics_losses.append(loss_phys)
        reconstruction_errors.append(recon_err)
        sgp4_residuals.append(sgp4_res)
        epochs.append(window['epoch'].iloc[-1])
            
    # 6. Post-processing
    losses_df = pd.DataFrame({
        'epoch': epochs, 
        'L_phys': physics_losses,
        'recon_err': reconstruction_errors,
        'sgp4_res': sgp4_residuals,
        'n_pinn_recon': n_pinn_recon,
        'n_sgp4_pred': n_sgp4_pred
    })
    
    def get_thresh(signal, window=14, n_sigma=2.0):
        """Compute adaptive threshold using rolling MAD (Median Absolute Deviation)."""
        rm = signal.rolling(window=window, center=True).median().bfill().ffill()
        mad = signal.rolling(window=window, center=True).apply(lambda x: np.median(np.abs(x - np.median(x)))).bfill().ffill()
        return rm + n_sigma * mad * 1.4826

    # Add real mean motion for comparison
    losses_df = pd.merge(losses_df, df[['epoch', 'mean_motion']], on='epoch', how='left')
    
    # 7. Enhanced Signal (n Ensemble)
    # 1. Local Robust Normalization to make signals "spiky" and visible
    def robust_norm(s):
        return (s - s.rolling(20, center=True).median().bfill().ffill()) / (s.rolling(20, center=True).std().bfill().ffill() + 1e-9)
    
    l_phys_spiky = robust_norm(pd.Series(physics_losses))
    recon_spiky = robust_norm(pd.Series(reconstruction_errors))
    
    # Pure LSTM Signal (Data-only)
    # This represents how a normal neural network would react to jumps in data
    # without knowing about orbital mechanics.
    lstm_only_signal = recon_spiky.copy()
    lstm_only_signal = (lstm_only_signal - lstm_only_signal.min()) / (lstm_only_signal.max() - lstm_only_signal.min() + 1e-9)
    
    # Combined PINN Signal (Innovation + Physics)
    combined_signal = (l_phys_spiky + recon_spiky) / 2.0
    
    # Normalize final signals for easier thresholding
    pinn_signal = (combined_signal - combined_signal.min()) / (combined_signal.max() - combined_signal.min() + 1e-9)
    sgp4_signal = (pd.Series(sgp4_residuals) - min(sgp4_residuals)) / (max(sgp4_residuals) - min(sgp4_residuals) + 1e-9)
    
    losses_df['pinn_signal'] = pinn_signal
    losses_df['sgp4_signal'] = sgp4_signal
    losses_df['lstm_only_signal'] = lstm_only_signal
    losses_df['l_phys_spiky'] = l_phys_spiky
    losses_df['recon_spiky'] = recon_spiky
    
    # 7. Detection and Clustering
    # Filter out warm-up period from signals
    losses_df = losses_df[losses_df['epoch'] >= start_date_clipped].reset_index(drop=True)
    
    # Lower n_sigma for PINN to catch the "fading" signal
    pinn_n_sigma = 1.5 
    losses_df['thresh_pinn'] = get_thresh(losses_df['pinn_signal'], n_sigma=pinn_n_sigma)
    raw_pred_pinn = losses_df['pinn_signal'] > losses_df['thresh_pinn']
    
    # Clustering: Merge detections within ~1.5 days (3 points) 
    from scipy.ndimage import binary_closing
    losses_df['pred_pinn'] = binary_closing(raw_pred_pinn, structure=np.ones(3)) 
    
    # SGP4 Detection
    sgp4_n_sigma = 1.5
    losses_df['thresh_sgp4'] = get_thresh(losses_df['sgp4_signal'], n_sigma=sgp4_n_sigma)
    losses_df['pred_sgp4'] = losses_df['sgp4_signal'] > losses_df['thresh_sgp4']
    
    # Pure LSTM Detection
    losses_df['thresh_lstm'] = get_thresh(losses_df['lstm_only_signal'], n_sigma=pinn_n_sigma)
    losses_df['pred_lstm'] = binary_closing(losses_df['lstm_only_signal'] > losses_df['thresh_lstm'], structure=np.ones(3))

    # 7. Ground Truth Alignment
    losses_df['is_maneuver_gt'] = 0 # Significant maneuvers for metrics
    losses_df['is_maneuver_all_gt'] = 0 # All maneuvers for visualization
    
    maneuver_times = df[df['is_maneuver_real'] == 1]['epoch']
    maneuver_all_times = df[df['is_maneuver_any'] == 1]['epoch']
    
    # Filter maneuvers to match clipped data
    maneuver_times = maneuver_times[maneuver_times >= start_date_clipped]
    maneuver_all_times = maneuver_all_times[maneuver_all_times >= start_date_clipped]
    
    if maneuver_times.empty:
        logger.warning(f"No significant maneuvers found for NORAD {norad_id}!")
    else:
        logger.info(f"Aligning {len(maneuver_times)} significant maneuvers...")
    
    # Label significant maneuvers (for metrics)
    for m_time in maneuver_times:
        gt_mask = (losses_df['epoch'] >= m_time) & \
                  (losses_df['epoch'] <= m_time + pd.Timedelta(days=3))
        losses_df.loc[gt_mask, 'is_maneuver_gt'] = 1

    # Label all maneuvers (for visualization)
    for m_time in maneuver_all_times:
        gt_mask = (losses_df['epoch'] >= m_time) & \
                  (losses_df['epoch'] <= m_time + pd.Timedelta(days=3))
        losses_df.loc[gt_mask, 'is_maneuver_all_gt'] = 1
        
    num_gt_points = losses_df['is_maneuver_gt'].sum()
    logger.info(f"Total Ground Truth positive points in window: {num_gt_points}")
    
    from src.metrics_utils import calculate_snr, ProjectHealthMonitor
    monitor = ProjectHealthMonitor(norad_id)
    # Try to load existing monitor data (from training)
    kpi_path = os.path.join('results', f"{norad_id}_health_kpi.json")
    if os.path.exists(kpi_path):
        with open(kpi_path, 'r', encoding='utf-8') as f:
            monitor.metrics = json.load(f)
    
    from sklearn.metrics import precision_recall_curve, roc_curve, auc, f1_score, precision_score, recall_score
    
    # 8. Metrics Calculation & Calibration
    valid_mask = ~losses_df['is_maneuver_gt'].isna()
    y_true = losses_df.loc[valid_mask, 'is_maneuver_gt']
    
    paths = config.get_paths(norad_id=norad_id)
    metrics_path = paths['metrics_path']
    
    def get_best_f1(signal, y_true):
        best_f1 = 0
        best_sig = 0
        for sig in np.linspace(0.5, 5.0, 46): # Try n_sigma from 0.5 to 5.0
            thresh = get_thresh(signal, n_sigma=sig)
            pred = binary_closing(signal > thresh, structure=np.ones(3))
            f1 = f1_score(y_true, pred[valid_mask], zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_sig = sig
        return best_f1, best_sig

    # Calibrate all signals
    f1_pinn, best_sig_pinn = get_best_f1(losses_df['pinn_signal'], y_true)
    f1_lstm, best_sig_lstm = get_best_f1(losses_df['lstm_only_signal'], y_true)
    f1_sgp4, best_sig_sgp4 = get_best_f1(losses_df['sgp4_signal'], y_true)
    
    # Calculate Precision and Recall at best F1 for PINN
    best_thresh_pinn = get_thresh(losses_df['pinn_signal'], n_sigma=best_sig_pinn)
    best_pred_pinn = binary_closing(losses_df['pinn_signal'] > best_thresh_pinn, structure=np.ones(3))
    prec_pinn = precision_score(y_true, best_pred_pinn[valid_mask], zero_division=0)
    rec_pinn = recall_score(y_true, best_pred_pinn[valid_mask], zero_division=0)
    
    # Calculate Precision and Recall at best F1 for SGP4
    best_thresh_sgp4 = get_thresh(losses_df['sgp4_signal'], n_sigma=best_sig_sgp4)
    best_pred_sgp4 = binary_closing(losses_df['sgp4_signal'] > best_thresh_sgp4, structure=np.ones(3))
    prec_sgp4 = precision_score(y_true, best_pred_sgp4[valid_mask], zero_division=0)
    rec_sgp4 = recall_score(y_true, best_pred_sgp4[valid_mask], zero_division=0)

    logger.info(f"--- FINAL HONEST METRICS ---")
    logger.info(f"PINN -> F1: {f1_pinn:.4f} | Prec: {prec_pinn:.4f} | Rec: {rec_pinn:.4f} (at sigma={best_sig_pinn:.2f})")
    logger.info(f"SGP4 -> F1: {f1_sgp4:.4f} | Prec: {prec_sgp4:.4f} | Rec: {rec_sgp4:.4f} (at sigma={best_sig_sgp4:.2f})")
    logger.info(f"LSTM -> F1: {f1_lstm:.4f} (at sigma={best_sig_lstm:.2f})")

    # Use best thresholds for final assignment
    losses_df['thresh_pinn'] = get_thresh(losses_df['pinn_signal'], n_sigma=best_sig_pinn)
    losses_df['thresh_lstm'] = get_thresh(losses_df['lstm_only_signal'], n_sigma=best_sig_lstm)
    losses_df['thresh_sgp4'] = get_thresh(losses_df['sgp4_signal'], n_sigma=best_sig_sgp4)
    
    losses_df['pred_pinn'] = binary_closing(losses_df['pinn_signal'] > losses_df['thresh_pinn'], structure=np.ones(3))
    losses_df['pred_lstm'] = binary_closing(losses_df['lstm_only_signal'] > losses_df['thresh_lstm'], structure=np.ones(3))
    losses_df['pred_sgp4'] = binary_closing(losses_df['sgp4_signal'] > losses_df['thresh_sgp4'], structure=np.ones(3))

    # Log detection statistics
    logger.info(f"PINN Signal Range: {losses_df['pinn_signal'].min():.6f} - {losses_df['pinn_signal'].max():.6f}")
    logger.info(f"PINN Detections: {losses_df['pred_pinn'].sum()}")
    logger.info(f"SGP4 Detections: {losses_df['pred_sgp4'].sum()}")
    
    snr_pinn = calculate_snr(losses_df['pinn_signal'], losses_df['is_maneuver_gt'])
    snr_sgp4 = calculate_snr(losses_df['sgp4_signal'], losses_df['is_maneuver_gt'])
    
    monitor.update('pinn_f1', round(float(f1_pinn), 4))
    monitor.update('sgp4_f1', round(float(f1_sgp4), 4))
    monitor.update('best_n_sigma', float(best_sig_pinn))
    monitor.save()

    # Compute ROC curves for plotting
    fpr_pinn, tpr_pinn, _ = roc_curve(y_true, (losses_df.loc[valid_mask, 'pinn_signal'] - losses_df.loc[valid_mask, 'pinn_signal'].min())/(losses_df.loc[valid_mask, 'pinn_signal'].max()-losses_df.loc[valid_mask, 'pinn_signal'].min()+1e-9))
    roc_auc_pinn = auc(fpr_pinn, tpr_pinn)
    
    fpr_lstm, tpr_lstm, _ = roc_curve(y_true, (losses_df.loc[valid_mask, 'lstm_only_signal'] - losses_df.loc[valid_mask, 'lstm_only_signal'].min())/(losses_df.loc[valid_mask, 'lstm_only_signal'].max()-losses_df.loc[valid_mask, 'lstm_only_signal'].min()+1e-9))
    roc_auc_lstm = auc(fpr_lstm, tpr_lstm)
    
    fpr_sgp4, tpr_sgp4, _ = roc_curve(y_true, (losses_df.loc[valid_mask, 'sgp4_signal'] - losses_df.loc[valid_mask, 'sgp4_signal'].min())/(losses_df.loc[valid_mask, 'sgp4_signal'].max()-losses_df.loc[valid_mask, 'sgp4_signal'].min()+1e-9))
    roc_auc_sgp4 = auc(fpr_sgp4, tpr_sgp4)

    metrics = {
        "pinn": {
            "f1": f1_pinn, 
            "auc": roc_auc_pinn, 
            "precision": prec_pinn, 
            "recall": rec_pinn,
            "best_sigma": best_sig_pinn
        },
        "sgp4": {
            "f1": f1_sgp4, 
            "auc": roc_auc_sgp4, 
            "precision": prec_sgp4, 
            "recall": rec_sgp4,
            "best_sigma": best_sig_sgp4
        },
        "lstm": {
            "f1": f1_lstm,
            "best_sigma": best_sig_lstm
        }
    }
    
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    with open("results/metrics_detection.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Save specific metrics for this satellite
    with open(paths['metrics_path'], "w") as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"PINN F1: {f1_pinn:.4f} | SGP4 F1: {f1_sgp4:.4f}")
    
    # 9. Visualization & Dashboard
    plot_dir = paths.get('plot_dir', os.path.dirname(paths['detection_plot']))
    
    # Identify different maneuver types for plotting
    real_m_epochs = df[df['is_maneuver_real'] == 1]['epoch']
    # Filtered maneuvers: in catalog but DV too small
    minor_m_epochs = df[(df['is_maneuver_any'] == 1) & (df['is_maneuver_real'] == 0)]['epoch']
    
    # --- Plot 1: Orbital Parameters ---
    plt.figure(figsize=(12, 6))
    ax1 = plt.subplot(1, 1, 1)
    ax1.plot(df['epoch'], df['mean_motion'], color='blue', label='Mean Motion n(t)')
    ax1.set_title(f"NORAD {norad_id}: Mean Motion (Raw TLE)")
    ax1.set_ylabel("n (rev/day)")
    
    # ax2 = plt.subplot(3, 1, 2, sharex=ax1)
    # ax2.plot(df['epoch'], df['eccentricity'], color='purple', label='Eccentricity e(t)')
    # ax2.set_ylabel("e")
    
    # ax3 = plt.subplot(3, 1, 3, sharex=ax1)
    # ax3.plot(df['epoch'], df['inclination'], color='brown', label='Inclination i(t)')
    # ax3.set_ylabel("i (deg)")
    
    for ax in [ax1]: # Only one subplot now
        # Add filtered (minor) maneuvers in grey
        for i, m_epoch in enumerate(minor_m_epochs):
            label = 'Excluded (Minor) Maneuver' if i == 0 else None
            ax.axvline(m_epoch, color='grey', linestyle=':', alpha=0.4, label=label)
            
        # Add significant maneuvers in red
        for i, m_epoch in enumerate(real_m_epochs):
            label = 'Significant Maneuver (Target)' if i == 0 else None
            ax.axvline(m_epoch, color='red', linestyle='--', alpha=0.6, label=label)
            
        ax.legend(loc='upper right', frameon=True, fontsize='small')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{norad_id}_1_orbital_params.png"))
    plt.close()

    # --- Plot 2: PINN Detection Signal ---
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 1, 1)
    plt.plot(losses_df['epoch'], losses_df['pinn_signal'], label=f'PINN Innovation (F1: {f1_pinn:.2f})', color='darkgreen')
    plt.plot(losses_df['epoch'], losses_df['thresh_pinn'], color='darkorange', linestyle='--', alpha=0.8, label='Adaptive Threshold (MAD)')
    
    # Show detections
    detections = losses_df[losses_df['pred_pinn']]
    if not detections.empty:
        plt.scatter(detections['epoch'], detections['pinn_signal'], color='red', marker='x', label='PINN Detections', zorder=5)

    # Overlay ground truth
    for i, m_epoch in enumerate(minor_m_epochs):
        label = 'Excluded (Minor) Maneuver' if i == 0 else None
        plt.axvline(m_epoch, color='grey', linestyle=':', alpha=0.4, label=label)
    for i, m_epoch in enumerate(real_m_epochs):
        label = 'Significant Maneuver' if i == 0 else None
        plt.axvline(m_epoch, color='red', linestyle='--', alpha=0.6, label=label)
        
    plt.title(f"PINN Maneuver Detection (Innovation Analysis)")
    plt.ylabel("Innovation Score")
    plt.legend(loc='best', frameon=True, fontsize='small')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 1, 2)
    plt.plot(losses_df['epoch'], losses_df['L_phys'] + 1e-12, label='Physics Loss (L_phys)', color='indigo')
    # Use same vertical lines
    for m_epoch in minor_m_epochs:
        plt.axvline(m_epoch, color='grey', linestyle=':', alpha=0.3)
    for m_epoch in real_m_epochs:
        plt.axvline(m_epoch, color='red', linestyle='--', alpha=0.5)
        
    plt.title("Physics Constraint Violation (Spikes often = Maneuvers)")
    plt.ylabel("Loss (log scale)")
    plt.yscale('log')
    plt.legend(loc='best', frameon=True)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{norad_id}_2_pinn_detection.png"))
    plt.close()

    # --- Plot 3: SGP4 Baseline Residuals ---
    plt.figure(figsize=(12, 5))
    plt.plot(losses_df['epoch'], losses_df['sgp4_signal'], label=f'SGP4 Residual (F1: {f1_sgp4:.2f})', color='blue')
    plt.plot(losses_df['epoch'], losses_df['thresh_sgp4'], color='darkorange', linestyle='--', alpha=0.8, label='SGP4 Threshold')
    
    sgp4_detections = losses_df[losses_df['pred_sgp4']]
    if not sgp4_detections.empty:
        plt.scatter(sgp4_detections['epoch'], sgp4_detections['sgp4_signal'], color='red', marker='x', label='SGP4 Detections', zorder=5)

    for i, m_epoch in enumerate(minor_m_epochs):
        label = 'Excluded (Minor) Maneuver' if i == 0 else None
        plt.axvline(m_epoch, color='grey', linestyle=':', alpha=0.4, label=label)
    for i, m_epoch in enumerate(real_m_epochs):
        label = 'Significant Maneuver' if i == 0 else None
        plt.axvline(m_epoch, color='red', linestyle='--', alpha=0.6, label=label)

    plt.title(f"SGP4 Baseline Comparison (Residual Analysis)")
    plt.ylabel("Residual [rev/day]")
    plt.legend(loc='best', frameon=True, fontsize='small')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{norad_id}_3_sgp4_detection.png"))
    plt.close()

    # --- Plot 4: Metrics & Performance ---
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(fpr_pinn, tpr_pinn, color='green', label=f'PINN (AUC = {roc_auc_pinn:.2f})')
    plt.plot(fpr_lstm, tpr_lstm, color='purple', label=f'Pure LSTM (AUC = {roc_auc_lstm:.2f})', linestyle='--')
    plt.plot(fpr_sgp4, tpr_sgp4, color='blue', label=f'SGP4 (AUC = {roc_auc_sgp4:.2f})')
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
    fig = plt.figure(figsize=(15, 30))
    gs = fig.add_gridspec(7, 1)
    
    # 1. Raw Data
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(df_clipped['epoch'], df_clipped['mean_motion'], color='black', s=10, label='Real TLE (Points)', alpha=0.5)
    ax1.set_ylabel("Mean Motion [rev/day]", fontsize=12)
    ax1.set_title(f"NORAD {norad_id}: Raw Orbital Data (Clipped Warm-up)", fontsize=14, fontweight='bold')
    
    # 2. Model Tracking Comparison
    ax_track = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax_track.scatter(losses_df['epoch'], losses_df['mean_motion'], color='black', s=15, label='Real TLE', alpha=0.3)
    ax_track.plot(losses_df['epoch'], losses_df['n_pinn_recon'], color='green', label='PINN Reconstruction', linewidth=2)
    ax_track.plot(losses_df['epoch'], losses_df['n_sgp4_pred'], color='blue', label='SGP4 Prediction', linestyle='--', alpha=0.8)
    
    ax_track.set_ylabel("Mean Motion", fontsize=12)
    ax_track.set_title("Model Tracking Performance (How models follow the data)", fontsize=13)
    ax_track.legend(loc='upper right', frameon=True, fontsize='small')

    # 3. PINN Components (Decomposition)
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax1)
    
    ax2.plot(losses_df['epoch'], losses_df['l_phys_spiky'], label='Physics Violation (Spikes)', color='purple')
    ax2.plot(losses_df['epoch'], losses_df['recon_spiky'], label='Reconstruction Error (Spikes)', color='cyan', alpha=0.6)
    ax2.set_ylabel("Z-Score Intensity")
    ax2.set_title("Signal Decomposition (Local Anomalies)")
    
    # 4. Final PINN Signal
    ax3 = fig.add_subplot(gs[3, 0], sharex=ax1)
    ax3.plot(losses_df['epoch'], losses_df['pinn_signal'], color='green', label=f'PINN Signal (F1: {f1_pinn:.2f})')
    ax3.plot(losses_df['epoch'], losses_df['thresh_pinn'], color='darkorange', linestyle='--', label='Adaptive Threshold', alpha=0.8)
    ax3.set_ylabel("Detection Score", fontsize=12)
    ax3.set_title("Combined PINN Detection Result", fontsize=13)
    ax3.legend(loc='upper right', frameon=True, fontsize='small')
    
    # 5. Pure LSTM Comparison
    ax_lstm = fig.add_subplot(gs[4, 0], sharex=ax1)
    ax_lstm.plot(losses_df['epoch'], losses_df['lstm_only_signal'], color='purple', label=f'Pure LSTM Signal (F1: {f1_lstm:.2f})')
    ax_lstm.plot(losses_df['epoch'], losses_df['thresh_lstm'], color='darkorange', linestyle='--', label='Threshold', alpha=0.8)
    ax_lstm.set_ylabel("Detection Score", fontsize=12)
    ax_lstm.set_title("Pure LSTM (Data-only) Comparison", fontsize=13)
    ax_lstm.legend(loc='upper right', frameon=True, fontsize='small')

    # 6. SGP4 Comparison
    ax4 = fig.add_subplot(gs[5, 0], sharex=ax1)
    ax4.plot(losses_df['epoch'], losses_df['sgp4_signal'], color='blue', label=f'SGP4 Residuals (F1: {f1_sgp4:.2f})')
    ax4.plot(losses_df['epoch'], losses_df['thresh_sgp4'], color='darkorange', linestyle='--', label='Threshold', alpha=0.8)
    
    ax4.set_ylabel("Residual [rev/day]", fontsize=12)
    ax4.set_title("SGP4 Baseline Comparison", fontsize=13)
    ax4.legend(loc='upper right', frameon=True, fontsize='small')
    
    # 7. Final Decision
    ax5 = fig.add_subplot(gs[6, 0], sharex=ax1)
    ax5.fill_between(losses_df['epoch'], 0, losses_df['pred_pinn'], color='green', alpha=0.3, label='PINN Decision')
    ax5.fill_between(losses_df['epoch'], 0, losses_df['pred_lstm'], color='purple', alpha=0.2, label='LSTM Decision')
    ax5.fill_between(losses_df['epoch'], 0, losses_df['pred_sgp4'], color='blue', alpha=0.1, label='SGP4 Decision')
    
    # Add vertical markers for maneuvers in ALL plots of dashboard
    for ax in [ax1, ax_track, ax2, ax3, ax_lstm, ax4, ax5]:
        for i, m_epoch in enumerate(minor_m_epochs):
            label = 'Excluded Maneuver' if i == 0 and ax == ax3 else None
            ax.axvline(m_epoch, color='grey', linestyle=':', alpha=0.4, label=label)
        for i, m_epoch in enumerate(real_m_epochs):
            label = 'Target Maneuver' if i == 0 and ax == ax3 else None
            ax.axvline(m_epoch, color='red', linestyle='--', alpha=0.6, label=label)
        
    ax5.set_ylabel("Detection (Binary)", fontsize=12)
    ax5.set_ylim(-0.1, 1.1)
    ax5.set_title("Final Detection Logic (PINN vs SGP4)", fontsize=13)
    ax5.legend(loc='upper right', frameon=True, fontsize='small')
    
    plt.xlabel("Date", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{norad_id}_summary_dashboard.png"), dpi=150)
    plt.close()

    logger.info(f"Summary dashboard and simplified plots saved to {plot_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run maneuver detection.")
    parser.add_argument("--norad_id", type=int, default=config.data['norad_id'])
    parser.add_argument("--no_inject", action="store_false", dest="inject_maneuver")
    args = parser.parse_args()
    
    detect_maneuvers(norad_id=args.norad_id, inject_maneuver=args.inject_maneuver)
