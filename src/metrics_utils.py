import numpy as np
import json
import os
import time

def calculate_physics_gain(mae_pure_lstm, mae_pinn):
    """
    Calculates how much physics component improved the model's accuracy.
    Physics Gain = (MAE_lstm - MAE_pinn) / MAE_lstm * 100%
    """
    if mae_pure_lstm == 0: return 0.0
    gain = (mae_pure_lstm - mae_pinn) / mae_pure_lstm * 100
    return round(gain, 2)

def calculate_snr(signal, is_maneuver_gt):
    """
    Calculates Signal-to-Noise Ratio for the detection signal.
    SNR = Mean(Signal during maneuver) / Std(Signal during quiet period)
    """
    maneuver_mask = is_maneuver_gt == 1
    quiet_mask = is_maneuver_gt == 0
    
    if not maneuver_mask.any() or not quiet_mask.any():
        return 0.0
    
    signal_mean = np.mean(signal[maneuver_mask])
    noise_std = np.std(signal[quiet_mask])
    
    if noise_std == 0: return 0.0
    return round(signal_mean / noise_std, 2)

class ProjectHealthMonitor:
    """Tracks and saves project KPIs for each run."""
    def __init__(self, norad_id, results_dir='results'):
        self.norad_id = norad_id
        self.results_dir = results_dir
        self.metrics = {
            'norad_id': norad_id,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'physics_gain_pct': 0.0,
            'pinn_f1': 0.0,
            'sgp4_f1': 0.0,
            'pinn_auc': 0.0,
            'snr_pinn': 0.0,
            'snr_sgp4': 0.0,
            'training_time_sec': 0.0
        }

    def update(self, key, value):
        if key in self.metrics:
            self.metrics[key] = value

    def save(self):
        os.makedirs(self.results_dir, exist_ok=True)
        file_path = os.path.join(self.results_dir, f"{self.norad_id}_health_kpi.json")
        with open(file_path, 'w') as f:
            json.dump(self.metrics, f, indent=4)
        return file_path
