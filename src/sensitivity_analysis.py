import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
import json
from src.config import config
from src.detect import detect_maneuvers

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("SensitivityAnalysis")

def run_sensitivity(norad_id=config.data['norad_id']):
    """
    Tests detection performance across different maneuver sizes (Delta n).
    """
    # Delta n in rev/day. 
    # 0.0001 is very small (~1 cm/s), 0.005 is large (~0.5 m/s)
    delta_ns = [0.0001, 0.0003, 0.0005, 0.001, 0.002, 0.005]
    f1_scores = []
    
    paths = config.get_paths(norad_id=norad_id)
    
    logger.info(f"🚀 Starting Sensitivity Analysis for NORAD {norad_id}")
    
    for dn in delta_ns:
        logger.info(f"Testing Delta n = {dn}")
        
        # Run detection with specific delta n
        detect_maneuvers(norad_id=norad_id, inject_maneuver=True, maneuver_delta_n=dn)
        
        with open(paths['metrics_path'], "r") as f:
            metrics = json.load(f)
            
        f1_scores.append(metrics['pinn']['f1'])
        
    # Plot results
    plt.figure(figsize=(10, 6))
    plt.plot(delta_ns, f1_scores, marker='o', linestyle='-', color='blue', linewidth=2)
    plt.xscale('log')
    plt.xlabel('Maneuver Size (Delta Mean Motion, rev/day)')
    plt.ylabel('F1-Score')
    plt.title(f'Detection Sensitivity Analysis (NORAD {norad_id})')
    plt.grid(True, which="both", ls="-", alpha=0.3)
    
    output_plot = f"results/plots/{norad_id}_sensitivity_analysis.png"
    plt.savefig(output_plot)
    logger.info(f"Sensitivity Analysis plot saved to {output_plot}")

if __name__ == "__main__":
    run_sensitivity()
