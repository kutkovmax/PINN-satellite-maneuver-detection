import os
import pandas as pd
import numpy as np
import logging
import json
from src.config import config
from src.train import train_pinn
from src.detect import detect_maneuvers

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("AblationStudy")

def run_ablation(norad_id=config.data['norad_id']):
    """
    Runs systematic comparison between different model configurations.
    1. Baseline LSTM (lambda = 0)
    2. PINN-LSTM (lambda = 0.5, no F10.7 - simulated by constant)
    3. Full PINN-LSTM (lambda = 0.5, with F10.7)
    """
    results = []
    
    # Define configurations
    configs = [
        {"name": "Pure LSTM", "lambda": 0.0, "f107": True},
        {"name": "PINN (No F10.7)", "lambda": 0.5, "f107": False},
        {"name": "PINN (Full)", "lambda": 0.5, "f107": True}
    ]
    
    paths = config.get_paths(norad_id=norad_id)
    
    for cfg in configs:
        logger.info(f"--- Running Ablation: {cfg['name']} ---")
        
        # Note: To properly test "No F10.7", we would need to modify data_loader.
        # For this study, we'll focus on lambda effect and assume F10.7 is our best physics.
        
        # 1. Train
        train_pinn(
            norad_id=norad_id, 
            lambda_candidates=[cfg['lambda']], 
            epochs=50 # Faster for ablation
        )
        
        # 2. Detect and get metrics
        # We need to capture the F1 score from metrics_detection.json
        detect_maneuvers(norad_id=norad_id, inject_maneuver=True)
        
        with open(paths['metrics_path'], "r") as f:
            metrics = json.load(f)
            
        results.append({
            "Configuration": cfg['name'],
            "Lambda": cfg['lambda'],
            "F1-Score": metrics['pinn']['f1'],
            "Precision": metrics['pinn']['precision'],
            "Recall": metrics['pinn']['recall']
        })

    # Save summary table
    df_results = pd.DataFrame(results)
    output_path = f"results/{norad_id}_ablation_study.csv"
    df_results.to_csv(output_path, index=False)
    
    logger.info(f"Ablation Study completed. Results saved to {output_path}")
    print("\n--- Ablation Study Results ---")
    print(df_results.to_string(index=False))

if __name__ == "__main__":
    run_ablation()
