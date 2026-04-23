import yaml
import os

class Config:
    def __init__(self, config_path="config.yaml"):
        with open(config_path, 'r') as f:
            self._config = yaml.safe_load(f)
            
    def get_paths(self, norad_id=None):
        """Returns all relevant paths for a specific satellite."""
        nid = norad_id or self._config['data']['norad_id']
        
        # Get satellite name from SATELLITE_INFO in data_loader
        from src.data_loader import SATELLITE_INFO
        name = SATELLITE_INFO.get(nid, {}).get('name', 'Unknown')
        name_clean = name.replace('/', '_').replace(' ', '_')
        dir_name = f"{nid}_{name_clean}"
        
        # Ensure plot directory exists
        plot_dir = os.path.join('results', 'plots', dir_name)
        os.makedirs(plot_dir, exist_ok=True)
        
        return {
            'processed_data': os.path.join('data', 'processed', f"{nid}_processed.csv"),
            'model_path': os.path.join('models', f"{nid}_pinn.pth"),
            'scalers_path': os.path.join('models', f"{nid}_scalers.pkl"),
            'training_log': os.path.join('results', f"{nid}_training_log.csv"),
            'training_plot': os.path.join(plot_dir, f"{nid}_training_curves.png"),
            'metrics_path': os.path.join('results', f"{nid}_metrics_detection.json"),
            'calibration_path': os.path.join('results', f"{nid}_calibration.json"),
            'plot_dir': plot_dir,
            'detection_plot': os.path.join(plot_dir, f"{nid}_detection_comparison.png"),
            'error_dist_plot': os.path.join(plot_dir, f"{nid}_error_distribution.png")
        }

    def __getattr__(self, name):
        if name in self._config:
            return self._config[name]
        raise AttributeError(f"Config has no attribute {name}")

# Global config instance
config = Config()
