import os
import pandas as pd
import numpy as np
from datetime import datetime, timezone
import logging
from src.config import config
from src.physics import compute_J2_drag_derivatives

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
R_EARTH = config.physics['r_e']
MU = config.physics['mu']

# Satellite to Maneuver File mapping
SATELLITE_INFO = {
    24793: {'man_file': None, 'b_coeff': 0.02, 'name': 'Iridium 7'},
    22076: {'man_file': 'topman.txt', 'b_coeff': 0.015, 'name': 'TOPEX/Poseidon'},
    26997: {'man_file': 'ja1man.txt', 'b_coeff': 0.018, 'name': 'Jason-1'},
    33105: {'man_file': 'ja2man.txt', 'b_coeff': 0.018, 'name': 'Jason-2'},
    41240: {'man_file': 'ja3man.txt', 'b_coeff': 0.018, 'name': 'Jason-3'},
    46469: {'man_file': 'h2cman.txt', 'b_coeff': 0.022, 'name': 'HY-2C'},
    27386: {'man_file': 'en1man.txt', 'b_coeff': 0.035, 'name': 'Envisat'},
    46984: {'man_file': 's6aman.txt', 'b_coeff': 0.018, 'name': 'Sentinel-6'}
}

def load_observed_maneuvers(norad_id, maneuvers_dir='data/observed_maneuvers'):
    """Parses observed maneuvers file for a given satellite."""
    info = SATELLITE_INFO.get(norad_id)
    if not info or not info['man_file']:
        logger.warning(f"No observed maneuvers file found for NORAD ID {norad_id}")
        return None
        
    file_path = os.path.join(maneuvers_dir, info['man_file'])
    if not os.path.exists(file_path):
        logger.error(f"Maneuver file {file_path} does not exist!")
        return None
        
    maneuvers = []
    with open(file_path, 'r') as f:
        for line in f:
            if not line.strip() or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 5:
                # Format: SATELLITE YEAR DAY HOUR MINUTE ...
                try:
                    year = int(parts[1])
                    day = int(parts[2])
                    hour = int(parts[3])
                    minute = int(parts[4])
                    
                    # Convert Year + Day of Year to datetime
                    # Day of year is 1-based
                    dt = datetime(year, 1, 1, hour, minute, tzinfo=timezone.utc) + pd.Timedelta(days=day-1)
                    
                    # For Jason satellites, we might want to capture DV to filter out small maneuvers
                    dv_total = 1.0 # Default: assume valid if no DV info (like TOPEX)
                    dv_along = 0
                    # Parameter type 007 is for Jasons
                    if len(parts) > 12 and parts[9] == '007': 
                        try:
                            # Q, S, W are radial, along-track, cross-track
                            # S (along-track) is at index 18
                            dv_along = abs(float(parts[18]))
                            dv_total = dv_along # Use along-track for filtering
                        except (ValueError, IndexError):
                            dv_total = 1.0
                    
                    maneuvers.append({'dt': dt, 'dv': dv_total})
                except (ValueError, IndexError) as e:
                    logger.warning(f"Skipping malformed maneuver line: {line.strip()} - {e}")
                    
    logger.info(f"Loaded {len(maneuvers)} observed maneuvers for NORAD ID {norad_id}")
    return sorted(maneuvers, key=lambda x: x['dt'])

def load_tle_data(tle_dir=config.data['raw_dir'], 
                  norad_id=config.data['norad_id'],
                  start_date=None, 
                  end_date=None):
    """Loads and filters TLE data for a specific satellite."""
    dfs = []
    # Search for files in tle_dir
    if not os.path.exists(tle_dir):
        logger.error(f"Directory {tle_dir} does not exist!")
        return None
        
    # If dates are not provided, use config defaults
    s_date = start_date or config.data['start_date']
    e_date = end_date or config.data['end_date']
    
    start_dt = pd.to_datetime(s_date).tz_localize(timezone.utc)
    end_dt = pd.to_datetime(e_date).tz_localize(timezone.utc)
    
    # Only load parquet files for relevant years to save time/memory
    years = range(start_dt.year, end_dt.year + 1)
    
    for year in years:
        file_name = f"tle_{year}.parquet"
        file_path = os.path.join(tle_dir, file_name)
        if os.path.exists(file_path):
            logger.info(f"Loading data from {file_path} for NORAD ID {norad_id}...")
            df_year = pd.read_parquet(file_path)
            df_obj = df_year[df_year['norad_id'] == norad_id]
            if not df_obj.empty:
                dfs.append(df_obj)
            
    if not dfs:
        logger.error(f"No data found for NORAD ID {norad_id} in specified years!")
        return None
        
    df = pd.concat(dfs).sort_values('epoch')
    
    # Filter by date range precisely
    df = df[(df['epoch'] >= start_dt) & (df['epoch'] <= end_dt)]
    
    logger.info(f"Loaded {len(df)} TLE records for NORAD ID {norad_id}.")
    return df

def get_f107_index(epochs):
    """
    Simulates F10.7 index based on solar cycle 22-25 history.
    In a real production environment, this would fetch data from Celestrak or NOAA.
    """
    # Simple sinusoidal model for solar cycle (approx 11 years)
    # 1992 was near solar maximum, 2024 is near solar maximum
    years = epochs.dt.year + epochs.dt.dayofyear / 365.25
    # Cycle 22 peak ~1991, Cycle 25 peak ~2024
    f107 = 150 + 70 * np.sin(2 * np.pi * (years - 1986) / 11)
    return f107

import argparse

def preprocess_data(df, maneuvers=None, b_coeff=0.02):
    """Preprocesses TLE data and labels maneuvers."""
    # 0. Robust Artifact Cleaning
    # Use a moving window to find Z-score of changes and remove extreme spikes
    for col in ['mean_motion', 'eccentricity', 'inclination']:
        diff = df[col].diff().abs()
        median_diff = diff.median()
        mad_diff = (diff - median_diff).abs().median()
        # Remove anything > 10 * MAD (standard outlier threshold for TLE)
        # For Jason-1 (26997), jumps in n > 0.005 rev/day are almost certainly errors
        threshold = 0.005 if col == 'mean_motion' else (mad_diff * 10 + 1e-9)
        df = df[diff < threshold].copy()
    
    # 0.1 Smoothing: disabled as it may hide sharp maneuver steps in TLE
    # window_size = 3
    # df['mean_motion'] = df['mean_motion'].rolling(window_size, center=True).median().bfill().ffill()
    # df['eccentricity'] = df['eccentricity'].rolling(window_size, center=True).median().bfill().ffill()
    # df['inclination'] = df['inclination'].rolling(window_size, center=True).median().bfill().ffill()
    
    # 1. Temporal features
    df = df.drop_duplicates(subset=['epoch']).sort_values('epoch')
    
    # 2. Outlier filtering: Disabled as maneuvers ARE outliers we want to detect
    # n = df['mean_motion']
    # rolling_n = n.rolling(window=10, center=True).mean().bfill().ffill()
    # rolling_std = n.rolling(window=10, center=True).std().bfill().ffill()
    # mask = np.abs(n - rolling_n) <= 3 * rolling_std
    # df = df[mask].copy()
    
    # 3. Add Solar Index F10.7
    df['f107'] = get_f107_index(df['epoch'])
    
    # 4. Feature engineering
    for col in ['raan', 'arg_perigee', 'mean_anomaly']:
        rad = np.radians(df[col])
        df[f'{col}_sin'] = np.sin(rad)
        df[f'{col}_cos'] = np.cos(rad)

    # Normalize features
    df['n_norm'] = (df['mean_motion'] - df['mean_motion'].min()) / (df['mean_motion'].max() - df['mean_motion'].min() + 1e-9)
    df['e_norm'] = (df['eccentricity'] - df['eccentricity'].min()) / (df['eccentricity'].max() - df['eccentricity'].min() + 1e-9)
    df['i_norm'] = (df['inclination'] - df['inclination'].min()) / (df['inclination'].max() - df['inclination'].min() + 1e-9)
        
    # 5. Semi-major axis (a)
    n_rad_s = df['mean_motion'] * (2 * np.pi / 86400.0)
    df['sma'] = (MU / n_rad_s**2)**(1/3)
    
    # 6. Pre-compute physics dn/dt
    logger.info("Computing physics derivatives with F10.7 correction...")
    physics_dn_dt = []
    
    # Get satellite-specific ballistic coefficient
    b_coeff = SATELLITE_INFO.get(df['norad_id'].iloc[0], {}).get('b_coeff', 0.02)
    
    for idx, row in df.iterrows():
        epoch = row['epoch']
        window = df[(df['epoch'] >= epoch - pd.Timedelta(days=3)) & 
                    (df['epoch'] <= epoch + pd.Timedelta(days=3))]
        
        avg_e = window['eccentricity'].mean()
        avg_i = window['inclination'].mean()
        avg_a = window['sma'].mean()
        avg_f107 = window['f107'].mean()
        
        dn_dt = compute_J2_drag_derivatives(row['mean_motion'], avg_e, avg_i, avg_a, 
                                            f107=avg_f107, b_coeff=b_coeff)
        physics_dn_dt.append(dn_dt)
        
    df['dn_dt_physics'] = physics_dn_dt
    
    # 7. Target: actual dn/dt, de/dt, di/dt
    df['dt_days'] = df['epoch'].diff().dt.total_seconds() / 86400.0
    dt = df['dt_days'].bfill()
    df['dn_dt_true'] = df['mean_motion'].diff().fillna(0.0) / dt
    df['de_dt_true'] = df['eccentricity'].diff().fillna(0.0) / dt
    df['di_dt_true'] = df['inclination'].diff().fillna(0.0) / dt
    
    # 8. Label real maneuvers if provided
    df['is_maneuver_real'] = 0
    if maneuvers:
        for m in maneuvers:
            m_time = m['dt']
            # Filter out extremely small maneuvers (e.g. < 0.001 m/s along-track)
            # that might be below TLE noise level
            if m.get('dv', 1.0) < 0.001: 
                continue
                
            # Find closest epoch within 1 day
            time_diff = (df['epoch'] - m_time).abs()
            if time_diff.min() < pd.Timedelta(days=1):
                closest_idx = time_diff.idxmin()
                df.loc[closest_idx, 'is_maneuver_real'] = 1
    
    return df

def save_processed_data(df, output_path=config.data['processed_path']):
    """Saves processed data to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Processed data saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load and preprocess TLE data.")
    parser.add_argument("--norad_id", type=int, default=config.data['norad_id'], help="NORAD ID of the satellite")
    parser.add_argument("--start_date", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end_date", type=str, default=None, help="End date (YYYY-MM-DD)")
    args = parser.parse_args()

    # Get dynamic output path based on norad_id
    paths = config.get_paths(norad_id=args.norad_id)
    output_path = paths['processed_data']

    df = load_tle_data(norad_id=args.norad_id, start_date=args.start_date, end_date=args.end_date)
    if df is not None:
        maneuvers = load_observed_maneuvers(args.norad_id)
        df_proc = preprocess_data(df, maneuvers=maneuvers)
        save_processed_data(df_proc, output_path=output_path)
