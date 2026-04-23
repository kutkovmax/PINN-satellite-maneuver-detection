import subprocess
import sys
import os
import argparse
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Pipeline")

def run_command(command, description):
    """Runs a system command and handles errors."""
    logger.info(f"Starting: {description}")
    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.getcwd()
        
        # Use sys.executable to ensure we use the same Python interpreter
        full_command = [sys.executable] + command
        subprocess.run(full_command, env=env, check=True)
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Error during {description}: {e}")
        return False

def run_full_pipeline(norad_id, start_date=None, end_date=None, inject=True):
    """Executes the full pipeline for a specific satellite."""
    logger.info(f"--- Processing NORAD: {norad_id} ---")
    
    # 1. Data Loading
    data_cmd = ["src/data_loader.py", "--norad_id", str(norad_id)]
    if start_date: data_cmd += ["--start_date", start_date]
    if end_date: data_cmd += ["--end_date", end_date]
    if not run_command(data_cmd, "Data Loading"): return
    
    # 2. Training
    if not run_command(["src/train.py", "--norad_id", str(norad_id), "--epochs", "50"], "Training"): return
    
    # 3. Calibration
    if not run_command(["src/calibrate_threshold.py", "--norad_id", str(norad_id)], "Calibration"): return
    
    # 4. Detection
    detect_cmd = ["src/detect.py", "--norad_id", str(norad_id)]
    if not inject: detect_cmd += ["--no_inject"]
    if not run_command(detect_cmd, "Detection"): return

def main():
    parser = argparse.ArgumentParser(description="PINN Maneuver Detection Pipeline")
    parser.add_argument("--all", action="store_true", help="Run for all pre-defined satellites")
    parser.add_argument("--norad_id", type=int, default=24793, help="Specific NORAD ID to run")
    parser.add_argument("--start_date", type=str, help="Start date YYYY-MM-DD")
    parser.add_argument("--end_date", type=str, help="End date YYYY-MM-DD")
    parser.add_argument("--no_inject", action="store_true", help="Disable synthetic maneuver injection")
    
    args = parser.parse_args()

    if args.all:
        satellites = [
            {"id": 24793, "start": "2024-06-01", "end": "2024-12-31", "inject": True},
            {"id": 22076, "start": "1993-02-01", "end": "1993-10-31", "inject": False},
            {"id": 26997, "start": "2002-06-07", "end": "2002-12-31", "inject": False},
            {"id": 33105, "start": "2008-12-20", "end": "2009-12-20", "inject": False},
            {"id": 41240, "start": "2016-07-17", "end": "2017-01-17", "inject": False},
            {"id": 46469, "start": "2021-03-21", "end": "2021-09-21", "inject": False},
            {"id": 27386, "start": "2002-09-01", "end": "2002-12-31", "inject": False}
        ]
        for sat in satellites:
            run_full_pipeline(sat["id"], sat["start"], sat["end"], sat["inject"])
    else:
        run_full_pipeline(args.norad_id, args.start_date, args.end_date, not args.no_inject)

    logger.info("Pipeline execution finished!")

if __name__ == "__main__":
    main()
