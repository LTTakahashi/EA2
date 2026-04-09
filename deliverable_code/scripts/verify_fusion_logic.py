
import pandas as pd
import numpy as np
import sys
import os

# Ensure src is in path
sys.path.insert(0, "./src")

from casas_ssm.validation.fusion_engine import FusionEngine
from casas_ssm.data.observation_loader import ObservationLoader

def verify_fusion_logic():
    print("--- Verifying Fusion Logic ---")
    data_dir = "/home/takahashi/event-driven-ssm-fusion/data"
    
    # 1. Load real observation data for func001 as reference
    obs_loader = ObservationLoader(data_dir)
    obs_df = obs_loader.load_all_sessions(func_id='func001')
    
    if obs_df.empty:
        print("ERROR: No observation data found for func001")
        return

    print(f"Loaded {len(obs_df)} observation events for func001")
    start_time = obs_df['timestamp'].min()
    end_time = obs_df['timestamp'].max()
    print(f"Time range: {start_time} to {end_time}")
    
    # 2. Generate Synthetic UKF Trajectory overlapping this range
    # Create 100 points every 1 minute
    dates = pd.date_range(start=start_time, end=end_time, periods=100)
    
    # Fake velocity: 0 to 2 m/s
    velocities_x = np.random.uniform(0, 2, size=100)
    velocities_y = np.random.uniform(0, 2, size=100)
    
    ukf_df = pd.DataFrame({
        'timestamp': dates,
        'x': np.random.uniform(0, 10, 100),
        'y': np.random.uniform(0, 10, 100),
        'v_x': velocities_x,
        'v_y': velocities_y
    })
    
    print(f"Generated {len(ukf_df)} synthetic UKF points")
    
    # 3. Run Fusion Engine
    engine = FusionEngine(data_dir)
    stats = engine.validate_spatial_consistency('func001', ukf_df)
    
    print("\nFusion Results (Stats per Task/Status):")
    print(stats)
    
    if not stats.empty:
        print("\nSUCCESS: Fusion engine merged data and computed stats.")
    else:
        print("\nFAILURE: Fusion engine returned empty stats.")

if __name__ == "__main__":
    verify_fusion_logic()
