
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple

from casas_ssm.data.observation_loader import ObservationLoader
# Assuming TrajectoryLoader or similar exists to get UKF output
# For validation, we might need to RUN the UKF or load cached results.
# Let's assume we can load UKF results from somewhere, or compute them on fly.
# For this implementation, we will stub the UKF loading part or point to where it should come from in future.

class FusionEngine:
    """
    Fuses UKF Trajectories with Observation Session Logs and N-Back Scores.
    Purpose: Validate spatial inference and correlate behavioral markers.
    """
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.obs_loader = ObservationLoader(data_dir)
        # self.nback_loader = NBackLoader(data_dir) # If needed for direct fusion
        
    def validate_spatial_consistency(self, func_id: str, ukf_trajectory: pd.DataFrame) -> pd.DataFrame:
        """
        Overlays observation tasks on UKF trajectory to check consistency.
        
        Args:
            func_id: Participant ID
            ukf_trajectory: DataFrame with ['timestamp', 'x', 'y', 'velocity', 'cluster_id'?]
            
        Returns:
            DataFrame with Task intervals and computed consistency metrics (e.g. mean velocity during 'MOVING' tasks).
        """
        # Load ground truth activities
        obs_df = self.obs_loader.load_all_sessions(func_id=func_id)
        if obs_df.empty:
            print(f"No observation data for {func_id}")
            return pd.DataFrame()
            
        # Ensure timestamps are localized/tz-aware if needed or naive. 
        # Observation loader produces naive UTC-like datetimes. 
        # Check UKF trajectory timestamp format.
        
        # Merge via asof merge or interval join?
        # Observations are discrete events but effectively mark an interval until next event?
        # Or are they point events? 
        # '01:50:49 ... MOVING' 
        # '01:50:50 ... STILL'
        # They denote state changes. So we can forward-fill status to define intervals.
        
        obs_df = obs_df.sort_values('timestamp')
        obs_df['end_timestamp'] = obs_df['timestamp'].shift(-1)
        
        # If gap is too large (e.g. different session), cap the interval?
        # For now, let's just forward fill 'status' onto the UKF trajectory.
        
        # Sort both
        obs_df = obs_df.sort_values('timestamp')
        ukf_sorted = ukf_trajectory.sort_values('timestamp')
        
        # Asof merge: for each UKF point, find the last observation
        merged = pd.merge_asof(
            ukf_sorted, 
            obs_df[['timestamp', 'task', 'status', 'sensor']], 
            on='timestamp', 
            direction='backward',
            tolerance=pd.Timedelta('5 minutes') # Don't extend validity too far
        )
        
        # Now compute metrics
        # 1. Moving vs Still consistency
        # If status == 'MOVING', velocity should be > threshold
        # If status == 'STILL', velocity should be < threshold
        
        if 'velocity_magnitude' not in merged.columns and 'v_x' in merged.columns:
            merged['velocity_magnitude'] = np.sqrt(merged['v_x']**2 + merged['v_y']**2)
            
        stats = merged.groupby(['task', 'status']).agg({
            'velocity_magnitude': ['mean', 'std', 'max'],
            'timestamp': 'count' # Duration in ticks
        })
        
        return stats.reset_index()

