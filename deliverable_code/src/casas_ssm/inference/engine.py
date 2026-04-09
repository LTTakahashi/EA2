import numpy as np
import pandas as pd
from typing import List, Dict
from ..models.ukf import UnscentedKalmanFilter
from ..data.trajectory_loader import TrajectoryLoader

class SpatialInferenceEngine:
    """
    Orchestrates the spatial inference process.
    Feeds events from TrajectoryLoader into the UKF and collects the estimated trajectory.
    """
    
    def __init__(self, ukf: UnscentedKalmanFilter, loader: TrajectoryLoader):
        self.ukf = ukf
        self.loader = loader
        
    def process_session(self, session_id: str = None) -> pd.DataFrame:
        """
        Runs the filter over the data stream.
        
        Args:
            session_id: Optional ID to filter specific session (not yet implemented in loader)
            
        Returns:
            DataFrame containing [timestamp, x, y, vx, vy, covariance_trace]
        """
        trajectory = []
        timestamps = []
        
        # Stream events
        # Note: loader.stream_events() yields (dt, sensor_id, value)
        # We need absolute timestamps for the output DataFrame.
        # The loader currently yields dt. We might need to modify loader to yield timestamp too.
        # Let's modify loader to yield (timestamp, dt, sensor_id, value)
        
        # For now, let's assume loader yields (dt, sensor_id, value) and we track time relative to start.
        current_time = 0.0
        last_sensor_id = None

        for timestamp, dt, sensor_id, value in self.loader.stream_events():
            # current_time += dt # Use absolute timestamp from loader

            # 1. Predict (with adaptive mu based on last sensor)
            self.ukf.predict(dt, last_sensor_id=last_sensor_id)

            # 2. Update
            self.ukf.update(sensor_id, measurement=value)

            # 3. Store State
            state = self.ukf.x.copy()
            cov_trace = np.trace(self.ukf.P)

            trajectory.append(np.concatenate([state, [cov_trace]]))
            timestamps.append(timestamp)

            # Track last sensor for next prediction
            last_sensor_id = sensor_id
            
        # Convert to DataFrame
        columns = ['x', 'y', 'vx', 'vy', 'uncertainty']
        df = pd.DataFrame(trajectory, columns=columns)
        df['time_offset'] = timestamps
        
        return df
