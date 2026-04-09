
import pandas as pd
import numpy as np
import os
from pathlib import Path
from typing import Optional, List

class ObservationLoader:
    """
    Loader for observation session data (MetaWear activity logs).
    Recursively finds Excel files in data/observation_sessions/{func_id}/...
    Standardizes 'V1'...'V5' columns to 'date', 'time', 'task', 'status', 'sensor'.
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.obs_dir = self.data_dir / "observation_sessions"
        
        # Column mapping based on inspection
        self.col_map = {
            'V1': 'date_str',
            'V2': 'time_str',
            'V3': 'task',
            'V4': 'status',
            'V5': 'sensor'
        }

    def load_all_sessions(self, func_id: Optional[str] = None) -> pd.DataFrame:
        """
        Loads all observation sessions, optionally filtering by func_id.
        Returns a single DataFrame with UTC timestamps.
        """
        if not self.obs_dir.exists():
            raise FileNotFoundError(f"Observation directory not found: {self.obs_dir}")

        all_dfs = []
        
        # Walk through directories
        for root, dirs, files in os.walk(self.obs_dir):
            for file in files:
                if file.endswith(".xlsx") and not file.startswith("~"):
                    # Extract func_id from path components
                    # Path structure: .../observation_sessions/{func_id}/{session_id}/...
                    rel_path = Path(root).relative_to(self.obs_dir)
                    parts = rel_path.parts
                    
                    if len(parts) >= 1:
                        # Assuming first folder is func_id (e.g., '001', 'func001')
                        current_func_id = parts[0]
                        
                        # Normalize: extract bare number from either format
                        if current_func_id.startswith('func'):
                            bare_id = current_func_id[4:]  # 'func001' -> '001'
                        else:
                            bare_id = current_func_id  # '001' -> '001'
                        
                        # Create normalized func_id (with 'func' prefix)
                        current_func_id_norm = f"func{bare_id}"
                        
                        # Filter: compare in normalized form
                        if func_id:
                            # Normalize the input func_id too
                            if func_id.startswith('func'):
                                target_bare_id = func_id[4:]
                            else:
                                target_bare_id = func_id
                            
                            if bare_id != target_bare_id:
                                continue
                            
                        file_path = Path(root) / file
                        try:
                            df = pd.read_excel(file_path, header=0)
                            
                            # Validating columns
                            if not all(col in df.columns for col in ['V1', 'V2', 'V3', 'V4', 'V5']):
                                # Try header=None if V-columns missing? 
                                # But inspection showed header works and columns are named V1..V5
                                # unless it's a different variant.
                                # Let's skip if strictly required columns are missing for now.
                                # Or rename if they have meaningful names (rare based on inspection).
                                pass
                            
                            # Rename columns
                            df = df.rename(columns=self.col_map)
                            
                            # Add metadata
                            df['func_id'] = current_func_id_norm
                            df['source_file'] = file
                            
                            all_dfs.append(df)
                            
                        except Exception as e:
                            print(f"Warning: Failed to read {file_path}: {e}")

        if not all_dfs:
            print("No observation files found or parsed.")
            return pd.DataFrame()
            
        final_df = pd.concat(all_dfs, ignore_index=True)
        
        # Parse Timestamps
        # V1 is Date (YYYY-MM-DD), V2 is Time (HH:MM:SS.mmmmmm)
        try:
            full_ts_str = final_df['date_str'].astype(str) + ' ' + final_df['time_str'].astype(str)
            final_df['timestamp'] = pd.to_datetime(full_ts_str, errors='coerce')
        except Exception as e:
            print(f"Warning: Timestamp parsing failed: {e}")

        # Drop rows with invalid timestamps
        final_df = final_df.dropna(subset=['timestamp'])
        
        return final_df

    def get_task_intervals(self, func_id: str) -> pd.DataFrame:
        """
        returns start/end times for each task based on observation logs.
        Useful for segmenting the UKF trajectory.
        """
        df = self.load_all_sessions(func_id=func_id)
        if df.empty:
            return pd.DataFrame()
            
        # Group by contiguous task blocks? 
        # Or just min/max time per task? 
        # Tasks might be repeated (e.g. T1 Flashlight, T2 Flashlight).
        # Better to return the raw stream or handled by fusion engine.
        return df[['timestamp', 'task', 'status', 'sensor']].sort_values('timestamp')
