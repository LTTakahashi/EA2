import pandas as pd
import numpy as np
from pathlib import Path
from typing import Generator, Tuple, List, Dict
from ..data.hybrid_sensor_mapper import HybridSensorMapper
from ..models.observation_model import SensorConfig

class TrajectoryLoader:
    """
    Loads HDF5 sensor data and streams events for the Spatial Inference Engine.
    """
    
    def __init__(self, hdf5_path: str, sensor_mapper: HybridSensorMapper):
        self.hdf5_path = Path(hdf5_path)
        self.mapper = sensor_mapper
        self.sensor_configs = self._build_sensor_configs()

    def _build_sensor_configs(self) -> Dict[str, SensorConfig]:
        """
        Converts the Mapper's sensor embeddings/clusters into SensorConfig objects.
        
        Since we don't have a floorplan, we use the embedding space (or a projection of it)
        as the "location" of the sensor.
        
        For Phase II, we assume the embeddings (2D PCA or t-SNE) represent the spatial layout.
        """
        configs = {}
        # In a real scenario, we would project 100D embeddings to 2D.
        # For now, let's assume the mapper has a method to get 2D coordinates
        # or we use a placeholder mapping if not available.
        
        # TODO: Implement embedding projection in Mapper or here.
        # For now, we will use random locations for testing if mapper doesn't provide coords.
        
        return configs

    def load_session(self, session_id: int) -> pd.DataFrame:
        """Loads a specific session from HDF5."""
        # This requires the HDF5 to be indexed by session or timestamp.
        # Since we have timestamp index, we can query by time range.
        # But first we need to know the time range of the session.
        # This implies we need a metadata index of sessions.
        pass

    def stream_events(self) -> Generator[Tuple[float, str, float], None, None]:
        """
        Streams events from the file.
        Yields: (dt, sensor_id, value)
        """
        store = pd.HDFStore(self.hdf5_path, mode='r')
        
        # Iterate over chunks to avoid loading 1GB+ into memory
        # 'data' is the key in our HDF5 files
        iterator = store.select('data', chunksize=50000, iterator=True)
        
        last_time = None
        
        for chunk in iterator:
            for _, row in chunk.iterrows():
                current_time = row['timestamp']
                
                if last_time is None:
                    dt = 0.0
                else:
                    dt = (current_time - last_time).total_seconds()
                
                last_time = current_time
                
                # Yield event
                yield current_time, dt, row['sensor_id'], 1.0 # Binary sensors always 1.0
                
        store.close()
