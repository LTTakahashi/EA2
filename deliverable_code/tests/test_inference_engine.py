import unittest
import numpy as np
import pandas as pd
import tempfile
import os
from unittest.mock import MagicMock
from casas_ssm.models.process_model import OrnsteinUhlenbeckModel, ProcessModelConfig
from casas_ssm.models.observation_model import BinarySensorLikelihood, SensorConfig
from casas_ssm.models.ukf import UnscentedKalmanFilter
from casas_ssm.data.trajectory_loader import TrajectoryLoader
from casas_ssm.inference.engine import SpatialInferenceEngine
from casas_ssm.data.hybrid_sensor_mapper import HybridSensorMapper

class TestSpatialInferenceEngine(unittest.TestCase):
    def setUp(self):
        # Create a temporary HDF5 file
        self.temp_dir = tempfile.TemporaryDirectory()
        self.h5_path = os.path.join(self.temp_dir.name, "test.h5")
        
        # Create synthetic data
        timestamps = pd.date_range(start="2025-01-01", periods=10, freq="1s")
        data = {
            'timestamp': timestamps,
            'sensor_id': [f"S_{i%2}" for i in range(10)],
            'sensor_type': ['Motion'] * 10
        }
        df = pd.DataFrame(data)
        df.to_hdf(self.h5_path, key='data', format='table', data_columns=['timestamp'])
        
        # Mock Mapper
        self.mapper = MagicMock(spec=HybridSensorMapper)
        
        # Initialize Loader
        self.loader = TrajectoryLoader(self.h5_path, self.mapper)
        
        # Manually inject sensor configs (since mapper is mocked and loader logic is pending)
        self.loader.sensor_configs = {
            "S_0": SensorConfig("S_0", np.array([0.0, 0.0])),
            "S_1": SensorConfig("S_1", np.array([10.0, 10.0]))
        }
        
        # Initialize UKF
        proc_config = ProcessModelConfig(dt=1.0)
        proc_model = OrnsteinUhlenbeckModel(proc_config)
        obs_model = BinarySensorLikelihood(self.loader.sensor_configs)
        self.ukf = UnscentedKalmanFilter(
            proc_model, obs_model, 
            initial_state=np.zeros(4), 
            initial_cov=np.eye(4)
        )
        
        self.engine = SpatialInferenceEngine(self.ukf, self.loader)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_process_session(self):
        df = self.engine.process_session()
        
        self.assertEqual(len(df), 10)
        self.assertIn('x', df.columns)
        self.assertIn('y', df.columns)
        self.assertIn('uncertainty', df.columns)
        self.assertIn('time_offset', df.columns)
        
        # Check if time_offset matches timestamps
        self.assertEqual(df['time_offset'].iloc[0], pd.Timestamp("2025-01-01 00:00:00"))
        
        # Check if uncertainty is positive
        self.assertTrue((df['uncertainty'] > 0).all())

if __name__ == '__main__':
    unittest.main()
