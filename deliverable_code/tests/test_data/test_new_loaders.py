
import pytest
from casas_ssm.data.nback_loader import NBackLoader
from casas_ssm.data.observation_loader import ObservationLoader
import pandas as pd

@pytest.fixture
def data_dir():
    return "/home/takahashi/event-driven-ssm-fusion/data"

def test_nback_loader(data_dir):
    loader = NBackLoader(data_dir)
    
    # Test shape tests loading
    df_tests = loader.load_shape_tests()
    assert not df_tests.empty
    assert 'func_id' in df_tests.columns
    print(f"\nShape tests loaded: {df_tests.shape}")
    
    # Test aggregation
    agg_df = loader.get_aggregated_metrics()
    assert not agg_df.empty
    assert 'nback_rt_mean' in agg_df.columns
    print(f"Aggregated metrics loaded: {agg_df.shape}")
    print(agg_df.head())

def test_observation_loader(data_dir):
    loader = ObservationLoader(data_dir)
    
    # Test loading all sessions (limit finding to a known ID if possible to speed up)
    # We'll just load one specificID to be fast: 'func001'
    df_obs = loader.load_all_sessions(func_id='func001')
    
    assert not df_obs.empty
    assert 'timestamp' in df_obs.columns
    assert 'func_id' in df_obs.columns
    assert df_obs['func_id'].iloc[0] == 'func001'
    
    print(f"\nObservation data for func001: {df_obs.shape}")
    print(df_obs.head())
    
    # Check timestamp validity
    assert pd.api.types.is_datetime64_any_dtype(df_obs['timestamp'])
