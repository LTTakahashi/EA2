import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
from casas_ssm.data.hybrid_sensor_mapper import HybridSensorMapper

# --- Fixtures ---

@pytest.fixture
def mapper():
    return HybridSensorMapper(session_gap_seconds=300, min_count=1, epochs=1)

@pytest.fixture
def sample_df():
    """Creates a DataFrame with known session boundaries."""
    # Events at: 0s, 10s, 400s (new session), 410s
    timestamps = [
        pd.Timestamp("2025-01-01 10:00:00"),
        pd.Timestamp("2025-01-01 10:00:10"),
        pd.Timestamp("2025-01-01 10:06:40"), # > 300s gap
        pd.Timestamp("2025-01-01 10:06:50")
    ]
    return pd.DataFrame({
        'timestamp': timestamps,
        'sensor_id': ['M001', 'M002', 'M001', 'D001']
    })

# --- Unit Tests ---

def test_extract_sessions(mapper, sample_df):
    """Test that sessions are split correctly based on time gap."""
    sessions = mapper.extract_sessions(sample_df, verbose=False)
    
    assert len(sessions) == 2
    assert sessions[0] == ['M001', 'M002']
    assert sessions[1] == ['M001', 'D001']

def test_extract_sessions_single_event_dropped(mapper):
    """Test that single-event sessions are dropped."""
    timestamps = [
        pd.Timestamp("2025-01-01 10:00:00"),
        pd.Timestamp("2025-01-01 11:00:00") # > 300s gap
    ]
    df = pd.DataFrame({
        'timestamp': timestamps,
        'sensor_id': ['M001', 'M002']
    })
    
    sessions = mapper.extract_sessions(df, verbose=False)
    assert len(sessions) == 0  # Both are single events

def test_train_word2vec(mapper):
    """Test Word2Vec training wrapper."""
    sessions = [['M001', 'M002'], ['M002', 'D001'], ['D001', 'M001']]
    
    model = mapper.train_word2vec(sessions, verbose=False)
    
    assert model is not None
    assert 'M001' in model.wv
    assert 'M002' in model.wv
    assert 'D001' in model.wv
    assert mapper.model is model

def test_find_optimal_k(mapper):
    """Test optimal K selection logic."""
    # Mock Word2Vec model
    mock_model = MagicMock()
    mock_model.wv.key_to_index = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
    # 5 sensors, random vectors
    mock_model.wv.__getitem__.side_effect = lambda x: np.random.rand(10)
    mapper.model = mock_model
    
    # We need at least K samples for K-Means. Here we have 5 sensors.
    # So K range must be small.
    k = mapper.find_optimal_k(k_range=(2, 3), verbose=False)
    
    assert k in [2, 3]
    assert mapper.optimal_k == k
    assert 'k_selection' in mapper.quality_metrics

def test_cluster_sensors(mapper):
    """Test clustering logic."""
    # Mock Word2Vec model
    mock_model = MagicMock()
    mock_model.wv.key_to_index = {'A': 0, 'B': 1, 'C': 2}
    mock_model.wv.__getitem__.side_effect = lambda x: np.random.rand(10)
    mapper.model = mock_model
    
    mapping = mapper.cluster_sensors(k=2, verbose=False)
    
    assert len(mapping) == 3
    assert set(mapping.keys()) == {'A', 'B', 'C'}
    assert all(v in [0, 1] for v in mapping.values())
    assert mapper.sensor_to_cluster == mapping

def test_validate_clusters_error_without_clustering(mapper):
    """Test that validation raises error if clustering hasn't run."""
    with pytest.raises(ValueError, match="Must cluster sensors"):
        mapper.validate_clusters(verbose=False)

def test_clustering_error_without_model(mapper):
    """Test that clustering raises error if model is missing."""
    with pytest.raises(ValueError, match="Must train Word2Vec"):
        mapper.cluster_sensors(k=2, verbose=False)
