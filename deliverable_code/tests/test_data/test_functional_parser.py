import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from hypothesis import given, strategies as st
from hypothesis.extra.pandas import data_frames, column, range_indexes
import tempfile
import os

from casas_ssm.data.functional_parser import FunctionalDataParser

# --- Fixtures ---

@pytest.fixture
def parser():
    return FunctionalDataParser(validate=True, optimize_memory=False)

@pytest.fixture
def sample_data_file():
    """Creates a temporary valid CASAS file."""
    content = (
        "2025-11-01 08:00:00.000000\tM001\tON\tMotion\t\n"
        "2025-11-01 08:00:01.500000\tM001\tOFF\tMotion\t\n"
        "2025-11-01 08:05:00.000000\tD001\tOPEN\tDoor\t\n"
    )
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        f.write(content)
        path = f.name
    yield path
    os.remove(path)

@pytest.fixture
def malformed_data_file():
    """Creates a temporary file with some malformed timestamps."""
    content = (
        "2025-11-01 08:00:00.000000\tM001\tON\tMotion\t\n"
        "INVALID_TIMESTAMP\tM001\tOFF\tMotion\t\n"  # Should be dropped
        "2025-11-01 08:05:00.000000\tD001\tOPEN\tDoor\t\n"
    )
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        f.write(content)
        path = f.name
    yield path
    os.remove(path)

@pytest.fixture
def unsorted_data_file():
    """Creates a temporary file with unsorted events."""
    content = (
        "2025-11-01 09:00:00.000000\tM001\tON\tMotion\t\n"  # Late
        "2025-11-01 08:00:00.000000\tM001\tOFF\tMotion\t\n" # Early
    )
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        f.write(content)
        path = f.name
    yield path
    os.remove(path)

# --- Unit Tests ---

def test_parse_valid_file(parser, sample_data_file):
    """Test parsing a standard valid file."""
    df = parser.parse_file(sample_data_file, verbose=False)
    
    assert len(df) == 3
    assert list(df.columns) == ['timestamp', 'sensor_id', 'state', 'sensor_type', 'timestamp_unix']
    assert df['sensor_id'].tolist() == ['M001', 'M001', 'D001']
    assert df['sensor_type'].tolist() == ['Motion', 'Motion', 'Door']
    # Check timestamp parsing
    assert df['timestamp'].iloc[0] == pd.Timestamp("2025-11-01 08:00:00")

def test_malformed_timestamps(parser, malformed_data_file):
    """Test that malformed timestamps are dropped."""
    df = parser.parse_file(malformed_data_file, verbose=False)
    
    assert len(df) == 2  # One invalid row dropped
    assert df['sensor_id'].tolist() == ['M001', 'D001']

def test_temporal_sorting(parser, unsorted_data_file):
    """Test that output is sorted by timestamp."""
    df = parser.parse_file(unsorted_data_file, verbose=False)
    
    assert len(df) == 2
    assert df['timestamp'].is_monotonic_increasing
    assert df['timestamp'].iloc[0] == pd.Timestamp("2025-11-01 08:00:00")

def test_missing_sensor_type():
    """Test that missing sensor_type raises ValueError when classification fails."""
    content = "2025-11-01 08:00:00.000000\tX999\tON\t\t\n" # Empty type, Unknown ID
    
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        f.write(content)
        path = f.name
        
    parser = FunctionalDataParser(validate=True)
    try:
        with pytest.raises(ValueError, match="null values in sensor_type"):
            parser.parse_file(path, verbose=False)
    finally:
        os.remove(path)

def test_memory_optimization(sample_data_file):
    """Test that categorical dtypes are applied."""
    parser = FunctionalDataParser(optimize_memory=True)
    df = parser.parse_file(sample_data_file, verbose=False)
    
    assert isinstance(df['sensor_id'].dtype, pd.CategoricalDtype)
    assert isinstance(df['sensor_type'].dtype, pd.CategoricalDtype)

def test_file_not_found(parser):
    """Test FileNotFoundError behavior."""
    with pytest.raises(FileNotFoundError):
        parser.parse_file("non_existent_file.txt")

# --- Property-Based Tests ---

@given(data_frames(
    columns=[
        column('timestamp', elements=st.datetimes(min_value=datetime(2020, 1, 1), max_value=datetime(2030, 1, 1))),
        column('sensor_id', elements=st.text(min_size=1, max_size=10, alphabet=st.characters(whitelist_categories=('L', 'N')))),
        column('state', elements=st.sampled_from(['ON', 'OFF', 'OPEN', 'CLOSE'])),
        column('sensor_type', elements=st.sampled_from(['Motion', 'Door', 'Item'])),
        column('empty', elements=st.just('')) # 5th column
    ],
    index=range_indexes(min_size=1, max_size=50)
))
def test_property_valid_dataframe(df):
    """
    Property test: Generate random valid dataframes, save to file, and parse.
    Ensures parser doesn't crash on valid arbitrary data.
    """
    # Convert timestamp to string format expected by parser
    df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S.%f')
    
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        # Write as tab-separated
        df.to_csv(f, sep='\t', header=False, index=False)
        path = f.name
        
    parser = FunctionalDataParser(validate=True)
    try:
        result_df = parser.parse_file(path, verbose=False)
        
        # Basic invariants
        assert len(result_df) == len(df)
        assert result_df['timestamp'].is_monotonic_increasing
        assert not result_df['sensor_type'].isna().any()
        
    finally:
        if os.path.exists(path):
            os.remove(path)

def test_save_hdf5(parser, sample_data_file):
    """Test saving to HDF5."""
    df = parser.parse_file(sample_data_file, verbose=False)
    
    with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as f:
        h5_path = f.name
        
    try:
        parser.save_hdf5(df, h5_path, verbose=False)
        
        # Verify file exists and is readable
        assert os.path.exists(h5_path)
        assert os.path.getsize(h5_path) > 0
        
        # Read back
        df_read = pd.read_hdf(h5_path, key='events')
        assert len(df_read) == len(df)
        assert list(df_read.columns) == list(df.columns)
        
    finally:
        if os.path.exists(h5_path):
            os.remove(h5_path)

def test_semantic_classification_integration(parser):
    """Test that parser uses classifier to fill missing types."""
    # File with missing sensor_type
    content = (
        "2025-11-01 08:00:00.000000\tM001\tON\t\t\n" # Should be inferred as Motion
        "2025-11-01 08:05:00.000000\tD001\tOPEN\t\t\n" # Should be inferred as Door
    )
    
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        f.write(content)
        path = f.name
        
    try:
        df = parser.parse_file(path, verbose=False)
        assert df['sensor_type'].tolist() == ['Motion', 'Door']
    finally:
        os.remove(path)
