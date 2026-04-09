import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import json
import os
from casas_ssm.data.functional_parser import FunctionalDataParser
from casas_ssm.data.hybrid_sensor_mapper import HybridSensorMapper

class TestPhase1_3_Hardening:
    
    @pytest.fixture
    def sample_data(self):
        """Create sample dataframe with gaps"""
        timestamps = pd.date_range(start='2023-01-01', periods=100, freq='10s')
        # Add a large gap
        timestamps = timestamps.append(pd.date_range(start='2023-01-01 01:00:00', periods=100, freq='10s'))
        
        df = pd.DataFrame({
            'timestamp': timestamps,
            'sensor_id': ['M001'] * 200,
            'sensor_type': ['Motion'] * 200,
            'state': ['ON'] * 200
        })
        return df

    def test_hdf5_indexing(self, tmp_path, sample_data):
        """Verify HDF5 file has timestamp index"""
        parser = FunctionalDataParser()
        outfile = tmp_path / "test.h5"
        
        parser.save_hdf5(sample_data, str(outfile), verbose=False)
        
        # Verify we can query by timestamp (requires index)
        # If index is missing, this query might be slow or warn, but mainly we check file structure
        with pd.HDFStore(str(outfile), mode='r') as store:
            storer = store.get_storer('events')
            assert 'timestamp' in storer.data_columns, "Timestamp should be indexed"
            
    def test_dynamic_session_gap(self, sample_data):
        """Verify dynamic gap calculation"""
        mapper = HybridSensorMapper()
        
        # Create data with known gap distribution
        # 90% gaps are 10s, one gap is 3600s
        # 95th percentile of active gaps (<3600) should be 10s
        
        gap = mapper.calculate_optimal_session_gap(sample_data)
        
        # Should be close to 10s, clamped to min 60s
        assert gap == 60, f"Expected clamped gap 60s, got {gap}"
        
        # Test with larger gaps
        timestamps = pd.date_range(start='2023-01-01', periods=100, freq='100s')
        df2 = pd.DataFrame({'timestamp': timestamps})
        gap2 = mapper.calculate_optimal_session_gap(df2)
        assert gap2 == 100, f"Expected gap 100s, got {gap2}"

    def test_audit_logging(self, tmp_path):
        """Verify inferred types are logged"""
        parser = FunctionalDataParser()
        
        # Create data with missing type
        # Note: to_csv with header=False and None produces empty string ,,
        # which read_csv with na_filter=True reads as NaN.
        # We explicitly construct the CSV content to be sure.
        csv_content = "2023-01-01\tM001\tON\t\n"
        
        infile = tmp_path / "input.txt"
        infile.write_text(csv_content)
        
        # Parse (should trigger inference)
        parser.parse_file(str(infile), verbose=False)
        
        # Check audit log
        assert len(parser.audit_log) == 1
        assert parser.audit_log[0]['sensor_id'] == 'M001'
        assert parser.audit_log[0]['inferred_type'] == 'Motion'
        
        # Save audit log
        audit_file = tmp_path / "audit.json"
        parser.save_audit_log(str(audit_file), verbose=False)
        
        assert audit_file.exists()
        with open(audit_file) as f:
            data = json.load(f)
            assert len(data) == 1
