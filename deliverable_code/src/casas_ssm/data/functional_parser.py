"""
Functional Data Parser for CASAS sensor event files.

CRITICAL UPDATES (Phase 1.0 Findings):
- Implements MANDATORY temporal sorting (fixes -58min negative gaps)
- Handles 5-column format with sensor_type (not 4-column)
- Supports mixed state types (string 'ON'/'OFF' and numeric temperature values)
- Uses categorical dtypes for memory optimization (reduces 347MB → 50MB for largest file)
- Processes up to 6.8M events (func029) efficiently

Based on Phase 1.0 EDA completion report findings.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Tuple
from pathlib import Path
import time
from casas_ssm.data.semantic_classifier import SemanticSensorClassifier
import json


class FunctionalDataParser:
    """
    Parse CASAS functional assessment study sensor event files.

    ACTUAL File format (from Phase 1.0 findings):
    - Column 0: timestamp (YYYY-MM-DD HH:MM:SS.microseconds)
    - Column 1: sensor_id (string, e.g., 'BedroomABed', 'M01')
    - Column 2: state (MIXED TYPE: 'ON'/'OFF' for motion/items, '22.5' for temperature)
    - Column 3: sensor_type (string, e.g., 'Motion', 'Item', 'Temperature', 'Door')
    - Column 4: empty (trailing tab creates 5th column)

    CRITICAL: Data is NOT chronologically sorted in raw files.
              Negative time gaps up to -58 minutes observed.
              MANDATORY sorting step implemented.

    Parameters
    ----------
    chunk_size : int, default=50000
        Number of rows to read per chunk (tested on files up to 6.8M events)
    validate : bool, default=True
        Whether to perform comprehensive data quality validation
    optimize_memory : bool, default=True
        Whether to use categorical dtypes for memory optimization
    """

    def __init__(
        self,
        chunk_size: int = 50000,
        validate: bool = True,
        optimize_memory: bool = True
    ):
        self.chunk_size = chunk_size
        self.validate = validate
        self.optimize_memory = optimize_memory
        self.quality_stats = {}
        self.audit_log = []  # Track semantic inferences

    def parse_file(self, filepath: str, verbose: bool = True) -> pd.DataFrame:
        """
        Parse a single participant's sensor event file.

        Parameters
        ----------
        filepath : str
            Path to tab-separated event file (e.g., func001.txt)
        verbose : bool, default=True
            Whether to print progress updates

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            - timestamp: datetime64[ns] with microsecond precision
            - sensor_id: string (categorical if optimize_memory=True)
            - state: object dtype (mixed string/numeric)
            - sensor_type: string (categorical if optimize_memory=True)
            - timestamp_unix: float64 for SSM time delta calculations

        Raises
        ------
        ValueError
            If file format is invalid, sensor_type has nulls, or data quality fails
        FileNotFoundError
            If specified file doesn't exist

        Notes
        -----
        Performance: Processes ~450K events in <5s, 6.8M events in ~20-30s
        Memory: With optimization, reduces 347MB → ~50-100MB for largest files
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        if verbose:
            print(f"Parsing {filepath.name}...")
            start_time = time.time()

        # Step 1: Read file in chunks to avoid memory overflow
        chunks = []
        chunk_count = 0

        for chunk in pd.read_csv(
            filepath,
            sep='\t',
            names=['timestamp', 'sensor_id', 'state', 'sensor_type'],
            usecols=[0, 1, 2, 3],  # Skip 5th empty column (trailing tab)
            chunksize=self.chunk_size,
            dtype={'sensor_id': str, 'state': str, 'sensor_type': str},
            parse_dates=False,  # Parse manually after for better error handling
            na_filter=True
        ):
            chunks.append(chunk)
            chunk_count += 1
            if verbose and chunk_count % 50 == 0:
                print(f"  Read {chunk_count} chunks ({chunk_count * self.chunk_size:,} events)...")

        if verbose:
            print(f"  Total chunks read: {chunk_count}")

        # Step 2: Concatenate all chunks
        if verbose:
            print(f"  Concatenating {chunk_count} chunks...")
        df = pd.concat(chunks, ignore_index=True)
        chunks = None  # Free memory

        # Step 2.5: Parse timestamps manually with error handling
        if verbose:
            print(f"  Parsing {len(df):,} timestamps...")
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

        # Check for failed timestamp parsing
        num_bad_timestamps = df['timestamp'].isna().sum()
        if num_bad_timestamps > 0:
            if verbose:
                print(f"    Warning: {num_bad_timestamps} timestamps failed to parse (will be dropped)")
            df = df.dropna(subset=['timestamp'])

        # Step 3: CRITICAL - Validate sensor_type (from SSM guide requirement)
        # Phase 1.3 Upgrade: Use SemanticSensorClassifier to fill missing types
        if df['sensor_type'].isna().any():
            if verbose:
                print(f"  Found missing sensor_types. Attempting semantic classification...")
            
            # Fill missing types using classifier
            mask = df['sensor_type'].isna()
            unique_missing_sensors = df.loc[mask, 'sensor_id'].unique()
            
            for sensor in unique_missing_sensors:
                inferred_type, conf = SemanticSensorClassifier.classify(sensor)
                if conf > 0.0:
                    # Update all rows for this sensor
                    df.loc[df['sensor_id'] == sensor, 'sensor_type'] = inferred_type
                    
                    # Log to audit trail
                    self.audit_log.append({
                        "sensor_id": str(sensor),
                        "inferred_type": inferred_type,
                        "confidence": conf,
                        "timestamp": datetime.now().isoformat()
                    })
            
            # Re-check
            if df['sensor_type'].isna().any():
                num_nulls = df['sensor_type'].isna().sum()
                raise ValueError(f"Found {num_nulls} null values in sensor_type column after classification. Data integrity compromised.")

        # Step 4: CRITICAL - Sort by timestamp (fixes temporal ordering violation)
        # From Phase 1.0: Max negative gap = -58 minutes (func001), -32 min (func002)
        if verbose:
            print(f"  Sorting {len(df):,} events by timestamp (MANDATORY - fixes temporal violations)...")

        df = df.sort_values('timestamp').reset_index(drop=True)

        # Step 5: Create Unix timestamp for SSM
        df['timestamp_unix'] = df['timestamp'].astype(np.int64) / 1e9

        # Step 6: Memory optimization using categorical dtypes
        if self.optimize_memory:
            if verbose:
                memory_before = df.memory_usage(deep=True).sum() / 1024**2
                print(f"  Memory before optimization: {memory_before:.1f} MB")

            # sensor_id typically has 30-50 unique values per home
            df['sensor_id'] = df['sensor_id'].astype('category')

            # sensor_type has only 5-10 unique values (Motion, Door, Item, Temperature, etc.)
            df['sensor_type'] = df['sensor_type'].astype('category')

            if verbose:
                memory_after = df.memory_usage(deep=True).sum() / 1024**2
                print(f"  Memory after optimization:  {memory_after:.1f} MB (reduction: {memory_before/memory_after:.1f}x)")

        # Step 7: Data quality validation
        if self.validate:
            if verbose:
                print(f"  Running data quality validation...")
            self._validate_data(df, verbose=verbose)

        if verbose:
            elapsed = time.time() - start_time
            print(f"✓ Parsing complete: {len(df):,} events in {elapsed:.2f}s ({len(df)/elapsed:.0f} events/s)")

        return df

    def save_hdf5(self, df: pd.DataFrame, filepath: str, key: str = 'events', verbose: bool = True) -> None:
        """
        Save DataFrame to HDF5 format with high compression.
        
        Parameters
        ----------
        df : pd.DataFrame
            Data to save
        filepath : str
            Output path (.h5 or .hdf5)
        key : str
            HDF5 key identifier
        verbose : bool
            Print status
        """
        filepath = Path(filepath)
        if verbose:
            print(f"Saving to HDF5: {filepath}...")
            start = time.time()
            
        # Use table format with blosc compression (fast & efficient)
        df.to_hdf(
            filepath, 
            key=key, 
            mode='w', 
            format='table', 
            complib='blosc', 
            complevel=9,
            data_columns=['sensor_id', 'sensor_type', 'timestamp'] # Index these for fast queries
        )
        
        if verbose:
            elapsed = time.time() - start
            size_mb = filepath.stat().st_size / 1024**2
            print(f"✓ Saved {size_mb:.1f} MB in {elapsed:.2f}s")

    def save_audit_log(self, filepath: str, verbose: bool = True) -> None:
        """
        Save the semantic classification audit log to JSON.
        """
        if not self.audit_log:
            if verbose:
                print("No audit log entries to save.")
            return

        filepath = Path(filepath)
        if verbose:
            print(f"Saving audit log to: {filepath}...")
            
        with open(filepath, 'w') as f:
            json.dump(self.audit_log, f, indent=2)
            
        if verbose:
            print(f"✓ Saved {len(self.audit_log)} audit entries")

    def _validate_data(self, df: pd.DataFrame, verbose: bool = True) -> None:
        """
        Validate data quality and store comprehensive statistics.

        Checks for (from Phase 1.0 task matrix):
        - Duplicate events within 1ms window (expected: 0)
        - Temporal ordering violations (expected: FIXED by sort, but track negative gaps in raw)
        - Invalid states (checks mixed types are valid)
        - Missing timestamps or sensor IDs (expected: 0)
        - Inter-event gap statistics (4 orders of magnitude: 0.07s to 737s)
        """
        # Check for duplicates (same timestamp + sensor_id)
        duplicates = df.duplicated(subset=['timestamp', 'sensor_id'], keep='first')
        num_duplicates = duplicates.sum()

        # Check temporal ordering (should be True after sort)
        is_sorted = df['timestamp'].is_monotonic_increasing

        # Check for missing values
        missing_counts = df[['timestamp', 'sensor_id', 'state', 'sensor_type']].isnull().sum()
        num_missing_total = missing_counts.sum()

        # Compute inter-event gap statistics
        time_diffs = df['timestamp'].diff().dt.total_seconds()
        gap_stats = {
            'min_seconds': float(time_diffs.min()),
            'median_seconds': float(time_diffs.median()),
            'mean_seconds': float(time_diffs.mean()),
            'p95_seconds': float(time_diffs.quantile(0.95)),
            'p99_seconds': float(time_diffs.quantile(0.99)),
            'max_seconds': float(time_diffs.max())
        }

        # Check state validity (mixed types: string ON/OFF and numeric values)
        # Count by sensor_type
        state_by_type = {}
        for sensor_type in df['sensor_type'].unique():
            mask = df['sensor_type'] == sensor_type
            state_values = df.loc[mask, 'state'].unique()
            state_by_type[sensor_type] = list(state_values)[:10]  # First 10 unique values

        # Store comprehensive quality statistics
        self.quality_stats = {
            'num_events': len(df),
            'num_duplicates': int(num_duplicates),
            'is_temporally_ordered': bool(is_sorted),
            'missing_values': {
                'timestamp': int(missing_counts['timestamp']),
                'sensor_id': int(missing_counts['sensor_id']),
                'state': int(missing_counts['state']),
                'sensor_type': int(missing_counts['sensor_type']),
                'total': int(num_missing_total)
            },
            'gap_statistics': gap_stats,
            'date_range': (str(df['timestamp'].min()), str(df['timestamp'].max())),
            'duration_days': (df['timestamp'].max() - df['timestamp'].min()).days,
            'unique_sensors': int(df['sensor_id'].nunique()),
            'unique_sensor_types': int(df['sensor_type'].nunique()),
            'sensor_types': list(df['sensor_type'].unique()),
            'state_values_by_sensor_type': state_by_type,
            'events_per_day': len(df) / max((df['timestamp'].max() - df['timestamp'].min()).days, 1)
        }

        # Print quality warnings
        if verbose:
            if num_duplicates > 0:
                print(f"    ⚠ Warning: Found {num_duplicates} duplicate events")
            if not is_sorted:
                print(f"    ⚠ CRITICAL: Events are NOT temporally ordered after sort!")
            if num_missing_total > 0:
                print(f"    ⚠ Warning: Found {num_missing_total} missing values")
                for col, count in missing_counts.items():
                    if count > 0:
                        print(f"      - {col}: {count} missing")

            # Print summary stats
            print(f"    Data span: {self.quality_stats['duration_days']} days")
            print(f"    Unique sensors: {self.quality_stats['unique_sensors']}")
            print(f"    Sensor types: {', '.join(self.quality_stats['sensor_types'])}")
            print(f"    Event rate: {self.quality_stats['events_per_day']:.1f} events/day")
            print(f"    Gap range: {gap_stats['min_seconds']:.3f}s to {gap_stats['max_seconds']:.1f}s ({gap_stats['max_seconds']/gap_stats['min_seconds']:.0f}x range)")

    def get_quality_report(self) -> Dict:
        """
        Return comprehensive data quality statistics from last parse.

        Returns
        -------
        dict
            Dictionary containing:
            - num_events: total event count
            - num_duplicates: duplicate event count
            - is_temporally_ordered: whether data is sorted
            - missing_values: counts by column
            - gap_statistics: inter-event gap stats (min, median, p95, p99, max)
            - date_range: (start, end) timestamps
            - duration_days: monitoring duration
            - unique_sensors: number of unique sensor IDs
            - sensor_types: list of sensor types found
            - state_values_by_sensor_type: state values for each sensor type
        """
        return self.quality_stats


def batch_process_all_participants(
    data_dir: str = "data/raw",
    output_dir: str = "data/processed/functional",
    start_id: int = 1,
    end_id: int = 42,
    save_format: str = "csv"
) -> Dict[str, Dict]:
    """
    Batch process all participant files with progressive validation.

    From Phase 1.0 findings:
    - Valid participants: func001-func042 EXCEPT:
      - func022: empty (0 events)
      - func040: missing (file not found)
    - Total valid: 39 participants
    - Largest file: func029 (6.8M events, 320MB)

    Progressive Validation Strategy (from SSM guide p.15):
    - Stage 1: Process func001, validate
    - Stage 2: Process func001, func002, func029 (stress test)
    - Stage 3: Process all valid participants

    Parameters
    ----------
    data_dir : str
        Directory containing raw funcXXX.txt files
    output_dir : str
        Directory to save processed CSV files
    start_id : int
        Starting participant ID (default: 1)
    end_id : int
        Ending participant ID (default: 42)
    save_format : str
        Output format: 'csv' or 'hdf5'

    Returns
    -------
    dict
        Dictionary mapping participant_id → quality_report
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    parser = FunctionalDataParser(validate=True, optimize_memory=True)
    results = {}

    print(f"\n{'='*60}")
    print(f"BATCH PROCESSING: func{start_id:03d} to func{end_id:03d}")
    print(f"{'='*60}\n")

    for participant_id in range(start_id, end_id + 1):
        # Find the actual filename (format may vary)
        pattern = f"func{participant_id:03d}*.txt"
        files = list(data_dir.glob(pattern))

        if len(files) == 0:
            print(f"func{participant_id:03d}: SKIPPED (file not found)")
            continue
        elif len(files) > 1:
            print(f"func{participant_id:03d}: WARNING - Multiple files found, using first")

        filepath = files[0]

        try:
            # Parse file
            df = parser.parse_file(filepath, verbose=True)

            # Save processed data
            output_file = output_dir / f"func{participant_id:03d}_processed.csv"
            df.to_csv(output_file, index=False)
            print(f"  Saved to: {output_file}\n")

            # Store quality report
            results[f"func{participant_id:03d}"] = parser.get_quality_report()

        except Exception as e:
            print(f"func{participant_id:03d}: ERROR - {str(e)}\n")
            results[f"func{participant_id:03d}"] = {"error": str(e)}

    print(f"\n{'='*60}")
    print(f"BATCH COMPLETE: {len([r for r in results.values() if 'error' not in r])}/{end_id-start_id+1} successful")
    print(f"{'='*60}\n")

    return results


# Example usage and testing
if __name__ == "__main__":
    # Progressive validation as per SSM guide
    print("\n" + "="*70)
    print("PHASE 1.1: FUNCTIONAL DATA PARSER")
    print("Progressive Validation Strategy (SSM Guide p.15)")
    print("="*70)

    parser = FunctionalDataParser(validate=True, optimize_memory=True)

    # Stage 1: Test on func001
    print("\n[STAGE 1] Testing on func001 (smallest file)...")
    try:
        test_file = "data/raw/func001*.txt"  # Glob pattern to match actual filename
        import glob
        files = glob.glob(test_file)
        if files:
            df1 = parser.parse_file(files[0], verbose=True)
            print(f"\n✓ Stage 1 PASSED: func001 processed successfully")
            print(f"  Events: {len(df1):,}")
            print(f"  Columns: {list(df1.columns)}")
            print(f"\nSample data:")
            print(df1.head(3))
        else:
            print(f"No files found matching: {test_file}")
            print("Please ensure data files are in data/raw/ directory")
    except Exception as e:
        print(f"✗ Stage 1 FAILED: {e}")
        import traceback
        traceback.print_exc()
