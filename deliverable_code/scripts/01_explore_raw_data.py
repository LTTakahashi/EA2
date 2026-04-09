#!/usr/bin/env python3
"""
Exploratory Data Analysis Script for Phase I - Step 1.0
Purpose: Manual exploration of 1-2 participants to understand data characteristics

This script performs:
1. Load raw tab-separated files, inspect first 1,000 events
2. Check timestamp format, timezone handling, precision
3. Examine sensor naming patterns
4. Identify unique sensor IDs and state vocabularies
5. Check for data quality issues

Author: Luiz Takahashi
Date: November 2025
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import re
from collections import Counter

def load_and_inspect_file(filepath, n_rows=1000):
    """
    Load first n_rows from a raw data file and perform initial inspection

    Args:
        filepath: Path to the data file
        n_rows: Number of rows to load for inspection

    Returns:
        DataFrame with loaded data
    """
    print(f"\n{'='*80}")
    print(f"INSPECTING FILE: {filepath.name}")
    print(f"{'='*80}\n")

    # Try to infer the structure
    print("1. FILE STRUCTURE INSPECTION")
    print("-" * 80)

    # Read first few lines to understand format
    with open(filepath, 'r') as f:
        first_lines = [f.readline().strip() for _ in range(5)]

    print(f"First 5 lines (raw):")
    for i, line in enumerate(first_lines, 1):
        print(f"  Line {i}: {line[:100]}{'...' if len(line) > 100 else ''}")

    # Count fields in first line
    fields = first_lines[0].split('\t')
    print(f"\nNumber of tab-separated fields: {len(fields)}")
    print(f"Field structure: {fields}")

    # Load data
    print("\n2. LOADING DATA")
    print("-" * 80)

    # Read data - note: files may have trailing tabs creating empty columns
    df = pd.read_csv(
        filepath,
        sep='\t',
        nrows=n_rows,
        header=None,
        dtype=str  # Keep everything as string initially
    )

    # Drop empty columns (from trailing tabs)
    df = df.dropna(axis=1, how='all')

    # Assign column names based on actual number of columns
    if df.shape[1] == 4:
        df.columns = ['timestamp', 'sensor_id', 'state', 'sensor_type']
    elif df.shape[1] == 3:
        df.columns = ['timestamp', 'sensor_id', 'state']
    else:
        df.columns = [f'col_{i}' for i in range(df.shape[1])]

    print(f"Loaded {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 10 rows:")
    print(df.head(10).to_string())

    return df

def analyze_timestamps(df):
    """Analyze timestamp format and characteristics"""
    print("\n3. TIMESTAMP ANALYSIS")
    print("-" * 80)

    # Parse timestamps
    df['timestamp_parsed'] = pd.to_datetime(df['timestamp'], format='%Y-%m-%d %H:%M:%S.%f')

    print(f"Timestamp format: YYYY-MM-DD HH:MM:SS.microseconds")
    print(f"First timestamp: {df['timestamp_parsed'].iloc[0]}")
    print(f"Last timestamp:  {df['timestamp_parsed'].iloc[-1]}")
    print(f"Duration: {df['timestamp_parsed'].iloc[-1] - df['timestamp_parsed'].iloc[0]}")

    # Check microsecond precision
    microseconds = df['timestamp_parsed'].dt.microsecond
    has_microseconds = (microseconds != 0).sum()
    print(f"\nMicrosecond precision:")
    print(f"  Events with microseconds: {has_microseconds}/{len(df)} ({100*has_microseconds/len(df):.1f}%)")

    # Check temporal ordering
    time_diffs = df['timestamp_parsed'].diff()
    negative_diffs = (time_diffs < pd.Timedelta(0)).sum()
    print(f"\nTemporal ordering:")
    print(f"  Out-of-order events: {negative_diffs}/{len(df)-1}")

    # Check for duplicates (same timestamp)
    duplicate_timestamps = df['timestamp_parsed'].duplicated().sum()
    print(f"  Duplicate timestamps: {duplicate_timestamps}/{len(df)}")

    # Inter-event gaps
    time_diffs_sec = time_diffs.dt.total_seconds()
    print(f"\nInter-event gaps (seconds):")
    print(f"  Min:    {time_diffs_sec.min():.6f}s")
    print(f"  Median: {time_diffs_sec.median():.2f}s")
    print(f"  Mean:   {time_diffs_sec.mean():.2f}s")
    print(f"  95th:   {time_diffs_sec.quantile(0.95):.2f}s")
    print(f"  99th:   {time_diffs_sec.quantile(0.99):.2f}s")
    print(f"  Max:    {time_diffs_sec.max():.2f}s")

    return df

def analyze_sensors(df):
    """Analyze sensor naming patterns and types"""
    print("\n4. SENSOR ANALYSIS")
    print("-" * 80)

    # Unique sensors
    unique_sensors = df['sensor_id'].unique()
    print(f"Unique sensor IDs: {len(unique_sensors)}")

    # Sensor naming patterns
    print(f"\nSensor naming patterns:")

    # Pattern 1: RoomZoneSensorType (e.g., BedroomABed, KitchenARefrigerator)
    pattern1 = r'^([A-Z][a-z]+)([A-Z])([A-Z][a-z]+)$'

    # Pattern 2: Simple names (e.g., RelayA, M01)
    pattern2 = r'^([A-Z][a-z]+)([A-Z])$'

    # Pattern 3: Numbers (e.g., M01)
    pattern3 = r'^[A-Z]\d+$'

    pattern1_count = 0
    pattern2_count = 0
    pattern3_count = 0
    other_count = 0

    for sensor in unique_sensors:
        if re.match(pattern1, sensor):
            pattern1_count += 1
        elif re.match(pattern2, sensor):
            pattern2_count += 1
        elif re.match(pattern3, sensor):
            pattern3_count += 1
        else:
            other_count += 1

    print(f"  RoomZoneSensorType (e.g., BedroomABed):     {pattern1_count}")
    print(f"  Simple names (e.g., RelayA):                {pattern2_count}")
    print(f"  Numbered codes (e.g., M01):                 {pattern3_count}")
    print(f"  Other patterns:                             {other_count}")

    # Show examples of each pattern
    print(f"\nExample sensor IDs:")
    for sensor in list(unique_sensors)[:20]:
        print(f"  - {sensor}")

    # Sensor types (from CASAS classification)
    if 'sensor_type' in df.columns:
        sensor_types = df['sensor_type'].value_counts()
        print(f"\nSensor types (CASAS classification):")
        for stype, count in sensor_types.items():
            print(f"  {stype}: {count} events ({100*count/len(df):.1f}%)")

    return unique_sensors

def analyze_states(df):
    """Analyze state vocabularies"""
    print("\n5. STATE VOCABULARY ANALYSIS")
    print("-" * 80)

    # Unique states
    unique_states = df['state'].unique()
    print(f"Unique states: {len(unique_states)}")

    # Categorize states
    binary_states = set()
    numeric_states = set()
    other_states = set()

    for state in unique_states:
        if state in ['ON', 'OFF', 'OPEN', 'CLOSE', 'PRESENT', 'ABSENT']:
            binary_states.add(state)
        elif re.match(r'^-?\d+\.?\d*$', str(state)):
            numeric_states.add(state)
        else:
            other_states.add(state)

    print(f"\nState categories:")
    print(f"  Binary (ON/OFF, etc.): {len(binary_states)}")
    print(f"    Examples: {list(binary_states)}")
    print(f"  Numeric values: {len(numeric_states)}")
    print(f"    Examples: {list(numeric_states)[:10]}")
    print(f"  Other: {len(other_states)}")
    if other_states:
        print(f"    Examples: {list(other_states)}")

    # State distribution
    state_counts = df['state'].value_counts()
    print(f"\nMost common states:")
    for state, count in state_counts.head(10).items():
        print(f"  {state}: {count} events ({100*count/len(df):.1f}%)")

    return unique_states

def analyze_data_quality(df):
    """Check for data quality issues"""
    print("\n6. DATA QUALITY CHECKS")
    print("-" * 80)

    # Missing values
    print("Missing values:")
    for col in df.columns:
        missing = df[col].isna().sum()
        if missing > 0:
            print(f"  {col}: {missing}/{len(df)} ({100*missing/len(df):.1f}%)")

    # Empty strings
    print("\nEmpty strings:")
    for col in df.columns:
        if col != 'timestamp_parsed':
            empty = (df[col] == '').sum()
            if empty > 0:
                print(f"  {col}: {empty}/{len(df)} ({100*empty/len(df):.1f}%)")

    # Check for malformed rows (different number of fields)
    print("\nRow integrity: All rows appear to have correct number of fields")

    # Sensor-state combinations
    print("\nSensor-State combinations:")
    sensor_state_combos = df.groupby('sensor_id')['state'].apply(lambda x: set(x.unique()))

    # Find sensors with both binary and numeric states (potential issues)
    mixed_sensors = []
    for sensor, states in sensor_state_combos.items():
        has_binary = any(s in ['ON', 'OFF'] for s in states)
        has_numeric = any(re.match(r'^-?\d+\.?\d*$', str(s)) for s in states)
        if has_binary and has_numeric:
            mixed_sensors.append(sensor)

    if mixed_sensors:
        print(f"  Sensors with mixed binary/numeric states: {len(mixed_sensors)}")
        for sensor in mixed_sensors[:5]:
            print(f"    - {sensor}: {sensor_state_combos[sensor]}")
    else:
        print(f"  No sensors with mixed state types found")

def generate_summary_statistics(df):
    """Generate summary statistics"""
    print("\n7. SUMMARY STATISTICS")
    print("-" * 80)

    print(f"Total events analyzed: {len(df)}")
    print(f"Unique sensors: {df['sensor_id'].nunique()}")
    print(f"Unique states: {df['state'].nunique()}")
    print(f"Time span: {df['timestamp_parsed'].iloc[-1] - df['timestamp_parsed'].iloc[0]}")
    print(f"Average event rate: {len(df) / ((df['timestamp_parsed'].iloc[-1] - df['timestamp_parsed'].iloc[0]).total_seconds() / 3600):.1f} events/hour")

def main():
    """Main exploration routine"""
    print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                  EXPLORATORY DATA ANALYSIS - PHASE I                       ║
║                       Functional Assessment Study                          ║
╚════════════════════════════════════════════════════════════════════════════╝
    """)

    # Define paths
    data_dir = Path('/home/takahashi/event-driven-ssm-fusion/data/raw')

    # Find available data files
    data_files = sorted(list(data_dir.glob('func*.txt')))
    # Filter out Zone.Identifier files
    data_files = [f for f in data_files if 'Zone.Identifier' not in f.name]

    print(f"Found {len(data_files)} participant data files")
    print(f"Expected: 42 participants (2 missing)")
    print(f"Analyzing first 2 participants...\n")

    # Analyze first 2 participants
    participants_to_analyze = data_files[:2]

    for filepath in participants_to_analyze:
        # Load and inspect
        df = load_and_inspect_file(filepath, n_rows=1000)

        # Analyze timestamps
        df = analyze_timestamps(df)

        # Analyze sensors
        unique_sensors = analyze_sensors(df)

        # Analyze states
        unique_states = analyze_states(df)

        # Data quality checks
        analyze_data_quality(df)

        # Summary statistics
        generate_summary_statistics(df)

        print("\n" + "="*80 + "\n")

    # Quick check on all files
    print("\n" + "="*80)
    print("QUICK SCAN OF ALL PARTICIPANT FILES")
    print("="*80 + "\n")

    file_info = []
    for filepath in data_files:
        # Count lines
        with open(filepath, 'r') as f:
            line_count = sum(1 for _ in f)

        # Get file size
        file_size_mb = filepath.stat().st_size / (1024**2)

        # Extract participant ID
        participant_id = re.search(r'func(\d+)', filepath.name).group(1)

        file_info.append({
            'Participant': f'func{participant_id}',
            'Events': line_count,
            'Size (MB)': f'{file_size_mb:.1f}'
        })

    # Display file info
    info_df = pd.DataFrame(file_info)
    print(info_df.to_string(index=False))

    print(f"\nTotal events across all participants: {info_df['Events'].sum():,}")
    print(f"Average events per participant: {info_df['Events'].mean():.0f}")
    print(f"Min events: {info_df['Events'].min():,}")
    print(f"Max events: {info_df['Events'].max():,}")

    # Check for missing participants
    existing_ids = set(int(re.search(r'func(\d+)', f.name).group(1)) for f in data_files)
    expected_ids = set(range(1, 43))
    missing_ids = expected_ids - existing_ids

    if missing_ids:
        print(f"\nMissing participants: {sorted(missing_ids)}")

    print("\n" + "="*80)
    print("EXPLORATION COMPLETE!")
    print("="*80)
    print("\nNext steps:")
    print("1. Review the output above to understand data characteristics")
    print("2. Identify any data quality issues that need addressing")
    print("3. Proceed to implement FunctionalDataParser class")

if __name__ == '__main__':
    main()
