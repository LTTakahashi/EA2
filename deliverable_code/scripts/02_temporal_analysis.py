#!/usr/bin/env python3
"""
Temporal Distribution Analysis Script for Phase I - Step 1.0
Purpose: Analyze temporal patterns, gaps, and event rates across participants

This script performs:
1. Compute inter-event gap statistics (min, median, p95, p99, max)
2. Detect multi-day gaps (sensor failures or participant absences)
3. Plot event rate timeline (events/hour over study duration)
4. Flag suspiciously low activity periods (< 5 events/day)

Author: Luiz Takahashi
Date: November 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_participant_data(filepath, chunk_size=50000):
    """
    Load participant data in chunks to avoid memory issues

    Args:
        filepath: Path to the data file
        chunk_size: Number of rows to read per chunk

    Returns:
        DataFrame with timestamp and sensor_id columns
    """
    chunks = []

    for chunk in pd.read_csv(
        filepath,
        sep='\t',
        header=None,
        dtype=str,
        chunksize=chunk_size
    ):
        # Drop empty columns from trailing tabs
        chunk = chunk.dropna(axis=1, how='all')

        # Only keep timestamp column for temporal analysis
        if chunk.shape[1] >= 1:
            chunk = chunk.iloc[:, 0]  # First column is timestamp
            chunks.append(chunk)

    # Combine chunks
    timestamps = pd.concat(chunks, ignore_index=True)

    # Parse timestamps (handle both with and without microseconds)
    df = pd.DataFrame({
        'timestamp': pd.to_datetime(timestamps, format='mixed')
    })

    return df

def compute_gap_statistics(df):
    """
    Compute comprehensive inter-event gap statistics

    Args:
        df: DataFrame with timestamp column

    Returns:
        Dictionary with gap statistics
    """
    # Compute inter-event gaps
    gaps = df['timestamp'].diff()
    gaps_seconds = gaps.dt.total_seconds()

    # Remove first NaN
    gaps_seconds = gaps_seconds.dropna()

    stats = {
        'min_seconds': gaps_seconds.min(),
        'median_seconds': gaps_seconds.median(),
        'mean_seconds': gaps_seconds.mean(),
        'p95_seconds': gaps_seconds.quantile(0.95),
        'p99_seconds': gaps_seconds.quantile(0.99),
        'max_seconds': gaps_seconds.max(),
        'max_hours': gaps_seconds.max() / 3600,
        'max_days': gaps_seconds.max() / 86400
    }

    return stats, gaps

def identify_long_gaps(df, gaps, threshold_hours=24):
    """
    Identify gaps longer than threshold (potential sensor failures)

    Args:
        df: DataFrame with timestamp column
        gaps: Series of timedeltas representing gaps
        threshold_hours: Gap threshold in hours

    Returns:
        DataFrame of long gaps
    """
    threshold = pd.Timedelta(hours=threshold_hours)

    # Find gaps exceeding threshold
    long_gap_mask = gaps > threshold
    long_gap_indices = long_gap_mask[long_gap_mask].index

    if len(long_gap_indices) == 0:
        return pd.DataFrame()

    # Get start and end of each long gap
    long_gaps = []
    for idx in long_gap_indices:
        gap_start = df.loc[idx - 1, 'timestamp']
        gap_end = df.loc[idx, 'timestamp']
        gap_duration = gaps.loc[idx]

        long_gaps.append({
            'gap_start': gap_start,
            'gap_end': gap_end,
            'duration_hours': gap_duration.total_seconds() / 3600,
            'duration_days': gap_duration.total_seconds() / 86400
        })

    return pd.DataFrame(long_gaps)

def compute_daily_event_rates(df):
    """
    Compute event rates per day

    Args:
        df: DataFrame with timestamp column

    Returns:
        DataFrame with daily event counts
    """
    # Extract date
    df['date'] = df['timestamp'].dt.date

    # Count events per day
    daily_counts = df.groupby('date').size().reset_index(name='event_count')
    daily_counts['date'] = pd.to_datetime(daily_counts['date'])

    return daily_counts

def flag_low_activity_days(daily_counts, threshold=5):
    """
    Flag days with suspiciously low activity

    Args:
        daily_counts: DataFrame with date and event_count
        threshold: Minimum events per day

    Returns:
        DataFrame of flagged days
    """
    low_activity = daily_counts[daily_counts['event_count'] < threshold].copy()
    return low_activity

def plot_event_rate_timeline(daily_counts, participant_id, output_dir):
    """
    Plot event rate timeline over study duration

    Args:
        daily_counts: DataFrame with date and event_count
        participant_id: Participant identifier
        output_dir: Directory to save plot
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # Plot 1: Daily event counts
    axes[0].plot(daily_counts['date'], daily_counts['event_count'],
                 linewidth=1, color='steelblue', alpha=0.7)
    axes[0].axhline(y=5, color='red', linestyle='--', linewidth=1,
                    label='Low activity threshold (5 events/day)')
    axes[0].set_xlabel('Date')
    axes[0].set_ylabel('Events per day')
    axes[0].set_title(f'{participant_id} - Daily Event Counts')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: 7-day rolling average
    daily_counts['rolling_avg'] = daily_counts['event_count'].rolling(window=7, center=True).mean()
    axes[1].plot(daily_counts['date'], daily_counts['rolling_avg'],
                 linewidth=2, color='darkgreen', label='7-day rolling average')
    axes[1].axhline(y=5, color='red', linestyle='--', linewidth=1,
                    label='Low activity threshold')
    axes[1].set_xlabel('Date')
    axes[1].set_ylabel('Events per day (7-day avg)')
    axes[1].set_title(f'{participant_id} - Event Rate Trend')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    output_path = output_dir / f'{participant_id}_temporal_timeline.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Timeline plot saved: {output_path}")

def analyze_participant(filepath, output_dir):
    """
    Perform complete temporal analysis for one participant

    Args:
        filepath: Path to participant data file
        output_dir: Directory to save outputs

    Returns:
        Dictionary with analysis results
    """
    participant_id = filepath.stem  # e.g., 'func001'

    print(f"\n{'='*80}")
    print(f"ANALYZING: {participant_id}")
    print(f"{'='*80}\n")

    # Load data
    print("1. Loading data...")
    df = load_participant_data(filepath)
    print(f"   Loaded {len(df):,} events")
    print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    duration_days = (df['timestamp'].max() - df['timestamp'].min()).days
    print(f"   Duration: {duration_days} days")

    # Compute gap statistics
    print("\n2. Computing inter-event gap statistics...")
    stats, gaps = compute_gap_statistics(df)

    print(f"   Min gap:     {stats['min_seconds']:.6f} seconds")
    print(f"   Median gap:  {stats['median_seconds']:.2f} seconds")
    print(f"   Mean gap:    {stats['mean_seconds']:.2f} seconds")
    print(f"   95th %ile:   {stats['p95_seconds']:.2f} seconds")
    print(f"   99th %ile:   {stats['p99_seconds']:.2f} seconds")
    print(f"   Max gap:     {stats['max_seconds']:.2f} seconds ({stats['max_hours']:.2f} hours, {stats['max_days']:.2f} days)")

    # Identify long gaps
    print("\n3. Identifying multi-day gaps (> 24 hours)...")
    long_gaps = identify_long_gaps(df, gaps, threshold_hours=24)

    if len(long_gaps) > 0:
        print(f"   Found {len(long_gaps)} gaps > 24 hours:")
        for idx, gap in long_gaps.iterrows():
            print(f"     - {gap['gap_start']} to {gap['gap_end']}: {gap['duration_days']:.2f} days")
    else:
        print("   No gaps > 24 hours found")

    # Compute daily event rates
    print("\n4. Computing daily event rates...")
    daily_counts = compute_daily_event_rates(df)
    print(f"   Average events/day: {daily_counts['event_count'].mean():.1f}")
    print(f"   Min events/day:     {daily_counts['event_count'].min()}")
    print(f"   Max events/day:     {daily_counts['event_count'].max()}")

    # Flag low activity days
    print("\n5. Flagging low activity days (< 5 events/day)...")
    low_activity = flag_low_activity_days(daily_counts, threshold=5)

    if len(low_activity) > 0:
        print(f"   Found {len(low_activity)} low activity days ({100*len(low_activity)/len(daily_counts):.1f}%):")
        print(f"   First few:")
        for idx, day in low_activity.head(10).iterrows():
            print(f"     - {day['date'].date()}: {day['event_count']} events")
    else:
        print("   No low activity days found")

    # Generate plots
    print("\n6. Generating timeline plots...")
    plot_event_rate_timeline(daily_counts, participant_id, output_dir)

    # Return summary
    return {
        'participant_id': participant_id,
        'total_events': len(df),
        'duration_days': duration_days,
        'gap_stats': stats,
        'num_long_gaps': len(long_gaps),
        'num_low_activity_days': len(low_activity),
        'avg_events_per_day': daily_counts['event_count'].mean()
    }

def main():
    """Main temporal analysis routine"""
    print("""
╔════════════════════════════════════════════════════════════════════════════╗
║              TEMPORAL DISTRIBUTION ANALYSIS - PHASE I                      ║
║                    Functional Assessment Study                             ║
╚════════════════════════════════════════════════════════════════════════════╝
    """)

    # Define paths
    data_dir = Path('/home/takahashi/event-driven-ssm-fusion/data/raw')
    output_dir = Path('/home/takahashi/event-driven-ssm-fusion/figures')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find available data files
    data_files = sorted(list(data_dir.glob('func*.txt')))
    data_files = [f for f in data_files if 'Zone.Identifier' not in f.name]

    # Filter out empty files
    data_files = [f for f in data_files if f.stat().st_size > 0]

    print(f"Found {len(data_files)} participant data files")
    print(f"Analyzing first 3 participants for detailed temporal analysis...\n")

    # Analyze first 3 participants in detail
    participants_to_analyze = data_files[:3]

    results = []
    for filepath in participants_to_analyze:
        result = analyze_participant(filepath, output_dir)
        results.append(result)
        print(f"\n{'='*80}\n")

    # Summary across analyzed participants
    print(f"\n{'='*80}")
    print("SUMMARY ACROSS ANALYZED PARTICIPANTS")
    print(f"{'='*80}\n")

    summary_df = pd.DataFrame(results)

    print("Event Statistics:")
    print(f"  Average total events:     {summary_df['total_events'].mean():,.0f}")
    print(f"  Average events/day:       {summary_df['avg_events_per_day'].mean():.1f}")
    print(f"  Average duration (days):  {summary_df['duration_days'].mean():.0f}")

    print("\nData Quality:")
    print(f"  Avg multi-day gaps:       {summary_df['num_long_gaps'].mean():.1f}")
    print(f"  Avg low activity days:    {summary_df['num_low_activity_days'].mean():.1f}")

    print("\nGap Statistics (across all analyzed):")
    all_stats = [r['gap_stats'] for r in results]
    print(f"  Median gap range:         {min(s['median_seconds'] for s in all_stats):.2f}s - {max(s['median_seconds'] for s in all_stats):.2f}s")
    print(f"  Max gap range:            {min(s['max_days'] for s in all_stats):.2f} - {max(s['max_days'] for s in all_stats):.2f} days")

    print("\n" + "="*80)
    print("TEMPORAL ANALYSIS COMPLETE!")
    print("="*80)
    print("\nOutputs:")
    print(f"  - Timeline plots saved to: {output_dir}")
    print("\nNext steps:")
    print("1. Review timeline plots to identify temporal anomalies")
    print("2. Investigate causes of multi-day gaps (participant absence vs. sensor failure)")
    print("3. Consider excluding or flagging low-quality data periods for analysis")

if __name__ == '__main__':
    main()
