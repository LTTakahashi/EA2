"""
Deep Dive: Unusual Night Cases

Looking closely at:
- func036: MORE active at night than day (ratio 1.06)
- func014: 2am activity peak
- func002: Nearly immobile at night (ratio 0.09)

What are their nights actually like?
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

sys.path.insert(0, "./src")

# Configuration
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results"

def analyze_nights_in_detail(func_id):
    """Deep analysis of a participant's night behavior."""
    traj_path = TRAJ_DIR / f"{func_id}_trajectory_aligned.parquet"
    if not traj_path.exists():
        print(f"{func_id}: No trajectory file found")
        return
    
    df = pd.read_parquet(traj_path)
    df['hour'] = df['timestamp'].dt.hour
    df['date'] = df['timestamp'].dt.date
    df['minute'] = df['timestamp'].dt.minute
    
    print(f"\n{'='*70}")
    print(f"DEEP DIVE: {func_id}")
    print(f"{'='*70}")
    
    # Load diagnosis
    diag_df = pd.read_excel(DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx")
    diag_df['func_id'] = diag_df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    diagnosis = diag_df[diag_df['func_id'] == func_id]['Diagnosis'].values
    if len(diagnosis) > 0:
        print(f"Diagnosis: {diagnosis[0]}")
    
    # Overall stats
    night_df = df[(df['hour'] >= 0) & (df['hour'] < 6)]
    day_df = df[(df['hour'] >= 6) & (df['hour'] < 24)]
    
    print(f"\n--- Overall ---")
    print(f"Total points: {len(df):,}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Night points: {len(night_df):,} ({len(night_df)/len(df)*100:.1f}%)")
    print(f"Night mean velocity: {night_df['velocity_magnitude'].mean():.4f}")
    print(f"Day mean velocity: {day_df['velocity_magnitude'].mean():.4f}")
    print(f"Night/Day ratio: {night_df['velocity_magnitude'].mean() / day_df['velocity_magnitude'].mean():.2f}")
    
    # Hour by hour at night
    print(f"\n--- Hourly Night Profile ---")
    for hour in range(6):
        hour_data = night_df[night_df['hour'] == hour]
        if len(hour_data) > 0:
            vel = hour_data['velocity_magnitude'].mean()
            pts = len(hour_data)
            bar = "█" * int(vel * 300)
            print(f"  {hour:02d}:00: vel={vel:.4f}, {pts:5d} pts {bar}")
    
    # Night by night breakdown
    print(f"\n--- Individual Nights ---")
    night_by_date = night_df.groupby('date').agg({
        'velocity_magnitude': ['mean', 'max', 'count'],
        'x': 'std',
        'y': 'std'
    })
    night_by_date.columns = ['mean_vel', 'max_vel', 'n_points', 'x_std', 'y_std']
    night_by_date = night_by_date.reset_index()
    
    # Sort by most active nights
    active_nights = night_by_date.nlargest(5, 'mean_vel')
    quiet_nights = night_by_date.nsmallest(5, 'mean_vel')
    
    print("\nMost Active Nights:")
    for _, row in active_nights.iterrows():
        print(f"  {row['date']}: vel={row['mean_vel']:.4f}, {int(row['n_points'])} pts, spatial std=({row['x_std']:.2f}, {row['y_std']:.2f})")
    
    print("\nQuietest Nights:")
    for _, row in quiet_nights.iterrows():
        print(f"  {row['date']}: vel={row['mean_vel']:.4f}, {int(row['n_points'])} pts")
    
    # What time are the active movements?
    print(f"\n--- When Does High Activity Happen? ---")
    # Find moments of high velocity at night
    high_vel_threshold = night_df['velocity_magnitude'].quantile(0.95)
    high_vel_moments = night_df[night_df['velocity_magnitude'] > high_vel_threshold]
    
    if len(high_vel_moments) > 0:
        print(f"High velocity threshold (95th percentile): {high_vel_threshold:.4f}")
        print(f"Number of high-velocity moments: {len(high_vel_moments)}")
        
        # Distribution by hour
        hour_dist = high_vel_moments.groupby('hour').size()
        print("\nHigh-velocity moments by hour:")
        for hour, count in hour_dist.items():
            pct = count / len(high_vel_moments) * 100
            bar = "█" * int(pct / 2)
            print(f"  {hour:02d}:00: {count:4d} ({pct:.1f}%) {bar}")
    
    # Spatial patterns at night
    print(f"\n--- Where Do They Go at Night? ---")
    night_center_x = night_df['x'].mean()
    night_center_y = night_df['y'].mean()
    day_center_x = day_df['x'].mean()
    day_center_y = day_df['y'].mean()
    
    print(f"Night center: ({night_center_x:.2f}, {night_center_y:.2f})")
    print(f"Day center: ({day_center_x:.2f}, {day_center_y:.2f})")
    shift = np.sqrt((night_center_x - day_center_x)**2 + (night_center_y - day_center_y)**2)
    print(f"Center shift: {shift:.2f}")
    
    # Compare spatial extent
    night_extent = np.sqrt((night_df['x'].max() - night_df['x'].min())**2 + 
                          (night_df['y'].max() - night_df['y'].min())**2)
    day_extent = np.sqrt((day_df['x'].max() - day_df['x'].min())**2 + 
                        (day_df['y'].max() - day_df['y'].min())**2)
    
    print(f"Night spatial extent: {night_extent:.2f}")
    print(f"Day spatial extent: {day_extent:.2f}")
    print(f"Night/Day extent ratio: {night_extent/day_extent:.2f}")
    
    # Look at a specific active night in detail
    if len(active_nights) > 0:
        most_active_date = active_nights.iloc[0]['date']
        print(f"\n--- Detailed Look: {most_active_date} ---")
        
        night_data = night_df[night_df['date'] == most_active_date].copy()
        night_data = night_data.sort_values('timestamp')
        
        print(f"This night had {len(night_data)} points")
        
        # Trace through the night
        print("\nTimeline of movement:")
        current_hour = -1
        for _, row in night_data.iterrows():
            if row['hour'] != current_hour:
                current_hour = row['hour']
                hour_slice = night_data[night_data['hour'] == current_hour]
                avg_vel = hour_slice['velocity_magnitude'].mean()
                n_pts = len(hour_slice)
                print(f"\n  {current_hour:02d}:00 - {n_pts} points, avg velocity {avg_vel:.4f}")
                
                # If high activity, describe positions
                if avg_vel > night_df['velocity_magnitude'].quantile(0.75):
                    x_range = hour_slice['x'].max() - hour_slice['x'].min()
                    y_range = hour_slice['y'].max() - hour_slice['y'].min()
                    center_x = hour_slice['x'].mean()
                    center_y = hour_slice['y'].mean()
                    print(f"       High activity! Center ({center_x:.1f}, {center_y:.1f}), range ({x_range:.1f}, {y_range:.1f})")

# Analyze the unusual cases
cases = ['func036', 'func014', 'func002']

for case in cases:
    analyze_nights_in_detail(case)

# Summary comparison
print("\n" + "="*70)
print("COMPARISON SUMMARY")
print("="*70)

print("""
func036 (Night/Day ratio 1.06):
  - MORE active at night than during day
  - What's happening? Needs investigation.

func014 (2am peak):
  - Peak activity in middle of night
  - Could indicate restlessness, wandering, or unusual schedule

func002 (Night/Day ratio 0.09):
  - Almost completely still at night
  - This is "normal" - sleeping

The contrast reveals that night behavior is not uniform.
Some people's nights are alive with movement.
Others are still.

What does this mean for cognition? 
We don't know yet. But we can now see the difference.
""")
