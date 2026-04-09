"""
Night Patterns Exploration

What happens between midnight and 6am?
- Who is still, who moves?
- How does night movement differ from day movement?
- Are there patterns that differ by cognitive status?

This is territory with little existing research.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats

sys.path.insert(0, "./src")

# Configuration
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results"

def analyze_night_behavior(traj_df, func_id):
    """Analyze night-time (0-6am) behavior for a participant."""
    df = traj_df.copy()
    df['hour'] = df['timestamp'].dt.hour
    df['date'] = df['timestamp'].dt.date
    
    # Night is 0-6am
    night_df = df[(df['hour'] >= 0) & (df['hour'] < 6)]
    day_df = df[(df['hour'] >= 6) & (df['hour'] < 24)]
    
    result = {
        'func_id': func_id,
        'total_points': len(df),
        'night_points': len(night_df),
        'day_points': len(day_df),
        'night_fraction': len(night_df) / len(df) if len(df) > 0 else 0,
    }
    
    if len(night_df) < 10:
        result['has_night_data'] = False
        return result
    
    result['has_night_data'] = True
    
    # Night vs Day velocity
    result['night_mean_velocity'] = night_df['velocity_magnitude'].mean()
    result['day_mean_velocity'] = day_df['velocity_magnitude'].mean()
    result['night_day_velocity_ratio'] = (
        result['night_mean_velocity'] / result['day_mean_velocity'] 
        if result['day_mean_velocity'] > 0 else np.nan
    )
    
    # Night velocity variability
    result['night_velocity_std'] = night_df['velocity_magnitude'].std()
    result['night_velocity_cv'] = (
        result['night_velocity_std'] / result['night_mean_velocity']
        if result['night_mean_velocity'] > 0 else np.nan
    )
    
    # Spatial extent at night vs day
    night_x_range = night_df['x'].max() - night_df['x'].min()
    night_y_range = night_df['y'].max() - night_df['y'].min()
    result['night_spatial_extent'] = np.sqrt(night_x_range**2 + night_y_range**2)
    
    day_x_range = day_df['x'].max() - day_df['x'].min()
    day_y_range = day_df['y'].max() - day_df['y'].min()
    result['day_spatial_extent'] = np.sqrt(day_x_range**2 + day_y_range**2)
    
    result['night_day_extent_ratio'] = (
        result['night_spatial_extent'] / result['day_spatial_extent']
        if result['day_spatial_extent'] > 0 else np.nan
    )
    
    # Night center of activity
    result['night_center_x'] = night_df['x'].mean()
    result['night_center_y'] = night_df['y'].mean()
    result['day_center_x'] = day_df['x'].mean()
    result['day_center_y'] = day_df['y'].mean()
    
    # Distance between night and day centers
    result['night_day_center_distance'] = np.sqrt(
        (result['night_center_x'] - result['day_center_x'])**2 +
        (result['night_center_y'] - result['day_center_y'])**2
    )
    
    # Night consistency across days
    night_by_date = night_df.groupby('date').agg({
        'velocity_magnitude': 'mean',
        'x': 'mean',
        'y': 'mean'
    }).reset_index()
    
    if len(night_by_date) >= 3:
        result['night_velocity_day_to_day_std'] = night_by_date['velocity_magnitude'].std()
        result['night_position_day_to_day_std'] = np.sqrt(
            night_by_date['x'].var() + night_by_date['y'].var()
        )
    else:
        result['night_velocity_day_to_day_std'] = np.nan
        result['night_position_day_to_day_std'] = np.nan
    
    # Hourly breakdown within night
    for hour in range(0, 6):
        hour_data = night_df[night_df['hour'] == hour]
        result[f'hour_{hour}_points'] = len(hour_data)
        result[f'hour_{hour}_mean_vel'] = hour_data['velocity_magnitude'].mean() if len(hour_data) > 0 else 0
    
    return result

def load_diagnoses():
    """Load cognitive diagnosis data."""
    diag_path = DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx"
    if not diag_path.exists():
        return pd.DataFrame()
    
    df = pd.read_excel(diag_path)
    
    # Normalize func_id - column is 'Participant #'
    if 'Participant #' in df.columns:
        df['func_id'] = df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    elif 'ParticipantID' in df.columns:
        df['func_id'] = df['ParticipantID'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    
    return df

def main():
    print("="*70)
    print("NIGHT PATTERNS EXPLORATION")
    print("What happens between midnight and 6am?")
    print("="*70)
    
    # Load trajectories
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    print(f"\nAnalyzing {len(traj_files)} participants...")
    
    # Analyze each participant
    results = []
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        df = pd.read_parquet(traj_path)
        result = analyze_night_behavior(df, func_id)
        results.append(result)
    
    results_df = pd.DataFrame(results)
    
    # Basic statistics
    print("\n" + "="*70)
    print("NIGHT ACTIVITY OVERVIEW")
    print("="*70)
    
    has_night = results_df[results_df['has_night_data'] == True]
    print(f"\nParticipants with night data: {len(has_night)}/{len(results_df)}")
    
    print("\n--- Night Activity Fraction ---")
    print("(What fraction of all activity happens 0-6am?)")
    for _, row in has_night.nlargest(10, 'night_fraction').iterrows():
        print(f"  {row['func_id']}: {row['night_fraction']*100:.1f}% of activity at night")
    
    print("\n--- Night vs Day Velocity ---")
    print("(Ratio > 1 means MORE active at night)")
    sorted_by_ratio = has_night.dropna(subset=['night_day_velocity_ratio']).sort_values('night_day_velocity_ratio', ascending=False)
    
    print("\nMost active at night (relative to day):")
    for _, row in sorted_by_ratio.head(5).iterrows():
        print(f"  {row['func_id']}: night/day velocity ratio = {row['night_day_velocity_ratio']:.2f}")
    
    print("\nLeast active at night (relative to day):")
    for _, row in sorted_by_ratio.tail(5).iterrows():
        print(f"  {row['func_id']}: night/day velocity ratio = {row['night_day_velocity_ratio']:.2f}")
    
    print("\n--- Night Spatial Range ---")
    print("(Where do they go at night?)")
    
    for _, row in has_night.nlargest(5, 'night_spatial_extent').iterrows():
        print(f"  {row['func_id']}: night spatial extent = {row['night_spatial_extent']:.2f}, "
              f"night/day ratio = {row['night_day_extent_ratio']:.2f}")
    
    print("\n--- Night-Day Center Distance ---")
    print("(Do they go to different areas at night?)")
    for _, row in has_night.nlargest(5, 'night_day_center_distance').iterrows():
        print(f"  {row['func_id']}: center shifts {row['night_day_center_distance']:.2f} units at night")
    
    # Hourly breakdown
    print("\n" + "="*70)
    print("HOURLY PATTERNS WITHIN NIGHT")
    print("="*70)
    
    hour_cols = [f'hour_{h}_mean_vel' for h in range(6)]
    hour_means = has_night[hour_cols].mean()
    
    print("\nAverage velocity by hour (across all participants):")
    for h in range(6):
        vel = hour_means[f'hour_{h}_mean_vel']
        bar = "█" * int(vel * 500)  # Visual bar
        print(f"  {h:02d}:00: {vel:.4f} {bar}")
    
    # Individual night profiles
    print("\n--- Individual Night Profiles ---")
    
    # Find participants with interesting patterns
    print("\nParticipants with high night activity in specific hours:")
    
    for _, row in has_night.iterrows():
        # Check if any hour has unusually high activity
        hour_pattern = [row.get(f'hour_{h}_mean_vel', 0) for h in range(6)]
        if max(hour_pattern) > 0.02:  # High activity threshold
            peak_hour = hour_pattern.index(max(hour_pattern))
            print(f"  {row['func_id']}: Peak at {peak_hour}:00am (vel={max(hour_pattern):.4f})")
    
    # Load diagnoses and correlate
    print("\n" + "="*70)
    print("NIGHT PATTERNS BY COGNITIVE STATUS")
    print("="*70)
    
    diag_df = load_diagnoses()
    if not diag_df.empty and 'Diagnosis' in diag_df.columns:
        merged = pd.merge(has_night, diag_df[['func_id', 'Diagnosis']], on='func_id', how='inner')
        
        print(f"\nParticipants with both night data and diagnosis: {len(merged)}")
        
        # Group by diagnosis
        night_features = ['night_mean_velocity', 'night_day_velocity_ratio', 
                         'night_spatial_extent', 'night_fraction']
        
        for feature in night_features:
            print(f"\n--- {feature} by Diagnosis ---")
            grouped = merged.groupby('Diagnosis')[feature].agg(['mean', 'std', 'count'])
            for diag, row in grouped.iterrows():
                print(f"  {diag:10s}: mean={row['mean']:.4f} (n={row['count']:.0f})")
            
            # Simple ANOVA if we have enough groups
            groups = merged.groupby('Diagnosis')[feature].apply(list)
            valid_groups = [g for g in groups if len(g) >= 3]
            if len(valid_groups) >= 2:
                f_stat, p_val = stats.f_oneway(*valid_groups)
                print(f"  ANOVA: F={f_stat:.2f}, p={p_val:.3f}")
    
    # Night consistency
    print("\n" + "="*70)
    print("NIGHT CONSISTENCY")
    print("="*70)
    print("(How consistent is night behavior day-to-day?)")
    
    consistent = has_night.dropna(subset=['night_velocity_day_to_day_std']).nsmallest(5, 'night_velocity_day_to_day_std')
    inconsistent = has_night.dropna(subset=['night_velocity_day_to_day_std']).nlargest(5, 'night_velocity_day_to_day_std')
    
    print("\nMost consistent night patterns:")
    for _, row in consistent.iterrows():
        print(f"  {row['func_id']}: velocity std across nights = {row['night_velocity_day_to_day_std']:.4f}")
    
    print("\nMost variable night patterns:")
    for _, row in inconsistent.iterrows():
        print(f"  {row['func_id']}: velocity std across nights = {row['night_velocity_day_to_day_std']:.4f}")
    
    # Save results
    results_df.to_csv(OUTPUT_DIR / "night_patterns.csv", index=False)
    
    print("\n" + "="*70)
    print("KEY OBSERVATIONS")
    print("="*70)
    
    mean_night_fraction = has_night['night_fraction'].mean()
    mean_night_day_ratio = has_night['night_day_velocity_ratio'].mean()
    
    print(f"""
    1. NIGHT ACTIVITY PREVALENCE
       - Average {mean_night_fraction*100:.1f}% of activity occurs at night (0-6am)
       - This varies substantially across individuals
    
    2. NIGHT vs DAY VELOCITY
       - Average night/day velocity ratio: {mean_night_day_ratio:.2f}
       - Values < 1 mean slower at night (expected for sleep)
       - Some individuals have ratio > 0.8 (very active at night)
    
    3. SPATIAL PATTERNS
       - Night center of activity often differs from day center
       - This likely reflects bedroom location vs living areas
    
    4. WHAT TO EXPLORE FURTHER
       - Do high night-activity participants have different cognitive status?
       - Does night consistency predict anything?
       - Are there specific hour patterns (e.g., 3am wandering)?
    """)
    
    print(f"\nResults saved to: {OUTPUT_DIR / 'night_patterns.csv'}")
    print(f"\nAnalysis complete: {datetime.now()}")

if __name__ == "__main__":
    main()
