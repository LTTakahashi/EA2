"""
The Exceptions: Lives That Don't Fit

Exploring individuals who defy their diagnostic group's pattern.
Why do they not conform? What can they teach us?

Counter-intuitive approach: n=1 deep analysis.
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

def comprehensive_profile(func_id, traj_df, diagnosis):
    """Create a comprehensive behavioral profile for one person."""
    df = traj_df.copy()
    
    profile = {'func_id': func_id, 'diagnosis': diagnosis}
    
    # Basic stats
    profile['n_points'] = len(df)
    profile['duration_days'] = (df['timestamp'].max() - df['timestamp'].min()).days
    profile['points_per_day'] = len(df) / profile['duration_days'] if profile['duration_days'] > 0 else np.nan
    
    # Velocity
    profile['velocity_mean'] = df['velocity_magnitude'].mean()
    profile['velocity_std'] = df['velocity_magnitude'].std()
    profile['velocity_max'] = df['velocity_magnitude'].max()
    
    # Spatial extent
    x_range = df['x'].max() - df['x'].min()
    y_range = df['y'].max() - df['y'].min()
    profile['spatial_extent'] = np.sqrt(x_range**2 + y_range**2)
    
    # Unique cells
    grid_size = 0.5
    df['grid_x'] = (df['x'] / grid_size).astype(int)
    df['grid_y'] = (df['y'] / grid_size).astype(int)
    df['grid_cell'] = df['grid_x'].astype(str) + '_' + df['grid_y'].astype(str)
    profile['n_unique_cells'] = df['grid_cell'].nunique()
    
    # Spatial entropy
    cell_counts = df['grid_cell'].value_counts()
    cell_probs = cell_counts / cell_counts.sum()
    profile['spatial_entropy'] = stats.entropy(cell_probs)
    
    # Night activity
    df['hour'] = df['timestamp'].dt.hour
    night_df = df[(df['hour'] >= 0) & (df['hour'] < 6)]
    profile['night_fraction'] = len(night_df) / len(df)
    profile['night_velocity'] = night_df['velocity_magnitude'].mean() if len(night_df) > 0 else np.nan
    day_df = df[(df['hour'] >= 6) & (df['hour'] < 24)]
    profile['day_velocity'] = day_df['velocity_magnitude'].mean() if len(day_df) > 0 else np.nan
    profile['night_day_ratio'] = (profile['night_velocity'] / profile['day_velocity'] 
                                   if profile['day_velocity'] and profile['day_velocity'] > 0 else np.nan)
    
    # Circadian pattern
    morning_vel = df[(df['hour'] >= 6) & (df['hour'] < 12)]['velocity_magnitude'].mean()
    evening_vel = df[(df['hour'] >= 18) & (df['hour'] < 24)]['velocity_magnitude'].mean()
    profile['morning_evening_ratio'] = morning_vel / evening_vel if evening_vel > 0 else np.nan
    
    return profile

def identify_exceptions(all_profiles):
    """Identify people who don't fit their diagnostic group's pattern."""
    df = pd.DataFrame(all_profiles)
    
    exceptions = []
    
    # For each metric, find outliers within each diagnosis
    metrics = ['velocity_mean', 'spatial_extent', 'n_unique_cells', 'night_fraction', 'spatial_entropy']
    
    for diag in df['diagnosis'].unique():
        group = df[df['diagnosis'] == diag]
        if len(group) < 3:
            continue
        
        for metric in metrics:
            values = group[metric].dropna()
            if len(values) < 3:
                continue
            
            mean = values.mean()
            std = values.std()
            
            if std == 0:
                continue
            
            # Find outliers (>1.5 std from mean)
            for idx, row in group.iterrows():
                if pd.isna(row[metric]):
                    continue
                z_score = (row[metric] - mean) / std
                if abs(z_score) > 1.5:
                    exceptions.append({
                        'func_id': row['func_id'],
                        'diagnosis': diag,
                        'metric': metric,
                        'value': row[metric],
                        'group_mean': mean,
                        'group_std': std,
                        'z_score': z_score,
                        'direction': 'high' if z_score > 0 else 'low'
                    })
    
    return pd.DataFrame(exceptions)

def trace_life(func_id, diagnosis):
    """Trace one person's trajectory through time - month by month."""
    traj_path = TRAJ_DIR / f"{func_id}_trajectory_aligned.parquet"
    if not traj_path.exists():
        return None
    
    df = pd.read_parquet(traj_path)
    df['month'] = df['timestamp'].dt.to_period('M')
    
    monthly = []
    for month, month_df in df.groupby('month'):
        if len(month_df) < 100:
            continue
        
        m = {
            'month': str(month),
            'n_points': len(month_df),
            'velocity_mean': month_df['velocity_magnitude'].mean(),
        }
        
        # Spatial
        x_range = month_df['x'].max() - month_df['x'].min()
        y_range = month_df['y'].max() - month_df['y'].min()
        m['spatial_extent'] = np.sqrt(x_range**2 + y_range**2)
        
        # Night
        month_df['hour'] = month_df['timestamp'].dt.hour
        night = month_df[(month_df['hour'] >= 0) & (month_df['hour'] < 6)]
        m['night_fraction'] = len(night) / len(month_df)
        
        monthly.append(m)
    
    return pd.DataFrame(monthly)

def main():
    print("="*70)
    print("THE EXCEPTIONS: LIVES THAT DON'T FIT")
    print("="*70)
    
    # Load diagnoses
    diag_df = pd.read_excel(DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx")
    diag_df['func_id'] = diag_df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    diag_df['Diagnosis_clean'] = diag_df['Diagnosis'].replace({'HOA (Header)': 'HOA', 'Neuro': 'Other'})
    
    # Build comprehensive profiles
    print("\n[1] Building comprehensive profiles...")
    
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    profiles = []
    
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        df = pd.read_parquet(traj_path)
        
        diag = diag_df[diag_df['func_id'] == func_id]['Diagnosis_clean'].values
        diagnosis = diag[0] if len(diag) > 0 else 'Unknown'
        
        profile = comprehensive_profile(func_id, df, diagnosis)
        profiles.append(profile)
    
    profiles_df = pd.DataFrame(profiles)
    
    # Identify exceptions
    print("\n[2] Identifying exceptions...")
    exceptions = identify_exceptions(profiles)
    
    # Group by person
    exception_counts = exceptions.groupby('func_id').size().sort_values(ascending=False)
    
    print("\n" + "="*70)
    print("WHO DOESN'T FIT?")
    print("="*70)
    
    print("\n--- Participants Who Are Exceptions on Multiple Metrics ---")
    for func_id, count in exception_counts.items():
        if count >= 2:
            person_exceptions = exceptions[exceptions['func_id'] == func_id]
            diag = person_exceptions['diagnosis'].iloc[0]
            print(f"\n{func_id} ({diag}): EXCEPTION ON {count} METRICS")
            for _, row in person_exceptions.iterrows():
                direction = "↑ above" if row['direction'] == 'high' else "↓ below"
                print(f"  - {row['metric']}: {row['value']:.3f} ({direction} group mean {row['group_mean']:.3f}, z={row['z_score']:.1f})")
    
    # Deep dive into top exceptions
    print("\n" + "="*70)
    print("DEEP DIVE: LIVES THAT DON'T FIT")
    print("="*70)
    
    top_exceptions = exception_counts.head(5).index.tolist()
    
    for func_id in top_exceptions:
        profile = profiles_df[profiles_df['func_id'] == func_id].iloc[0]
        person_exceptions = exceptions[exceptions['func_id'] == func_id]
        
        print(f"\n{'='*70}")
        print(f"CASE STUDY: {func_id} ({profile['diagnosis']})")
        print(f"{'='*70}")
        
        print(f"\n--- Basic Profile ---")
        print(f"  Observation period: {profile['duration_days']} days")
        print(f"  Total points: {profile['n_points']:,}")
        print(f"  Points per day: {profile['points_per_day']:.0f}")
        
        print(f"\n--- Movement Characteristics ---")
        print(f"  Mean velocity: {profile['velocity_mean']:.4f}")
        print(f"  Spatial extent: {profile['spatial_extent']:.2f}")
        print(f"  Unique cells: {profile['n_unique_cells']}")
        print(f"  Spatial entropy: {profile['spatial_entropy']:.2f}")
        
        print(f"\n--- Night Behavior ---")
        print(f"  Night fraction: {profile['night_fraction']*100:.1f}%")
        print(f"  Night/day velocity ratio: {profile['night_day_ratio']:.2f}" if pd.notna(profile['night_day_ratio']) else "  Night/day ratio: N/A")
        
        print(f"\n--- Why Is This Person An Exception? ---")
        for _, row in person_exceptions.iterrows():
            direction = "HIGHER" if row['direction'] == 'high' else "LOWER"
            print(f"  {row['metric']}: {direction} than their {row['diagnosis']} peers")
            print(f"    Their value: {row['value']:.3f}")
            print(f"    Group mean: {row['group_mean']:.3f} ± {row['group_std']:.3f}")
        
        # If long observation, trace through time
        if profile['duration_days'] > 60:
            monthly = trace_life(func_id, profile['diagnosis'])
            if monthly is not None and len(monthly) >= 3:
                print(f"\n--- Life Trajectory (Month by Month) ---")
                
                first_quarter = monthly.head(len(monthly)//4 + 1)
                last_quarter = monthly.tail(len(monthly)//4 + 1)
                
                vel_change = (last_quarter['velocity_mean'].mean() - first_quarter['velocity_mean'].mean()) / first_quarter['velocity_mean'].mean() * 100
                spatial_change = (last_quarter['spatial_extent'].mean() - first_quarter['spatial_extent'].mean()) / first_quarter['spatial_extent'].mean() * 100
                night_change = (last_quarter['night_fraction'].mean() - first_quarter['night_fraction'].mean())
                
                print(f"  Period: {monthly['month'].iloc[0]} to {monthly['month'].iloc[-1]} ({len(monthly)} months)")
                print(f"  Velocity change: {vel_change:+.1f}%")
                print(f"  Spatial extent change: {spatial_change:+.1f}%")
                print(f"  Night activity change: {night_change*100:+.1f} percentage points")
        
        # Interpretation prompt
        print(f"\n--- WHAT MIGHT EXPLAIN THIS? ---")
        
        # Generate hypotheses based on exception pattern
        for _, row in person_exceptions.iterrows():
            if row['metric'] == 'velocity_mean' and row['direction'] == 'high':
                print(f"  → High velocity in {row['diagnosis']}: Preserved mobility? Different dementia subtype?")
            elif row['metric'] == 'velocity_mean' and row['direction'] == 'low':
                print(f"  → Low velocity in {row['diagnosis']}: Physical limitations? Depression? Different home layout?")
            elif row['metric'] == 'n_unique_cells' and row['direction'] == 'high':
                print(f"  → High spatial range in {row['diagnosis']}: Wandering? Large home? Caregiver presence?")
            elif row['metric'] == 'n_unique_cells' and row['direction'] == 'low':
                print(f"  → Low spatial range in {row['diagnosis']}: Self-restricting? Small apartment? Mobility issues?")
            elif row['metric'] == 'night_fraction' and row['direction'] == 'high':
                print(f"  → High night activity in {row['diagnosis']}: Sleep disorder? Night shift? Restlessness?")
            elif row['metric'] == 'spatial_entropy' and row['direction'] == 'high':
                print(f"  → High entropy in {row['diagnosis']}: Disorganized movement? Exploring? Confusion?")
    
    print("\n" + "="*70)
    print("WHAT THE EXCEPTIONS TEACH US")
    print("="*70)
    
    print("""
    The exceptions reveal that DIAGNOSIS DOES NOT DETERMINE BEHAVIOR.
    
    Some people with Dementia are highly active.
    Some people classified HOA barely move.
    Some people with MCI use more space than healthy peers.
    
    The diagnostic label is one frame. The lived pattern is another.
    They don't always align.
    
    This matters because:
    1. Group averages hide individual reality
    2. The same diagnosis can mean different lives
    3. Behavior might predict diagnosis, but diagnosis doesn't predict behavior
    
    Each exception is a question: Why doesn't this person fit?
    Each question is an invitation to understand rather than categorize.
    """)
    
    # Save
    profiles_df.to_csv(OUTPUT_DIR / "individual_profiles.csv", index=False)
    exceptions.to_csv(OUTPUT_DIR / "exceptions_analysis.csv", index=False)
    
    print(f"\nResults saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
