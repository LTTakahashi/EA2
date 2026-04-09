"""
Exploration 1: Activity Texture in Dementia

What makes Dementia generate 8,947 points/day vs SCD's 4,857?
Is it repetition, fragmentation, or chaos?
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats
from collections import Counter

sys.path.insert(0, "./src")

# Configuration
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results"

def compute_activity_texture(traj_df, sample_days=7):
    """Compute metrics that characterize the texture of activity."""
    df = traj_df.copy()
    df['date'] = df['timestamp'].dt.date
    
    # Sample representative days if too much data
    unique_dates = df['date'].unique()
    if len(unique_dates) > sample_days:
        sampled_dates = np.random.choice(unique_dates, sample_days, replace=False)
        df = df[df['date'].isin(sampled_dates)]
    
    metrics = {}
    
    # 1. Spatial repetition: How often do they return to the same locations?
    # Discretize positions into grid cells
    grid_size = 0.5  # Half meter grid
    df['grid_x'] = (df['x'] / grid_size).astype(int)
    df['grid_y'] = (df['y'] / grid_size).astype(int)
    df['grid_cell'] = df['grid_x'].astype(str) + '_' + df['grid_y'].astype(str)
    
    cell_counts = df['grid_cell'].value_counts()
    metrics['n_unique_cells'] = len(cell_counts)
    metrics['max_cell_visits'] = cell_counts.max()
    metrics['mean_cell_visits'] = cell_counts.mean()
    
    # Entropy of cell distribution (higher = more spread out)
    cell_probs = cell_counts / cell_counts.sum()
    metrics['spatial_entropy'] = stats.entropy(cell_probs)
    
    # 2. Temporal fragmentation: How many movement bouts?
    # Define a bout as continuous movement with gaps < 5 minutes
    df = df.sort_values('timestamp')
    df['time_gap'] = df['timestamp'].diff().dt.total_seconds()
    
    bout_threshold = 300  # 5 minutes
    df['new_bout'] = (df['time_gap'] > bout_threshold).astype(int)
    n_bouts = df['new_bout'].sum() + 1
    
    metrics['n_bouts'] = n_bouts
    metrics['bouts_per_day'] = n_bouts / len(df['date'].unique())
    
    # 3. Velocity variability within bouts
    metrics['velocity_mean'] = df['velocity_magnitude'].mean()
    metrics['velocity_std'] = df['velocity_magnitude'].std()
    metrics['velocity_cv'] = metrics['velocity_std'] / metrics['velocity_mean'] if metrics['velocity_mean'] > 0 else np.nan
    
    # 4. Path repetition: Do they traverse the same paths?
    # Create bigrams of consecutive cells
    df['prev_cell'] = df['grid_cell'].shift(1)
    df['transition'] = df['prev_cell'] + '->' + df['grid_cell']
    
    transition_counts = df['transition'].value_counts()
    metrics['n_unique_transitions'] = len(transition_counts)
    metrics['max_transition_repeat'] = transition_counts.max()
    metrics['transition_entropy'] = stats.entropy(transition_counts / transition_counts.sum())
    
    # 5. Perseveration index: ratio of most common cell to total
    metrics['perseveration_index'] = cell_counts.max() / len(df)
    
    # 6. Points per hour
    duration_hours = (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600
    metrics['points_per_hour'] = len(df) / duration_hours if duration_hours > 0 else np.nan
    
    return metrics

def main():
    print("="*70)
    print("ACTIVITY TEXTURE: WHAT MAKES HIGH EVENT COUNTS?")
    print("="*70)
    
    # Load diagnoses
    diag_df = pd.read_excel(DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx")
    diag_df['func_id'] = diag_df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    diag_df['Diagnosis_clean'] = diag_df['Diagnosis'].replace({'HOA (Header)': 'HOA', 'Neuro': 'Other'})
    
    # Load trajectories and compute texture metrics
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    
    print(f"\nAnalyzing {len(traj_files)} participants...")
    
    results = []
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        
        try:
            df = pd.read_parquet(traj_path)
            metrics = compute_activity_texture(df)
            metrics['func_id'] = func_id
            metrics['total_points'] = len(df)
            
            # Get diagnosis
            diag = diag_df[diag_df['func_id'] == func_id]['Diagnosis_clean'].values
            metrics['diagnosis'] = diag[0] if len(diag) > 0 else 'Unknown'
            
            results.append(metrics)
            print(f"  {func_id} ({metrics['diagnosis']}): entropy={metrics['spatial_entropy']:.2f}, "
                  f"persev={metrics['perseveration_index']:.3f}")
        except Exception as e:
            print(f"  {func_id}: ERROR - {e}")
    
    results_df = pd.DataFrame(results)
    
    # Compare by diagnosis
    print("\n" + "="*70)
    print("TEXTURE METRICS BY DIAGNOSIS")
    print("="*70)
    
    texture_metrics = ['spatial_entropy', 'perseveration_index', 'n_bouts', 'bouts_per_day',
                       'velocity_cv', 'transition_entropy', 'n_unique_cells']
    
    for metric in texture_metrics:
        print(f"\n--- {metric} ---")
        grouped = results_df.groupby('diagnosis')[metric].agg(['mean', 'std', 'count'])
        for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
            print(f"  {diag:10s}: mean={row['mean']:.3f} ± {row['std']:.3f} (n={row['count']:.0f})")
        
        # Statistical comparison: Dementia vs HOA
        dementia = results_df[results_df['diagnosis'] == 'Dementia'][metric].dropna()
        hoa = results_df[results_df['diagnosis'] == 'HOA'][metric].dropna()
        
        if len(dementia) >= 3 and len(hoa) >= 3:
            t, p = stats.mannwhitneyu(dementia, hoa)
            direction = "higher" if dementia.mean() > hoa.mean() else "lower"
            print(f"  Dementia vs HOA: Dementia is {direction}, U={t:.1f}, p={p:.3f}")
    
    # Individual cases
    print("\n" + "="*70)
    print("DEMENTIA CASES: DETAILED LOOK")
    print("="*70)
    
    dementia_cases = results_df[results_df['diagnosis'] == 'Dementia']
    
    for _, row in dementia_cases.iterrows():
        print(f"\n{row['func_id']}:")
        print(f"  Total points: {row['total_points']:,}")
        print(f"  Spatial entropy: {row['spatial_entropy']:.2f}")
        print(f"  Perseveration index: {row['perseveration_index']:.3f}")
        print(f"  Bouts per day: {row['bouts_per_day']:.1f}")
        print(f"  Unique cells visited: {row['n_unique_cells']}")
        print(f"  Transition entropy: {row['transition_entropy']:.2f}")
    
    # Summary
    print("\n" + "="*70)
    print("WHAT THE TEXTURE REVEALS")
    print("="*70)
    
    dementia_entropy = results_df[results_df['diagnosis'] == 'Dementia']['spatial_entropy'].mean()
    hoa_entropy = results_df[results_df['diagnosis'] == 'HOA']['spatial_entropy'].mean()
    
    dementia_persev = results_df[results_df['diagnosis'] == 'Dementia']['perseveration_index'].mean()
    hoa_persev = results_df[results_df['diagnosis'] == 'HOA']['perseveration_index'].mean()
    
    dementia_bouts = results_df[results_df['diagnosis'] == 'Dementia']['bouts_per_day'].mean()
    hoa_bouts = results_df[results_df['diagnosis'] == 'HOA']['bouts_per_day'].mean()
    
    print(f"""
    Spatial Entropy (higher = more spread out):
      - Dementia: {dementia_entropy:.2f}
      - HOA: {hoa_entropy:.2f}
      
    Perseveration Index (higher = more repetitive):
      - Dementia: {dementia_persev:.3f}
      - HOA: {hoa_persev:.3f}
    
    Bouts per Day (higher = more fragmented):
      - Dementia: {dementia_bouts:.1f}
      - HOA: {hoa_bouts:.1f}
    
    INTERPRETATION:
    - If Dementia has LOWER entropy and HIGHER perseveration: repetitive, stuck
    - If Dementia has HIGHER entropy and LOWER perseveration: scattered, chaotic
    - If Dementia has more bouts: fragmented activity
    """)
    
    # Save
    results_df.to_csv(OUTPUT_DIR / "activity_texture.csv", index=False)
    print(f"\nResults saved to: {OUTPUT_DIR / 'activity_texture.csv'}")

if __name__ == "__main__":
    main()
