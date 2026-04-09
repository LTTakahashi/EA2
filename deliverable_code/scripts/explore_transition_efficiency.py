"""
Gap 4: Transition Efficiency

When someone moves from zone A to zone B, is the path:
- Direct? (A → B)
- Wandering? (A → C → D → B)
- Stuck? (A → C → A → C → A → B)

The efficiency of transitions reveals how smoothly person and environment couple.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats
from collections import defaultdict, Counter

sys.path.insert(0, "./src")

DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results"

def compute_transition_efficiency(traj_df, sample_days=14):
    """Measure how efficiently someone transitions between zones."""
    df = traj_df.copy()
    df['date'] = df['timestamp'].dt.date
    
    # Sample if needed
    unique_dates = df['date'].unique()
    if len(unique_dates) > sample_days:
        sampled_dates = np.random.choice(unique_dates, sample_days, replace=False)
        df = df[df['date'].isin(sampled_dates)]
    
    # Discretize to zones
    grid_size = 1.0
    df['zone'] = (df['x'] / grid_size).astype(int).astype(str) + '_' + \
                 (df['y'] / grid_size).astype(int).astype(str)
    
    # Get zone sequence (only when zone changes)
    df = df.sort_values('timestamp')
    zone_seq = []
    prev_zone = None
    for _, row in df.iterrows():
        if row['zone'] != prev_zone:
            zone_seq.append(row['zone'])
            prev_zone = row['zone']
    
    if len(zone_seq) < 10:
        return {'insufficient_data': True}
    
    metrics = {'insufficient_data': False}
    metrics['n_zone_changes'] = len(zone_seq)
    
    # 1. Self-return rate: how often does A → B → A happen (immediate return)?
    immediate_returns = 0
    for i in range(len(zone_seq) - 2):
        if zone_seq[i] == zone_seq[i+2]:
            immediate_returns += 1
    
    metrics['immediate_return_rate'] = immediate_returns / (len(zone_seq) - 2)
    
    # 2. Cycling detection: A → B → A → B → A patterns
    cycles = 0
    for i in range(len(zone_seq) - 4):
        if (zone_seq[i] == zone_seq[i+2] == zone_seq[i+4] and 
            zone_seq[i+1] == zone_seq[i+3]):
            cycles += 1
    
    metrics['cycling_rate'] = cycles / (len(zone_seq) - 4) if len(zone_seq) > 4 else 0
    
    # 3. Journey length: when going from A to B, how many intermediate steps?
    # Find pairs of the same zone and count steps between
    zone_first_occurrence = {}
    journey_lengths = []
    
    for i, zone in enumerate(zone_seq):
        if zone in zone_first_occurrence:
            # Found a return to this zone
            journey_length = i - zone_first_occurrence[zone]
            if journey_length > 1:  # At least one intermediate zone
                journey_lengths.append(journey_length)
        zone_first_occurrence[zone] = i
    
    if len(journey_lengths) > 0:
        metrics['mean_journey_length'] = np.mean(journey_lengths)
        metrics['journey_length_std'] = np.std(journey_lengths)
        metrics['max_journey_length'] = max(journey_lengths)
    
    # 4. Unique zones ratio: how many unique zones visited relative to total transitions?
    unique_zones = len(set(zone_seq))
    metrics['unique_zone_ratio'] = unique_zones / len(zone_seq)
    
    # 5. Transition efficiency score: combination of metrics
    # Higher is more efficient (fewer returns, fewer cycles, shorter journeys)
    metrics['efficiency_score'] = (
        (1 - metrics['immediate_return_rate']) * 0.3 +
        (1 - metrics['cycling_rate']) * 0.3 +
        min(1, 2 / metrics.get('mean_journey_length', 2)) * 0.2 +
        metrics['unique_zone_ratio'] * 0.2
    )
    
    # 6. Morning efficiency: how smooth is the morning transition (5-9am)?
    df['hour'] = df['timestamp'].dt.hour
    morning_df = df[(df['hour'] >= 5) & (df['hour'] < 9)]
    
    if len(morning_df) > 0:
        morning_zones = []
        prev_zone = None
        for _, row in morning_df.sort_values('timestamp').iterrows():
            if row['zone'] != prev_zone:
                morning_zones.append(row['zone'])
                prev_zone = row['zone']
        
        if len(morning_zones) >= 3:
            # Morning return rate
            morning_returns = sum(1 for i in range(len(morning_zones)-2) 
                                if morning_zones[i] == morning_zones[i+2])
            metrics['morning_return_rate'] = morning_returns / (len(morning_zones) - 2)
            metrics['morning_zone_count'] = len(morning_zones)
    
    return metrics

def main():
    print("="*70)
    print("TRANSITION EFFICIENCY: Direct, Wandering, or Stuck?")
    print("="*70)
    
    # Load diagnoses
    diag_df = pd.read_excel(DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx")
    diag_df['func_id'] = diag_df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    diag_df['Diagnosis_clean'] = diag_df['Diagnosis'].replace({'HOA (Header)': 'HOA', 'Neuro': 'Other'})
    
    # Analyze each participant
    print("\n[1] Analyzing transition efficiency...")
    
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    results = []
    
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        
        try:
            df = pd.read_parquet(traj_path)
            metrics = compute_transition_efficiency(df)
            metrics['func_id'] = func_id
            
            diag = diag_df[diag_df['func_id'] == func_id]['Diagnosis_clean'].values
            metrics['diagnosis'] = diag[0] if len(diag) > 0 else 'Unknown'
            
            if not metrics.get('insufficient_data', True):
                results.append(metrics)
                print(f"  {func_id} ({metrics['diagnosis']}): "
                      f"efficiency={metrics['efficiency_score']:.2f}, "
                      f"return_rate={metrics['immediate_return_rate']:.2f}")
        except Exception as e:
            print(f"  {func_id}: ERROR - {e}")
    
    results_df = pd.DataFrame(results)
    
    # Analysis by diagnosis
    print("\n" + "="*70)
    print("TRANSITION EFFICIENCY BY DIAGNOSIS")
    print("="*70)
    
    metrics_to_show = [
        ('efficiency_score', 'Overall Efficiency Score (higher = more efficient)'),
        ('immediate_return_rate', 'Immediate Return Rate (A→B→A, lower = more efficient)'),
        ('cycling_rate', 'Cycling Rate (A→B→A→B pattern, lower = less stuck)'),
        ('mean_journey_length', 'Mean Journey Length (lower = more direct)'),
        ('morning_return_rate', 'Morning Return Rate (5-9am, lower = smoother morning)')
    ]
    
    for metric, description in metrics_to_show:
        if metric not in results_df.columns:
            continue
        
        print(f"\n--- {description} ---")
        grouped = results_df.groupby('diagnosis')[metric].agg(['mean', 'std', 'count'])
        
        ascending = metric not in ['efficiency_score']
        for diag, row in grouped.sort_values('mean', ascending=ascending).iterrows():
            print(f"  {diag:10s}: {row['mean']:.3f} ± {row['std']:.3f} (n={row['count']:.0f})")
        
        # Statistical comparison
        dementia = results_df[results_df['diagnosis'] == 'Dementia'][metric].dropna()
        hoa = results_df[results_df['diagnosis'] == 'HOA'][metric].dropna()
        
        if len(dementia) >= 3 and len(hoa) >= 3:
            t, p = stats.mannwhitneyu(dementia, hoa)
            if metric == 'efficiency_score':
                direction = "more efficient" if dementia.mean() > hoa.mean() else "less efficient"
            else:
                direction = "higher" if dementia.mean() > hoa.mean() else "lower"
            print(f"  → Dementia is {direction}: U={t:.1f}, p={p:.3f}")
    
    # Notable cases
    print("\n" + "="*70)
    print("NOTABLE CASES")
    print("="*70)
    
    # Most efficient
    most_efficient = results_df.nlargest(3, 'efficiency_score')
    print("\n--- Most Efficient Transitions ---")
    for _, row in most_efficient.iterrows():
        print(f"  {row['func_id']} ({row['diagnosis']}): score={row['efficiency_score']:.2f}")
    
    # Most stuck (highest cycling)
    if 'cycling_rate' in results_df.columns:
        most_stuck = results_df.nlargest(3, 'cycling_rate')
        print("\n--- Most 'Stuck' (Cycling) Patterns ---")
        for _, row in most_stuck.iterrows():
            print(f"  {row['func_id']} ({row['diagnosis']}): cycling={row['cycling_rate']:.3f}")
    
    # Summary
    print("\n" + "="*70)
    print("WHAT TRANSITION EFFICIENCY REVEALS")
    print("="*70)
    
    print("""
    TRANSITION EFFICIENCY asks: How smoothly does this person flow through space?
    
    HIGH EFFICIENCY (Direct):
    - A → B transitions without detours
    - Low return rate (doesn't go back and forth)
    - The person "knows" where they're going
    
    LOW EFFICIENCY (Wandering):
    - A → C → D → B transitions
    - Longer journeys to get between places
    - The path is not direct
    
    STUCK (Cycling):
    - A → B → A → B patterns
    - Going back and forth between zones
    - Possibly confusion, indecision, or perseveration
    
    RELATIONAL MEANING:
    - Efficiency reflects how well person-environment coupling supports flow
    - Low efficiency might mean: the coupling is breaking down
    - The person's relationship to space has become uncertain
    """)
    
    # Save
    results_df.to_csv(OUTPUT_DIR / "transition_efficiency.csv", index=False)
    print(f"\nResults saved to: {OUTPUT_DIR / 'transition_efficiency.csv'}")

if __name__ == "__main__":
    main()
