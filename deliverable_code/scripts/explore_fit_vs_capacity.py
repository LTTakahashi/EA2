"""
Breakdown of Fit vs Breakdown of Capacity

The relational frame asks: when we see "cognitive decline," is it:
1. The PERSON'S internal capacity breaking down?
2. Or the FIT between person and environment breaking down?

We can explore this by comparing:
- Internal capacity: N-back scores (working memory, attention)
- Environmental coupling: behavioral complexity in the home

If capacity and coupling are aligned → the person uses what they have
If capacity is high but coupling is low → the person under-utilizes
If capacity is low but coupling is high → the person over-extends (or the home compensates)

The MISMATCH between capacity and coupling might be the most interesting signal.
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

def compute_behavioral_complexity(traj_df, sample_days=14):
    """Compute measures of behavioral complexity (environmental coupling)."""
    df = traj_df.copy()
    df['date'] = df['timestamp'].dt.date
    
    # Sample if needed
    unique_dates = df['date'].unique()
    if len(unique_dates) > sample_days:
        sampled_dates = np.random.choice(unique_dates, sample_days, replace=False)
        df = df[df['date'].isin(sampled_dates)]
    
    metrics = {}
    
    # Spatial complexity
    grid_size = 0.5
    df['grid_x'] = (df['x'] / grid_size).astype(int)
    df['grid_y'] = (df['y'] / grid_size).astype(int)
    df['grid_cell'] = df['grid_x'].astype(str) + '_' + df['grid_y'].astype(str)
    
    metrics['n_unique_cells'] = df['grid_cell'].nunique()
    
    cell_counts = df['grid_cell'].value_counts()
    cell_probs = cell_counts / cell_counts.sum()
    metrics['spatial_entropy'] = stats.entropy(cell_probs)
    
    # Spatial extent
    x_range = df['x'].max() - df['x'].min()
    y_range = df['y'].max() - df['y'].min()
    metrics['spatial_extent'] = np.sqrt(x_range**2 + y_range**2)
    
    # Velocity complexity
    metrics['velocity_mean'] = df['velocity_magnitude'].mean()
    metrics['velocity_std'] = df['velocity_magnitude'].std()
    metrics['velocity_cv'] = metrics['velocity_std'] / metrics['velocity_mean'] if metrics['velocity_mean'] > 0 else np.nan
    
    # Temporal complexity
    df['hour'] = df['timestamp'].dt.hour
    hour_counts = df.groupby('hour').size()
    hour_probs = hour_counts / hour_counts.sum()
    metrics['temporal_entropy'] = stats.entropy(hour_probs)
    
    # Transition complexity
    df = df.sort_values('timestamp')
    df['prev_cell'] = df['grid_cell'].shift(1)
    df['transition'] = df['prev_cell'] + '->' + df['grid_cell']
    trans_counts = df['transition'].value_counts()
    trans_probs = trans_counts / trans_counts.sum()
    metrics['transition_entropy'] = stats.entropy(trans_probs)
    
    # Overall complexity index (normalized average of entropy measures)
    # Higher = more complex coupling with environment
    metrics['behavioral_complexity'] = np.mean([
        metrics['spatial_entropy'] / 3.0,  # normalize roughly
        metrics['temporal_entropy'] / 3.0,
        metrics['transition_entropy'] / 4.0,
        min(metrics['n_unique_cells'] / 50.0, 1.0),
        min(metrics['spatial_extent'] / 20.0, 1.0)
    ])
    
    return metrics

def main():
    print("="*70)
    print("BREAKDOWN OF FIT vs BREAKDOWN OF CAPACITY")
    print("="*70)
    
    print("""
    The question: When we see "cognitive decline," is it:
    1. Internal CAPACITY breaking down? (the person is less capable)
    2. PERSON-ENVIRONMENT FIT breaking down? (the coupling is degrading)
    
    We compare:
    - N-back scores (internal capacity: working memory, attention)
    - Behavioral complexity (environmental coupling: how richly they use the home)
    
    The MISMATCH might be the most interesting signal.
    """)
    
    # Load N-back data
    print("\n[1] Loading N-back data (internal capacity)...")
    nback_path = DATA_DIR / "nback_scores" / "nback_scores_phase3.csv"
    
    if not nback_path.exists():
        print(f"  N-back file not found: {nback_path}")
        return
    
    nback_df = pd.read_csv(nback_path)
    
    # Get participant-level N-back summary
    if 'ParticipantID' in nback_df.columns:
        nback_summary = nback_df.groupby('ParticipantID').agg({
            'Accuracy': 'mean',
        }).reset_index()
        nback_summary.columns = ['participant_id', 'nback_accuracy']
        nback_summary['func_id'] = nback_summary['participant_id'].apply(lambda x: f"func{int(x):03d}")
    else:
        print("  ParticipantID column not found in N-back data")
        return
    
    print(f"  Found N-back data for {len(nback_summary)} participants")
    
    # Load diagnoses
    diag_df = pd.read_excel(DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx")
    diag_df['func_id'] = diag_df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    diag_df['Diagnosis_clean'] = diag_df['Diagnosis'].replace({'HOA (Header)': 'HOA', 'Neuro': 'Other'})
    
    # Compute behavioral complexity
    print("\n[2] Computing behavioral complexity (environmental coupling)...")
    
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    complexity_results = []
    
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        
        try:
            df = pd.read_parquet(traj_path)
            metrics = compute_behavioral_complexity(df)
            metrics['func_id'] = func_id
            
            # Get diagnosis
            diag = diag_df[diag_df['func_id'] == func_id]['Diagnosis_clean'].values
            metrics['diagnosis'] = diag[0] if len(diag) > 0 else 'Unknown'
            
            complexity_results.append(metrics)
        except Exception as e:
            print(f"  {func_id}: ERROR - {e}")
    
    complexity_df = pd.DataFrame(complexity_results)
    
    # Merge N-back and complexity
    print("\n[3] Analyzing capacity-coupling relationship...")
    
    merged = pd.merge(complexity_df, nback_summary[['func_id', 'nback_accuracy']], 
                      on='func_id', how='inner')
    
    print(f"  Participants with both N-back and behavioral data: {len(merged)}")
    
    # Correlation: capacity vs coupling
    print("\n" + "="*70)
    print("CAPACITY vs COUPLING CORRELATION")
    print("="*70)
    
    coupling_metrics = ['behavioral_complexity', 'spatial_entropy', 'n_unique_cells', 
                       'spatial_extent', 'transition_entropy']
    
    print("\n--- Correlation: N-back Accuracy vs Behavioral Metrics ---")
    for metric in coupling_metrics:
        valid = merged[['nback_accuracy', metric]].dropna()
        if len(valid) >= 5:
            r, p = stats.pearsonr(valid['nback_accuracy'], valid[metric])
            sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
            print(f"  N-back vs {metric:25s}: r={r:+.3f}, p={p:.3f} {sig}")
    
    # Identify mismatch cases
    print("\n" + "="*70)
    print("CAPACITY-COUPLING MISMATCH")
    print("="*70)
    
    # Normalize both measures
    merged['capacity_z'] = (merged['nback_accuracy'] - merged['nback_accuracy'].mean()) / merged['nback_accuracy'].std()
    merged['coupling_z'] = (merged['behavioral_complexity'] - merged['behavioral_complexity'].mean()) / merged['behavioral_complexity'].std()
    merged['mismatch'] = merged['capacity_z'] - merged['coupling_z']
    
    print("""
    MISMATCH = Capacity Z-score - Coupling Z-score
    
    Positive mismatch: High capacity, low coupling (UNDER-UTILIZING)
      → Person has cognitive resources but doesn't use the environment fully
    
    Negative mismatch: Low capacity, high coupling (OVER-EXTENDING or COMPENSATING)
      → Person uses environment richly despite limited cognitive resources
      → OR the environment is supporting/compensating for capacity loss
    """)
    
    # Show mismatch distribution
    print("\n--- Mismatch by Diagnosis ---")
    grouped = merged.groupby('diagnosis')['mismatch'].agg(['mean', 'std', 'count'])
    for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
        direction = "under-utilizes" if row['mean'] > 0 else "over-extends/compensates"
        print(f"  {diag:10s}: mismatch={row['mean']:+.2f} → tends to {direction} (n={row['count']:.0f})")
    
    # Notable mismatch cases
    print("\n" + "="*70)
    print("NOTABLE MISMATCH CASES")
    print("="*70)
    
    # High capacity, low coupling (under-utilizers)
    under_utilizers = merged[merged['mismatch'] > 1].sort_values('mismatch', ascending=False)
    
    print("\n--- Under-Utilizers: High Capacity, Low Coupling ---")
    if len(under_utilizers) > 0:
        for _, row in under_utilizers.iterrows():
            print(f"  {row['func_id']} ({row['diagnosis']}): "
                  f"N-back={row['nback_accuracy']:.2f} (z={row['capacity_z']:+.1f}), "
                  f"coupling={row['behavioral_complexity']:.2f} (z={row['coupling_z']:+.1f})")
            print(f"      → This person has good cognitive capacity but uses the home minimally.")
            print(f"      → Why? Physical limitation? Depression? Choice?")
    else:
        print("  No clear under-utilizers found.")
    
    # Low capacity, high coupling (over-extenders or compensated)
    over_extenders = merged[merged['mismatch'] < -1].sort_values('mismatch')
    
    print("\n--- Over-Extenders/Compensators: Low Capacity, High Coupling ---")
    if len(over_extenders) > 0:
        for _, row in over_extenders.iterrows():
            print(f"  {row['func_id']} ({row['diagnosis']}): "
                  f"N-back={row['nback_accuracy']:.2f} (z={row['capacity_z']:+.1f}), "
                  f"coupling={row['behavioral_complexity']:.2f} (z={row['coupling_z']:+.1f})")
            print(f"      → This person has limited cognitive capacity but uses the home richly.")
            print(f"      → Why? Home supports them? Compensatory effort? Different kind of ability?")
    else:
        print("  No clear over-extenders found.")
    
    # The relational interpretation
    print("\n" + "="*70)
    print("WHAT THIS REVEALS ABOUT FIT vs CAPACITY")
    print("="*70)
    
    # Check if capacity predicts coupling
    valid = merged[['nback_accuracy', 'behavioral_complexity']].dropna()
    r, p = stats.pearsonr(valid['nback_accuracy'], valid['behavioral_complexity'])
    
    print(f"""
    CORRELATION between capacity and coupling: r = {r:.3f}, p = {p:.3f}
    
    If r is high: capacity largely determines coupling
      → Internal ability shapes environmental use
      → "Decline" is primarily about the person
    
    If r is low: capacity and coupling are relatively independent
      → Environmental coupling has its own dynamics
      → "Decline" might be about fit, not just capacity
      → Some people maintain rich coupling despite limited capacity
      → Some people under-utilize despite preserved capacity
    
    RELATIONAL INTERPRETATION:
    - The person-environment FIT is not just a reflection of the person's capacity
    - The home itself, and the relationship to it, has independent significance
    - Diagnosis tells us about capacity; it doesn't fully predict coupling
    """)
    
    # Save
    merged.to_csv(OUTPUT_DIR / "capacity_coupling_analysis.csv", index=False)
    print(f"\nResults saved to: {OUTPUT_DIR / 'capacity_coupling_analysis.csv'}")

if __name__ == "__main__":
    main()
