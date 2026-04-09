"""
Transition Patterns as Relational Coupling

How does movement unfold as a sequence of zone transitions?
- Is the sequence predictable (smooth coupling)?
- Or wandering (coupling breakdown)?

This is genuinely relational: not "where is the person" but 
"how does their movement flow between zones?"
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats
from collections import defaultdict, Counter

sys.path.insert(0, "./src")

# Configuration
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results"

def discretize_to_zones(traj_df, grid_size=1.0):
    """Discretize continuous positions into zones."""
    df = traj_df.copy()
    
    # Create zone grid
    df['zone_x'] = (df['x'] / grid_size).astype(int)
    df['zone_y'] = (df['y'] / grid_size).astype(int)
    df['zone'] = df['zone_x'].astype(str) + '_' + df['zone_y'].astype(str)
    
    return df

def extract_transitions(df):
    """Extract sequence of zone transitions."""
    # Only consider transitions when zone changes
    df = df.sort_values('timestamp')
    df['prev_zone'] = df['zone'].shift(1)
    df['zone_changed'] = df['zone'] != df['prev_zone']
    
    # Get only the transitions
    transitions = df[df['zone_changed']].copy()
    transitions['transition'] = transitions['prev_zone'] + ' -> ' + transitions['zone']
    
    return transitions

def compute_transition_metrics(traj_df, sample_days=14):
    """Compute metrics about transition patterns."""
    df = traj_df.copy()
    df['date'] = df['timestamp'].dt.date
    
    # Sample if too much data
    unique_dates = df['date'].unique()
    if len(unique_dates) > sample_days:
        sampled_dates = np.random.choice(unique_dates, sample_days, replace=False)
        df = df[df['date'].isin(sampled_dates)]
    
    # Discretize to zones
    df = discretize_to_zones(df)
    
    metrics = {}
    
    # Number of unique zones visited
    metrics['n_zones'] = df['zone'].nunique()
    
    # Extract transitions
    transitions = extract_transitions(df)
    
    if len(transitions) < 10:
        metrics['insufficient_transitions'] = True
        return metrics
    
    metrics['insufficient_transitions'] = False
    metrics['n_transitions'] = len(transitions)
    
    # Transition counts
    transition_counts = transitions['transition'].value_counts()
    
    # 1. Transition entropy (higher = more unpredictable)
    trans_probs = transition_counts / transition_counts.sum()
    metrics['transition_entropy'] = stats.entropy(trans_probs)
    
    # 2. Transition predictability (how dominated by top transitions?)
    top_5_count = transition_counts.head(5).sum()
    metrics['top_5_transition_fraction'] = top_5_count / transition_counts.sum()
    
    # 3. Self-transitions (returning to same zone)
    # This happens when they briefly leave and return
    zone_sequence = df[df['zone'] != df['zone'].shift(1)]['zone'].tolist()
    if len(zone_sequence) >= 2:
        returns = sum(1 for i in range(len(zone_sequence)-1) if zone_sequence[i] == zone_sequence[i+1])
        metrics['self_return_fraction'] = returns / (len(zone_sequence) - 1)
    
    # 4. Transition regularity: do the same sequences happen at the same times?
    # Look at morning transitions (6-9am)
    df['hour'] = df['timestamp'].dt.hour
    morning_trans = extract_transitions(df[(df['hour'] >= 6) & (df['hour'] < 9)])
    evening_trans = extract_transitions(df[(df['hour'] >= 18) & (df['hour'] < 21)])
    
    if len(morning_trans) > 0:
        morning_counts = morning_trans['transition'].value_counts()
        morning_probs = morning_counts / morning_counts.sum()
        metrics['morning_transition_entropy'] = stats.entropy(morning_probs)
        metrics['morning_top_transition'] = morning_counts.index[0] if len(morning_counts) > 0 else None
        metrics['morning_top_fraction'] = morning_counts.iloc[0] / morning_counts.sum() if len(morning_counts) > 0 else 0
    
    if len(evening_trans) > 0:
        evening_counts = evening_trans['transition'].value_counts()
        evening_probs = evening_counts / evening_counts.sum()
        metrics['evening_transition_entropy'] = stats.entropy(evening_probs)
    
    # 5. Transition chain length: how many zones before returning to start?
    zone_seq = df[df['zone'] != df['zone'].shift(1)]['zone'].tolist()
    if len(zone_seq) >= 3:
        chain_lengths = []
        current_chain = [zone_seq[0]]
        for z in zone_seq[1:]:
            if z == current_chain[0]:
                chain_lengths.append(len(current_chain))
                current_chain = [z]
            else:
                current_chain.append(z)
        
        if len(chain_lengths) > 0:
            metrics['mean_chain_length'] = np.mean(chain_lengths)
            metrics['max_chain_length'] = max(chain_lengths)
            metrics['chain_length_std'] = np.std(chain_lengths)
    
    # 6. Markov predictability: given current zone, how predictable is next zone?
    zone_pairs = list(zip(zone_seq[:-1], zone_seq[1:]))
    from_zone_counts = Counter([p[0] for p in zone_pairs])
    
    conditional_entropies = []
    for from_z in from_zone_counts:
        nexts = [p[1] for p in zone_pairs if p[0] == from_z]
        next_counts = Counter(nexts)
        next_probs = np.array(list(next_counts.values())) / sum(next_counts.values())
        conditional_entropies.append(stats.entropy(next_probs))
    
    if len(conditional_entropies) > 0:
        metrics['mean_conditional_entropy'] = np.mean(conditional_entropies)
        # Lower = more predictable given current zone
    
    return metrics

def main():
    print("="*70)
    print("TRANSITION PATTERNS AS RELATIONAL COUPLING")
    print("How does movement flow between zones?")
    print("="*70)
    
    # Load diagnoses
    diag_df = pd.read_excel(DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx")
    diag_df['func_id'] = diag_df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    diag_df['Diagnosis_clean'] = diag_df['Diagnosis'].replace({'HOA (Header)': 'HOA', 'Neuro': 'Other'})
    
    # Analyze each participant
    print("\n[1] Analyzing transition patterns...")
    
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    results = []
    
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        
        try:
            df = pd.read_parquet(traj_path)
            metrics = compute_transition_metrics(df)
            metrics['func_id'] = func_id
            
            # Get diagnosis
            diag = diag_df[diag_df['func_id'] == func_id]['Diagnosis_clean'].values
            metrics['diagnosis'] = diag[0] if len(diag) > 0 else 'Unknown'
            
            if not metrics.get('insufficient_transitions', True):
                results.append(metrics)
                print(f"  {func_id} ({metrics['diagnosis']}): "
                      f"entropy={metrics['transition_entropy']:.2f}, "
                      f"predictability={metrics['top_5_transition_fraction']:.2f}")
        except Exception as e:
            print(f"  {func_id}: ERROR - {e}")
    
    results_df = pd.DataFrame(results)
    
    # Analysis by diagnosis
    print("\n" + "="*70)
    print("TRANSITION PATTERNS BY DIAGNOSIS")
    print("="*70)
    
    # Key metrics
    key_metrics = [
        ('transition_entropy', 'Transition Entropy (higher = less predictable)'),
        ('top_5_transition_fraction', 'Top-5 Transition Dominance (higher = more routine)'),
        ('mean_conditional_entropy', 'Conditional Entropy (higher = less predictable given current zone)'),
        ('mean_chain_length', 'Mean Chain Length (zones before returning)')
    ]
    
    for metric, description in key_metrics:
        if metric not in results_df.columns:
            continue
        
        print(f"\n--- {description} ---")
        grouped = results_df.groupby('diagnosis')[metric].agg(['mean', 'std', 'count'])
        
        for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
            print(f"  {diag:10s}: mean={row['mean']:.3f} ± {row['std']:.3f} (n={row['count']:.0f})")
        
        # Statistical comparison
        dementia = results_df[results_df['diagnosis'] == 'Dementia'][metric].dropna()
        hoa = results_df[results_df['diagnosis'] == 'HOA'][metric].dropna()
        
        if len(dementia) >= 3 and len(hoa) >= 3:
            t, p = stats.mannwhitneyu(dementia, hoa)
            direction = "higher" if dementia.mean() > hoa.mean() else "lower"
            print(f"  → Dementia is {direction} than HOA: U={t:.1f}, p={p:.3f}")
    
    # Morning routine analysis
    print("\n" + "="*70)
    print("MORNING ROUTINE PREDICTABILITY")
    print("="*70)
    
    if 'morning_transition_entropy' in results_df.columns:
        print("\n--- Morning Transition Entropy (6-9am) ---")
        print("(Lower = more predictable morning routine)")
        
        grouped = results_df.groupby('diagnosis')['morning_transition_entropy'].agg(['mean', 'std', 'count'])
        for diag, row in grouped.sort_values('mean').iterrows():
            print(f"  {diag:10s}: mean={row['mean']:.3f} ± {row['std']:.3f} (n={row['count']:.0f})")
    
    # Chain length analysis
    print("\n" + "="*70)
    print("JOURNEY COMPLEXITY")
    print("="*70)
    
    if 'mean_chain_length' in results_df.columns:
        print("\n--- Mean Chain Length ---")
        print("(How many zones visited before returning to start?)")
        print("(Higher = longer journeys / more exploration)")
        
        grouped = results_df.groupby('diagnosis')['mean_chain_length'].agg(['mean', 'std', 'count'])
        for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
            print(f"  {diag:10s}: mean={row['mean']:.2f} ± {row['std']:.2f} (n={row['count']:.0f})")
    
    # Individual cases
    print("\n" + "="*70)
    print("NOTABLE CASES")
    print("="*70)
    
    # Most unpredictable
    if 'transition_entropy' in results_df.columns:
        high_entropy = results_df.nlargest(3, 'transition_entropy')
        print("\n--- Most Unpredictable Transitions ---")
        for _, row in high_entropy.iterrows():
            print(f"  {row['func_id']} ({row['diagnosis']}): entropy={row['transition_entropy']:.2f}")
    
    # Most routine
    if 'top_5_transition_fraction' in results_df.columns:
        high_routine = results_df.nlargest(3, 'top_5_transition_fraction')
        print("\n--- Most Routine Transitions ---")
        for _, row in high_routine.iterrows():
            print(f"  {row['func_id']} ({row['diagnosis']}): top-5 fraction={row['top_5_transition_fraction']:.2f}")
    
    # Summary
    print("\n" + "="*70)
    print("WHAT TRANSITION PATTERNS REVEAL")
    print("="*70)
    
    if 'transition_entropy' in results_df.columns:
        dem_entropy = results_df[results_df['diagnosis'] == 'Dementia']['transition_entropy'].mean()
        hoa_entropy = results_df[results_df['diagnosis'] == 'HOA']['transition_entropy'].mean()
        scd_entropy = results_df[results_df['diagnosis'] == 'SCD']['transition_entropy'].mean()
        
        print(f"""
    TRANSITION ENTROPY (unpredictability):
      - Dementia: {dem_entropy:.2f}
      - HOA: {hoa_entropy:.2f}
      - SCD: {scd_entropy:.2f}
    
    INTERPRETATION:
    - Higher entropy = less predictable movement between zones
    - Lower entropy = more routine, more predictable coupling
    
    RELATIONAL MEANING:
    - Predictable transitions suggest intact person-environment coupling
    - The person "knows" how to flow through the home
    - Unpredictable transitions suggest coupling breakdown
    - The sequence has lost its structure
    
    This is genuinely relational:
    Not "where is the person" but "how does their movement relate to the 
    spatial structure of the home?"
    """)
    
    # Save
    results_df.to_csv(OUTPUT_DIR / "transition_patterns.csv", index=False)
    print(f"\nResults saved to: {OUTPUT_DIR / 'transition_patterns.csv'}")

if __name__ == "__main__":
    main()
