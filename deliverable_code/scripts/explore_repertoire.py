"""
Repertoire of Days: How Many Kinds of Days Does a Person Have?

Old assumption: There is one routine. Loss of it = decline.
New hypothesis: A healthy life has a REPERTOIRE of days. 
               A declining life collapses into a Repertoire of One.

We will:
1. Create a "day signature" for each day (hour→zone pattern)
2. Cluster days into distinct types
3. Count the repertoire size
4. Compare by diagnosis
5. Check if repertoire shrinks longitudinally
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from collections import defaultdict, Counter

sys.path.insert(0, "./src")

DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results"

def create_day_signature(day_df, n_hours=24):
    """
    Create a signature for a single day.
    Signature = for each hour, what zone they're in most often.
    Returns a vector of length n_hours.
    """
    day_df = day_df.copy()
    day_df['hour'] = day_df['timestamp'].dt.hour
    
    # Discretize to zones
    grid_size = 1.0
    day_df['zone'] = (day_df['x'] / grid_size).astype(int).astype(str) + '_' + \
                     (day_df['y'] / grid_size).astype(int).astype(str)
    
    # For each hour, get the dominant zone
    signature = []
    for hour in range(n_hours):
        hour_df = day_df[day_df['hour'] == hour]
        if len(hour_df) > 0:
            # Use zone hash for numerical representation
            dominant_zone = hour_df['zone'].mode()
            if len(dominant_zone) > 0:
                signature.append(hash(dominant_zone.iloc[0]) % 1000)  # Numerical zone ID
            else:
                signature.append(-1)  # No data
        else:
            signature.append(-1)  # No data for this hour
    
    return np.array(signature)

def day_similarity(sig1, sig2):
    """
    Compute similarity between two day signatures.
    Returns fraction of hours with matching zones.
    """
    # Only compare hours where both have data
    valid_mask = (sig1 >= 0) & (sig2 >= 0)
    if valid_mask.sum() < 6:  # Need at least 6 hours overlap
        return 0.0
    
    matches = (sig1[valid_mask] == sig2[valid_mask]).sum()
    return matches / valid_mask.sum()

def cluster_days(day_signatures, threshold=0.6):
    """
    Cluster days based on their signatures.
    Returns cluster assignments.
    """
    n_days = len(day_signatures)
    if n_days < 3:
        return np.arange(n_days), n_days  # Each day is its own cluster
    
    # Create distance matrix
    dist_matrix = np.zeros((n_days, n_days))
    for i in range(n_days):
        for j in range(i+1, n_days):
            similarity = day_similarity(day_signatures[i], day_signatures[j])
            distance = 1 - similarity
            dist_matrix[i, j] = distance
            dist_matrix[j, i] = distance
    
    # Hierarchical clustering
    condensed_dist = squareform(dist_matrix)
    if len(condensed_dist) > 0:
        linkage_matrix = linkage(condensed_dist, method='average')
        clusters = fcluster(linkage_matrix, t=threshold, criterion='distance')
    else:
        clusters = np.ones(n_days, dtype=int)
    
    n_clusters = len(np.unique(clusters))
    return clusters, n_clusters

def analyze_repertoire(traj_df, max_days=60):
    """Analyze the repertoire of days for a participant."""
    df = traj_df.copy()
    df['date'] = df['timestamp'].dt.date
    
    unique_dates = sorted(df['date'].unique())
    if len(unique_dates) < 5:
        return {'insufficient_days': True}
    
    # Limit to max_days for computational efficiency
    if len(unique_dates) > max_days:
        unique_dates = unique_dates[:max_days]
    
    # Create signature for each day
    day_signatures = []
    valid_dates = []
    for date in unique_dates:
        day_df = df[df['date'] == date]
        if len(day_df) > 100:  # Need enough data points
            sig = create_day_signature(day_df)
            if (sig >= 0).sum() >= 12:  # At least 12 hours with data
                day_signatures.append(sig)
                valid_dates.append(date)
    
    if len(day_signatures) < 5:
        return {'insufficient_days': True}
    
    metrics = {'insufficient_days': False}
    metrics['n_days_analyzed'] = len(day_signatures)
    
    # Cluster days
    clusters, n_clusters = cluster_days(day_signatures)
    metrics['n_day_types'] = n_clusters
    
    # Repertoire diversity (entropy of cluster distribution)
    cluster_counts = Counter(clusters)
    cluster_probs = np.array(list(cluster_counts.values())) / len(clusters)
    metrics['repertoire_entropy'] = stats.entropy(cluster_probs)
    
    # Dominant day-type fraction (how much of life is ONE type?)
    max_cluster_frac = max(cluster_counts.values()) / len(clusters)
    metrics['dominant_day_fraction'] = max_cluster_frac
    
    # Day-to-day variability
    day_to_day_similarity = []
    for i in range(len(day_signatures) - 1):
        sim = day_similarity(day_signatures[i], day_signatures[i+1])
        day_to_day_similarity.append(sim)
    
    if len(day_to_day_similarity) > 0:
        metrics['mean_consecutive_similarity'] = np.mean(day_to_day_similarity)
        metrics['std_consecutive_similarity'] = np.std(day_to_day_similarity)
    
    return metrics

def analyze_repertoire_longitudinal(traj_df, window_days=30):
    """
    Check if repertoire shrinks over time.
    Split observation into early and late windows.
    """
    df = traj_df.copy()
    df['date'] = df['timestamp'].dt.date
    
    unique_dates = sorted(df['date'].unique())
    if len(unique_dates) < window_days * 2:
        return None
    
    # Early window
    early_dates = unique_dates[:window_days]
    early_df = df[df['date'].isin(early_dates)]
    early_metrics = analyze_repertoire(early_df, max_days=window_days)
    
    # Late window
    late_dates = unique_dates[-window_days:]
    late_df = df[df['date'].isin(late_dates)]
    late_metrics = analyze_repertoire(late_df, max_days=window_days)
    
    if early_metrics.get('insufficient_days') or late_metrics.get('insufficient_days'):
        return None
    
    return {
        'early_n_types': early_metrics.get('n_day_types', np.nan),
        'late_n_types': late_metrics.get('n_day_types', np.nan),
        'early_entropy': early_metrics.get('repertoire_entropy', np.nan),
        'late_entropy': late_metrics.get('repertoire_entropy', np.nan),
        'repertoire_change': late_metrics.get('n_day_types', 0) - early_metrics.get('n_day_types', 0)
    }

def main():
    print("="*70)
    print("REPERTOIRE OF DAYS: How Many Kinds of Days?")
    print("="*70)
    
    print("""
    HYPOTHESIS:
    - Healthy life = Repertoire of many day-types (flexibility)
    - Declining life = Repertoire of One (every day the same)
    
    We will cluster days by pattern and count distinct types.
    """)
    
    # Load diagnoses
    diag_df = pd.read_excel(DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx")
    diag_df['func_id'] = diag_df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    diag_df['Diagnosis_clean'] = diag_df['Diagnosis'].replace({'HOA (Header)': 'HOA', 'Neuro': 'Other'})
    
    # Analyze each participant
    print("\n[1] Analyzing repertoire of days...")
    
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    results = []
    long_results = []
    
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        
        try:
            df = pd.read_parquet(traj_path)
            metrics = analyze_repertoire(df)
            metrics['func_id'] = func_id
            
            diag = diag_df[diag_df['func_id'] == func_id]['Diagnosis_clean'].values
            metrics['diagnosis'] = diag[0] if len(diag) > 0 else 'Unknown'
            
            if not metrics.get('insufficient_days', True):
                results.append(metrics)
                print(f"  {func_id} ({metrics['diagnosis']}): "
                      f"{metrics['n_day_types']} day-types, "
                      f"dominant={metrics['dominant_day_fraction']:.0%}")
                
                # Longitudinal analysis
                long_metrics = analyze_repertoire_longitudinal(df)
                if long_metrics:
                    long_metrics['func_id'] = func_id
                    long_metrics['diagnosis'] = metrics['diagnosis']
                    long_results.append(long_metrics)
        except Exception as e:
            print(f"  {func_id}: ERROR - {e}")
    
    results_df = pd.DataFrame(results)
    
    # Analysis by diagnosis
    print("\n" + "="*70)
    print("REPERTOIRE BY DIAGNOSIS")
    print("="*70)
    
    print("\n--- Number of Day-Types ---")
    print("(Higher = more varied life, more kinds of days)")
    grouped = results_df.groupby('diagnosis')['n_day_types'].agg(['mean', 'std', 'count'])
    for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
        print(f"  {diag:10s}: {row['mean']:.1f} ± {row['std']:.1f} day-types (n={row['count']:.0f})")
    
    # Statistical comparison
    dementia = results_df[results_df['diagnosis'] == 'Dementia']['n_day_types'].dropna()
    hoa = results_df[results_df['diagnosis'] == 'HOA']['n_day_types'].dropna()
    scd = results_df[results_df['diagnosis'] == 'SCD']['n_day_types'].dropna()
    mci = results_df[results_df['diagnosis'] == 'MCI']['n_day_types'].dropna()
    
    if len(dementia) >= 2 and len(hoa) >= 2:
        u, p = stats.mannwhitneyu(dementia, hoa)
        diff = dementia.mean() - hoa.mean()
        print(f"\n  Dementia vs HOA: diff={diff:+.1f} day-types, p={p:.3f}")
    
    print("\n--- Dominant Day Fraction ---")
    print("(Higher = more of life is ONE type, closer to Repertoire of One)")
    grouped = results_df.groupby('diagnosis')['dominant_day_fraction'].agg(['mean', 'std', 'count'])
    for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
        print(f"  {diag:10s}: {row['mean']:.0%} ± {row['std']:.0%} (n={row['count']:.0f})")
    
    print("\n--- Repertoire Entropy ---")
    print("(Higher = more evenly distributed across day-types)")
    if 'repertoire_entropy' in results_df.columns:
        grouped = results_df.groupby('diagnosis')['repertoire_entropy'].agg(['mean', 'std', 'count'])
        for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
            print(f"  {diag:10s}: {row['mean']:.2f} ± {row['std']:.2f} (n={row['count']:.0f})")
    
    # Longitudinal analysis
    if len(long_results) > 0:
        print("\n" + "="*70)
        print("LONGITUDINAL: Does Repertoire Shrink Over Time?")
        print("="*70)
        
        long_df = pd.DataFrame(long_results)
        
        print("\n--- Repertoire Change (Late - Early) ---")
        print("(Negative = repertoire shrinking over time)")
        grouped = long_df.groupby('diagnosis')['repertoire_change'].agg(['mean', 'std', 'count'])
        for diag, row in grouped.sort_values('mean').iterrows():
            direction = "shrinking" if row['mean'] < 0 else "expanding"
            print(f"  {diag:10s}: {row['mean']:+.1f} ({direction}) (n={row['count']:.0f})")
        
        # Individual trajectories
        print("\n--- Individual Longitudinal Changes ---")
        for _, row in long_df.iterrows():
            change_dir = "↓" if row['repertoire_change'] < 0 else "↑" if row['repertoire_change'] > 0 else "="
            print(f"  {row['func_id']} ({row['diagnosis']}): "
                  f"{row['early_n_types']:.0f} → {row['late_n_types']:.0f} {change_dir}")
    
    # Summary
    print("\n" + "="*70)
    print("WHAT THE REPERTOIRE REVEALS")
    print("="*70)
    
    print("""
    THE REPERTOIRE HYPOTHESIS:
    
    A healthy life has MANY kinds of days:
    - Workdays
    - Rest days  
    - Social days
    - Adventure days
    
    A declining life collapses into SAMENESS:
    - Every day is Tuesday
    - The clock says different, but the pattern is identical
    
    RELATIONAL MEANING:
    - Repertoire size = behavioral flexibility
    - Low repertoire = rigidity, collapse, loss of adaptiveness
    - The person-environment coupling has lost its variety
    
    INTERVENTION IMPLICATION:
    - Don't just "maintain the routine"
    - MULTIPLY the routines
    - Introduce different kinds of days
    """)
    
    # Save
    results_df.to_csv(OUTPUT_DIR / "repertoire_analysis.csv", index=False)
    if len(long_results) > 0:
        long_df.to_csv(OUTPUT_DIR / "repertoire_longitudinal.csv", index=False)
    
    print(f"\nResults saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
