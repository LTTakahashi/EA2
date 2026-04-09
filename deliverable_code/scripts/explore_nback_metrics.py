#!/usr/bin/env python3
"""
CRITICAL TEST: Does day-similarity vs N-back correlation hold with Total Correct?

Dr. Schmitter-Edgecombe raised: "accuracy is not a measure of cognitive capacity, 
you need to use the total correct score"

This script:
1. Computes day-similarity (same method as paper)
2. Correlates with BOTH accuracy and total correct
3. Answers: Does r = -0.43 survive the metric change?
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import sys

# Paths
DATA_DIR = Path("data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"


def load_nback_data():
    """Load N-back data with BOTH accuracy and total correct."""
    path = DATA_DIR / "n-back_cognitive_scores" / "func_shape_tests_20251117.xlsx"
    if not path.exists():
        print(f"N-back file not found: {path}")
        return None
    
    df = pd.read_excel(path)
    df['func_id'] = df['Device'].apply(lambda x: x.split('-')[0] if isinstance(x, str) else x)
    df['Score'] = pd.to_numeric(df['Score'], errors='coerce')
    df['Number Attempted'] = pd.to_numeric(df['Number Attempted'], errors='coerce')
    
    valid = df[df['Number Attempted'] > 0].copy()
    valid['accuracy'] = valid['Score'] / valid['Number Attempted']
    
    agg = valid.groupby('func_id').agg({
        'accuracy': 'mean',
        'Score': 'sum',
        'Number Attempted': 'sum',
        'All Mean Reaction': 'mean'
    }).reset_index()
    
    agg = agg.rename(columns={
        'accuracy': 'nback_accuracy_mean',
        'Score': 'total_correct',
        'Number Attempted': 'total_attempted',
        'All Mean Reaction': 'nback_rt_mean'
    })
    
    return agg


def compute_day_similarity(traj_df, max_days=30):
    """Compute mean pairwise day-similarity (same as paper)."""
    df = traj_df.copy()
    df['date'] = df['timestamp'].dt.date
    df['hour'] = df['timestamp'].dt.hour
    
    grid_size = 1.0
    df['zone'] = (df['x'] / grid_size).astype(int).astype(str) + '_' + \
                 (df['y'] / grid_size).astype(int).astype(str)
    
    unique_dates = sorted(df['date'].unique())[:max_days]
    if len(unique_dates) < 5:
        return np.nan
    
    profiles = []
    for date in unique_dates:
        day_df = df[df['date'] == date]
        if len(day_df) < 50:
            continue
        profile = {}
        for hour in range(24):
            hour_df = day_df[day_df['hour'] == hour]
            if len(hour_df) > 0:
                mode = hour_df['zone'].mode()
                profile[hour] = mode.iloc[0] if len(mode) > 0 else None
        if len(profile) >= 12:
            profiles.append(profile)
    
    if len(profiles) < 5:
        return np.nan
    
    similarities = []
    for i in range(len(profiles)):
        for j in range(i+1, len(profiles)):
            common = set(profiles[i].keys()) & set(profiles[j].keys())
            if len(common) >= 6:
                matches = sum(1 for h in common if profiles[i][h] == profiles[j][h])
                similarities.append(matches / len(common))
    
    return np.mean(similarities) if similarities else np.nan


def main():
    print("=" * 70)
    print("CRITICAL TEST: Day-Similarity Correlation with Accuracy vs Total Correct")
    print("=" * 70)
    
    # Load N-back data
    nback_df = load_nback_data()
    if nback_df is None:
        return
    
    print(f"\nN-back data loaded: {len(nback_df)} participants")
    print("\nN-back metrics available:")
    print(nback_df[['func_id', 'nback_accuracy_mean', 'total_correct', 'total_attempted']].head(10))
    
    # Compute day-similarity for all participants
    print("\n" + "-" * 70)
    print("Computing day-similarity for all participants...")
    print("-" * 70)
    
    results = []
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        try:
            df = pd.read_parquet(traj_path)
            day_sim = compute_day_similarity(df)
            
            nback_row = nback_df[nback_df['func_id'] == func_id]
            if len(nback_row) > 0 and not np.isnan(day_sim):
                results.append({
                    'func_id': func_id,
                    'day_similarity': day_sim,
                    'nback_accuracy': nback_row['nback_accuracy_mean'].values[0],
                    'total_correct': nback_row['total_correct'].values[0],
                    'total_attempted': nback_row['total_attempted'].values[0]
                })
                print(f"  {func_id}: day_sim={day_sim:.3f}, acc={nback_row['nback_accuracy_mean'].values[0]:.3f}, total_correct={nback_row['total_correct'].values[0]:.0f}")
        except Exception as e:
            print(f"  {func_id}: ERROR - {e}")
            continue
    
    results_df = pd.DataFrame(results)
    print(f"\nTotal participants with both metrics: {len(results_df)}")
    
    # THE CRITICAL COMPARISON
    print("\n" + "=" * 70)
    print("THE CRITICAL COMPARISON")
    print("=" * 70)
    
    # Correlation with Accuracy (what we reported)
    r_acc, p_acc = stats.pearsonr(results_df['nback_accuracy'], results_df['day_similarity'])
    print(f"\nDay-Similarity vs N-back ACCURACY (what we reported):")
    print(f"  r = {r_acc:.3f}, p = {p_acc:.4f}")
    print(f"  {'*** SIGNIFICANT ***' if p_acc < 0.05 else 'not significant'}")
    
    # Correlation with Total Correct (what's recommended)
    r_total, p_total = stats.pearsonr(results_df['total_correct'], results_df['day_similarity'])
    print(f"\nDay-Similarity vs N-back TOTAL CORRECT (recommended):")
    print(f"  r = {r_total:.3f}, p = {p_total:.4f}")
    print(f"  {'*** SIGNIFICANT ***' if p_total < 0.05 else 'not significant'}")
    
    # How correlated are accuracy and total correct?
    r_metrics, p_metrics = stats.pearsonr(results_df['nback_accuracy'], results_df['total_correct'])
    print(f"\nAccuracy vs Total Correct (are they measuring the same thing?):")
    print(f"  r = {r_metrics:.3f}, p = {p_metrics:.4f}")
    
    # Insight about what total correct captures
    print("\n" + "-" * 70)
    print("INTERPRETATION")
    print("-" * 70)
    
    if abs(r_acc - r_total) < 0.1:
        print("\n✓ Results are ROBUST to metric choice")
        print(f"  Accuracy: r = {r_acc:.3f}")
        print(f"  Total Correct: r = {r_total:.3f}")
        print("  The finding holds regardless of which metric is used.")
    else:
        print("\n⚠ Results DIFFER between metrics")
        print(f"  Accuracy: r = {r_acc:.3f}")
        print(f"  Total Correct: r = {r_total:.3f}")
        print(f"  Difference: {abs(r_acc - r_total):.3f}")
        
        if abs(r_total) > abs(r_acc):
            print("  Total Correct shows STRONGER relationship")
        elif abs(r_total) < abs(r_acc):
            print("  Accuracy shows STRONGER relationship (but Total Correct recommended)")
    
    # Additional: normalized total correct (per session)
    results_df['total_correct_normalized'] = results_df['total_correct'] / results_df['total_attempted']
    r_norm, p_norm = stats.pearsonr(results_df['total_correct_normalized'], results_df['day_similarity'])
    print(f"\nBonus: Day-Similarity vs Normalized Total Correct (= Accuracy):")
    print(f"  r = {r_norm:.3f}, p = {p_norm:.4f}")
    print("  (This should match accuracy since it's the same computation)")
    
    # Save results
    results_df.to_csv('data/validation_results/day_similarity_nback_comparison.csv', index=False)
    print(f"\nResults saved to: data/validation_results/day_similarity_nback_comparison.csv")


if __name__ == "__main__":
    main()
