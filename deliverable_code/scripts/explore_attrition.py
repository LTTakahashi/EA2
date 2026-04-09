"""
Study Attrition as Signal: Observation Duration vs Cognitive Status

Who stays in the study? Who leaves early?
Is participation duration itself informative about cognitive state?

This treats "missing data" not as a methodological problem 
but as a potential window into the phenomenon.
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

def main():
    print("="*70)
    print("STUDY ATTRITION AS SIGNAL")
    print("Observation Duration vs Cognitive Status")
    print("="*70)
    
    # Load trajectories and compute observation windows
    print("\n[1] Computing observation windows...")
    
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    
    windows = []
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        df = pd.read_parquet(traj_path)
        
        start = df['timestamp'].min()
        end = df['timestamp'].max()
        duration_hours = (end - start).total_seconds() / 3600
        duration_days = duration_hours / 24
        n_points = len(df)
        
        windows.append({
            'func_id': func_id,
            'start_date': start.date(),
            'end_date': end.date(),
            'duration_hours': duration_hours,
            'duration_days': duration_days,
            'n_points': n_points,
            'points_per_day': n_points / duration_days if duration_days > 0 else 0
        })
    
    windows_df = pd.DataFrame(windows)
    
    # Load diagnoses
    print("\n[2] Loading diagnoses...")
    diag_df = pd.read_excel(DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx")
    diag_df['func_id'] = diag_df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    
    # Merge
    merged = pd.merge(windows_df, diag_df[['func_id', 'Diagnosis']], on='func_id', how='left')
    
    print(f"\nTotal participants: {len(merged)}")
    print(f"With diagnosis: {merged['Diagnosis'].notna().sum()}")
    
    # Overview
    print("\n" + "="*70)
    print("OBSERVATION DURATION OVERVIEW")
    print("="*70)
    
    print("\n--- Duration Distribution ---")
    print(f"Minimum: {merged['duration_days'].min():.1f} days")
    print(f"Maximum: {merged['duration_days'].max():.1f} days")
    print(f"Median: {merged['duration_days'].median():.1f} days")
    print(f"Mean: {merged['duration_days'].mean():.1f} days")
    
    # Categorize by duration
    merged['duration_category'] = pd.cut(
        merged['duration_days'],
        bins=[0, 7, 30, 180, 1000],
        labels=['<1 week', '1 week-1 month', '1-6 months', '>6 months']
    )
    
    print("\n--- Duration Categories ---")
    for cat in ['<1 week', '1 week-1 month', '1-6 months', '>6 months']:
        count = (merged['duration_category'] == cat).sum()
        pct = count / len(merged) * 100
        bar = "█" * int(pct / 2)
        print(f"  {cat:15s}: {count:2d} ({pct:.1f}%) {bar}")
    
    # By diagnosis
    print("\n" + "="*70)
    print("DURATION BY COGNITIVE STATUS")
    print("="*70)
    
    # Clean up diagnosis categories
    merged['Diagnosis_clean'] = merged['Diagnosis'].replace({
        'HOA (Header)': 'HOA',
        'Neuro': 'Other'
    })
    
    grouped = merged.groupby('Diagnosis_clean')['duration_days'].agg(['mean', 'std', 'median', 'min', 'max', 'count'])
    
    print("\n--- Mean Observation Duration by Diagnosis ---")
    for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
        print(f"  {diag:10s}: mean={row['mean']:6.1f} days, median={row['median']:6.1f}, range=[{row['min']:.0f}-{row['max']:.0f}] (n={row['count']:.0f})")
    
    # Statistical comparison
    print("\n--- Statistical Comparisons ---")
    
    hoa = merged[merged['Diagnosis_clean'] == 'HOA']['duration_days']
    mci = merged[merged['Diagnosis_clean'] == 'MCI']['duration_days']
    scd = merged[merged['Diagnosis_clean'] == 'SCD']['duration_days']
    dementia = merged[merged['Diagnosis_clean'] == 'Dementia']['duration_days']
    
    if len(hoa) >= 3 and len(mci) >= 3:
        t, p = stats.mannwhitneyu(hoa, mci)
        print(f"HOA vs MCI: U={t:.1f}, p={p:.3f}")
    
    if len(hoa) >= 3 and len(scd) >= 3:
        t, p = stats.mannwhitneyu(hoa, scd)
        print(f"HOA vs SCD: U={t:.1f}, p={p:.3f}")
    
    if len(hoa) >= 3 and len(dementia) >= 3:
        t, p = stats.mannwhitneyu(hoa, dementia)
        print(f"HOA vs Dementia: U={t:.1f}, p={p:.3f}")
    
    # Kruskal-Wallis across all groups
    groups = [g['duration_days'].values for _, g in merged.groupby('Diagnosis_clean') if len(g) >= 3]
    if len(groups) >= 2:
        h, p = stats.kruskal(*groups)
        print(f"\nKruskal-Wallis (all groups): H={h:.2f}, p={p:.3f}")
    
    # Individual cases: who had short observations?
    print("\n" + "="*70)
    print("SHORT OBSERVATION CASES")
    print("="*70)
    
    short = merged[merged['duration_days'] < 14].sort_values('duration_days')
    
    print("\nParticipants with <2 weeks observation:")
    for _, row in short.iterrows():
        print(f"  {row['func_id']}: {row['duration_days']:.1f} days, diagnosis={row['Diagnosis']}, "
              f"{row['n_points']:,} points")
    
    # Diagnosis distribution among short-term participants
    if len(short) > 0:
        print("\nDiagnosis breakdown for short observations:")
        short_diag = short['Diagnosis_clean'].value_counts()
        for diag, count in short_diag.items():
            overall_count = (merged['Diagnosis_clean'] == diag).sum()
            pct_of_diag = count / overall_count * 100 if overall_count > 0 else 0
            print(f"  {diag}: {count}/{overall_count} ({pct_of_diag:.0f}% of all {diag})")
    
    # Long observation cases
    print("\n" + "="*70)
    print("LONG OBSERVATION CASES")
    print("="*70)
    
    long = merged[merged['duration_days'] > 365].sort_values('duration_days', ascending=False)
    
    print("\nParticipants with >1 year observation:")
    for _, row in long.iterrows():
        print(f"  {row['func_id']}: {row['duration_days']:.1f} days ({row['duration_days']/30:.1f} months), "
              f"diagnosis={row['Diagnosis']}, {row['n_points']:,} points")
    
    if len(long) > 0:
        print("\nDiagnosis breakdown for long observations:")
        long_diag = long['Diagnosis_clean'].value_counts()
        for diag, count in long_diag.items():
            overall_count = (merged['Diagnosis_clean'] == diag).sum()
            pct_of_diag = count / overall_count * 100 if overall_count > 0 else 0
            print(f"  {diag}: {count}/{overall_count} ({pct_of_diag:.0f}% of all {diag})")
    
    # Points per day: engagement intensity
    print("\n" + "="*70)
    print("ENGAGEMENT INTENSITY: Points per Day")
    print("="*70)
    
    print("\n--- Points/Day by Diagnosis ---")
    ppd_grouped = merged.groupby('Diagnosis_clean')['points_per_day'].agg(['mean', 'median', 'count'])
    for diag, row in ppd_grouped.sort_values('mean', ascending=False).iterrows():
        print(f"  {diag:10s}: mean={row['mean']:6.0f} pts/day, median={row['median']:6.0f} (n={row['count']:.0f})")
    
    # Key findings
    print("\n" + "="*70)
    print("KEY FINDINGS")
    print("="*70)
    
    # Calculate actual values for findings
    hoa_mean = merged[merged['Diagnosis_clean'] == 'HOA']['duration_days'].mean()
    scd_mean = merged[merged['Diagnosis_clean'] == 'SCD']['duration_days'].mean()
    mci_mean = merged[merged['Diagnosis_clean'] == 'MCI']['duration_days'].mean()
    dementia_mean = merged[merged['Diagnosis_clean'] == 'Dementia']['duration_days'].mean()
    
    print(f"""
    1. DURATION VARIES DRAMATICALLY
       - Range: {merged['duration_days'].min():.0f} to {merged['duration_days'].max():.0f} days
       - Some participants: <1 week
       - Others: >1 year
    
    2. DURATION BY DIAGNOSIS (mean days)
       - HOA (Healthy): {hoa_mean:.0f} days
       - SCD (Subjective): {scd_mean:.0f} days
       - MCI: {mci_mean:.0f} days
       - Dementia: {dementia_mean:.0f} days
    
    3. IS THERE A PATTERN?
       - Do certain diagnoses drop out earlier?
       - The data can show us, but sample sizes are small.
    
    4. WHAT ATTRITION MIGHT MEAN
       - Short observation: forgot, overwhelmed, withdrew, moved, died?
       - Long observation: stable, engaged, institutional setting?
       - The absence of data is itself informative.
    """)
    
    # Save results
    merged.to_csv(OUTPUT_DIR / "observation_duration_analysis.csv", index=False)
    print(f"\nResults saved to: {OUTPUT_DIR / 'observation_duration_analysis.csv'}")
    print(f"\nAnalysis complete: {datetime.now()}")

if __name__ == "__main__":
    main()
