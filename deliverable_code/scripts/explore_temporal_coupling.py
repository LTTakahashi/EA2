"""
Gap 3: Temporal Coupling

Does the person's behavior couple with temporal structure?
- Do they go to the kitchen at consistent times?
- Is their night pattern repeatable?
- Does the time-location relationship stay stable over months?

If temporal coupling is stable → preserved structure
If temporal coupling is unstable → structure breaking down
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats
from collections import defaultdict

sys.path.insert(0, "./src")

DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results"

def compute_temporal_coupling(traj_df):
    """Measure how consistently behavior couples with time of day."""
    df = traj_df.copy()
    df['hour'] = df['timestamp'].dt.hour
    df['date'] = df['timestamp'].dt.date
    df['week'] = df['timestamp'].dt.isocalendar().week
    
    # Discretize to zones
    grid_size = 1.0
    df['zone'] = (df['x'] / grid_size).astype(int).astype(str) + '_' + \
                 (df['y'] / grid_size).astype(int).astype(str)
    
    metrics = {}
    
    # 1. Hour-Location consistency: For each hour, how consistent is the primary zone?
    hour_zone_consistency = []
    for hour in range(24):
        hour_df = df[df['hour'] == hour]
        if len(hour_df) < 10:
            continue
        
        zone_counts = hour_df['zone'].value_counts()
        # What fraction of time at this hour is spent in the top zone?
        top_zone_fraction = zone_counts.iloc[0] / zone_counts.sum() if len(zone_counts) > 0 else 0
        hour_zone_consistency.append(top_zone_fraction)
    
    if len(hour_zone_consistency) > 0:
        metrics['hour_zone_consistency_mean'] = np.mean(hour_zone_consistency)
        metrics['hour_zone_consistency_std'] = np.std(hour_zone_consistency)
    
    # 2. Day-to-day pattern stability
    # For each day, compute the hour→zone pattern, then compare across days
    days = df['date'].unique()
    if len(days) >= 3:
        daily_patterns = []
        for day in days[:30]:  # Limit to first 30 days
            day_df = df[df['date'] == day]
            # Create hour→most_common_zone mapping
            pattern = {}
            for hour in range(24):
                hour_df = day_df[day_df['hour'] == hour]
                if len(hour_df) > 0:
                    pattern[hour] = hour_df['zone'].mode().iloc[0] if len(hour_df['zone'].mode()) > 0 else None
            daily_patterns.append(pattern)
        
        # Compare patterns: how often do same hours have same zones across days?
        consistency_scores = []
        for i in range(len(daily_patterns)):
            for j in range(i+1, len(daily_patterns)):
                common_hours = set(daily_patterns[i].keys()) & set(daily_patterns[j].keys())
                if len(common_hours) > 0:
                    matches = sum(1 for h in common_hours 
                                  if daily_patterns[i][h] == daily_patterns[j][h])
                    consistency_scores.append(matches / len(common_hours))
        
        if len(consistency_scores) > 0:
            metrics['day_to_day_consistency'] = np.mean(consistency_scores)
    
    # 3. Week-to-week stability (for long observations)
    weeks = sorted(df['week'].unique())
    if len(weeks) >= 4:
        weekly_patterns = []
        for week in weeks[:12]:  # First 12 weeks
            week_df = df[df['week'] == week]
            pattern = {}
            for hour in range(24):
                hour_df = week_df[week_df['hour'] == hour]
                if len(hour_df) > 0:
                    mode = hour_df['zone'].mode()
                    pattern[hour] = mode.iloc[0] if len(mode) > 0 else None
            weekly_patterns.append(pattern)
        
        # Week-to-week consistency
        consistency_scores = []
        for i in range(len(weekly_patterns)):
            for j in range(i+1, len(weekly_patterns)):
                common_hours = set(weekly_patterns[i].keys()) & set(weekly_patterns[j].keys())
                if len(common_hours) > 0:
                    matches = sum(1 for h in common_hours 
                                  if weekly_patterns[i][h] == weekly_patterns[j][h])
                    consistency_scores.append(matches / len(common_hours))
        
        if len(consistency_scores) > 0:
            metrics['week_to_week_consistency'] = np.mean(consistency_scores)
    
    # 4. Night-Day coupling stability
    # Is their night→day transition consistent?
    night_to_day_zones = []
    for day in days[:30]:
        day_df = df[df['date'] == day]
        
        # Zone at 5am
        five_am = day_df[day_df['hour'] == 5]['zone']
        # Zone at 8am
        eight_am = day_df[day_df['hour'] == 8]['zone']
        
        if len(five_am) > 0 and len(eight_am) > 0:
            night_to_day_zones.append((five_am.mode().iloc[0] if len(five_am.mode()) > 0 else None,
                                       eight_am.mode().iloc[0] if len(eight_am.mode()) > 0 else None))
    
    if len(night_to_day_zones) >= 3:
        # How consistent is the 5am→8am transition across days?
        first_pattern = night_to_day_zones[0]
        matches = sum(1 for p in night_to_day_zones if p == first_pattern)
        metrics['morning_transition_stability'] = matches / len(night_to_day_zones)
    
    return metrics

def main():
    print("="*70)
    print("TEMPORAL COUPLING: Does Behavior Match Daily Rhythms?")
    print("="*70)
    
    # Load diagnoses
    diag_df = pd.read_excel(DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx")
    diag_df['func_id'] = diag_df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    diag_df['Diagnosis_clean'] = diag_df['Diagnosis'].replace({'HOA (Header)': 'HOA', 'Neuro': 'Other'})
    
    # Analyze each participant
    print("\n[1] Analyzing temporal coupling...")
    
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    results = []
    
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        
        try:
            df = pd.read_parquet(traj_path)
            metrics = compute_temporal_coupling(df)
            metrics['func_id'] = func_id
            
            diag = diag_df[diag_df['func_id'] == func_id]['Diagnosis_clean'].values
            metrics['diagnosis'] = diag[0] if len(diag) > 0 else 'Unknown'
            
            results.append(metrics)
            
            hour_con = metrics.get('hour_zone_consistency_mean', 'N/A')
            day_con = metrics.get('day_to_day_consistency', 'N/A')
            print(f"  {func_id} ({metrics['diagnosis']}): hour={hour_con:.2f if isinstance(hour_con, float) else 'N/A'}, "
                  f"day={day_con:.2f if isinstance(day_con, float) else 'N/A'}")
        except Exception as e:
            print(f"  {func_id}: ERROR - {e}")
    
    results_df = pd.DataFrame(results)
    
    # Analysis by diagnosis
    print("\n" + "="*70)
    print("TEMPORAL COUPLING BY DIAGNOSIS")
    print("="*70)
    
    metrics_to_show = [
        ('hour_zone_consistency_mean', 'Hour-Zone Consistency (same zone at same hour)'),
        ('day_to_day_consistency', 'Day-to-Day Pattern Stability'),
        ('week_to_week_consistency', 'Week-to-Week Pattern Stability'),
        ('morning_transition_stability', 'Morning Transition Stability (5am→8am)')
    ]
    
    for metric, description in metrics_to_show:
        if metric not in results_df.columns:
            continue
        
        valid = results_df[results_df[metric].notna()]
        if len(valid) < 5:
            continue
            
        print(f"\n--- {description} ---")
        grouped = valid.groupby('diagnosis')[metric].agg(['mean', 'std', 'count'])
        
        for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
            print(f"  {diag:10s}: {row['mean']:.3f} ± {row['std']:.3f} (n={row['count']:.0f})")
        
        # Statistical comparison
        dementia = valid[valid['diagnosis'] == 'Dementia'][metric].dropna()
        hoa = valid[valid['diagnosis'] == 'HOA'][metric].dropna()
        
        if len(dementia) >= 3 and len(hoa) >= 3:
            t, p = stats.mannwhitneyu(dementia, hoa)
            direction = "more stable" if dementia.mean() > hoa.mean() else "less stable"
            print(f"  → Dementia is {direction} than HOA: U={t:.1f}, p={p:.3f}")
    
    # Summary
    print("\n" + "="*70)
    print("WHAT TEMPORAL COUPLING REVEALS")
    print("="*70)
    
    print("""
    TEMPORAL COUPLING asks: Does behavior MATCH daily rhythms?
    
    High consistency = Same zones at same times, day after day
      → The person's behavior is synchronized with temporal structure
      → Preserved coupling between person and daily rhythms
    
    Low consistency = Variable zones at same times
      → The temporal-spatial relationship is breaking down
      → The person's behavior has decoupled from time structure
    
    RELATIONAL MEANING:
    - Not "where are they" but "does where they are match WHEN it is?"
    - Time as structure, not confound
    """)
    
    # Save
    results_df.to_csv(OUTPUT_DIR / "temporal_coupling.csv", index=False)
    print(f"\nResults saved to: {OUTPUT_DIR / 'temporal_coupling.csv'}")

if __name__ == "__main__":
    main()
