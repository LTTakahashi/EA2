"""
Exploration 2: Within-Person Longitudinal Change

For participants with 17+ months of data:
Can we see patterns change over time?
Is there a "before and after" visible in their trajectories?
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from scipy import stats

sys.path.insert(0, "./src")

# Configuration
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results"

def compute_monthly_metrics(traj_df):
    """Compute metrics for each month of observation."""
    df = traj_df.copy()
    df['month'] = df['timestamp'].dt.to_period('M')
    
    monthly_results = []
    
    for month, month_df in df.groupby('month'):
        if len(month_df) < 100:  # Skip months with too little data
            continue
        
        metrics = {
            'month': str(month),
            'n_points': len(month_df),
            'n_days': month_df['timestamp'].dt.date.nunique(),
        }
        
        # Velocity
        metrics['velocity_mean'] = month_df['velocity_magnitude'].mean()
        metrics['velocity_std'] = month_df['velocity_magnitude'].std()
        
        # Spatial extent
        x_range = month_df['x'].max() - month_df['x'].min()
        y_range = month_df['y'].max() - month_df['y'].min()
        metrics['spatial_extent'] = np.sqrt(x_range**2 + y_range**2)
        
        # Spatial center
        metrics['center_x'] = month_df['x'].mean()
        metrics['center_y'] = month_df['y'].mean()
        
        # Night activity
        month_df['hour'] = month_df['timestamp'].dt.hour
        night_df = month_df[(month_df['hour'] >= 0) & (month_df['hour'] < 6)]
        metrics['night_fraction'] = len(night_df) / len(month_df)
        metrics['night_velocity'] = night_df['velocity_magnitude'].mean() if len(night_df) > 0 else np.nan
        
        # Uncertainty (if available)
        if 'uncertainty' in month_df.columns:
            metrics['uncertainty_mean'] = month_df['uncertainty'].mean()
        
        monthly_results.append(metrics)
    
    return pd.DataFrame(monthly_results)

def analyze_trajectory_over_time(func_id, diagnosis):
    """Analyze one participant's trajectory over their full observation period."""
    traj_path = TRAJ_DIR / f"{func_id}_trajectory_aligned.parquet"
    if not traj_path.exists():
        return None
    
    df = pd.read_parquet(traj_path)
    
    # Compute monthly metrics
    monthly = compute_monthly_metrics(df)
    
    if len(monthly) < 3:  # Need at least 3 months
        return None
    
    # Add month index for trend analysis
    monthly['month_index'] = range(len(monthly))
    
    # Compute trends using linear regression
    trends = {}
    for col in ['velocity_mean', 'spatial_extent', 'night_fraction', 'night_velocity']:
        if col in monthly.columns:
            valid = monthly[['month_index', col]].dropna()
            if len(valid) >= 3:
                slope, intercept, r, p, se = stats.linregress(valid['month_index'], valid[col])
                trends[f'{col}_slope'] = slope
                trends[f'{col}_r'] = r
                trends[f'{col}_p'] = p
    
    result = {
        'func_id': func_id,
        'diagnosis': diagnosis,
        'n_months': len(monthly),
        'total_points': len(df),
        'first_month': str(monthly['month'].iloc[0]),
        'last_month': str(monthly['month'].iloc[-1]),
        **trends
    }
    
    # First vs last quarter comparison
    n_months = len(monthly)
    quarter_size = max(n_months // 4, 1)
    
    first_quarter = monthly.head(quarter_size)
    last_quarter = monthly.tail(quarter_size)
    
    for col in ['velocity_mean', 'spatial_extent', 'night_fraction']:
        if col in monthly.columns:
            result[f'{col}_first'] = first_quarter[col].mean()
            result[f'{col}_last'] = last_quarter[col].mean()
            result[f'{col}_change'] = result[f'{col}_last'] - result[f'{col}_first']
            result[f'{col}_pct_change'] = (
                (result[f'{col}_change'] / result[f'{col}_first'] * 100)
                if result[f'{col}_first'] != 0 else np.nan
            )
    
    # Store monthly data for detailed analysis
    result['monthly_data'] = monthly
    
    return result

def main():
    print("="*70)
    print("WITHIN-PERSON LONGITUDINAL CHANGE")
    print("What happens over 17+ months?")
    print("="*70)
    
    # Load diagnoses
    diag_df = pd.read_excel(DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx")
    diag_df['func_id'] = diag_df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    
    # Find long-observation participants
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    
    long_participants = []
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        df = pd.read_parquet(traj_path)
        duration_days = (df['timestamp'].max() - df['timestamp'].min()).days
        
        if duration_days > 180:  # More than 6 months
            diag = diag_df[diag_df['func_id'] == func_id]['Diagnosis'].values
            long_participants.append({
                'func_id': func_id,
                'duration_days': duration_days,
                'diagnosis': diag[0] if len(diag) > 0 else 'Unknown'
            })
    
    print(f"\nFound {len(long_participants)} participants with >6 months observation")
    
    # Analyze each
    results = []
    for p in long_participants:
        print(f"\nAnalyzing {p['func_id']} ({p['diagnosis']}, {p['duration_days']} days)...")
        
        result = analyze_trajectory_over_time(p['func_id'], p['diagnosis'])
        if result:
            results.append(result)
            
            # Print summary
            print(f"  Months analyzed: {result['n_months']}")
            
            if 'velocity_mean_slope' in result:
                direction = "increasing" if result['velocity_mean_slope'] > 0 else "decreasing"
                print(f"  Velocity trend: {direction} (slope={result['velocity_mean_slope']:.4f}, p={result.get('velocity_mean_p', np.nan):.3f})")
            
            if 'spatial_extent_slope' in result:
                direction = "expanding" if result['spatial_extent_slope'] > 0 else "contracting"
                print(f"  Spatial extent trend: {direction} (slope={result['spatial_extent_slope']:.3f})")
            
            if 'night_fraction_slope' in result:
                direction = "increasing" if result['night_fraction_slope'] > 0 else "decreasing"
                print(f"  Night activity trend: {direction}")
    
    # Summary table
    print("\n" + "="*70)
    print("LONGITUDINAL TRENDS SUMMARY")
    print("="*70)
    
    for result in results:
        print(f"\n{result['func_id']} ({result['diagnosis']}):")
        print(f"  Period: {result['first_month']} to {result['last_month']} ({result['n_months']} months)")
        
        # Velocity change
        if 'velocity_mean_pct_change' in result:
            pct = result['velocity_mean_pct_change']
            direction = "↑" if pct > 0 else "↓"
            print(f"  Velocity: {result.get('velocity_mean_first', 0):.4f} → {result.get('velocity_mean_last', 0):.4f} ({direction}{abs(pct):.1f}%)")
        
        # Spatial extent change
        if 'spatial_extent_pct_change' in result:
            pct = result['spatial_extent_pct_change']
            direction = "↑" if pct > 0 else "↓"
            print(f"  Spatial extent: {result.get('spatial_extent_first', 0):.2f} → {result.get('spatial_extent_last', 0):.2f} ({direction}{abs(pct):.1f}%)")
        
        # Night activity change
        if 'night_fraction_pct_change' in result:
            pct = result['night_fraction_pct_change']
            direction = "↑" if pct > 0 else "↓"
            first_pct = result.get('night_fraction_first', 0) * 100
            last_pct = result.get('night_fraction_last', 0) * 100
            print(f"  Night activity: {first_pct:.1f}% → {last_pct:.1f}% ({direction}{abs(pct):.1f}%)")
    
    # Key findings
    print("\n" + "="*70)
    print("KEY PATTERNS IN LONGITUDINAL DATA")
    print("="*70)
    
    # Count directions of change
    velocity_increasing = sum(1 for r in results if r.get('velocity_mean_slope', 0) > 0)
    velocity_decreasing = len(results) - velocity_increasing
    
    spatial_expanding = sum(1 for r in results if r.get('spatial_extent_slope', 0) > 0)
    spatial_contracting = len(results) - spatial_expanding
    
    night_increasing = sum(1 for r in results if r.get('night_fraction_slope', 0) > 0)
    night_decreasing = len(results) - night_increasing
    
    print(f"""
    Velocity over time:
      - Increasing: {velocity_increasing}/{len(results)}
      - Decreasing: {velocity_decreasing}/{len(results)}
    
    Spatial extent over time:
      - Expanding: {spatial_expanding}/{len(results)}  
      - Contracting: {spatial_contracting}/{len(results)}
    
    Night activity over time:
      - Increasing: {night_increasing}/{len(results)}
      - Decreasing: {night_decreasing}/{len(results)}
    
    INTERPRETATION:
    - Contracting spatial extent might indicate "world getting smaller"
    - Increasing night activity might indicate sleep disruption developing
    - Velocity changes are ambiguous (could be health, season, life events)
    """)
    
    # Save results (without monthly_data for CSV)
    results_for_save = [{k: v for k, v in r.items() if k != 'monthly_data'} for r in results]
    pd.DataFrame(results_for_save).to_csv(OUTPUT_DIR / "longitudinal_changes.csv", index=False)
    
    print(f"\nResults saved to: {OUTPUT_DIR / 'longitudinal_changes.csv'}")
    print(f"\nAnalysis complete: {datetime.now()}")

if __name__ == "__main__":
    main()
