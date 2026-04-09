"""
Fusion Validation Analysis Script.

This script:
1. Loads UKF trajectories from parquet files
2. Fuses with observation session data (MOVING/STILL labels)
3. Computes consistency metrics (velocity during tasks)
4. Correlates with N-back cognitive scores
5. Generates summary statistics for publication
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats

sys.path.insert(0, "./src")

from casas_ssm.validation.fusion_engine import FusionEngine
from casas_ssm.data.nback_loader import NBackLoader
from casas_ssm.data.observation_loader import ObservationLoader

# Configuration
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_trajectory(func_id: str) -> pd.DataFrame:
    """Load UKF trajectory for a participant."""
    path = TRAJ_DIR / f"{func_id}_trajectory.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)

def compute_fusion_metrics(func_id: str, traj_df: pd.DataFrame, obs_loader: ObservationLoader) -> dict:
    """
    Compute consistency metrics between UKF trajectory and observation labels.
    
    Returns dict with:
    - mean_velocity_moving: Average velocity when observer labeled MOVING
    - mean_velocity_still: Average velocity when observer labeled STILL
    - velocity_ratio: Ratio of moving/still velocities (higher = better consistency)
    """
    obs_df = obs_loader.load_all_sessions(func_id=func_id)
    
    if obs_df.empty or traj_df.empty:
        return {'func_id': func_id, 'has_observations': False}
    
    # Merge trajectories with observations using asof join
    obs_df = obs_df.sort_values('timestamp')
    traj_df = traj_df.sort_values('timestamp')
    
    # asof merge: for each trajectory point, find the most recent observation
    merged = pd.merge_asof(
        traj_df,
        obs_df[['timestamp', 'task', 'status']],
        on='timestamp',
        direction='backward',
        tolerance=pd.Timedelta('10 minutes')
    )
    
    # Filter to only rows with valid status
    merged_valid = merged.dropna(subset=['status'])
    
    if len(merged_valid) < 10:
        return {'func_id': func_id, 'has_observations': True, 'matched_points': len(merged_valid)}
    
    # Compute velocity stats by status
    moving_mask = merged_valid['status'].str.upper() == 'MOVING'
    still_mask = merged_valid['status'].str.upper() == 'STILL'
    
    moving_vel = merged_valid.loc[moving_mask, 'velocity_magnitude'].mean() if moving_mask.any() else np.nan
    still_vel = merged_valid.loc[still_mask, 'velocity_magnitude'].mean() if still_mask.any() else np.nan
    
    velocity_ratio = moving_vel / still_vel if still_vel > 0 else np.nan
    
    return {
        'func_id': func_id,
        'has_observations': True,
        'matched_points': len(merged_valid),
        'moving_points': moving_mask.sum(),
        'still_points': still_mask.sum(),
        'mean_velocity_moving': moving_vel,
        'mean_velocity_still': still_vel,
        'velocity_ratio': velocity_ratio,
        'mean_uncertainty': merged_valid['uncertainty'].mean()
    }

def main():
    print("="*60)
    print("FUSION VALIDATION ANALYSIS")
    print(f"Started: {datetime.now()}")
    print("="*60)
    
    # Load N-back data
    print("\n[1] Loading N-back cognitive scores...")
    nback_loader = NBackLoader(str(DATA_DIR))
    nback_df = nback_loader.get_aggregated_metrics()
    print(f"    Loaded N-back data for {len(nback_df)} participants")
    
    # Initialize observation loader
    obs_loader = ObservationLoader(str(DATA_DIR))
    
    # Find all trajectory files
    print("\n[2] Loading trajectories...")
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    print(f"    Found {len(traj_files)} trajectory files")
    
    # Compute fusion metrics for each participant
    print("\n[3] Computing fusion metrics...")
    fusion_results = []
    
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        traj_df = pd.read_parquet(traj_path)
        
        metrics = compute_fusion_metrics(func_id, traj_df, obs_loader)
        fusion_results.append(metrics)
        
        if metrics.get('matched_points', 0) > 0:
            print(f"    {func_id}: {metrics.get('matched_points', 0)} matched, "
                  f"ratio={metrics.get('velocity_ratio', 0):.2f}")
        else:
            print(f"    {func_id}: No observation data")
    
    fusion_df = pd.DataFrame(fusion_results)
    
    # Merge with N-back scores
    print("\n[4] Correlating with N-back scores...")
    merged_df = pd.merge(fusion_df, nback_df, on='func_id', how='inner')
    
    # Filter to participants with valid fusion data
    valid_df = merged_df.dropna(subset=['velocity_ratio', 'nback_rt_mean'])
    print(f"    {len(valid_df)} participants with both fusion and N-back data")
    
    if len(valid_df) >= 5:
        # Compute correlations
        correlations = {}
        
        # Velocity ratio vs N-back metrics
        for nback_col in ['nback_accuracy_mean', 'nback_rt_mean', 'nback_iiv_mean']:
            if nback_col in valid_df.columns:
                r, p = stats.pearsonr(valid_df['velocity_ratio'], valid_df[nback_col])
                correlations[f'velocity_ratio_vs_{nback_col}'] = {'r': r, 'p': p}
                print(f"    Velocity Ratio vs {nback_col}: r={r:.3f}, p={p:.3f}")
        
        # Mean uncertainty vs N-back (higher uncertainty might indicate cognitive issues?)
        if 'mean_uncertainty' in valid_df.columns and 'nback_accuracy_mean' in valid_df.columns:
            r, p = stats.pearsonr(valid_df['mean_uncertainty'], valid_df['nback_accuracy_mean'])
            correlations['uncertainty_vs_accuracy'] = {'r': r, 'p': p}
            print(f"    Mean Uncertainty vs N-back Accuracy: r={r:.3f}, p={p:.3f}")
    else:
        print("    Insufficient data for correlation analysis")
        correlations = {}
    
    # Save results
    print("\n[5] Saving results...")
    fusion_df.to_csv(OUTPUT_DIR / "fusion_metrics.csv", index=False)
    merged_df.to_csv(OUTPUT_DIR / "fusion_nback_merged.csv", index=False)
    
    with open(OUTPUT_DIR / "correlations.json", 'w') as f:
        json.dump(correlations, f, indent=2)
    
    print(f"    Results saved to {OUTPUT_DIR}")
    
    # Summary statistics
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Participants processed: {len(fusion_results)}")
    print(f"With observation data: {fusion_df['has_observations'].sum()}")
    print(f"With N-back + fusion: {len(valid_df)}")
    
    if len(valid_df) > 0:
        print(f"\nMean velocity ratio (MOVING/STILL): {valid_df['velocity_ratio'].mean():.2f}")
        print(f"  Expected: > 1.0 indicates spatial consistency")
    
    print(f"\nCompleted: {datetime.now()}")

if __name__ == "__main__":
    main()
