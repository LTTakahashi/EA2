"""
Coherence Feature Extraction and Correlation Analysis.

Computes "coherence" features from UKF trajectories:
1. Trajectory Smoothness - inverse of acceleration variance
2. Directional Consistency - autocorrelation of heading
3. Velocity Profile Shape - regularity of velocity distribution
4. Movement Fragmentation - number of stop-start transitions

Then correlates with:
- N-back cognitive scores
- Cognitive diagnoses (if available)

Goal: Test whether coherence features outperform crude velocity ratio.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats
from scipy.signal import find_peaks
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, "./src")

from casas_ssm.data.nback_loader import NBackLoader
from casas_ssm.data.observation_loader import ObservationLoader

# Configuration
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def compute_acceleration(traj_df: pd.DataFrame) -> pd.DataFrame:
    """Compute acceleration from velocity columns."""
    df = traj_df.copy()
    
    # Time differences
    df['dt'] = df['timestamp'].diff().dt.total_seconds()
    df['dt'] = df['dt'].clip(lower=0.001, upper=300)  # Clip to reasonable range
    
    # Velocity differences -> acceleration
    df['ax'] = df['vx'].diff() / df['dt']
    df['ay'] = df['vy'].diff() / df['dt']
    df['accel_magnitude'] = np.sqrt(df['ax']**2 + df['ay']**2)
    
    return df

def compute_heading(traj_df: pd.DataFrame) -> pd.DataFrame:
    """Compute heading (direction of movement) from position."""
    df = traj_df.copy()
    
    # Position differences
    df['dx'] = df['x'].diff()
    df['dy'] = df['y'].diff()
    
    # Heading in radians
    df['heading'] = np.arctan2(df['dy'], df['dx'])
    
    # Heading change (angular velocity)
    df['heading_change'] = df['heading'].diff()
    # Normalize to [-pi, pi]
    df['heading_change'] = np.arctan2(np.sin(df['heading_change']), 
                                       np.cos(df['heading_change']))
    
    return df

def compute_coherence_features(traj_df: pd.DataFrame) -> dict:
    """
    Extract coherence features from a trajectory.
    
    Returns dict with:
    - trajectory_smoothness: inverse of acceleration variance (higher = smoother)
    - directional_consistency: 1 - var(heading_change)/pi^2 (higher = more consistent)
    - velocity_regularity: 1 - cv(velocity) (higher = more regular)
    - movement_continuity: fraction of time moving (vs stopped)
    - acceleration_kurtosis: peakedness of acceleration distribution
    """
    if len(traj_df) < 100:
        return {}
    
    # Add derived columns
    df = compute_acceleration(traj_df)
    df = compute_heading(df)
    
    features = {}
    
    # 1. Trajectory Smoothness
    # Low acceleration variance = smooth movement
    accel_var = df['accel_magnitude'].var()
    if accel_var > 0:
        features['trajectory_smoothness'] = 1.0 / (1.0 + accel_var)
    else:
        features['trajectory_smoothness'] = 1.0
    
    # Also raw acceleration stats
    features['accel_mean'] = df['accel_magnitude'].mean()
    features['accel_std'] = df['accel_magnitude'].std()
    
    # 2. Directional Consistency
    # Low heading change variance = consistent direction
    heading_var = df['heading_change'].dropna().var()
    if not np.isnan(heading_var):
        # Normalize by max possible variance (pi^2)
        features['directional_consistency'] = 1.0 - min(heading_var / (np.pi**2), 1.0)
    else:
        features['directional_consistency'] = np.nan
    
    # Heading autocorrelation at lag 1
    heading_clean = df['heading'].dropna()
    if len(heading_clean) > 10:
        # Circular correlation for heading
        heading_autocorr = np.corrcoef(heading_clean.iloc[:-1], heading_clean.iloc[1:])[0, 1]
        features['heading_autocorr'] = heading_autocorr if not np.isnan(heading_autocorr) else 0
    else:
        features['heading_autocorr'] = np.nan
    
    # 3. Velocity Regularity
    # Coefficient of variation of velocity (lower = more regular)
    vel_mean = df['velocity_magnitude'].mean()
    vel_std = df['velocity_magnitude'].std()
    if vel_mean > 0:
        cv = vel_std / vel_mean
        features['velocity_regularity'] = 1.0 / (1.0 + cv)
        features['velocity_cv'] = cv
    else:
        features['velocity_regularity'] = np.nan
        features['velocity_cv'] = np.nan
    
    # 4. Movement Continuity
    # Fraction of time with non-trivial velocity
    velocity_threshold = 0.005  # m/s threshold for "moving"
    moving_mask = df['velocity_magnitude'] > velocity_threshold
    features['movement_continuity'] = moving_mask.mean()
    
    # 5. Acceleration Distribution Shape
    accel_clean = df['accel_magnitude'].dropna()
    if len(accel_clean) > 10:
        features['accel_kurtosis'] = stats.kurtosis(accel_clean)
        features['accel_skewness'] = stats.skew(accel_clean)
    else:
        features['accel_kurtosis'] = np.nan
        features['accel_skewness'] = np.nan
    
    # 6. Stop-Start Fragmentation
    # Count transitions from moving to stopped and vice versa
    stopped_mask = df['velocity_magnitude'] < velocity_threshold
    transitions = (stopped_mask.astype(int).diff().abs()).sum()
    features['movement_fragmentation'] = transitions / len(df) if len(df) > 0 else np.nan
    
    # 7. Path Tortuosity (total distance / displacement)
    step_distances = np.sqrt(df['dx']**2 + df['dy']**2)
    total_distance = step_distances.sum()
    displacement = np.sqrt((df['x'].iloc[-1] - df['x'].iloc[0])**2 + 
                          (df['y'].iloc[-1] - df['y'].iloc[0])**2)
    if displacement > 0.1:
        features['path_tortuosity'] = total_distance / displacement
    else:
        features['path_tortuosity'] = np.nan
    
    # 8. Uncertainty trajectory (how filter uncertainty evolves)
    features['uncertainty_mean'] = df['uncertainty'].mean()
    features['uncertainty_std'] = df['uncertainty'].std()
    features['uncertainty_trend'] = np.polyfit(range(len(df)), df['uncertainty'].fillna(df['uncertainty'].mean()), 1)[0] if len(df) > 10 else np.nan
    
    return features

def load_diagnoses():
    """Load cognitive diagnosis data."""
    diag_path = DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx"
    if not diag_path.exists():
        return pd.DataFrame()
    
    df = pd.read_excel(diag_path)
    
    # Normalize func_id
    if 'ParticipantID' in df.columns:
        df['func_id'] = df['ParticipantID'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    elif 'func_id' not in df.columns:
        # Try to find ID column
        for col in df.columns:
            if 'id' in col.lower() or 'participant' in col.lower():
                df['func_id'] = df[col].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
                break
    
    return df

def main():
    print("="*60)
    print("COHERENCE FEATURE EXTRACTION")
    print(f"Started: {datetime.now()}")
    print("="*60)
    
    # Load N-back data
    print("\n[1] Loading cognitive data...")
    nback_loader = NBackLoader(str(DATA_DIR))
    nback_df = nback_loader.get_aggregated_metrics()
    print(f"    N-back data: {len(nback_df)} participants")
    
    # Load diagnoses
    diag_df = load_diagnoses()
    print(f"    Diagnosis data: {len(diag_df)} participants")
    
    # Load trajectory files
    print("\n[2] Loading trajectories...")
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    print(f"    Found {len(traj_files)} trajectory files")
    
    # Extract coherence features
    print("\n[3] Computing coherence features...")
    all_features = []
    
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        
        try:
            traj_df = pd.read_parquet(traj_path)
            features = compute_coherence_features(traj_df)
            features['func_id'] = func_id
            features['n_events'] = len(traj_df)
            all_features.append(features)
            print(f"    {func_id}: smoothness={features.get('trajectory_smoothness', 0):.4f}, "
                  f"consistency={features.get('directional_consistency', 0):.4f}")
        except Exception as e:
            print(f"    {func_id}: FAILED - {e}")
    
    features_df = pd.DataFrame(all_features)
    print(f"\n    Extracted features for {len(features_df)} participants")
    
    # Merge with N-back
    print("\n[4] Correlating with cognitive scores...")
    merged_df = pd.merge(features_df, nback_df, on='func_id', how='inner')
    print(f"    {len(merged_df)} participants with both features and N-back")
    
    # Also load and merge previous velocity ratio results
    velocity_path = OUTPUT_DIR / "fusion_metrics.csv"
    if velocity_path.exists():
        velocity_df = pd.read_csv(velocity_path)
        merged_df = pd.merge(merged_df, velocity_df[['func_id', 'velocity_ratio']], on='func_id', how='left')
    
    # Correlations
    coherence_features = [
        'trajectory_smoothness', 'directional_consistency', 'velocity_regularity',
        'movement_continuity', 'heading_autocorr', 'movement_fragmentation',
        'path_tortuosity', 'accel_kurtosis'
    ]
    
    nback_metrics = ['nback_accuracy_mean', 'nback_rt_mean', 'nback_iiv_mean']
    
    results = []
    
    print("\n    Coherence Feature Correlations with N-back:")
    print("    " + "-"*60)
    
    for feature in coherence_features:
        if feature not in merged_df.columns:
            continue
            
        for nback_col in nback_metrics:
            if nback_col not in merged_df.columns:
                continue
            
            # Get valid pairs
            valid = merged_df[[feature, nback_col]].dropna()
            if len(valid) < 10:
                continue
            
            r, p = stats.pearsonr(valid[feature], valid[nback_col])
            
            results.append({
                'feature': feature,
                'cognitive_metric': nback_col,
                'r': r,
                'p': p,
                'n': len(valid),
                'significant': p < 0.05
            })
            
            sig_marker = "*" if p < 0.05 else " "
            print(f"    {feature:25s} vs {nback_col:20s}: r={r:+.3f} p={p:.3f} n={len(valid)} {sig_marker}")
    
    # Compare to velocity ratio
    print("\n    Velocity Ratio (baseline) Correlations:")
    print("    " + "-"*60)
    
    if 'velocity_ratio' in merged_df.columns:
        for nback_col in nback_metrics:
            valid = merged_df[['velocity_ratio', nback_col]].dropna()
            if len(valid) < 10:
                continue
            r, p = stats.pearsonr(valid['velocity_ratio'], valid[nback_col])
            print(f"    {'velocity_ratio':25s} vs {nback_col:20s}: r={r:+.3f} p={p:.3f} n={len(valid)}")
    
    # Correlate with diagnoses if available
    if not diag_df.empty and 'func_id' in diag_df.columns:
        print("\n[5] Checking diagnostic group differences...")
        
        # Merge with diagnoses
        diag_merged = pd.merge(features_df, diag_df, on='func_id', how='inner')
        
        # Find diagnosis column
        diag_col = None
        for col in diag_df.columns:
            if 'diagnosis' in col.lower() or 'status' in col.lower() or 'group' in col.lower():
                diag_col = col
                break
        
        if diag_col:
            print(f"    Using diagnosis column: {diag_col}")
            print(f"    Groups: {diag_merged[diag_col].value_counts().to_dict()}")
            
            # ANOVA for each coherence feature
            for feature in coherence_features:
                if feature not in diag_merged.columns:
                    continue
                
                groups = diag_merged.groupby(diag_col)[feature].apply(list)
                valid_groups = [g for g in groups if len(g) >= 3]
                
                if len(valid_groups) >= 2:
                    f_stat, p_val = stats.f_oneway(*valid_groups)
                    sig = "*" if p_val < 0.05 else " "
                    print(f"    {feature:25s}: F={f_stat:.2f} p={p_val:.3f} {sig}")
    
    # Save results
    print("\n[6] Saving results...")
    
    features_df.to_csv(OUTPUT_DIR / "coherence_features.csv", index=False)
    merged_df.to_csv(OUTPUT_DIR / "coherence_nback_merged.csv", index=False)
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "coherence_correlations.csv", index=False)
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    if len(results_df) > 0:
        best_corr = results_df.loc[results_df['r'].abs().idxmax()]
        print(f"Strongest correlation: {best_corr['feature']} vs {best_corr['cognitive_metric']}")
        print(f"    r = {best_corr['r']:.3f}, p = {best_corr['p']:.3f}")
        
        sig_count = results_df['significant'].sum()
        print(f"\nSignificant correlations (p<0.05): {sig_count}/{len(results_df)}")
        
        # Effect size comparison
        print("\n--- Effect Size Comparison ---")
        print("Crude feature (velocity_ratio): r ≈ 0.035")
        print(f"Best coherence feature: r = {best_corr['r']:.3f}")
        
        if abs(best_corr['r']) > 0.10:
            print("\n→ Coherence features show STRONGER effects than crude velocity ratio")
        elif abs(best_corr['r']) > 0.05:
            print("\n→ Coherence features show slightly stronger effects")
        else:
            print("\n→ Coherence features show similar (weak) effects to velocity ratio")
    
    print(f"\nCompleted: {datetime.now()}")

if __name__ == "__main__":
    main()
