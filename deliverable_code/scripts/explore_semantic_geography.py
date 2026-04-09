"""
Semantic Geography of the Home

Map trajectories to functional zones (Kitchen, Bathroom, Bedroom, etc.)
Compare how different cognitive groups relate to different zones.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats
from collections import defaultdict

sys.path.insert(0, "./src")

# Configuration
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results"

# Define semantic zone groupings from sensor names
ZONE_MAPPINGS = {
    'Kitchen': ['Kitchen', 'Dining', 'Refrigerator', 'Stove', 'Sink'],
    'Bathroom': ['Bathroom', 'Toilet', 'Shower'],
    'Bedroom': ['Bedroom', 'Bed'],
    'LivingRoom': ['LivingRoom', 'Living', 'Chair'],
    'Office': ['Office', 'Desk'],
    'Entry': ['Entry', 'Door', 'Hallway', 'Main'],
    'Other': []  # Catch-all
}

def get_zone_from_sensor(sensor_name):
    """Map a sensor name to a functional zone."""
    sensor_upper = sensor_name.upper()
    for zone, keywords in ZONE_MAPPINGS.items():
        for keyword in keywords:
            if keyword.upper() in sensor_upper:
                return zone
    return 'Other'

def load_sensor_positions():
    """Load sensor positions from the Word2Vec model."""
    # Load sensor to cluster mapping
    with open(DATA_DIR / "models/hybrid_sensor_mapper/sensor_to_cluster.json") as f:
        sensor_to_cluster = json.load(f)
    
    # We need the actual positions - try loading embeddings
    try:
        from gensim.models import Word2Vec
        model = Word2Vec.load(str(DATA_DIR / "models/hybrid_sensor_mapper/sensor_embeddings.w2v"))
        
        sensor_positions = {}
        sensor_zones = {}
        
        for sensor, cluster in sensor_to_cluster.items():
            zone = get_zone_from_sensor(sensor)
            sensor_zones[sensor] = zone
            
            if sensor in model.wv:
                # Get the first 2 dimensions as x,y
                vec = model.wv[sensor]
                sensor_positions[sensor] = (vec[0], vec[1])
        
        return sensor_to_cluster, sensor_positions, sensor_zones
    except Exception as e:
        print(f"Warning: Could not load Word2Vec model: {e}")
        # Fall back to just cluster info
        sensor_zones = {s: get_zone_from_sensor(s) for s in sensor_to_cluster}
        return sensor_to_cluster, None, sensor_zones

def estimate_zone_from_position(x, y, cluster_centers):
    """Estimate which zone a trajectory point belongs to."""
    # Find nearest cluster center
    min_dist = float('inf')
    nearest_cluster = None
    
    for cluster_id, (cx, cy) in cluster_centers.items():
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        if dist < min_dist:
            min_dist = dist
            nearest_cluster = cluster_id
    
    return nearest_cluster

def analyze_zone_usage(traj_df, sensor_to_cluster, sensor_zones):
    """Analyze how much time is spent in each zone."""
    df = traj_df.copy()
    
    # Build cluster to zone mapping
    cluster_zones = defaultdict(lambda: 'Other')
    for sensor, cluster in sensor_to_cluster.items():
        zone = sensor_zones.get(sensor, 'Other')
        # A cluster takes the zone of its dominant sensor
        cluster_zones[cluster] = zone
    
    # Assign each trajectory point to a zone based on nearest cluster
    # The trajectory is already in PCA space derived from sensor embeddings
    # So position clusters should correspond to sensor clusters
    
    # Simple approach: map trajectory positions to grid and assign zones
    grid_size = 0.5
    df['grid_x'] = (df['x'] / grid_size).astype(int)
    df['grid_y'] = (df['y'] / grid_size).astype(int)
    df['grid_cell'] = df['grid_x'].astype(str) + '_' + df['grid_y'].astype(str)
    
    # Since we can't directly map to sensors, use the clustering pattern
    # Estimate zones based on position characteristics
    
    results = {}
    
    # Zone approximation based on position density
    # Kitchen/Dining tends to be one cluster
    # Bathroom/Bedroom another
    # LivingRoom another
    
    # For now, compute position-based features
    results['n_unique_cells'] = df['grid_cell'].nunique()
    
    # Time of day patterns by position
    df['hour'] = df['timestamp'].dt.hour
    
    # Early morning positions (likely bedroom)
    early = df[(df['hour'] >= 5) & (df['hour'] < 8)]
    if len(early) > 0:
        results['early_center_x'] = early['x'].mean()
        results['early_center_y'] = early['y'].mean()
    
    # Meal times (likely kitchen)
    meal = df[((df['hour'] >= 7) & (df['hour'] < 9)) |  # Breakfast
              ((df['hour'] >= 11) & (df['hour'] < 14)) |  # Lunch
              ((df['hour'] >= 17) & (df['hour'] < 20))]  # Dinner
    if len(meal) > 0:
        results['meal_center_x'] = meal['x'].mean()
        results['meal_center_y'] = meal['y'].mean()
    
    # Late night (likely bedroom or bathroom)
    night = df[(df['hour'] >= 0) & (df['hour'] < 5)]
    if len(night) > 0:
        results['night_center_x'] = night['x'].mean()
        results['night_center_y'] = night['y'].mean()
    
    # Daytime non-meal (likely living room)
    daytime = df[(df['hour'] >= 9) & (df['hour'] < 17) & 
                 ~(((df['hour'] >= 11) & (df['hour'] < 14)))]
    if len(daytime) > 0:
        results['daytime_center_x'] = daytime['x'].mean()
        results['daytime_center_y'] = daytime['y'].mean()
    
    # Distance between activity centers (proxy for home usage range)
    centers = []
    for period in ['early', 'meal', 'night', 'daytime']:
        if f'{period}_center_x' in results:
            centers.append((results[f'{period}_center_x'], results[f'{period}_center_y']))
    
    if len(centers) >= 2:
        # Max distance between centers
        max_dist = 0
        for i, c1 in enumerate(centers):
            for c2 in centers[i+1:]:
                dist = np.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)
                max_dist = max(max_dist, dist)
        results['max_center_distance'] = max_dist
    
    return results

def main():
    print("="*70)
    print("SEMANTIC GEOGRAPHY OF THE HOME")
    print("How do different cognitive groups relate to home spaces?")
    print("="*70)
    
    # Load sensor mappings
    print("\n[1] Loading sensor semantics...")
    sensor_to_cluster, sensor_positions, sensor_zones = load_sensor_positions()
    
    # Print zone summary
    zone_counts = defaultdict(int)
    for sensor, zone in sensor_zones.items():
        zone_counts[zone] += 1
    
    print("\nSensors by Zone:")
    for zone, count in sorted(zone_counts.items()):
        print(f"  {zone}: {count} sensors")
    
    # Load diagnoses
    diag_df = pd.read_excel(DATA_DIR / "cognitive_diagnoses" / "cognitive_diagnoses.xlsx")
    diag_df['func_id'] = diag_df['Participant #'].apply(lambda x: f"func{int(x):03d}" if pd.notna(x) else None)
    diag_df['Diagnosis_clean'] = diag_df['Diagnosis'].replace({'HOA (Header)': 'HOA', 'Neuro': 'Other'})
    
    # Analyze each participant
    print("\n[2] Analyzing zone usage patterns...")
    
    traj_files = sorted(TRAJ_DIR.glob("func*_trajectory_aligned.parquet"))
    results = []
    
    for traj_path in traj_files:
        func_id = traj_path.stem.replace("_trajectory_aligned", "")
        
        try:
            df = pd.read_parquet(traj_path)
            zone_metrics = analyze_zone_usage(df, sensor_to_cluster, sensor_zones)
            zone_metrics['func_id'] = func_id
            
            # Get diagnosis
            diag = diag_df[diag_df['func_id'] == func_id]['Diagnosis_clean'].values
            zone_metrics['diagnosis'] = diag[0] if len(diag) > 0 else 'Unknown'
            
            results.append(zone_metrics)
            print(f"  {func_id} ({zone_metrics['diagnosis']}): "
                  f"unique_cells={zone_metrics['n_unique_cells']}")
        except Exception as e:
            print(f"  {func_id}: ERROR - {e}")
    
    results_df = pd.DataFrame(results)
    
    # Analysis by diagnosis
    print("\n" + "="*70)
    print("SPATIAL USAGE BY DIAGNOSIS")
    print("="*70)
    
    print("\n--- Unique Cells (Spatial Diversity) ---")
    grouped = results_df.groupby('diagnosis')['n_unique_cells'].agg(['mean', 'std', 'count'])
    for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
        print(f"  {diag:10s}: mean={row['mean']:.1f} ± {row['std']:.1f} (n={row['count']:.0f})")
    
    print("\n--- Max Distance Between Activity Centers ---")
    print("(How much of the home do they traverse?)")
    valid = results_df.dropna(subset=['max_center_distance'])
    if len(valid) > 0:
        grouped = valid.groupby('diagnosis')['max_center_distance'].agg(['mean', 'std', 'count'])
        for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
            print(f"  {diag:10s}: mean={row['mean']:.2f} ± {row['std']:.2f} (n={row['count']:.0f})")
    
    # Time-of-day position analysis
    print("\n" + "="*70)
    print("TIME-OF-DAY SPATIAL PATTERNS")
    print("="*70)
    
    print("""
    Activity Centers by Time of Day:
    - Early morning (5-8am): Likely BEDROOM → getting up
    - Meal times: Likely KITCHEN → eating
    - Daytime (non-meal): Likely LIVING ROOM → activities
    - Night (0-5am): Likely BEDROOM → sleeping
    """)
    
    # Check if early and night centers are similar (bedroom consistent)
    valid_both = results_df.dropna(subset=['early_center_x', 'early_center_y', 
                                           'night_center_x', 'night_center_y'])
    
    if len(valid_both) > 0:
        valid_both['early_night_distance'] = np.sqrt(
            (valid_both['early_center_x'] - valid_both['night_center_x'])**2 +
            (valid_both['early_center_y'] - valid_both['night_center_y'])**2
        )
        
        print("\n--- Early Morning vs Night Position Consistency ---")
        print("(Low distance = stable bedroom location)")
        grouped = valid_both.groupby('diagnosis')['early_night_distance'].agg(['mean', 'std', 'count'])
        for diag, row in grouped.sort_values('mean').iterrows():
            print(f"  {diag:10s}: mean={row['mean']:.2f} ± {row['std']:.2f} (n={row['count']:.0f})")
    
    # Meal vs daytime position (kitchen vs living room separation)
    valid_both = results_df.dropna(subset=['meal_center_x', 'meal_center_y', 
                                           'daytime_center_x', 'daytime_center_y'])
    
    if len(valid_both) > 0:
        valid_both['meal_daytime_distance'] = np.sqrt(
            (valid_both['meal_center_x'] - valid_both['daytime_center_x'])**2 +
            (valid_both['meal_center_y'] - valid_both['daytime_center_y'])**2
        )
        
        print("\n--- Meal Time vs Daytime Position Separation ---")
        print("(Higher distance = clearer kitchen/living room distinction)")
        grouped = valid_both.groupby('diagnosis')['meal_daytime_distance'].agg(['mean', 'std', 'count'])
        for diag, row in grouped.sort_values('mean', ascending=False).iterrows():
            print(f"  {diag:10s}: mean={row['mean']:.2f} ± {row['std']:.2f} (n={row['count']:.0f})")
    
    # Summary
    print("\n" + "="*70)
    print("KEY OBSERVATIONS")
    print("="*70)
    
    print("""
    INTERPRETATION FRAMEWORK:
    
    1. SPATIAL DIVERSITY (unique cells):
       - More cells = using more of the home
       - Fewer cells = concentrated in limited area
    
    2. CENTER DISTANCE:
       - Large distance = moving between distinct zones
       - Small distance = staying in one area
    
    3. EARLY/NIGHT CONSISTENCY:
       - Low distance = stable sleep location
       - High distance = variable night positions (wandering?)
    
    4. MEAL/DAYTIME SEPARATION:
       - High separation = distinct kitchen vs living room use
       - Low separation = blurred boundaries (eating where they sit?)
    
    These patterns might differ by cognitive status:
    - Dementia: more night wandering, less distinct zones
    - MCI: reduced spatial diversity
    - HOA: stable, differentiated zone usage
    """)
    
    # Save results
    results_df.to_csv(OUTPUT_DIR / "semantic_geography.csv", index=False)
    print(f"\nResults saved to: {OUTPUT_DIR / 'semantic_geography.csv'}")

if __name__ == "__main__":
    main()
