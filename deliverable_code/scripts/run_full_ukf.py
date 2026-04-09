"""
Batch UKF Pipeline for All Participants.

This script:
1. Loads pre-trained HybridSensorMapper (W2V embeddings + cluster mappings)
2. For each participant HDF5 file:
   a. Initializes UKF with adaptive room-aware mean reversion
   b. Streams events through the filter
   c. Saves resulting trajectory as Parquet
3. Aggregates summary statistics
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import time

# Setup path
sys.path.insert(0, "./src")

from casas_ssm.models.ukf import UnscentedKalmanFilter
from casas_ssm.models.process_model import OrnsteinUhlenbeckModel, ProcessModelConfig
from casas_ssm.models.observation_model import BinarySensorLikelihood, SensorConfig
from casas_ssm.data.trajectory_loader import TrajectoryLoader
from casas_ssm.inference.engine import SpatialInferenceEngine
from gensim.models import Word2Vec

# ============== Configuration ==============
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models" / "hybrid_sensor_mapper"
OUTPUT_DIR = DATA_DIR / "trajectories"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# UKF Parameters (from Phase 2 tuning)
THETA = 0.5  # Mean reversion strength
SIGMA = 1.0  # Process noise
SENSOR_RADIUS = 2.0  # meters
MEASUREMENT_NOISE = 0.5

# ============== Load Pre-trained Mapper ==============
def load_sensor_mappings():
    """Load sensor-to-cluster mapping and W2V embeddings."""
    # Cluster mapping
    with open(MODELS_DIR / "sensor_to_cluster.json", 'r') as f:
        sensor_to_cluster = json.load(f)
    
    # W2V model for embeddings (to derive spatial layout proxy)
    w2v = Word2Vec.load(str(MODELS_DIR / "sensor_embeddings.w2v"))
    
    return sensor_to_cluster, w2v

def derive_sensor_positions(w2v, sensor_to_cluster):
    """
    Derive 2D positions for sensors using PCA on W2V embeddings.
    This is a PROXY for actual floor plan positions.
    In real deployment, these would come from architectural data.
    """
    from sklearn.decomposition import PCA
    
    sensors = list(w2v.wv.key_to_index.keys())
    embeddings = np.array([w2v.wv[s] for s in sensors])
    
    # Project to 2D
    pca = PCA(n_components=2)
    positions_2d = pca.fit_transform(embeddings)
    
    # Scale to approximate home dimensions (10m x 10m)
    positions_2d = positions_2d - positions_2d.min(axis=0)
    max_range = positions_2d.max(axis=0)
    if max_range[0] > 0:
        positions_2d[:, 0] = (positions_2d[:, 0] / max_range[0]) * 10
    if max_range[1] > 0:
        positions_2d[:, 1] = (positions_2d[:, 1] / max_range[1]) * 10
    
    sensor_positions = {s: positions_2d[i] for i, s in enumerate(sensors)}
    
    # Compute room centroids
    room_centroids = {}
    for cluster_id in set(sensor_to_cluster.values()):
        cluster_sensors = [s for s, c in sensor_to_cluster.items() if c == cluster_id]
        if cluster_sensors:
            cluster_positions = [sensor_positions[s] for s in cluster_sensors if s in sensor_positions]
            if cluster_positions:
                room_centroids[cluster_id] = np.mean(cluster_positions, axis=0)
    
    return sensor_positions, room_centroids

def create_ukf(sensor_positions, sensor_to_cluster, room_centroids):
    """Create a fresh UKF instance with the given configuration."""
    
    # Create observation model (sensor configs)
    sensor_configs = {
        sensor_id: SensorConfig(
            sensor_id=sensor_id,
            location=pos,
            radius=SENSOR_RADIUS
        )
        for sensor_id, pos in sensor_positions.items()
    }
    obs_model = BinarySensorLikelihood(sensor_configs)
    
    # Create process model with adaptive mu
    process_config = ProcessModelConfig(
        theta=THETA,
        sigma=SIGMA,
        mu=np.array([5.0, 5.0, 0.0, 0.0]),  # Center of home
        adaptive_mu=True,
        room_centroids=room_centroids
    )
    process_model = OrnsteinUhlenbeckModel(process_config)
    
    # Initial state (center of home, stationary)
    initial_state = np.array([5.0, 5.0, 0.0, 0.0])
    initial_cov = np.diag([4.0, 4.0, 1.0, 1.0])  # Large initial uncertainty
    
    # Create UKF
    ukf = UnscentedKalmanFilter(
        process_model=process_model,
        observation_model=obs_model,
        initial_state=initial_state,
        initial_cov=initial_cov,
        sensor_to_cluster=sensor_to_cluster
    )
    
    return ukf

def process_participant(hdf5_path, ukf, sensor_to_cluster, max_events=10000):
    """
    Process a single participant's HDF5 file through the UKF.
    
    Args:
        hdf5_path: Path to HDF5 file
        ukf: Configured UKF instance
        sensor_to_cluster: Mapping for adaptive mu
        max_events: Cap on events to process (default 10K for testing, None for all)
        
    Returns:
        DataFrame with trajectory [timestamp, x, y, vx, vy, uncertainty]
    """
    trajectory = []
    timestamps = []
    
    store = pd.HDFStore(hdf5_path, mode='r')
    
    try:
        # Read all events at once for speed (or limit for testing)
        if max_events:
            events_df = store.select('events', stop=max_events)
        else:
            events_df = store.select('events')
        
        events_df = events_df.sort_values('timestamp').reset_index(drop=True)
        
        last_time = None
        last_sensor_id = None
        
        for idx in range(len(events_df)):
            row = events_df.iloc[idx]
            current_time = row['timestamp']
            sensor_id = row['sensor_id']
            
            if last_time is None:
                dt = 0.0
            else:
                dt = (current_time - last_time).total_seconds()
                # Cap dt to prevent numerical instability for huge gaps
                dt = min(dt, 3600.0)  # Max 1 hour
            
            last_time = current_time
            
            # Skip if sensor not in model
            if sensor_id not in ukf.observation_model.sensors:
                continue
            
            # 1. Predict
            ukf.predict(dt, last_sensor_id=last_sensor_id)
            
            # 2. Update
            ukf.update(sensor_id, measurement=1.0)
            
            # 3. Store
            state = ukf.x.copy()
            cov_trace = np.trace(ukf.P)
            trajectory.append(np.concatenate([state, [cov_trace]]))
            timestamps.append(current_time)
            
            last_sensor_id = sensor_id
                
    finally:
        store.close()
    
    if not trajectory:
        return pd.DataFrame()
    
    columns = ['x', 'y', 'vx', 'vy', 'uncertainty']
    df = pd.DataFrame(trajectory, columns=columns)
    df['timestamp'] = timestamps
    
    # Compute velocity magnitude
    df['velocity_magnitude'] = np.sqrt(df['vx']**2 + df['vy']**2)
    
    return df

def main():
    print("="*60)
    print("BATCH UKF PIPELINE")
    print(f"Started: {datetime.now()}")
    print("="*60)
    
    # Load mappings
    print("\n[1] Loading sensor mappings...")
    sensor_to_cluster, w2v = load_sensor_mappings()
    print(f"    Loaded {len(sensor_to_cluster)} sensors in {len(set(sensor_to_cluster.values()))} clusters")
    
    # Derive positions
    print("\n[2] Deriving sensor positions from embeddings...")
    sensor_positions, room_centroids = derive_sensor_positions(w2v, sensor_to_cluster)
    print(f"    Derived positions for {len(sensor_positions)} sensors")
    print(f"    Computed centroids for {len(room_centroids)} rooms")
    
    # Find all HDF5 files
    print("\n[3] Scanning for HDF5 files...")
    hdf5_files = sorted(PROCESSED_DIR.glob("func*.h5"))
    # Filter out tiny files (likely corrupted)
    hdf5_files = [f for f in hdf5_files if f.stat().st_size > 10000]
    print(f"    Found {len(hdf5_files)} valid HDF5 files")
    
    # Process each participant
    print("\n[4] Processing participants...")
    results = []
    
    for i, hdf5_path in enumerate(hdf5_files):
        func_id = hdf5_path.name.split('.')[0]
        print(f"\n    [{i+1}/{len(hdf5_files)}] Processing {func_id}...", end=" ", flush=True)
        
        start_time = time.time()
        
        try:
            # Create fresh UKF for each participant
            ukf = create_ukf(sensor_positions, sensor_to_cluster, room_centroids)
            
            # Process
            trajectory_df = process_participant(hdf5_path, ukf, sensor_to_cluster)
            
            if trajectory_df.empty:
                print("EMPTY (no valid events)")
                continue
            
            # Save trajectory
            output_path = OUTPUT_DIR / f"{func_id}_trajectory.parquet"
            trajectory_df.to_parquet(output_path, index=False)
            
            elapsed = time.time() - start_time
            print(f"OK ({len(trajectory_df)} events in {elapsed:.1f}s)")
            
            results.append({
                'func_id': func_id,
                'events': len(trajectory_df),
                'duration_s': elapsed,
                'output_path': str(output_path)
            })
            
        except Exception as e:
            print(f"FAILED: {e}")
            results.append({
                'func_id': func_id,
                'events': 0,
                'duration_s': 0,
                'error': str(e)
            })
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    results_df = pd.DataFrame(results)
    successful = results_df[results_df['events'] > 0]
    
    print(f"Successfully processed: {len(successful)}/{len(hdf5_files)} participants")
    print(f"Total events processed: {successful['events'].sum():,}")
    print(f"Total processing time: {results_df['duration_s'].sum():.1f}s")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Save summary
    summary_path = OUTPUT_DIR / "processing_summary.csv"
    results_df.to_csv(summary_path, index=False)
    print(f"Summary saved: {summary_path}")
    
    print(f"\nCompleted: {datetime.now()}")

if __name__ == "__main__":
    main()
