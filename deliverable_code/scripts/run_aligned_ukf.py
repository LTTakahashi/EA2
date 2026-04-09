"""
Observation Window UKF Processing.

Processes UKF ONLY for time periods where observation sessions exist.
This ensures trajectory/observation timestamp alignment.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import time

sys.path.insert(0, "./src")

from casas_ssm.models.ukf import UnscentedKalmanFilter
from casas_ssm.models.process_model import OrnsteinUhlenbeckModel, ProcessModelConfig
from casas_ssm.models.observation_model import BinarySensorLikelihood, SensorConfig
from casas_ssm.data.observation_loader import ObservationLoader
from gensim.models import Word2Vec
from sklearn.decomposition import PCA

# Configuration
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models" / "hybrid_sensor_mapper"
OUTPUT_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THETA = 0.5
SIGMA = 1.0
SENSOR_RADIUS = 2.0

def load_sensor_mappings():
    with open(MODELS_DIR / "sensor_to_cluster.json", 'r') as f:
        sensor_to_cluster = json.load(f)
    w2v = Word2Vec.load(str(MODELS_DIR / "sensor_embeddings.w2v"))
    return sensor_to_cluster, w2v

def derive_sensor_positions(w2v, sensor_to_cluster):
    sensors = list(w2v.wv.key_to_index.keys())
    embeddings = np.array([w2v.wv[s] for s in sensors])
    
    pca = PCA(n_components=2)
    positions_2d = pca.fit_transform(embeddings)
    positions_2d = positions_2d - positions_2d.min(axis=0)
    max_range = positions_2d.max(axis=0)
    if max_range[0] > 0:
        positions_2d[:, 0] = (positions_2d[:, 0] / max_range[0]) * 10
    if max_range[1] > 0:
        positions_2d[:, 1] = (positions_2d[:, 1] / max_range[1]) * 10
    
    sensor_positions = {s: positions_2d[i] for i, s in enumerate(sensors)}
    
    room_centroids = {}
    for cluster_id in set(sensor_to_cluster.values()):
        cluster_sensors = [s for s, c in sensor_to_cluster.items() if c == cluster_id]
        if cluster_sensors:
            cluster_positions = [sensor_positions[s] for s in cluster_sensors if s in sensor_positions]
            if cluster_positions:
                room_centroids[cluster_id] = np.mean(cluster_positions, axis=0)
    
    return sensor_positions, room_centroids

def create_ukf(sensor_positions, sensor_to_cluster, room_centroids):
    sensor_configs = {
        sensor_id: SensorConfig(sensor_id=sensor_id, location=pos, radius=SENSOR_RADIUS)
        for sensor_id, pos in sensor_positions.items()
    }
    obs_model = BinarySensorLikelihood(sensor_configs)
    
    process_config = ProcessModelConfig(
        theta=THETA, sigma=SIGMA,
        mu=np.array([5.0, 5.0, 0.0, 0.0]),
        adaptive_mu=True, room_centroids=room_centroids
    )
    process_model = OrnsteinUhlenbeckModel(process_config)
    
    initial_state = np.array([5.0, 5.0, 0.0, 0.0])
    initial_cov = np.diag([4.0, 4.0, 1.0, 1.0])
    
    ukf = UnscentedKalmanFilter(
        process_model=process_model,
        observation_model=obs_model,
        initial_state=initial_state,
        initial_cov=initial_cov,
        sensor_to_cluster=sensor_to_cluster
    )
    return ukf

def process_participant_window(hdf5_path, ukf, start_time, end_time):
    """Process UKF for events within a specific time window."""
    trajectory = []
    timestamps = []
    
    store = pd.HDFStore(hdf5_path, mode='r')
    try:
        # Query only events in the window
        events_df = store.select('events', 
                                  where=f"timestamp >= '{start_time}' and timestamp <= '{end_time}'")
        
        if events_df.empty:
            return pd.DataFrame()
        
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
                dt = min(dt, 3600.0)
            
            last_time = current_time
            
            if sensor_id not in ukf.observation_model.sensors:
                continue
            
            ukf.predict(dt, last_sensor_id=last_sensor_id)
            ukf.update(sensor_id, measurement=1.0)
            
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
    df['velocity_magnitude'] = np.sqrt(df['vx']**2 + df['vy']**2)
    
    return df

def main():
    print("="*60)
    print("OBSERVATION-ALIGNED UKF PROCESSING")
    print(f"Started: {datetime.now()}")
    print("="*60)
    
    print("\n[1] Loading sensor mappings...")
    sensor_to_cluster, w2v = load_sensor_mappings()
    sensor_positions, room_centroids = derive_sensor_positions(w2v, sensor_to_cluster)
    print(f"    {len(sensor_positions)} sensors, {len(room_centroids)} rooms")
    
    print("\n[2] Loading observation time windows...")
    obs_loader = ObservationLoader(str(DATA_DIR))
    
    # Load all observations to find time windows per participant
    all_obs = obs_loader.load_all_sessions()
    if all_obs.empty:
        print("ERROR: No observations found!")
        return
    
    # Get time range per participant
    obs_windows = all_obs.groupby('func_id').agg({
        'timestamp': ['min', 'max']
    }).reset_index()
    obs_windows.columns = ['func_id', 'obs_start', 'obs_end']
    print(f"    Found observation windows for {len(obs_windows)} participants")
    
    # Process each participant
    print("\n[3] Processing participants...")
    results = []
    
    for _, row in obs_windows.iterrows():
        func_id = row['func_id']
        obs_start = row['obs_start']
        obs_end = row['obs_end']
        
        # Find corresponding HDF5 file
        hdf5_files = list(PROCESSED_DIR.glob(f"{func_id}*.h5"))
        if not hdf5_files:
            print(f"    {func_id}: No HDF5 file found")
            continue
        
        hdf5_path = hdf5_files[0]
        
        print(f"    {func_id}: Window {obs_start.date()} to {obs_end.date()}...", end=" ", flush=True)
        
        start_time_proc = time.time()
        
        try:
            ukf = create_ukf(sensor_positions, sensor_to_cluster, room_centroids)
            trajectory_df = process_participant_window(hdf5_path, ukf, obs_start, obs_end)
            
            if trajectory_df.empty:
                print("EMPTY")
                continue
            
            output_path = OUTPUT_DIR / f"{func_id}_trajectory_aligned.parquet"
            trajectory_df.to_parquet(output_path, index=False)
            
            elapsed = time.time() - start_time_proc
            print(f"OK ({len(trajectory_df)} events in {elapsed:.1f}s)")
            
            results.append({
                'func_id': func_id,
                'events': len(trajectory_df),
                'obs_start': obs_start,
                'obs_end': obs_end,
                'output_path': str(output_path)
            })
            
        except Exception as e:
            print(f"FAILED: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    results_df = pd.DataFrame(results)
    print(f"Successfully processed: {len(results)}/{len(obs_windows)} participants")
    print(f"Total events processed: {results_df['events'].sum():,}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    results_df.to_csv(OUTPUT_DIR / "processing_summary.csv", index=False)
    print(f"\nCompleted: {datetime.now()}")

if __name__ == "__main__":
    main()
