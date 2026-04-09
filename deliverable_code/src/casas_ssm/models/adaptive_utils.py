"""
Utilities for Adaptive OU Model (Phase 2.6 Enhancement).

Provides functions to compute room-level centroids from sensor clusters.
"""

import numpy as np
from typing import Dict


def compute_room_centroids(
    sensor_configs: Dict[str, 'SensorConfig'],
    sensor_to_cluster: Dict[str, int]
) -> Dict[int, np.ndarray]:
    """
    Compute spatial centroid for each sensor cluster (room).

    Args:
        sensor_configs: Dict mapping sensor_id -> SensorConfig
        sensor_to_cluster: Dict mapping sensor_id -> cluster_id

    Returns:
        Dict mapping cluster_id -> centroid [x, y]

    Example:
        >>> sensors = {'M001': SensorConfig('M001', [10, 5], radius=2)}
        >>> mapping = {'M001': 0, 'M002': 0, 'D003': 1}
        >>> centroids = compute_room_centroids(sensors, mapping)
        >>> centroids[0]  # Bedroom centroid
        array([12.5, 7.3])
    """
    # Group sensors by cluster
    cluster_sensors = {}
    for sensor_id, cluster_id in sensor_to_cluster.items():
        if sensor_id not in sensor_configs:
            continue  # Skip sensors without spatial info
        if cluster_id not in cluster_sensors:
            cluster_sensors[cluster_id] = []
        cluster_sensors[cluster_id].append(sensor_id)

    # Compute centroid for each cluster
    centroids = {}
    for cluster_id, sensor_ids in cluster_sensors.items():
        positions = np.array([
            sensor_configs[sid].location
            for sid in sensor_ids
            if sid in sensor_configs
        ])

        if len(positions) > 0:
            centroids[cluster_id] = np.mean(positions, axis=0)

    return centroids


def validate_room_centroids(centroids: Dict[int, np.ndarray], verbose: bool = True) -> Dict:
    """
    Validate room centroids for sanity.

    Checks:
    1. All centroids are 2D [x, y]
    2. Centroids are well-separated (min distance > 2m)
    3. No NaNs or Infs

    Args:
        centroids: Dict mapping cluster_id -> [x, y]
        verbose: Print validation report

    Returns:
        Dict with validation metrics
    """
    metrics = {
        'num_rooms': len(centroids),
        'min_separation': float('inf'),
        'max_separation': 0.0,
        'valid': True,
        'warnings': []
    }

    if len(centroids) == 0:
        metrics['valid'] = False
        metrics['warnings'].append("No centroids provided")
        return metrics

    # Check dimensions and validity
    for cluster_id, centroid in centroids.items():
        if centroid.shape != (2,):
            metrics['valid'] = False
            metrics['warnings'].append(f"Cluster {cluster_id}: Invalid shape {centroid.shape}")

        if not np.all(np.isfinite(centroid)):
            metrics['valid'] = False
            metrics['warnings'].append(f"Cluster {cluster_id}: Contains NaN/Inf")

    # Check separation
    cluster_ids = list(centroids.keys())
    for i, id1 in enumerate(cluster_ids):
        for id2 in cluster_ids[i+1:]:
            dist = np.linalg.norm(centroids[id1] - centroids[id2])
            metrics['min_separation'] = min(metrics['min_separation'], dist)
            metrics['max_separation'] = max(metrics['max_separation'], dist)

    if metrics['min_separation'] < 2.0:
        metrics['warnings'].append(
            f"Some rooms are very close (min separation: {metrics['min_separation']:.2f}m)"
        )

    if verbose:
        print(f"\n=== Room Centroid Validation ===")
        print(f"Number of rooms: {metrics['num_rooms']}")
        print(f"Separation range: {metrics['min_separation']:.2f}m to {metrics['max_separation']:.2f}m")
        if metrics['warnings']:
            print(f"Warnings:")
            for w in metrics['warnings']:
                print(f"  - {w}")
        else:
            print(f"Status: All checks passed")

    return metrics
