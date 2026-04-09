"""
Adversarial Synthetic Data Generator (Phase 2.6 Enhancement).

Generates realistic synthetic trajectories with overlapping class distributions.

Key Differences from Phase 2 Synthetic Data:
- Phase 2: Perfect separation (AUC=1.0) → unrealistic
- Phase 2.6: Controlled overlap (AUC=0.7-0.8) → realistic

Realistic Impairments:
1. Sensor Noise: Missed events, false triggers
2. Behavioral Variance: High intra-class variability
3. Class Overlap: Mild impairment vs healthy boundary is fuzzy
4. Temporal Jitter: Event timing uncertainty
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class AdversarialConfig:
    """Configuration for adversarial synthetic data generation."""
    # Class separation control (AUC target)
    target_auc: float = 0.75  # Target AUC (0.7-0.8 is realistic)

    # Sensor noise
    missed_event_rate: float = 0.1  # 10% events dropped
    false_trigger_rate: float = 0.05  # 5% false positives
    timing_jitter_std: float = 2.0  # seconds

    # Behavioral parameters (overlapping distributions)
    # Key: Use OVERLAPPING parameters to achieve target AUC ~0.75
    healthy_mobility_mean: float = 100.0  # events/day
    healthy_mobility_std: float = 30.0    # INCREASED variance for overlap
    impaired_mobility_mean: float = 75.0  # Closer to healthy (more overlap)
    impaired_mobility_std: float = 35.0   # Higher variance (more erratic)

    healthy_entropy_mean: float = 2.3     # Adjusted for overlap
    healthy_entropy_std: float = 0.5      # INCREASED variance
    impaired_entropy_mean: float = 1.9    # Lower (more repetitive)
    impaired_entropy_std: float = 0.6     # INCREASED variance

    # Trajectory generation
    num_sensors: int = 20
    apartment_size: Tuple[float, float] = (15.0, 10.0)  # meters
    session_duration: float = 86400.0  # 1 day in seconds


def generate_overlapping_feature_distributions(
    n_healthy: int,
    n_impaired: int,
    config: AdversarialConfig,
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate feature vectors with controlled class overlap.

    Creates 2D features: [mobility_score, spatial_entropy]
    with overlapping Gaussian distributions.

    Args:
        n_healthy: Number of healthy samples
        n_impaired: Number of impaired samples
        config: Adversarial configuration
        random_state: Random seed for reproducibility

    Returns:
        features: (n_healthy + n_impaired, 2) array
        labels: (n_healthy + n_impaired,) array (0=healthy, 1=impaired)

    Notes:
        Target AUC is achieved by controlling the distance between
        class means relative to the pooled standard deviation:
        - AUC = 0.5: No separation (d' = 0)
        - AUC = 0.7: Moderate overlap (d' ≈ 0.8)
        - AUC = 0.9: Minimal overlap (d' ≈ 2.0)
    """
    rng = np.random.RandomState(random_state)

    # Healthy class features
    healthy_mobility = rng.normal(
        config.healthy_mobility_mean,
        config.healthy_mobility_std,
        size=n_healthy
    )
    healthy_entropy = rng.normal(
        config.healthy_entropy_mean,
        config.healthy_entropy_std,
        size=n_healthy
    )

    # Impaired class features (with overlap!)
    impaired_mobility = rng.normal(
        config.impaired_mobility_mean,
        config.impaired_mobility_std,
        size=n_impaired
    )
    impaired_entropy = rng.normal(
        config.impaired_entropy_mean,
        config.impaired_entropy_std,
        size=n_impaired
    )

    # Combine
    features = np.vstack([
        np.column_stack([healthy_mobility, healthy_entropy]),
        np.column_stack([impaired_mobility, impaired_entropy])
    ])

    labels = np.concatenate([
        np.zeros(n_healthy),
        np.ones(n_impaired)
    ])

    return features, labels


def inject_sensor_noise(
    events: pd.DataFrame,
    config: AdversarialConfig,
    random_state: Optional[int] = None
) -> pd.DataFrame:
    """
    Add realistic sensor noise to event stream.

    Types of noise:
    1. Missed Events: Random events dropped
    2. False Triggers: Spurious sensor firings
    3. Timing Jitter: Timestamps perturbed

    Args:
        events: DataFrame with columns [timestamp, sensor_id, value]
        config: Adversarial configuration
        random_state: Random seed

    Returns:
        Noisy event stream
    """
    rng = np.random.RandomState(random_state)
    events = events.copy()

    # 1. Missed Events (drop random rows)
    if config.missed_event_rate > 0:
        keep_mask = rng.rand(len(events)) > config.missed_event_rate
        events = events[keep_mask].reset_index(drop=True)

    # 2. Timing Jitter
    if config.timing_jitter_std > 0:
        jitter = rng.normal(0, config.timing_jitter_std, size=len(events))
        events['timestamp'] = events['timestamp'] + pd.to_timedelta(jitter, unit='s')
        events = events.sort_values('timestamp').reset_index(drop=True)

    # 3. False Triggers (inject random events)
    if config.false_trigger_rate > 0:
        n_false = int(len(events) * config.false_trigger_rate)
        if n_false > 0:
            # Sample random sensors and timestamps
            false_sensors = rng.choice(events['sensor_id'].unique(), size=n_false)
            time_range = (events['timestamp'].min(), events['timestamp'].max())
            false_times = pd.to_datetime(
                rng.uniform(
                    time_range[0].value,
                    time_range[1].value,
                    size=n_false
                ),
                unit='ns'
            )

            false_events = pd.DataFrame({
                'timestamp': false_times,
                'sensor_id': false_sensors,
                'value': 1.0
            })

            events = pd.concat([events, false_events], ignore_index=True)
            events = events.sort_values('timestamp').reset_index(drop=True)

    return events


def generate_realistic_trajectory(
    label: int,
    config: AdversarialConfig,
    sensor_locations: Dict[str, np.ndarray],
    random_state: Optional[int] = None
) -> pd.DataFrame:
    """
    Generate a single realistic trajectory with class-specific behavior.

    Args:
        label: 0 (healthy) or 1 (impaired)
        config: Adversarial configuration
        sensor_locations: Dict mapping sensor_id -> [x, y]
        random_state: Random seed

    Returns:
        DataFrame with columns [timestamp, sensor_id, value, true_x, true_y]

    Behavioral Differences:
    - Healthy: Higher mobility, broader spatial coverage, regular patterns
    - Impaired: Lower mobility, restricted zones, erratic timing
    """
    rng = np.random.RandomState(random_state)

    # Sample trajectory parameters based on class
    if label == 0:  # Healthy
        n_events = int(rng.normal(
            config.healthy_mobility_mean,
            config.healthy_mobility_std
        ))
        spatial_coverage = 0.8  # Use 80% of sensors
        regularity = 0.9  # High temporal regularity
    else:  # Impaired
        n_events = int(rng.normal(
            config.impaired_mobility_mean,
            config.impaired_mobility_std
        ))
        spatial_coverage = 0.5  # Use 50% of sensors (restricted)
        regularity = 0.6  # Lower regularity (more erratic)

    n_events = max(50, min(n_events, 500))  # Clamp to reasonable range

    # Select sensor subset (spatial coverage)
    all_sensors = list(sensor_locations.keys())
    n_active_sensors = int(len(all_sensors) * spatial_coverage)
    active_sensors = rng.choice(all_sensors, size=n_active_sensors, replace=False)

    # Generate event times
    if regularity > 0.7:
        # Regular: Poisson-like with circadian rhythm
        times = np.sort(rng.uniform(0, config.session_duration, size=n_events))
    else:
        # Irregular: Bursty (mixture of fast and slow periods)
        n_bursts = rng.randint(5, 15)
        burst_starts = np.sort(rng.uniform(0, config.session_duration, size=n_bursts))
        burst_sizes = rng.multinomial(n_events, np.ones(n_bursts) / n_bursts)

        times = []
        for start, size in zip(burst_starts, burst_sizes):
            burst_times = start + rng.exponential(10, size=size)  # Fast events
            times.extend(burst_times)
        times = np.sort(times)[:n_events]

    # Convert to timestamps
    base_time = pd.Timestamp('2024-01-01 00:00:00')
    timestamps = [base_time + pd.Timedelta(seconds=t) for t in times]

    # Generate sensor sequence (random walk through space)
    sensor_ids = []
    true_positions = []

    current_sensor = rng.choice(active_sensors)
    for _ in range(n_events):
        sensor_ids.append(current_sensor)
        true_positions.append(sensor_locations[current_sensor])

        # Next sensor: random walk (neighbor or random jump)
        if rng.rand() < 0.7:
            # Move to nearby sensor (spatial continuity)
            current_pos = sensor_locations[current_sensor]
            distances = {
                s: np.linalg.norm(current_pos - sensor_locations[s])
                for s in active_sensors
            }
            nearby = sorted(distances.items(), key=lambda x: x[1])[1:4]
            current_sensor = rng.choice([s for s, d in nearby])
        else:
            # Random jump (discontinuity)
            current_sensor = rng.choice(active_sensors)

    # Create DataFrame
    events = pd.DataFrame({
        'timestamp': timestamps,
        'sensor_id': sensor_ids,
        'value': 1.0,
        'true_x': [pos[0] for pos in true_positions],
        'true_y': [pos[1] for pos in true_positions]
    })

    # Inject sensor noise
    events = inject_sensor_noise(events, config, random_state=random_state)

    return events


def generate_adversarial_dataset(
    n_healthy: int = 50,
    n_impaired: int = 50,
    config: Optional[AdversarialConfig] = None,
    random_state: Optional[int] = None
) -> Tuple[Dict[int, pd.DataFrame], np.ndarray]:
    """
    Generate full adversarial dataset with overlapping classes.

    Args:
        n_healthy: Number of healthy trajectories
        n_impaired: Number of impaired trajectories
        config: Adversarial configuration (uses default if None)
        random_state: Random seed for reproducibility

    Returns:
        trajectories: Dict mapping subject_id -> event DataFrame
        labels: (n_healthy + n_impaired,) array of labels

    Example:
        >>> trajectories, labels = generate_adversarial_dataset(
        ...     n_healthy=30, n_impaired=30,
        ...     config=AdversarialConfig(target_auc=0.75)
        ... )
        >>> print(f"Generated {len(trajectories)} subjects")
        >>> print(f"Healthy: {(labels == 0).sum()}, Impaired: {(labels == 1).sum()}")
    """
    if config is None:
        config = AdversarialConfig()

    rng = np.random.RandomState(random_state)

    # Generate sensor layout (grid + random perturbation)
    n_sensors = config.num_sensors
    width, height = config.apartment_size

    sensor_locations = {}
    for i in range(n_sensors):
        # Grid placement with jitter
        col = i % 5
        row = i // 5
        x = (col + 0.5) * width / 5 + rng.uniform(-0.5, 0.5)
        y = (row + 0.5) * height / 4 + rng.uniform(-0.5, 0.5)
        sensor_locations[f'M{i:03d}'] = np.array([x, y])

    # Generate trajectories
    trajectories = {}
    labels = []

    subject_id = 0
    for label in [0, 1]:
        n_subjects = n_healthy if label == 0 else n_impaired

        for _ in range(n_subjects):
            traj = generate_realistic_trajectory(
                label=label,
                config=config,
                sensor_locations=sensor_locations,
                random_state=rng.randint(0, 1000000)
            )
            trajectories[subject_id] = traj
            labels.append(label)
            subject_id += 1

    labels = np.array(labels)

    return trajectories, labels, sensor_locations
