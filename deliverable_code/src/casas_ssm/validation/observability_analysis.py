"""
Observability Analysis Tools (Phase 2.6 Enhancement).

Analyzes when and where the UKF has sufficient information to estimate state.

Key Questions:
1. Coverage: What % of apartment is within sensor radii?
2. Dead Zones: Where can the person be "invisible" to sensors?
3. Temporal Gaps: How long between sensor firings?
4. Degradation: How does uncertainty grow during gaps?

Based on:
- Observability Gramian for linear systems
- Coverage analysis for sensor networks
- Geometric Dilution of Precision (GDOP) concepts
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection


@dataclass
class ObservabilityMetrics:
    """Results from observability analysis."""
    coverage_fraction: float  # % of area covered by sensors
    dead_zones: List[np.ndarray]  # Uncovered regions
    mean_gap_duration: float  # Average time between events (seconds)
    max_gap_duration: float  # Longest gap (seconds)
    gap_histogram: np.ndarray  # Distribution of gaps
    num_long_gaps: int  # Gaps > threshold (e.g., 30 min)
    uncertainty_growth: Optional[Dict[str, float]] = None  # How P grows during gaps


def compute_sensor_coverage(
    sensor_locations: Dict[str, np.ndarray],
    sensor_radii: Dict[str, float],
    apartment_bounds: Tuple[float, float, float, float],
    grid_resolution: float = 0.5
) -> Tuple[float, np.ndarray]:
    """
    Compute spatial coverage of sensor network.

    Args:
        sensor_locations: Dict mapping sensor_id -> [x, y]
        sensor_radii: Dict mapping sensor_id -> radius (meters)
        apartment_bounds: (x_min, x_max, y_min, y_max) in meters
        grid_resolution: Grid cell size for coverage map

    Returns:
        coverage_fraction: % of apartment covered (0-1)
        coverage_map: 2D boolean array (covered cells = True)

    Example:
        >>> sensors = {'M001': np.array([5, 5]), 'M002': np.array([10, 5])}
        >>> radii = {'M001': 2.0, 'M002': 2.0}
        >>> coverage, map = compute_sensor_coverage(sensors, radii, (0, 15, 0, 10))
        >>> print(f"Coverage: {coverage * 100:.1f}%")
    """
    x_min, x_max, y_min, y_max = apartment_bounds

    # Create grid
    x_grid = np.arange(x_min, x_max, grid_resolution)
    y_grid = np.arange(y_min, y_max, grid_resolution)
    X, Y = np.meshgrid(x_grid, y_grid)

    # Initialize coverage map
    coverage_map = np.zeros_like(X, dtype=bool)

    # Mark cells within sensor radii
    for sensor_id, location in sensor_locations.items():
        radius = sensor_radii.get(sensor_id, 2.0)  # Default 2m
        dist_sq = (X - location[0])**2 + (Y - location[1])**2
        coverage_map |= (dist_sq <= radius**2)

    coverage_fraction = np.sum(coverage_map) / coverage_map.size

    return coverage_fraction, coverage_map


def analyze_temporal_gaps(
    event_times: pd.Series,
    long_gap_threshold: float = 1800.0,  # 30 minutes in seconds
    verbose: bool = True
) -> ObservabilityMetrics:
    """
    Analyze temporal gaps between sensor events.

    Args:
        event_times: Series of event timestamps
        long_gap_threshold: Threshold for "long gap" (seconds)
        verbose: Print summary

    Returns:
        ObservabilityMetrics with gap statistics

    Notes:
        Long gaps (>30 min) often indicate:
        - Sleep periods (expected)
        - Sitting still (reading, watching TV)
        - Sensor malfunction (unexpected)
    """
    # Compute inter-event times
    event_times = event_times.sort_values()
    gaps = event_times.diff().dt.total_seconds().dropna()

    # Filter out first event gap (often large)
    gaps = gaps[gaps > 0]

    mean_gap = gaps.mean()
    max_gap = gaps.max()
    num_long_gaps = (gaps > long_gap_threshold).sum()

    # Histogram
    bins = [0, 1, 5, 10, 30, 60, 300, 1800, 3600, np.inf]  # seconds
    gap_hist, _ = np.histogram(gaps, bins=bins)

    if verbose:
        print("\n" + "="*70)
        print("TEMPORAL GAP ANALYSIS")
        print("="*70)
        print(f"Total events: {len(event_times)}")
        print(f"Mean gap: {mean_gap:.2f} seconds ({mean_gap/60:.1f} min)")
        print(f"Max gap: {max_gap:.2f} seconds ({max_gap/60:.1f} min)")
        print(f"Long gaps (>{long_gap_threshold/60:.0f} min): {num_long_gaps}")

        print(f"\nGap Distribution:")
        labels = ['<1s', '1-5s', '5-10s', '10-30s', '30-60s', '1-5min', '5-30min', '30-60min', '>1hr']
        for label, count in zip(labels, gap_hist):
            pct = (count / len(gaps)) * 100
            print(f"  {label:10s}: {count:6d} ({pct:5.1f}%)")

        print("="*70)

    metrics = ObservabilityMetrics(
        coverage_fraction=0.0,  # Not computed here
        dead_zones=[],
        mean_gap_duration=mean_gap,
        max_gap_duration=max_gap,
        gap_histogram=gap_hist,
        num_long_gaps=num_long_gaps
    )

    return metrics


def analyze_uncertainty_growth(
    trajectory_df: pd.DataFrame,
    gap_threshold: float = 60.0,
    verbose: bool = True
) -> Dict[str, float]:
    """
    Analyze how filter uncertainty grows during observation gaps.

    Args:
        trajectory_df: DataFrame with columns [time_offset, uncertainty]
        gap_threshold: Minimum gap duration to analyze (seconds)
        verbose: Print results

    Returns:
        Dict with uncertainty growth statistics

    Notes:
        During gaps, P(t) grows as:
        P(t+dt) = F P(t) F^T + Q(dt)

        For OU model with theta=0.5, position uncertainty grows ~exponentially
        until saturation.
    """
    if 'uncertainty' not in trajectory_df.columns:
        print("Warning: No 'uncertainty' column in trajectory DataFrame")
        return {}

    # Find gaps
    time_diffs = trajectory_df['time_offset'].diff()
    gap_mask = time_diffs > gap_threshold

    if gap_mask.sum() == 0:
        if verbose:
            print("No gaps longer than threshold found.")
        return {}

    # Analyze uncertainty before/after gaps
    gap_indices = np.where(gap_mask)[0]

    uncertainty_before = []
    uncertainty_after = []
    gap_durations = []

    for idx in gap_indices:
        if idx > 0 and idx < len(trajectory_df):
            uncertainty_before.append(trajectory_df.iloc[idx - 1]['uncertainty'])
            uncertainty_after.append(trajectory_df.iloc[idx]['uncertainty'])
            gap_durations.append(time_diffs.iloc[idx])

    if len(uncertainty_before) == 0:
        return {}

    uncertainty_before = np.array(uncertainty_before)
    uncertainty_after = np.array(uncertainty_after)
    gap_durations = np.array(gap_durations)

    # Compute growth rate
    growth_factor = uncertainty_after / (uncertainty_before + 1e-6)
    mean_growth = np.mean(growth_factor)
    max_growth = np.max(growth_factor)

    # Correlation: gap duration vs uncertainty growth
    correlation = np.corrcoef(gap_durations, growth_factor)[0, 1]

    results = {
        'mean_growth_factor': float(mean_growth),
        'max_growth_factor': float(max_growth),
        'correlation_gap_vs_growth': float(correlation),
        'num_gaps_analyzed': len(gap_durations)
    }

    if verbose:
        print("\n" + "="*70)
        print("UNCERTAINTY GROWTH DURING GAPS")
        print("="*70)
        print(f"Gaps analyzed: {results['num_gaps_analyzed']}")
        print(f"Mean uncertainty growth: {mean_growth:.2f}x")
        print(f"Max uncertainty growth: {max_growth:.2f}x")
        print(f"Correlation (gap duration vs growth): {correlation:.3f}")
        print("="*70)

    return results


def plot_coverage_map(
    sensor_locations: Dict[str, np.ndarray],
    sensor_radii: Dict[str, float],
    apartment_bounds: Tuple[float, float, float, float],
    trajectory: Optional[pd.DataFrame] = None,
    save_path: Optional[str] = None
):
    """
    Visualize sensor coverage and optional trajectory.

    Args:
        sensor_locations: Dict mapping sensor_id -> [x, y]
        sensor_radii: Dict mapping sensor_id -> radius
        apartment_bounds: (x_min, x_max, y_min, y_max)
        trajectory: Optional trajectory DataFrame with [true_x, true_y]
        save_path: Optional save path

    Creates:
        - Sensor coverage circles
        - Dead zones (uncovered areas)
        - Trajectory overlay (if provided)
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    x_min, x_max, y_min, y_max = apartment_bounds

    # Compute coverage map
    coverage_fraction, coverage_map = compute_sensor_coverage(
        sensor_locations, sensor_radii, apartment_bounds, grid_resolution=0.5
    )

    # Plot coverage map
    x_grid = np.linspace(x_min, x_max, coverage_map.shape[1])
    y_grid = np.linspace(y_min, y_max, coverage_map.shape[0])

    ax.imshow(
        coverage_map,
        extent=[x_min, x_max, y_min, y_max],
        origin='lower',
        cmap='Greens',
        alpha=0.3
    )

    # Plot sensor circles
    for sensor_id, location in sensor_locations.items():
        radius = sensor_radii.get(sensor_id, 2.0)
        circle = Circle(location, radius, fill=False, edgecolor='blue', linewidth=1.5, alpha=0.6)
        ax.add_patch(circle)
        ax.plot(location[0], location[1], 'bo', markersize=8)
        ax.text(location[0], location[1], sensor_id, fontsize=8, ha='center', va='bottom')

    # Plot trajectory (if provided)
    if trajectory is not None and 'true_x' in trajectory.columns:
        ax.plot(
            trajectory['true_x'],
            trajectory['true_y'],
            'r-',
            alpha=0.5,
            linewidth=2,
            label='True Trajectory'
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_title(f'Sensor Coverage Map (Coverage: {coverage_fraction*100:.1f}%)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved coverage map: {save_path}")

    return fig, coverage_fraction


def identify_dead_zones(
    coverage_map: np.ndarray,
    apartment_bounds: Tuple[float, float, float, float],
    grid_resolution: float = 0.5,
    min_area: float = 1.0
) -> List[Dict]:
    """
    Identify contiguous uncovered regions (dead zones).

    Args:
        coverage_map: 2D boolean array from compute_sensor_coverage()
        apartment_bounds: (x_min, x_max, y_min, y_max)
        grid_resolution: Grid cell size
        min_area: Minimum area (m^2) to report

    Returns:
        List of dicts with dead zone info: {area, centroid, bbox}
    """
    from scipy import ndimage

    # Find connected components of uncovered cells
    uncovered = ~coverage_map
    labeled, num_features = ndimage.label(uncovered)

    x_min, x_max, y_min, y_max = apartment_bounds

    dead_zones = []

    for region_id in range(1, num_features + 1):
        region_mask = (labeled == region_id)
        region_area = np.sum(region_mask) * (grid_resolution ** 2)

        if region_area < min_area:
            continue

        # Compute centroid
        y_indices, x_indices = np.where(region_mask)
        centroid_x = x_min + np.mean(x_indices) * grid_resolution
        centroid_y = y_min + np.mean(y_indices) * grid_resolution

        dead_zones.append({
            'area': region_area,
            'centroid': np.array([centroid_x, centroid_y]),
            'num_cells': np.sum(region_mask)
        })

    return dead_zones


def comprehensive_observability_report(
    sensor_locations: Dict[str, np.ndarray],
    sensor_radii: Dict[str, float],
    event_stream: pd.DataFrame,
    apartment_bounds: Tuple[float, float, float, float],
    trajectory_df: Optional[pd.DataFrame] = None,
    save_dir: Optional[str] = None
) -> Dict:
    """
    Generate comprehensive observability report.

    Args:
        sensor_locations: Sensor positions
        sensor_radii: Sensor coverage radii
        event_stream: Event DataFrame with 'timestamp' column
        apartment_bounds: Apartment dimensions
        trajectory_df: Optional trajectory with 'uncertainty' column
        save_dir: Optional directory to save plots

    Returns:
        Dict with all observability metrics
    """
    print("\n" + "="*70)
    print("COMPREHENSIVE OBSERVABILITY ANALYSIS")
    print("="*70)

    # 1. Spatial Coverage
    print("\n[1/3] Analyzing Spatial Coverage...")
    coverage_fraction, coverage_map = compute_sensor_coverage(
        sensor_locations, sensor_radii, apartment_bounds
    )

    dead_zones = identify_dead_zones(coverage_map, apartment_bounds)

    print(f"Coverage: {coverage_fraction * 100:.1f}%")
    print(f"Dead zones (>1 m²): {len(dead_zones)}")

    # 2. Temporal Gaps
    print("\n[2/3] Analyzing Temporal Gaps...")
    gap_metrics = analyze_temporal_gaps(event_stream['timestamp'])

    # 3. Uncertainty Growth
    uncertainty_growth = None
    if trajectory_df is not None:
        print("\n[3/3] Analyzing Uncertainty Growth...")
        uncertainty_growth = analyze_uncertainty_growth(trajectory_df)

    # Generate plots
    if save_dir:
        from pathlib import Path
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        plot_coverage_map(
            sensor_locations, sensor_radii, apartment_bounds,
            trajectory=event_stream if 'true_x' in event_stream.columns else None,
            save_path=str(save_dir / 'coverage_map.png')
        )

    # Compile report
    report = {
        'spatial_coverage': {
            'coverage_fraction': coverage_fraction,
            'num_sensors': len(sensor_locations),
            'dead_zones': dead_zones
        },
        'temporal_gaps': {
            'mean_gap': gap_metrics.mean_gap_duration,
            'max_gap': gap_metrics.max_gap_duration,
            'num_long_gaps': gap_metrics.num_long_gaps
        },
        'uncertainty_growth': uncertainty_growth
    }

    print("\n" + "="*70)
    print("OBSERVABILITY REPORT COMPLETE")
    print("="*70)

    return report
