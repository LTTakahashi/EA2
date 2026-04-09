"""
Filter Consistency Tests (Phase 2.6 Enhancement).

Implements:
1. NEES (Normalized Estimation Error Squared): Checks if uncertainty bounds are realistic
2. NIS (Normalized Innovation Squared): Checks if measurements match predictions
3. Chi-Squared Tests: Statistical validation of consistency

Based on:
- Bar-Shalom, Y., et al. "Estimation with Applications to Tracking and Navigation" (2001)
- Simon, D. "Optimal State Estimation" (2006)
"""

import numpy as np
from scipy import stats
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class ConsistencyMetrics:
    """Results from filter consistency analysis."""
    nees_values: np.ndarray  # NEES at each time step
    nis_values: np.ndarray   # NIS at each time step (if measurements available)
    nees_mean: float         # Average NEES
    nees_ci: Tuple[float, float]  # 95% confidence interval for NEES
    nees_consistent: bool    # True if filter is consistent
    nis_mean: Optional[float] = None
    nis_ci: Optional[Tuple[float, float]] = None
    nis_consistent: Optional[bool] = None
    num_samples: int = 0
    state_dim: int = 0


def compute_nees(
    true_states: np.ndarray,
    estimated_states: np.ndarray,
    covariances: np.ndarray
) -> np.ndarray:
    """
    Compute Normalized Estimation Error Squared (NEES).

    NEES tests if the filter's uncertainty estimates (P) are consistent
    with actual errors (x_true - x_est).

    Formula:
        NEES(t) = (x_true - x_est)^T P^{-1} (x_true - x_est)

    If the filter is consistent, NEES should be Chi-Squared distributed
    with n degrees of freedom (where n = state dimension).

    Args:
        true_states: (N, n) array of ground truth states
        estimated_states: (N, n) array of filter estimates
        covariances: (N, n, n) array of covariance matrices

    Returns:
        (N,) array of NEES values

    Notes:
        - NEES should average to n (state dimension)
        - If NEES >> n: filter is overconfident (P too small)
        - If NEES << n: filter is underconfident (P too large)
    """
    N, n = true_states.shape
    nees = np.zeros(N)

    for t in range(N):
        error = true_states[t] - estimated_states[t]
        P_inv = np.linalg.inv(covariances[t])
        nees[t] = error.T @ P_inv @ error

    return nees


def compute_nis(
    innovations: np.ndarray,
    innovation_covariances: np.ndarray
) -> np.ndarray:
    """
    Compute Normalized Innovation Squared (NIS).

    NIS tests if measurement residuals are consistent with predicted
    measurement uncertainty.

    Formula:
        NIS(t) = y(t)^T S^{-1} y(t)

    where:
        y(t) = z_measured - z_predicted (innovation/residual)
        S = H P H^T + R (innovation covariance)

    If the filter is consistent, NIS should be Chi-Squared distributed
    with m degrees of freedom (where m = measurement dimension).

    Args:
        innovations: (N, m) array of measurement residuals
        innovation_covariances: (N, m, m) array of innovation covariances

    Returns:
        (N,) array of NIS values
    """
    N, m = innovations.shape
    nis = np.zeros(N)

    for t in range(N):
        y = innovations[t]
        if innovation_covariances.ndim == 3:
            S_inv = np.linalg.inv(innovation_covariances[t])
        else:
            # Scalar case
            S_inv = 1.0 / innovation_covariances[t]
            y = np.array([y])

        if m == 1:
            nis[t] = y[0]**2 * S_inv if np.isscalar(S_inv) else y.T @ S_inv @ y
        else:
            nis[t] = y.T @ S_inv @ y

    return nis


def chi_squared_test(
    values: np.ndarray,
    dof: int,
    alpha: float = 0.05
) -> Tuple[float, Tuple[float, float], bool]:
    """
    Perform Chi-Squared consistency test.

    Under the null hypothesis (filter is consistent), the test statistic
    should lie within the (alpha/2, 1-alpha/2) confidence interval.

    Args:
        values: NEES or NIS values (N samples)
        dof: Degrees of freedom (state dim for NEES, meas dim for NIS)
        alpha: Significance level (default 0.05 for 95% CI)

    Returns:
        mean_value: Sample mean
        ci: (lower, upper) confidence bounds
        is_consistent: True if mean lies within CI
    """
    N = len(values)
    mean_value = np.mean(values)

    # Confidence interval for Chi-Squared with dof degrees of freedom
    # Sum of N Chi-Squared(dof) random variables ~ Chi-Squared(N*dof)
    # Divide by N to get per-sample bounds
    lower = stats.chi2.ppf(alpha/2, N * dof) / N
    upper = stats.chi2.ppf(1 - alpha/2, N * dof) / N

    is_consistent = lower <= mean_value <= upper

    return mean_value, (lower, upper), is_consistent


def analyze_filter_consistency(
    true_states: np.ndarray,
    estimated_states: np.ndarray,
    covariances: np.ndarray,
    innovations: Optional[np.ndarray] = None,
    innovation_covariances: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    verbose: bool = True
) -> ConsistencyMetrics:
    """
    Comprehensive filter consistency analysis.

    Performs NEES and NIS tests with Chi-Squared validation.

    Args:
        true_states: (N, n) ground truth trajectory
        estimated_states: (N, n) filter estimates
        covariances: (N, n, n) filter covariances
        innovations: (N, m) measurement residuals (optional)
        innovation_covariances: (N, m, m) innovation covariances (optional)
        alpha: Significance level (default 0.05)
        verbose: Print detailed report

    Returns:
        ConsistencyMetrics with NEES/NIS results

    Example:
        >>> metrics = analyze_filter_consistency(
        ...     true_states=ground_truth,
        ...     estimated_states=filter_output,
        ...     covariances=filter_covariances
        ... )
        >>> print(f"NEES: {metrics.nees_mean:.2f} (Consistent: {metrics.nees_consistent})")
    """
    N, n = true_states.shape

    # Compute NEES
    nees = compute_nees(true_states, estimated_states, covariances)
    nees_mean, nees_ci, nees_consistent = chi_squared_test(nees, n, alpha)

    # Compute NIS (if measurements provided)
    nis = None
    nis_mean = None
    nis_ci = None
    nis_consistent = None

    if innovations is not None and innovation_covariances is not None:
        nis = compute_nis(innovations, innovation_covariances)
        m = innovations.shape[1] if innovations.ndim > 1 else 1
        nis_mean, nis_ci, nis_consistent = chi_squared_test(nis, m, alpha)

    # Report
    if verbose:
        print("\n" + "="*70)
        print("FILTER CONSISTENCY ANALYSIS")
        print("="*70)
        print(f"\nSamples: {N}")
        print(f"State Dimension: {n}")
        print(f"Significance Level: {alpha} (95% confidence)")

        print(f"\n--- NEES Test ---")
        print(f"Mean NEES: {nees_mean:.3f}")
        print(f"Expected: {n:.3f} (state dimension)")
        print(f"95% CI: [{nees_ci[0]:.3f}, {nees_ci[1]:.3f}]")
        print(f"Status: {'✓ CONSISTENT' if nees_consistent else '✗ INCONSISTENT'}")

        if nees_mean > nees_ci[1]:
            print(f"  → Filter is OVERCONFIDENT (uncertainty too small)")
        elif nees_mean < nees_ci[0]:
            print(f"  → Filter is UNDERCONFIDENT (uncertainty too large)")

        if nis is not None:
            print(f"\n--- NIS Test ---")
            print(f"Mean NIS: {nis_mean:.3f}")
            print(f"Expected: {m:.3f} (measurement dimension)")
            print(f"95% CI: [{nis_ci[0]:.3f}, {nis_ci[1]:.3f}]")
            print(f"Status: {'✓ CONSISTENT' if nis_consistent else '✗ INCONSISTENT'}")

        print("="*70)

    return ConsistencyMetrics(
        nees_values=nees,
        nis_values=nis if nis is not None else np.array([]),
        nees_mean=nees_mean,
        nees_ci=nees_ci,
        nees_consistent=nees_consistent,
        nis_mean=nis_mean,
        nis_ci=nis_ci,
        nis_consistent=nis_consistent,
        num_samples=N,
        state_dim=n
    )


def plot_consistency_results(
    metrics: ConsistencyMetrics,
    save_path: Optional[str] = None
):
    """
    Visualize NEES and NIS over time with confidence bounds.

    Args:
        metrics: ConsistencyMetrics from analyze_filter_consistency()
        save_path: Optional path to save figure

    Creates:
        - Time series plot of NEES with Chi-Squared bounds
        - Time series plot of NIS (if available)
    """
    n_plots = 2 if len(metrics.nis_values) > 0 else 1
    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 4 * n_plots))

    if n_plots == 1:
        axes = [axes]

    # NEES Plot
    ax = axes[0]
    ax.plot(metrics.nees_values, label='NEES', alpha=0.7)
    ax.axhline(metrics.nees_mean, color='r', linestyle='--', label=f'Mean: {metrics.nees_mean:.2f}')
    ax.axhline(metrics.nees_ci[0], color='g', linestyle=':', label=f'95% CI')
    ax.axhline(metrics.nees_ci[1], color='g', linestyle=':')
    ax.fill_between(range(len(metrics.nees_values)),
                     metrics.nees_ci[0], metrics.nees_ci[1],
                     alpha=0.2, color='g')
    ax.set_xlabel('Time Step')
    ax.set_ylabel('NEES')
    ax.set_title(f'NEES Test (Consistent: {metrics.nees_consistent})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # NIS Plot (if available)
    if len(metrics.nis_values) > 0:
        ax = axes[1]
        ax.plot(metrics.nis_values, label='NIS', alpha=0.7)
        ax.axhline(metrics.nis_mean, color='r', linestyle='--', label=f'Mean: {metrics.nis_mean:.2f}')
        ax.axhline(metrics.nis_ci[0], color='g', linestyle=':', label=f'95% CI')
        ax.axhline(metrics.nis_ci[1], color='g', linestyle=':')
        ax.fill_between(range(len(metrics.nis_values)),
                         metrics.nis_ci[0], metrics.nis_ci[1],
                         alpha=0.2, color='g')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('NIS')
        ax.set_title(f'NIS Test (Consistent: {metrics.nis_consistent})')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved consistency plot: {save_path}")

    return fig
