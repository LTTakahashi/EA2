"""
Visual Exploration: High vs Low Tortuosity Trajectories

Not to prove anything. Just to look.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, "./src")

# Configuration
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load coherence features
features_df = pd.read_csv(DATA_DIR / "validation_results" / "coherence_features.csv")

# Find high and low tortuosity participants
features_sorted = features_df.dropna(subset=['path_tortuosity']).sort_values('path_tortuosity')

n_each = 4  # Look at 4 from each end

low_tort = features_sorted.head(n_each)
high_tort = features_sorted.tail(n_each)

print("="*60)
print("VISUAL EXPLORATION: TRAJECTORY PATTERNS")
print("="*60)

print(f"\nLow Tortuosity (more direct paths):")
for _, row in low_tort.iterrows():
    print(f"  {row['func_id']}: tortuosity = {row['path_tortuosity']:.2f}")

print(f"\nHigh Tortuosity (more wandering paths):")
for _, row in high_tort.iterrows():
    print(f"  {row['func_id']}: tortuosity = {row['path_tortuosity']:.2f}")

def plot_trajectory_sample(func_id: str, ax, title_suffix="", max_points=5000):
    """Plot a sample of trajectory for visual inspection."""
    traj_path = TRAJ_DIR / f"{func_id}_trajectory_aligned.parquet"
    if not traj_path.exists():
        ax.text(0.5, 0.5, "No data", ha='center', va='center')
        return
    
    df = pd.read_parquet(traj_path)
    
    # Sample if too large
    if len(df) > max_points:
        step = len(df) // max_points
        df = df.iloc[::step]
    
    # Color by time
    colors = np.linspace(0, 1, len(df))
    
    ax.scatter(df['x'], df['y'], c=colors, cmap='viridis', s=1, alpha=0.5)
    ax.plot(df['x'].iloc[0], df['y'].iloc[0], 'go', markersize=8, label='start')
    ax.plot(df['x'].iloc[-1], df['y'].iloc[-1], 'ro', markersize=8, label='end')
    
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f"{func_id} {title_suffix}")
    ax.set_aspect('equal', adjustable='box')

def plot_velocity_distribution(func_id: str, ax):
    """Plot velocity distribution for a participant."""
    traj_path = TRAJ_DIR / f"{func_id}_trajectory_aligned.parquet"
    if not traj_path.exists():
        return
    
    df = pd.read_parquet(traj_path)
    
    ax.hist(df['velocity_magnitude'], bins=50, alpha=0.7, density=True)
    ax.axvline(df['velocity_magnitude'].mean(), color='red', linestyle='--', label='mean')
    ax.set_xlabel('Velocity')
    ax.set_ylabel('Density')
    ax.set_title(f"{func_id} velocity dist")
    ax.set_xlim(0, df['velocity_magnitude'].quantile(0.95))

# Create comparison figure
print("\nCreating trajectory visualizations...")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle("Low Tortuosity (Top) vs High Tortuosity (Bottom)", fontsize=14)

# Plot low tortuosity
for i, (_, row) in enumerate(low_tort.iterrows()):
    if i < 4:
        plot_trajectory_sample(row['func_id'], axes[0, i], f"τ={row['path_tortuosity']:.1f}")

# Plot high tortuosity
for i, (_, row) in enumerate(high_tort.iterrows()):
    if i < 4:
        plot_trajectory_sample(row['func_id'], axes[1, i], f"τ={row['path_tortuosity']:.1f}")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "trajectory_comparison.png", dpi=150)
print(f"  Saved: {OUTPUT_DIR / 'trajectory_comparison.png'}")

# Create velocity distribution comparison
fig2, axes2 = plt.subplots(2, 4, figsize=(16, 6))
fig2.suptitle("Velocity Distributions: Low Tortuosity (Top) vs High Tortuosity (Bottom)", fontsize=14)

for i, (_, row) in enumerate(low_tort.iterrows()):
    if i < 4:
        plot_velocity_distribution(row['func_id'], axes2[0, i])

for i, (_, row) in enumerate(high_tort.iterrows()):
    if i < 4:
        plot_velocity_distribution(row['func_id'], axes2[1, i])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "velocity_distributions.png", dpi=150)
print(f"  Saved: {OUTPUT_DIR / 'velocity_distributions.png'}")

# Create detailed single-participant views
print("\nCreating detailed views for extreme cases...")

# Most direct (lowest tortuosity)
most_direct = low_tort.iloc[0]
# Most wandering (highest tortuosity)
most_wandering = high_tort.iloc[-1]

fig3, axes3 = plt.subplots(1, 2, figsize=(14, 6))

for ax, (func_id, label) in zip(axes3, [(most_direct['func_id'], 'Most Direct'), 
                                         (most_wandering['func_id'], 'Most Wandering')]):
    traj_path = TRAJ_DIR / f"{func_id}_trajectory_aligned.parquet"
    df = pd.read_parquet(traj_path)
    
    # Sample for visibility
    if len(df) > 3000:
        df = df.iloc[::len(df)//3000]
    
    # Plot with time coloring
    scatter = ax.scatter(df['x'], df['y'], c=range(len(df)), cmap='plasma', s=2, alpha=0.6)
    ax.plot(df['x'].iloc[0], df['y'].iloc[0], 'g^', markersize=12, label='start', zorder=5)
    ax.plot(df['x'].iloc[-1], df['y'].iloc[-1], 'rv', markersize=12, label='end', zorder=5)
    
    tort_val = features_df[features_df['func_id'] == func_id]['path_tortuosity'].values[0]
    ax.set_title(f"{label}: {func_id}\nTortuosity = {tort_val:.1f}")
    ax.set_xlabel('x position')
    ax.set_ylabel('y position')
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    
    plt.colorbar(scatter, ax=ax, label='Time progression')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "extreme_comparison.png", dpi=150)
print(f"  Saved: {OUTPUT_DIR / 'extreme_comparison.png'}")

# Print some qualitative observations
print("\n" + "="*60)
print("WHAT DO WE SEE?")
print("="*60)

print("""
Look at the saved images in:
  {output_dir}

Questions to hold while looking:
  - Do the high-tortuosity paths look 'worse' or just 'different'?
  - Is one pattern clearly 'searching' and the other 'purposeful'?  
  - Or is the difference more subtle?
  - What assumptions did we bring about what 'good' movement looks like?
""".format(output_dir=OUTPUT_DIR))

# Also print raw trajectory stats for comparison
print("\nTrajectory Statistics:")
print("-" * 60)

for label, group in [("Low Tortuosity", low_tort), ("High Tortuosity", high_tort)]:
    print(f"\n{label}:")
    for _, row in group.iterrows():
        traj_path = TRAJ_DIR / f"{row['func_id']}_trajectory_aligned.parquet"
        if traj_path.exists():
            df = pd.read_parquet(traj_path)
            duration = (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600
            print(f"  {row['func_id']}: {len(df):,} points, {duration:.1f} hours, "
                  f"mean_vel={df['velocity_magnitude'].mean():.4f}")

print("\nDone. Go look at the images.")
