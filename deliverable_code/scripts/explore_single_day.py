"""
A Single Day: Tracing Life Through Space

What does one day look like in trajectory space?
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from datetime import datetime, timedelta

sys.path.insert(0, "./src")

# Configuration
DATA_DIR = Path("/home/takahashi/event-driven-ssm-fusion/data")
TRAJ_DIR = DATA_DIR / "trajectories_aligned"
OUTPUT_DIR = DATA_DIR / "validation_results" / "visualizations"

# Choose a participant with shorter observation window (func001)
func_id = "func001"

print("="*60)
print(f"A SINGLE DAY: {func_id}")
print("="*60)

# Load trajectory
traj_path = TRAJ_DIR / f"{func_id}_trajectory_aligned.parquet"
df = pd.read_parquet(traj_path)

print(f"\nLoaded {len(df):,} trajectory points")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# Find a complete day with good activity
df['date'] = df['timestamp'].dt.date
df['hour'] = df['timestamp'].dt.hour

daily_counts = df.groupby('date').size()
print(f"\nPoints per day:")
for date, count in daily_counts.items():
    print(f"  {date}: {count:,} points")

# Pick the day with most activity
best_day = daily_counts.idxmax()
print(f"\nVisualizing: {best_day} ({daily_counts[best_day]:,} points)")

# Filter to that day
day_df = df[df['date'] == best_day].copy()

# Create the visualization
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. Full day trajectory
ax = axes[0, 0]
colors = (day_df['timestamp'] - day_df['timestamp'].min()).dt.total_seconds() / 3600  # hours
scatter = ax.scatter(day_df['x'], day_df['y'], c=colors, cmap='viridis', s=3, alpha=0.6)
ax.plot(day_df['x'].iloc[0], day_df['y'].iloc[0], 'g^', markersize=15, label='Day starts', zorder=5)
ax.plot(day_df['x'].iloc[-1], day_df['y'].iloc[-1], 'rv', markersize=15, label='Day ends', zorder=5)
ax.set_title(f"Full Day: {best_day}", fontsize=12)
ax.set_xlabel('x position')
ax.set_ylabel('y position')
ax.legend()
ax.set_aspect('equal')
plt.colorbar(scatter, ax=ax, label='Hour of day')

# 2. Hourly breakdown - 4 six-hour segments
time_segments = [
    (0, 6, "Night (0-6am)"),
    (6, 12, "Morning (6am-12pm)"),
    (12, 18, "Afternoon (12-6pm)"),
    (18, 24, "Evening (6pm-12am)")
]

subplot_positions = [(0, 1), (0, 2), (1, 0), (1, 1)]  # positions for 4 segments

for idx, (start_h, end_h, label) in enumerate(time_segments):
    row, col = subplot_positions[idx]
    ax = axes[row, col]
    
    segment = day_df[(day_df['hour'] >= start_h) & (day_df['hour'] < end_h)]
    
    if len(segment) > 0:
        ax.scatter(segment['x'], segment['y'], 
                  c=(segment['timestamp'] - segment['timestamp'].min()).dt.total_seconds() / 60,
                  cmap='plasma', s=5, alpha=0.7)
        ax.plot(segment['x'].iloc[0], segment['y'].iloc[0], 'g^', markersize=10, zorder=5)
        ax.plot(segment['x'].iloc[-1], segment['y'].iloc[-1], 'rv', markersize=10, zorder=5)
    
    ax.set_title(f"{label}\n({len(segment):,} points)", fontsize=11)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')
    
    # Use same axis limits as full day for comparison
    ax.set_xlim(day_df['x'].min() - 0.5, day_df['x'].max() + 0.5)
    ax.set_ylim(day_df['y'].min() - 0.5, day_df['y'].max() + 0.5)

# 3. Velocity over time
ax = axes[1, 2]
day_df['minutes'] = (day_df['timestamp'] - day_df['timestamp'].min()).dt.total_seconds() / 60
ax.plot(day_df['minutes'], day_df['velocity_magnitude'], alpha=0.5, linewidth=0.5)
ax.set_xlabel('Minutes since midnight')
ax.set_ylabel('Velocity magnitude')
ax.set_title('Movement intensity through the day')

# Mark approximate hour boundaries
for h in range(0, 24, 6):
    ax.axvline(h * 60, color='gray', linestyle='--', alpha=0.3)
    ax.text(h * 60, ax.get_ylim()[1], f'{h}h', ha='center', fontsize=8)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "single_day_exploration.png", dpi=150)
print(f"\nSaved: {OUTPUT_DIR / 'single_day_exploration.png'}")

# Print narrative of the day
print("\n" + "="*60)
print("WHAT HAPPENED THIS DAY?")
print("="*60)

for start_h, end_h, label in time_segments:
    segment = day_df[(day_df['hour'] >= start_h) & (day_df['hour'] < end_h)]
    if len(segment) > 0:
        # Find main position (centroid of points)
        center_x = segment['x'].mean()
        center_y = segment['y'].mean()
        spread = np.sqrt(segment['x'].var() + segment['y'].var())
        mean_vel = segment['velocity_magnitude'].mean()
        
        print(f"\n{label}:")
        print(f"  {len(segment):,} position updates")
        print(f"  Center of activity: ({center_x:.1f}, {center_y:.1f})")
        print(f"  Spatial spread: {spread:.2f}")
        print(f"  Mean velocity: {mean_vel:.4f}")
        
        if spread < 1:
            print(f"  → Mostly stationary (low spread)")
        elif mean_vel > 0.02:
            print(f"  → Active movement")
        else:
            print(f"  → Light activity")

# Copy to artifacts for viewing
import shutil
shutil.copy(OUTPUT_DIR / "single_day_exploration.png", 
            "/home/takahashi/.gemini/antigravity/brain/ab2e7f7b-2b94-45d5-9e59-c29d0d9eea13/single_day_exploration.png")
print(f"\nCopied to artifacts for viewing")
