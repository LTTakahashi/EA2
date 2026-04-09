#!/usr/bin/env python3
"""
Generate System Architecture Diagram for Phase 2 Publication.

Creates a professional flowchart showing the complete pipeline:
Phase I → Phase II → Phase 2.6 (UKF+UKS) → Features → Classification
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

def create_box(ax, x, y, width, height, text, color, text_color='white'):
    """Create a fancy box with text."""
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.05",
        edgecolor='black',
        facecolor=color,
        linewidth=1.5,
        zorder=2
    )
    ax.add_patch(box)

    ax.text(
        x + width/2, y + height/2, text,
        ha='center', va='center',
        fontsize=9, fontweight='bold',
        color=text_color,
        zorder=3
    )

def create_arrow(ax, x1, y1, x2, y2):
    """Create a curved arrow between two points."""
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle='->,head_width=0.4,head_length=0.4',
        connectionstyle="arc3,rad=0",
        color='black',
        linewidth=2,
        zorder=1
    )
    ax.add_patch(arrow)

def main():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(-0.5, 14.5)
    ax.set_ylim(-0.5, 8.5)
    ax.axis('off')

    # Color scheme
    color_data = '#3498db'      # Blue - Data
    color_phase1 = '#9b59b6'    # Purple - Phase I
    color_phase2 = '#27ae60'    # Green - Phase II
    color_phase26 = '#e67e22'   # Orange - Phase 2.6
    color_output = '#e74c3c'    # Red - Output

    # Title
    ax.text(7, 8.0, 'System Architecture: Event-Driven SSM for Cognitive Health Monitoring',
            ha='center', va='center', fontsize=14, fontweight='bold')

    # Layer 1: Phase I (Sensor Mapping)
    ax.text(0.5, 6.8, 'Phase I: Sensor Integration', fontsize=10, fontweight='bold', color=color_phase1)
    create_box(ax, 0.5, 5.8, 1.8, 0.8, 'HDF5\nEvents', color_data)
    create_arrow(ax, 2.3, 6.2, 3.0, 6.2)
    create_box(ax, 3.0, 5.8, 2.2, 0.8, 'Hybrid Sensor\nMapper', color_phase1)
    create_arrow(ax, 5.2, 6.2, 5.9, 6.2)
    create_box(ax, 5.9, 5.8, 1.8, 0.8, 'Room\nCentroids', color_data)

    # Layer 2: Phase II UKF (Forward Filter)
    ax.text(0.5, 5.2, 'Phase II: Spatial Inference', fontsize=10, fontweight='bold', color=color_phase2)
    create_box(ax, 0.5, 4.2, 1.8, 0.8, 'Event\nStream', color_data)
    create_arrow(ax, 2.3, 4.6, 3.0, 4.6)

    # UKF with internal predict/update
    create_box(ax, 3.0, 4.2, 2.5, 0.8, 'Unscented Kalman\nFilter (UKF)', color_phase2)
    ax.text(4.25, 3.9, 'Predict | Update', ha='center', fontsize=7, style='italic')

    create_arrow(ax, 5.5, 4.6, 6.2, 4.6)
    create_box(ax, 6.2, 4.2, 2.0, 0.8, 'Filtered\nTrajectory', color_data)

    # Adaptive μ feedback loop
    create_box(ax, 3.0, 3.0, 2.5, 0.6, 'Adaptive μ\n(Room-Aware)', color_phase26, text_color='white')
    arrow_feedback = FancyArrowPatch(
        (7.7, 5.8), (4.25, 3.6),
        arrowstyle='->,head_width=0.3,head_length=0.3',
        connectionstyle="arc3,rad=0.5",
        color=color_phase26,
        linewidth=1.5,
        linestyle='--',
        zorder=1
    )
    ax.add_patch(arrow_feedback)
    ax.text(6.5, 4.2, 'Sensor\nCluster', fontsize=7, color=color_phase26, style='italic')

    # Layer 3: Phase 2.6 UKS (Smoother)
    ax.text(8.5, 5.2, 'Phase 2.6: Refinement', fontsize=10, fontweight='bold', color=color_phase26)
    create_box(ax, 8.5, 4.2, 2.3, 0.8, 'Rauch-Tung-Striebel\nSmoother (UKS)', color_phase26)
    ax.text(9.65, 3.9, 'Backward Pass', ha='center', fontsize=7, style='italic')

    create_arrow(ax, 8.2, 4.6, 8.5, 4.6)
    create_arrow(ax, 10.8, 4.6, 11.3, 4.6)
    create_box(ax, 11.3, 4.2, 2.0, 0.8, 'Smoothed\nTrajectory', color_data)

    # Layer 4: Feature Extraction
    ax.text(0.5, 3.4, 'Feature Engineering', fontsize=10, fontweight='bold', color='#34495e')
    # Arrow from Event Stream box (bottom center) to Feature Extractor (top center)
    create_arrow(ax, 1.4, 4.2, 1.75, 2.6)
    create_box(ax, 0.5, 1.8, 2.5, 0.8, 'Feature Extractor\n20+ Features', '#34495e')

    # Feature categories - positioned clearly below the feature extractor box
    ax.text(0.7, 1.5, 'Feature Types:', fontsize=7, ha='left', fontweight='bold', style='italic')
    ax.text(0.7, 1.25, '• Spatial (n=5)', fontsize=6.5, ha='left')
    ax.text(0.7, 1.05, '• Temporal (n=8)', fontsize=6.5, ha='left')
    ax.text(0.7, 0.85, '• Circadian (n=3)', fontsize=6.5, ha='left')
    ax.text(0.7, 0.65, '• Spectral (n=4)', fontsize=6.5, ha='left')

    # Arrow from Smoothed Trajectory box (bottom center) down towards validation
    create_arrow(ax, 12.3, 4.2, 12.3, 1.3)

    # Layer 5: Classification
    ax.text(8.5, 3.4, 'Diagnostic Classification', fontsize=10, fontweight='bold', color=color_output)
    create_box(ax, 3.3, 1.8, 2.2, 0.8, 'LASSO\nClassifier', color_output)
    ax.text(4.4, 1.45, 'L1 Regularization', ha='center', fontsize=7, style='italic')

    create_arrow(ax, 3.0, 2.2, 3.3, 2.2)
    create_arrow(ax, 5.5, 2.2, 6.2, 2.2)
    create_box(ax, 6.2, 1.8, 2.0, 0.8, 'Diagnosis\nPrediction', color_output)

    # Validation layer
    ax.text(8.5, 1.6, 'Validation (Phase 2.6)', fontsize=9, fontweight='bold', color='#7f8c8d')
    create_box(ax, 8.5, 0.5, 2.0, 0.8, 'NEES/NIS\nTests', '#95a5a6', text_color='black')
    create_box(ax, 10.8, 0.5, 2.5, 0.8, 'LOSO Cross-\nValidation', '#95a5a6', text_color='black')

    # Arrows connecting Smoothed Trajectory to validation boxes
    # From bottom of trajectory arrow to LOSO
    create_arrow(ax, 12.3, 1.3, 12.05, 1.3)
    # From LOSO to NEES/NIS (horizontal connection)
    create_arrow(ax, 10.8, 0.9, 10.5, 0.9)

    # Add legend - moved to upper left to avoid overlap with feature labels
    legend_elements = [
        mpatches.Patch(color=color_data, label='Data'),
        mpatches.Patch(color=color_phase1, label='Phase I (Sensor Mapping)'),
        mpatches.Patch(color=color_phase2, label='Phase II (UKF)'),
        mpatches.Patch(color=color_phase26, label='Phase 2.6 (Adaptive μ + UKS)'),
        mpatches.Patch(color=color_output, label='Classification')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=8, frameon=True,
              bbox_to_anchor=(0.0, 0.95))

    # Adjust layout with padding
    plt.tight_layout(pad=0.5)

    # Save with extra padding to prevent clipping
    output_path = '/home/takahashi/event-driven-ssm-fusion/docs/figures/figure1_architecture.pdf'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.3)
    output_path_png = output_path.replace('.pdf', '.png')
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight', pad_inches=0.3)

    print(f"✓ Architecture diagram saved to:")
    print(f"  - {output_path}")
    print(f"  - {output_path_png}")

    # plt.show()  # Disabled for non-interactive mode

if __name__ == '__main__':
    import os
    os.makedirs('/home/takahashi/event-driven-ssm-fusion/docs/figures', exist_ok=True)
    main()
