#!/usr/bin/env python3
"""
GENUINE EXPLORATION: What does the accuracy vs total correct divergence teach us?

We found:
- Accuracy → day-similarity: r = -0.39, p = 0.02
- Total Correct → day-similarity: r = -0.14, p = 0.44
- Accuracy vs Total Correct: r = 0.30

Instead of trying to "fix" this or prove something, let's explore:
1. What is the relationship between accuracy, total correct, and attempts?
2. Is there a third variable (engagement) lurking?
3. What questions does this open?
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Load the comparison data we just generated
df = pd.read_csv('data/validation_results/day_similarity_nback_comparison.csv')

print("=" * 70)
print("GENUINE EXPLORATION: Understanding the Divergence")
print("=" * 70)

print(f"\nParticipants: {len(df)}")
print(f"\nColumns: {df.columns.tolist()}")

# First, let's understand the structure of what we have
print("\n" + "=" * 70)
print("1. WHAT DO WE ACTUALLY HAVE?")
print("=" * 70)

print("\nBasic statistics:")
print(df[['day_similarity', 'nback_accuracy', 'total_correct', 'total_attempted']].describe())

# The relationship between accuracy and attempts
print("\n" + "=" * 70)
print("2. IS ENGAGEMENT A HIDDEN VARIABLE?")
print("=" * 70)

# How many tests did people take?
print("\nTest-taking frequency (total_attempted):")
print(f"  Min: {df['total_attempted'].min():.0f}")
print(f"  Max: {df['total_attempted'].max():.0f}")
print(f"  Mean: {df['total_attempted'].mean():.0f}")
print(f"  Median: {df['total_attempted'].median():.0f}")

# Is taking more tests associated with higher accuracy?
r_acc_attempts, p = stats.pearsonr(df['nback_accuracy'], df['total_attempted'])
print(f"\nAccuracy vs Attempts: r = {r_acc_attempts:.3f}, p = {p:.4f}")
if p < 0.05:
    print("  → People who take more tests have different accuracy")
else:
    print("  → No relationship: taking more tests ≠ better accuracy")

# Is taking more tests associated with behavioral patterns?
r_sim_attempts, p = stats.pearsonr(df['day_similarity'], df['total_attempted'])
print(f"\nDay-similarity vs Attempts: r = {r_sim_attempts:.3f}, p = {p:.4f}")
if p < 0.05:
    print("  → People who take more tests have different behavioral patterns")
else:
    print("  → No relationship: test-taking frequency ≠ behavioral organization")

print("\n" + "=" * 70)
print("3. CONTROL FOR ENGAGEMENT: PARTIAL CORRELATION")
print("=" * 70)

# What if we partial out the effect of attempts?
from scipy.stats import pearsonr

def partial_correlation(x, y, control):
    """Compute partial correlation controlling for a third variable."""
    # Residualize x and y with respect to control
    x_resid = x - np.polyval(np.polyfit(control, x, 1), control)
    y_resid = y - np.polyval(np.polyfit(control, y, 1), control)
    return pearsonr(x_resid, y_resid)

r_partial, p_partial = partial_correlation(
    df['nback_accuracy'].values,
    df['day_similarity'].values,
    df['total_attempted'].values
)
print(f"\nAccuracy vs Day-Similarity, controlling for Attempts:")
print(f"  r = {r_partial:.3f}, p = {p_partial:.4f}")
print(f"  (Original: r = -0.391)")

if abs(r_partial) < abs(-0.391) * 0.5:
    print("  → Relationship weakens substantially when controlling for engagement")
    print("  → Engagement might be a confound")
else:
    print("  → Relationship holds after controlling for engagement")
    print("  → Accuracy itself (not just engagement) predicts behavioral patterns")

print("\n" + "=" * 70)
print("4. LOOK AT THE INDIVIDUAL CASES")
print("=" * 70)

# Who are the extremes?
print("\nHighest day-similarity (most routine-bound):")
top = df.nlargest(5, 'day_similarity')[['func_id', 'day_similarity', 'nback_accuracy', 'total_attempted']]
print(top.to_string(index=False))

print("\nLowest day-similarity (most variable days):")
bottom = df.nsmallest(5, 'day_similarity')[['func_id', 'day_similarity', 'nback_accuracy', 'total_attempted']]
print(bottom.to_string(index=False))

print("\nWhat do you notice?")

# Is there a floor/ceiling effect?
print("\n" + "=" * 70)
print("5. IS ACCURACY COMPRESSED? (Floor/ceiling effects)")
print("=" * 70)

print(f"\nAccuracy range: {df['nback_accuracy'].min():.3f} to {df['nback_accuracy'].max():.3f}")
high_acc = (df['nback_accuracy'] > 0.95).sum()
print(f"Participants with accuracy > 95%: {high_acc} ({100*high_acc/len(df):.0f}%)")

# Maybe accuracy only varies within a narrow range?
print("\nAccuracy distribution:")
print(f"  10th percentile: {df['nback_accuracy'].quantile(0.10):.3f}")
print(f"  25th percentile: {df['nback_accuracy'].quantile(0.25):.3f}")
print(f"  50th percentile: {df['nback_accuracy'].quantile(0.50):.3f}")
print(f"  75th percentile: {df['nback_accuracy'].quantile(0.75):.3f}")
print(f"  90th percentile: {df['nback_accuracy'].quantile(0.90):.3f}")

print("\n" + "=" * 70)
print("6. WHAT IF WE USE DIFFERENT COGNITIVE METRICS?")
print("=" * 70)

# Load the original n-back data to see what else is available
from pathlib import Path
nback_path = Path("data/n-back_cognitive_scores/func_shape_tests_20251117.xlsx")
if nback_path.exists():
    nback_raw = pd.read_excel(nback_path)
    print(f"\nRaw n-back columns: {nback_raw.columns.tolist()}")
    print("\nOther potentially useful columns:")
    for col in nback_raw.columns:
        if 'reaction' in col.lower() or 'rt' in col.lower() or 'std' in col.lower():
            print(f"  {col}")

print("\n" + "=" * 70)
print("7. THE QUESTIONS THAT ARISE")
print("=" * 70)

print("""
From this exploration, several questions emerge:

QUESTION A: Is "cognitive capacity" best measured by accuracy or by performance stability?
  - Accuracy tells us: how well do you do on average?
  - IIV (intra-individual variability) tells us: how consistent are you?
  - Maybe behavioral organization links to consistency, not average performance

QUESTION B: What does "engagement" mean in this context?
  - Taking more tests could mean: more compliant, more interested, more capable of sustained attention
  - Is sustained engagement itself a marker of cognitive capacity?
  - Or is it something separate that confounds our finding?

QUESTION C: Is the n-back task itself the right measure?
  - N-back measures working memory
  - But behavioral organization might relate to executive function, planning, flexibility
  - Would a different cognitive test show a different pattern?

QUESTION D: What's special about the extreme cases?
  - func019: day_sim = 1.0 (perfectly routine), accuracy = 0.956
  - func033: day_sim = 0.597 (most variable), accuracy = 0.931
  - func011: day_sim = 0.643 (variable), accuracy = 0.972 (highest accuracy!)
  
  The person with the highest accuracy has one of the LOWEST day-similarities.
  This is consistent with our finding — but why?

QUESTION E: Is this about capacity or about life circumstances?
  - Maybe people with varied days have more demands on them
  - Jobs, social obligations, caregiving → more varied patterns
  - Those same people might also perform well cognitively (selection effect)
  
QUESTION F: What would Dr. Dubrawski's "variance is life" predict?
  - He said: more variance → more adaptive capacity
  - Our finding: better accuracy → more variance in days
  - This is consistent: capacity → behavioral flexibility → varied days
  - But total correct doesn't predict variance — why?
""")

# Save exploration for later
df.to_csv('data/validation_results/nback_exploration_full.csv', index=False)
print("\nExploration results saved.")
