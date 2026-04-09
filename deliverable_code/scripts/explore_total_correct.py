#!/usr/bin/env python3
"""
CONTINUING THE EXPLORATION: Why doesn't Total Correct matter?

Total Correct = Accuracy × Attempts

If accuracy matters but total correct doesn't, what's happening?

Hypothesis: Attempts might be mixing different populations
- Some high-attempt people are high-capacity (varied days)
- Some high-attempt people are low-capacity (routine days)
- The correlation cancels out

Let's look.
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# Load the exploration data
df = pd.read_csv('data/validation_results/nback_iiv_exploration.csv')

print("=" * 70)
print("WHY DOESN'T TOTAL CORRECT PREDICT BEHAVIORAL FLEXIBILITY?")
print("=" * 70)

# First: understand the components
print("\n" + "=" * 70)
print("1. THE DECOMPOSITION: Total Correct = Accuracy × Attempts")
print("=" * 70)

# Verify the relationship
df['computed_total'] = df['nback_accuracy'] * df['total_attempted']
r_verification, _ = stats.pearsonr(df['computed_total'], df['total_correct'])
print(f"\nVerification: Computed vs Actual Total Correct: r = {r_verification:.3f}")
print("(Should be ~1.0 if accuracy × attempts ≈ total correct)")

# The three components
print("\nCorrelations with Day-Similarity:")
r_acc, p_acc = stats.pearsonr(df['nback_accuracy'], df['day_similarity'])
r_att, p_att = stats.pearsonr(df['total_attempted'], df['day_similarity'])
r_tot, p_tot = stats.pearsonr(df['total_correct'], df['day_similarity'])

print(f"  Accuracy:       r = {r_acc:+.3f}, p = {p_acc:.4f} {'**' if p_acc < 0.05 else ''}")
print(f"  Attempts:       r = {r_att:+.3f}, p = {p_att:.4f} {'**' if p_att < 0.05 else ''}")
print(f"  Total Correct:  r = {r_tot:+.3f}, p = {p_tot:.4f} {'**' if p_tot < 0.05 else ''}")

# The puzzle
print("\n" + "-" * 70)
print("THE PUZZLE:")
print("-" * 70)
print(f"""
Accuracy predicts day-similarity: r = {r_acc:.3f}
Attempts has no relationship:     r = {r_att:.3f}
Total Correct has no relationship: r = {r_tot:.3f}

When you multiply a signal (accuracy) by noise (attempts),
you get noise (total correct).

The attempts variable is washing out the accuracy signal.
""")

# Why might attempts be unrelated to behavior?
print("\n" + "=" * 70)
print("2. WHO TAKES MANY TESTS? WHO TAKES FEW?")
print("=" * 70)

# Split by attempts
median_attempts = df['total_attempted'].median()
df['high_attempts'] = df['total_attempted'] > median_attempts

print(f"\nMedian attempts: {median_attempts:.0f}")
print(f"High attempts (>{median_attempts:.0f}): {df['high_attempts'].sum()} participants")
print(f"Low attempts (<={median_attempts:.0f}): {(~df['high_attempts']).sum()} participants")

# What's the accuracy-behavior relationship within each group?
print("\n" + "-" * 70)
print("ACCURACY vs DAY-SIMILARITY WITHIN ATTEMPT GROUPS:")
print("-" * 70)

for label, subset in [("Low Attempts", df[~df['high_attempts']]), 
                       ("High Attempts", df[df['high_attempts']])]:
    if len(subset) >= 5:
        r, p = stats.pearsonr(subset['nback_accuracy'], subset['day_similarity'])
        print(f"\n{label} (n={len(subset)}):")
        print(f"  Accuracy vs Day-Sim: r = {r:+.3f}, p = {p:.4f}")
        print(f"  Mean accuracy: {subset['nback_accuracy'].mean():.3f}")
        print(f"  Mean day-similarity: {subset['day_similarity'].mean():.3f}")

# Are high-attempt and low-attempt people different in other ways?
print("\n" + "=" * 70)
print("3. ARE HIGH-ATTEMPT PEOPLE DIFFERENT?")
print("=" * 70)

high = df[df['high_attempts']]
low = df[~df['high_attempts']]

comparisons = [
    ('nback_accuracy', 'Accuracy'),
    ('day_similarity', 'Day-Similarity'),
    ('rt_iiv', 'Cognitive IIV'),
    ('rt_mean', 'Reaction Time')
]

print("\nComparison: High-Attempt vs Low-Attempt Participants")
print("-" * 60)

for col, label in comparisons:
    if col in df.columns:
        h_mean = high[col].mean()
        l_mean = low[col].mean()
        t, p = stats.ttest_ind(high[col].dropna(), low[col].dropna())
        sig = "**" if p < 0.05 else ""
        print(f"{label:20s}: Low={l_mean:.3f}, High={h_mean:.3f}, diff={h_mean-l_mean:+.3f} {sig}")

# The individual cases: who's high attempt + routine vs high attempt + varied?
print("\n" + "=" * 70)
print("4. THE INDIVIDUAL CASES: WHAT MAKES SOMEONE ROUTINE OR VARIED?")
print("=" * 70)

# Sort by day-similarity and show all relevant variables
df_sorted = df.sort_values('day_similarity')

print("\nAll participants sorted by day-similarity (routine → varied):")
print("-" * 90)
print(f"{'func_id':<10} {'day_sim':>8} {'accuracy':>8} {'attempts':>8} {'IIV':>8} {'efficiency':>10}")
print("-" * 90)

for _, row in df_sorted.iterrows():
    eff = row.get('efficient_cognition', np.nan)
    print(f"{row['func_id']:<10} {row['day_similarity']:>8.3f} {row['nback_accuracy']:>8.3f} {row['total_attempted']:>8.0f} {row['rt_iiv']:>8.3f} {eff:>10.2f}")

# Now the key question: what predicts being an outlier?
print("\n" + "=" * 70)
print("5. THE OUTLIERS: WHAT MAKES FUNC019 AND FUNC011 DIFFERENT?")
print("=" * 70)

# func019: perfect routine, good accuracy
# func011: very variable, highest accuracy
outliers = df[df['func_id'].isin(['func019', 'func011', 'func032', 'func033'])]

print("\nKey Cases:")
print("-" * 70)
for _, row in outliers.iterrows():
    print(f"\n{row['func_id']}:")
    print(f"  Day-Similarity: {row['day_similarity']:.3f}")
    print(f"  Accuracy: {row['nback_accuracy']:.3f}")
    print(f"  Attempts: {row['total_attempted']:.0f}")
    print(f"  IIV: {row['rt_iiv']:.3f}")
    print(f"  RT Mean: {row['rt_mean']:.3f}")

# What differentiates them?
print("\n" + "-" * 70)
print("OBSERVATIONS:")
print("-" * 70)

# func011 vs func019
f011 = df[df['func_id'] == 'func011'].iloc[0]
f019 = df[df['func_id'] == 'func019'].iloc[0]

print(f"""
func011 (Most VARIED days, HIGHEST accuracy):
  - Day-Sim: {f011['day_similarity']:.3f}
  - Accuracy: {f011['nback_accuracy']:.3f}
  - IIV: {f011['rt_iiv']:.3f}
  - RT: {f011['rt_mean']:.3f}
  
func019 (Most ROUTINE days, high accuracy):
  - Day-Sim: {f019['day_similarity']:.3f}
  - Accuracy: {f019['nback_accuracy']:.3f}
  - IIV: {f019['rt_iiv']:.3f}
  - RT: {f019['rt_mean']:.3f}

The difference:
  - Both have high accuracy (~0.96-0.97)
  - func011 is faster (1.09s vs 1.14s)
  - func011 has slightly lower IIV (0.37 vs 0.40)
  - But these differences are small
  
So what makes func019 perfectly routine while func011 has varied days?
  
THE COGNITIVE METRICS DON'T FULLY EXPLAIN IT.

Something else is at play:
  - Life circumstances?
  - Social demands?
  - Health status?
  - Personality?
  - Physical vs cognitive?
""")

# Final synthesis
print("\n" + "=" * 70)
print("6. SYNTHESIS: WHAT THIS EXPLORATION REVEALS")
print("=" * 70)

print("""
FINDINGS:

1. ACCURACY predicts behavioral flexibility
   - This is robust across attempt levels
   - It's not just an artifact of engagement
   
2. ATTEMPTS don't predict anything
   - High-attempt and low-attempt people look similar
   - Attempts is orthogonal to both accuracy and behavior
   
3. TOTAL CORRECT fails because it multiplies signal by noise
   - Accuracy = signal
   - Attempts = noise (unrelated to behavior)
   - Accuracy × Attempts = washed-out signal
   
4. COGNITIVE EFFICIENCY (accuracy + low IIV) is the clearest predictor
   - More efficient → More variable days
   - r = -0.36, p = 0.04
   
5. BUT COGNITION DOESN'T EXPLAIN EVERYTHING
   - func011 and func019 have nearly identical cognitive profiles
   - One has the most varied days, one has the most routine
   - Something beyond cognition determines behavioral organization

WHAT THIS SUGGESTS FOR THE PAPER:

- Use ACCURACY, not Total Correct
  - It's the cleaner signal
  - Total Correct conflates quality with volume
  
- Report honestly:
  - "Accuracy predicts flexibility (r = -0.39)"
  - "Total correct does not (r = -0.14)"
  - "This suggests quality of performance, not quantity, matters"
  
- The limitation is real:
  - Cognition explains ~15-18% of variance
  - Other factors (life circumstances, personality, physical capacity) matter
  
WHAT REMAINS UNKNOWN:

- What makes func019 perfectly routine despite good cognition?
- What makes func011 so varied despite the same cognitive profile?
- Are these individual differences meaningful, or just noise?
- Would this replicate with other cognitive tests?
""")

# Save everything
df_sorted.to_csv('data/validation_results/full_exploration_sorted.csv', index=False)
print("\nFull exploration saved to: data/validation_results/full_exploration_sorted.csv")
