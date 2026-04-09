#!/usr/bin/env python3
"""
EXPLORATION: Does Cognitive Variability (IIV) relate to Behavioral Variability?

The question: Is there a relationship between:
- How CONSISTENT someone is cognitively (reaction time variability)
- How VARIABLE their daily patterns are (day-similarity)

Possibilities:
1. Consistent cognition → Varied behavior (capacity enables flexibility)
2. Variable cognition → Varied behavior (everything fluctuates together)
3. No relationship (different systems)
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

# Load existing data
df = pd.read_csv('data/validation_results/day_similarity_nback_comparison.csv')

# Load full n-back data with IIV metrics
nback_path = Path("data/n-back_cognitive_scores/func_shape_tests_20251117.xlsx")
nback_raw = pd.read_excel(nback_path)

# Extract func_id
nback_raw['func_id'] = nback_raw['Device'].apply(lambda x: x.split('-')[0] if isinstance(x, str) else x)

# Aggregate IIV metrics per participant
nback_agg = nback_raw.groupby('func_id').agg({
    'All Mean Reaction': 'mean',       # Mean RT across sessions
    'All Std Reaction': 'mean',        # Mean of RT SDs (within-session variability)
    'Correct Mean Reaction': 'mean',
    'Correct Std Reaction': 'mean',
    'Wrong Mean Reaction': 'mean',     
    'Duration (s)': 'mean'
}).reset_index()

nback_agg = nback_agg.rename(columns={
    'All Mean Reaction': 'rt_mean',
    'All Std Reaction': 'rt_iiv',        # This is IIV
    'Correct Mean Reaction': 'rt_correct_mean',
    'Correct Std Reaction': 'rt_correct_iiv',
    'Duration (s)': 'duration_mean'
})

# Merge with behavioral data
merged = df.merge(nback_agg, on='func_id', how='left')

print("=" * 70)
print("EXPLORATION: Cognitive Variability (IIV) vs Behavioral Variability")
print("=" * 70)

print(f"\nParticipants with both metrics: {len(merged)}")

# What is IIV?
print("\n" + "=" * 70)
print("1. UNDERSTANDING IIV (Intra-Individual Variability)")
print("=" * 70)

print("\nIIV = Standard deviation of reaction times within sessions, averaged across sessions")
print("High IIV = Inconsistent, variable cognitive performance")
print("Low IIV = Consistent, stable cognitive performance")

print(f"\nIIV distribution:")
print(f"  Min: {merged['rt_iiv'].min():.3f}")
print(f"  Max: {merged['rt_iiv'].max():.3f}")
print(f"  Mean: {merged['rt_iiv'].mean():.3f}")
print(f"  Std: {merged['rt_iiv'].std():.3f}")

# Core question: IIV vs day-similarity
print("\n" + "=" * 70)
print("2. THE CORE QUESTION: Does Cognitive IIV predict Behavioral Variability?")
print("=" * 70)

r_iiv_sim, p = stats.pearsonr(merged['rt_iiv'].dropna(), 
                               merged.loc[merged['rt_iiv'].notna(), 'day_similarity'])
print(f"\nRT-IIV vs Day-Similarity:")
print(f"  r = {r_iiv_sim:.3f}, p = {p:.4f}")

if r_iiv_sim > 0:
    print("  → POSITIVE: More variable cognition → More routine behavior")
    print("     Interpretation: Cognitive instability → compensatory routinization?")
elif r_iiv_sim < 0:
    print("  → NEGATIVE: More variable cognition → More variable behavior")
    print("     Interpretation: Everything fluctuates together")
else:
    print("  → No relationship")

# Comparison with accuracy
print("\n" + "=" * 70)
print("3. COMPARISON: Which cognitive metric best predicts behavior?")
print("=" * 70)

metrics = {
    'nback_accuracy': 'Accuracy (% correct)',
    'total_correct': 'Total Correct (raw count)',
    'rt_mean': 'Reaction Time (speed)',
    'rt_iiv': 'RT Variability (IIV)',
    'rt_correct_iiv': 'Correct-Trial IIV'
}

for col, label in metrics.items():
    if col in merged.columns:
        valid = merged[[col, 'day_similarity']].dropna()
        if len(valid) >= 5:
            r, p = stats.pearsonr(valid[col], valid['day_similarity'])
            sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"  {label:30s}: r = {r:+.3f}, p = {p:.4f} {sig}")

# What about the relationship between accuracy and IIV?
print("\n" + "=" * 70)
print("4. ARE ACCURACY AND IIV RELATED?")
print("=" * 70)

r_acc_iiv, p = stats.pearsonr(merged['nback_accuracy'], merged['rt_iiv'])
print(f"\nAccuracy vs IIV: r = {r_acc_iiv:.3f}, p = {p:.4f}")

if r_acc_iiv < 0:
    print("  → Negative: More accurate = Less variable (makes sense)")
elif r_acc_iiv > 0:
    print("  → Positive: More accurate = More variable (surprising)")
else:
    print("  → No relationship")

# Speed-accuracy tradeoff
r_acc_rt, p = stats.pearsonr(merged['nback_accuracy'], merged['rt_mean'])
print(f"\nAccuracy vs Mean RT: r = {r_acc_rt:.3f}, p = {p:.4f}")

if r_acc_rt > 0:
    print("  → Positive: More accurate = Slower (classic speed-accuracy tradeoff)")
elif r_acc_rt < 0:
    print("  → Negative: More accurate = Faster (efficient processing)")

# The extreme cases again
print("\n" + "=" * 70)
print("5. THE EXTREME CASES: What's their IIV?")
print("=" * 70)

print("\nMost variable days (low day-similarity):")
bottom = merged.nsmallest(5, 'day_similarity')[['func_id', 'day_similarity', 'nback_accuracy', 'rt_iiv', 'rt_mean']]
print(bottom.to_string(index=False))

print("\nMost routine days (high day-similarity):")
top = merged.nlargest(5, 'day_similarity')[['func_id', 'day_similarity', 'nback_accuracy', 'rt_iiv', 'rt_mean']]
print(top.to_string(index=False))

# Multiple regression idea
print("\n" + "=" * 70)
print("6. WHAT IF WE COMBINE ACCURACY AND IIV?")
print("=" * 70)

from scipy.stats import zscore

# Standardize predictors
merged['acc_z'] = zscore(merged['nback_accuracy'])
merged['iiv_z'] = zscore(merged['rt_iiv'])

# Create a composite: high accuracy + low IIV = "efficient cognition"
merged['efficient_cognition'] = merged['acc_z'] - merged['iiv_z']

r_eff, p = stats.pearsonr(merged['efficient_cognition'].dropna(), 
                           merged.loc[merged['efficient_cognition'].notna(), 'day_similarity'])
print(f"\n'Efficient Cognition' (high accuracy + low IIV) vs Day-Similarity:")
print(f"  r = {r_eff:.3f}, p = {p:.4f}")

if r_eff < 0:
    print("  → More efficient cognition → More variable behavior")
    print("     This suggests: Cognitive efficiency enables behavioral flexibility")

# The synthesis
print("\n" + "=" * 70)
print("7. WHAT THIS OPENS")
print("=" * 70)

print("""
What we're seeing:

1. ACCURACY predicts behavioral flexibility (r = -0.39)
   - Better performance → more varied days

2. TOTAL CORRECT does not predict (r = -0.14)
   - Accumulated volume doesn't matter

3. IIV relationship: [see above]
   - Cognitive consistency may or may not matter

4. The pattern suggests:
   - It's not about HOW MUCH you do (total correct)
   - It's not about HOW MUCH you engage (attempts)
   - It's about HOW WELL you perform when you perform (accuracy)
   
5. This fits "variance is life":
   - Capacity to perform well → Capacity to vary behavior
   - Behavioral flexibility as a marker of cognitive reserve
   
6. What's NOT answered:
   - Why func019 has perfect routine (day_sim = 1.0) but good accuracy (0.96)?
   - What life circumstances drive behavioral variability?
   - Would this replicate with other cognitive tasks?
""")

# Save
merged.to_csv('data/validation_results/nback_iiv_exploration.csv', index=False)
print("\nResults saved to: data/validation_results/nback_iiv_exploration.csv")
