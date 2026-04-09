
import pandas as pd
df = pd.read_excel("/home/takahashi/event-driven-ssm-fusion/data/n-back_cognitive_scores/func_shape_tests_20251117.xlsx", nrows=1)
print(df.columns.tolist())
