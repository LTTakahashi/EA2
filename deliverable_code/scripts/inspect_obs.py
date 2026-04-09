import pandas as pd
import os

def inspect_file(filepath):
    print(f"\n--- Inspecting {os.path.basename(filepath)} ---")
    try:
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath, nrows=5)
        elif filepath.endswith('.xlsx'):
            df = pd.read_excel(filepath, nrows=5)
        else:
            print("Unsupported file type")
            return

        print("Columns:", df.columns.tolist())
        print("\nFirst 5 rows:")
        print(df.to_string())
        
        # Check for messiness indicators
        print(f"\nData Types:\n{df.dtypes}")
        
    except Exception as e:
        print(f"Error reading {filepath}: {e}")

base_path = "/home/takahashi/event-driven-ssm-fusion/data/observation_sessions"
files_to_inspect = [
    f"{base_path}/001/T1/001T1Flashlight.xlsx",
    f"{base_path}/001/T1/001T1Travel_Bag.xlsx"
]

for f in files_to_inspect:
    if os.path.exists(f):
        inspect_file(f)
    else:
        print(f"File not found: {f}")
