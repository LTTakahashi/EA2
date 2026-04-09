import pandas as pd
import numpy as np
from casas_ssm.validation.feature_extractor import FeatureExtractor
from casas_ssm.validation.random_forest_baseline import RandomForestBaseline

def generate_synthetic_events(label: int, n_events=100):
    """
    Generates synthetic events.
    Label 0 (Healthy): High entropy (visits many sensors), Low burstiness (regular).
    Label 1 (Impaired): Low entropy (stays in one room), High burstiness (erratic).
    """
    timestamps = pd.date_range(start="2025-01-01", periods=n_events, freq="10s")
    
    if label == 0:
        # Healthy: Uniform distribution over 10 sensors
        sensors = np.random.choice([f"S_{i}" for i in range(10)], size=n_events)
        # Regular timing (already 10s freq)
    else:
        # Impaired: Biased towards S_0, S_1
        sensors = np.random.choice([f"S_{i}" for i in range(3)], size=n_events)
        # Erratic timing: Add random delays
        delays = np.random.exponential(scale=60, size=n_events)
        timestamps = timestamps + pd.to_timedelta(delays, unit='s')
        
    df = pd.DataFrame({
        'timestamp': timestamps,
        'sensor_id': sensors,
        'sensor_type': ['Motion'] * n_events
    })
    return df

def run_verification():
    print("Initializing Random Forest Baseline Verification...")
    
    extractor = FeatureExtractor()
    features_list = []
    labels = []
    
    # Generate 20 samples (10 healthy, 10 impaired)
    for i in range(20):
        label = i % 2
        events = generate_synthetic_events(label)
        feats = extractor.extract_features(events)
        features_list.append(feats)
        labels.append(label)
        
    X = pd.DataFrame(features_list).fillna(0)
    y = pd.Series(labels)
    
    print(f"Extracted {X.shape[1]} features: {X.columns.tolist()}")
    
    if X.shape[1] < 10:
        print("FAILURE: Too few features extracted.")
        return
    
    rf = RandomForestBaseline()
    results = rf.evaluate(X, y, cv=3)
    
    print("Results:", results)
    
    if results['accuracy_mean'] > 0.8:
        print("SUCCESS: Random Forest successfully distinguishes synthetic classes.")
    else:
        print("FAILURE: Random Forest performance is too low.")

if __name__ == "__main__":
    run_verification()
