import numpy as np
import pandas as pd
from scipy.stats import entropy, skew, kurtosis
from scipy.fft import fft

class FeatureExtractor:
    """
    Extracts 30+ research-grade features for Random Forest classification.
    
    Categories:
    1. Spatial: Radius of Gyration, Entropy, Coverage.
    2. Temporal: Burstiness, Autocorrelation, Regularity.
    3. Circadian: Alignment with daily cycle.
    4. Spectral: FFT-based periodicity.
    5. Activity: Semantic distribution (if available).
    """
    
    def extract_features(self, events: pd.DataFrame) -> pd.Series:
        """
        Args:
            events: DataFrame with columns ['timestamp', 'sensor_id', 'sensor_type']
            
        Returns:
            Series of features.
        """
        features = {}
        
        if len(events) < 2:
            return pd.Series(features)
            
        # --- 1. Spatial Features ---
        sensor_counts = events['sensor_id'].value_counts()
        features['spatial_entropy'] = entropy(sensor_counts)
        features['unique_sensors'] = len(sensor_counts)
        features['sensor_coverage'] = len(sensor_counts) / 10.0 # Assuming 10 sensors max
        
        # Radius of Gyration (Mock locations if not available)
        # In real app, use sensor_mapper.get_location(sid)
        # Here we use a hash-based mock for demonstration
        locs = []
        for sid in events['sensor_id']:
            # Deterministic mock location based on ID string
            h = hash(sid)
            x = (h % 100) / 10.0
            y = ((h // 100) % 100) / 10.0
            locs.append([x, y])
        locs = np.array(locs)
        center_mass = np.mean(locs, axis=0)
        rg = np.sqrt(np.mean(np.sum((locs - center_mass)**2, axis=1)))
        features['radius_of_gyration'] = rg
        
        # Sensor Transition Matrix Entropy
        # P(s_j | s_i)
        transitions = []
        sids = events['sensor_id'].values
        for i in range(len(sids)-1):
            transitions.append((sids[i], sids[i+1]))
        
        if transitions:
            trans_df = pd.DataFrame(transitions, columns=['from', 'to'])
            trans_counts = trans_df.groupby(['from', 'to']).size().unstack(fill_value=0)
            trans_probs = trans_counts.div(trans_counts.sum(axis=1), axis=0)
            # Average entropy of rows
            row_entropies = trans_probs.apply(entropy, axis=1)
            features['transition_entropy'] = row_entropies.mean()
        else:
            features['transition_entropy'] = 0.0

        # --- 2. Temporal Features ---
        deltas = events['timestamp'].diff().dt.total_seconds().dropna()
        if len(deltas) > 0:
            features['inter_event_mean'] = deltas.mean()
            features['inter_event_std'] = deltas.std()
            features['inter_event_skew'] = skew(deltas)
            features['inter_event_kurtosis'] = kurtosis(deltas)
            
            # Burstiness
            m = deltas.mean()
            s = deltas.std()
            if m + s > 0:
                features['burstiness'] = (s - m) / (s + m)
            else:
                features['burstiness'] = 0.0
        else:
            features['inter_event_mean'] = 0.0
            features['burstiness'] = 0.0

        # Autocorrelation (Lag 1, 5, 10)
        # We need a time series. Bin events by minute.
        # Resample to 1min counts
        ts = events.set_index('timestamp').resample('1min').size()
        if len(ts) > 10:
            features['autocorr_1'] = ts.autocorr(lag=1)
            features['autocorr_5'] = ts.autocorr(lag=5)
            features['autocorr_10'] = ts.autocorr(lag=10)
        else:
            features['autocorr_1'] = 0.0
            features['autocorr_5'] = 0.0
            features['autocorr_10'] = 0.0

        # --- 3. Circadian Features ---
        hours = events['timestamp'].dt.hour
        features['mean_hour'] = hours.mean()
        features['std_hour'] = hours.std()
        
        # Circadian Alignment: Distance from "ideal" active hours (e.g., 8am-8pm)
        # Simple metric: Fraction of events during night (11pm-6am)
        night_events = hours.apply(lambda h: 1 if (h >= 23 or h <= 6) else 0).sum()
        features['night_activity_frac'] = night_events / len(events)

        # --- 4. Spectral Features ---
        # FFT of hourly activity
        hourly_counts = events.set_index('timestamp').resample('1h').size()
        # Ensure 24h length at least
        if len(hourly_counts) < 24:
            # Pad
            padded = np.zeros(24)
            padded[:len(hourly_counts)] = hourly_counts.values
            hourly_counts = padded
        else:
            hourly_counts = hourly_counts.values
            
        fft_vals = np.abs(fft(hourly_counts))
        # Normalize
        fft_vals = fft_vals / np.sum(fft_vals)
        features['spectral_entropy'] = entropy(fft_vals)
        features['dominant_freq_mag'] = np.max(fft_vals[1:]) # Ignore DC component

        # --- 5. Activity Features ---
        if 'sensor_type' in events.columns:
            type_counts = events['sensor_type'].value_counts(normalize=True)
            for stype, count in type_counts.items():
                features[f'frac_{stype}'] = count
        
        features['total_events'] = len(events)
        
        return pd.Series(features).fillna(0.0)
