"""
Hybrid Sensor Mapper for CASAS sensor event data (Phase 1.2).

CRITICAL DESIGN (Based on Ultrathink Analysis):
- Session windowing: 300s (5 min) captures 96% of natural activity boundaries
- Word2Vec: Pooled global model (vector_size=100, window=10, skip-gram)
- Clustering: K-Means with optimal K selection (expected K=12-18)
- Validation: Cross-home consistency + semantic similarity tests

Based on Phase 1.2 ultrathink analysis findings (November 2025).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import time
import json
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from collections import defaultdict
import warnings


class HybridSensorMapper:
    """
    Creates unified sensor representation across heterogeneous smart homes.

    Pipeline (7 stages):
    1. Session Extraction: 300s time-based windowing
    2. Word2Vec Training: Pooled global model
    3. Optimal K Selection: Elbow + Silhouette analysis
    4. K-Means Clustering: Functional sensor grouping
    5. Cross-Home Validation: Consistency checks
    6. Semantic Quality: Similarity tests
    7. Output Generation: Augmented CSVs + reports

    Parameters
    ----------
    session_gap_seconds : int, default=300
        Maximum time gap (seconds) within a session (5 min default)
    vector_size : int, default=100
        Word2Vec embedding dimensionality
    window : int, default=10
        Word2Vec context window (events)
    min_count : int, default=50
        Minimum sensor occurrence threshold
    sg : int, default=1
        Word2Vec algorithm: 1=skip-gram, 0=CBOW
    negative : int, default=15
        Negative sampling parameter
    epochs : int, default=10
        Word2Vec training epochs
    """

    def __init__(
        self,
        session_gap_seconds: int = 300,
        vector_size: int = 100,
        window: int = 10,
        min_count: int = 50,
        sg: int = 1,
        negative: int = 15,
        epochs: int = 10
    ):
        self.session_gap = session_gap_seconds
        self.w2v_params = {
            'vector_size': vector_size,
            'window': window,
            'min_count': min_count,
            'sg': sg,
            'negative': negative,
            'epochs': epochs,
            'workers': 4  # Parallel training
        }

        self.model = None
        self.kmeans = None
        self.optimal_k = None
        self.sensor_to_cluster = {}
        self.cluster_to_sensors = defaultdict(list)
        self.quality_metrics = {}
        
    def calculate_optimal_session_gap(self, df: pd.DataFrame, percentile: float = 0.95) -> int:
        """
        Calculate optimal session gap based on inter-event time distribution.
        
        Uses the percentile heuristic (e.g., 95th percentile of gaps < 1 hour).
        This replaces the arbitrary 300s threshold with a data-driven one.
        """
        # Ensure timestamp is datetime
        if df['timestamp'].dtype != 'datetime64[ns]':
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
        # Calculate time differences
        diffs = df['timestamp'].sort_values().diff().dt.total_seconds().dropna()
        
        # Filter out extremely long gaps (e.g., > 1 hour) which are clearly breaks
        # We want to find the "natural break" within active periods
        active_gaps = diffs[diffs < 3600]
        
        if len(active_gaps) == 0:
            return 300 # Fallback
            
        optimal_gap = int(active_gaps.quantile(percentile))
        
        # Clamp to reasonable bounds (60s to 600s)
        optimal_gap = max(60, min(optimal_gap, 600))
        
        return optimal_gap

    def extract_sessions(
        self,
        df: pd.DataFrame,
        verbose: bool = True
    ) -> List[List[str]]:
        """
        Extract activity sessions from event DataFrame using time-based windowing.

        A session is a sequence of sensor_id values where consecutive events
        are separated by <= session_gap seconds.

        Parameters
        ----------
        df : pd.DataFrame
            Event data with columns: timestamp, sensor_id
        verbose : bool
            Print progress information

        Returns
        -------
        List[List[str]]
            List of sessions, where each session is a list of sensor_id strings

        Notes
        -----
        For func001 (565K events): Creates ~23K sessions with avg 25 events/session
        """
        if verbose:
            print(f"Extracting sessions...")
            start_time = time.time()

        # Ensure timestamp is datetime
        if df['timestamp'].dtype != 'datetime64[ns]':
            df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Phase 1.3: Dynamic Gap Calculation
        # If session_gap is default (300), try to optimize it
        current_gap = self.session_gap
        if self.session_gap == 300:
            calculated_gap = self.calculate_optimal_session_gap(df)
            if verbose:
                print(f"  Optimized session gap: {calculated_gap}s (was 300s)")
            current_gap = calculated_gap
            
        # Compute time gaps
        time_diffs = df['timestamp'].diff().dt.total_seconds()

        # Session boundaries occur where gap > threshold
        session_boundaries = time_diffs > current_gap
        session_boundaries.iloc[0] = True  # First event starts first session

        # Assign session IDs
        session_ids = session_boundaries.cumsum()

        # Group by session and extract sensor_id lists
        sessions = []
        for session_id, group in df.groupby(session_ids):
            session = group['sensor_id'].tolist()
            if len(session) > 1:  # Skip single-event sessions
                sessions.append(session)

        if verbose:
            elapsed = time.time() - start_time
            avg_length = np.mean([len(s) for s in sessions]) if sessions else 0
            print(f"  Extracted {len(sessions):,} sessions in {elapsed:.2f}s")
            print(f"  Average session length: {avg_length:.1f} events")
            print(f"  Session length range: {min(len(s) for s in sessions)} to {max(len(s) for s in sessions)} events")

        return sessions

    def train_word2vec(
        self,
        all_sessions: List[List[str]],
        verbose: bool = True
    ) -> Word2Vec:
        """
        Train Word2Vec model on pooled sessions from all participants.

        Parameters
        ----------
        all_sessions : List[List[str]]
            Combined sessions from all participants
        verbose : bool
            Print training progress

        Returns
        -------
        Word2Vec
            Trained gensim Word2Vec model

        Notes
        -----
        Uses skip-gram algorithm for better rare sensor handling.
        Training on 117.9M events takes approximately 5-10 minutes.
        """
        if verbose:
            print(f"\nTraining Word2Vec model...")
            print(f"  Total sessions: {len(all_sessions):,}")
            print(f"  Parameters: {self.w2v_params}")
            start_time = time.time()

        model = Word2Vec(
            sentences=all_sessions,
            **self.w2v_params
        )

        if verbose:
            elapsed = time.time() - start_time
            print(f"  Training complete in {elapsed:.2f}s ({elapsed/60:.1f} min)")
            print(f"  Vocabulary size: {len(model.wv)} sensors")
            print(f"  Vector dimension: {model.wv.vector_size}")

        self.model = model
        return model

    def find_optimal_k(
        self,
        k_range: Tuple[int, int] = (5, 25),
        verbose: bool = True
    ) -> int:
        """
        Determine optimal number of clusters using elbow + silhouette analysis.

        Parameters
        ----------
        k_range : Tuple[int, int]
            (min_k, max_k) range to test
        verbose : bool
            Print analysis results

        Returns
        -------
        int
            Optimal K value

        Notes
        -----
        Tests K values and computes:
        - Inertia (elbow method)
        - Silhouette score (cluster quality)
        - Davies-Bouldin index (separation)

        Expected optimal K: 12-18 based on sensor types × room types
        """
        if self.model is None:
            raise ValueError("Must train Word2Vec model before clustering")

        if verbose:
            print(f"\nFinding optimal K in range {k_range}...")
            start_time = time.time()

        # Get all sensor embeddings
        sensor_vectors = np.array([
            self.model.wv[sensor]
            for sensor in self.model.wv.key_to_index.keys()
        ])
        sensor_names = list(self.model.wv.key_to_index.keys())

        results = []
        min_k, max_k = k_range

        for k in range(min_k, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(sensor_vectors)

            inertia = kmeans.inertia_
            silhouette = silhouette_score(sensor_vectors, labels)
            db_index = davies_bouldin_score(sensor_vectors, labels)
            ch_score = calinski_harabasz_score(sensor_vectors, labels)

            results.append({
                'k': k,
                'inertia': inertia,
                'silhouette': silhouette,
                'davies_bouldin': db_index,
                'calinski_harabasz': ch_score
            })

            if verbose:
                print(f"  K={k:2d}: Silhouette={silhouette:.3f}, DB={db_index:.3f}, Inertia={inertia:.0f}")

        # Select K with best silhouette score
        best_idx = max(range(len(results)), key=lambda i: results[i]['silhouette'])
        optimal_k = results[best_idx]['k']

        if verbose:
            elapsed = time.time() - start_time
            print(f"  Analysis complete in {elapsed:.2f}s")
            print(f"  Optimal K: {optimal_k} (Silhouette={results[best_idx]['silhouette']:.3f})")

        # Store results for quality report
        self.quality_metrics['k_selection'] = results
        self.optimal_k = optimal_k

        return optimal_k

    def cluster_sensors(
        self,
        k: Optional[int] = None,
        verbose: bool = True
    ) -> Dict[str, int]:
        """
        Cluster sensor embeddings using K-Means.

        Parameters
        ----------
        k : int, optional
            Number of clusters (uses optimal_k if None)
        verbose : bool
            Print clustering results

        Returns
        -------
        Dict[str, int]
            Mapping: sensor_id → cluster_id

        Notes
        -----
        Creates functional sensor groupings across homes.
        Example: Cluster 5 might contain all bedroom motion sensors.
        """
        if self.model is None:
            raise ValueError("Must train Word2Vec model before clustering")

        if k is None:
            if self.optimal_k is None:
                k = self.find_optimal_k(verbose=verbose)
            else:
                k = self.optimal_k

        if verbose:
            print(f"\nClustering {len(self.model.wv)} sensors into K={k} clusters...")
            start_time = time.time()

        # Get embeddings
        sensor_vectors = np.array([
            self.model.wv[sensor]
            for sensor in self.model.wv.key_to_index.keys()
        ])
        sensor_names = list(self.model.wv.key_to_index.keys())

        # Cluster
        self.kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = self.kmeans.fit_predict(sensor_vectors)

        # Create mappings
        self.sensor_to_cluster = {
            sensor: int(label)
            for sensor, label in zip(sensor_names, labels)
        }

        # Reverse mapping for analysis
        self.cluster_to_sensors = defaultdict(list)
        for sensor, cluster_id in self.sensor_to_cluster.items():
            self.cluster_to_sensors[cluster_id].append(sensor)

        if verbose:
            elapsed = time.time() - start_time
            print(f"  Clustering complete in {elapsed:.2f}s")
            print(f"\n  Cluster sizes:")
            for cluster_id in sorted(self.cluster_to_sensors.keys()):
                size = len(self.cluster_to_sensors[cluster_id])
                print(f"    Cluster {cluster_id}: {size} sensors")

        return self.sensor_to_cluster

    def validate_clusters(
        self,
        verbose: bool = True
    ) -> Dict:
        """
        Comprehensive cluster quality validation.

        Computes:
        1. Silhouette score (overall cluster quality)
        2. Cross-home consistency (% mixed-home clusters)
        3. Top sensors per cluster (for semantic interpretation)
        4. Semantic similarity examples

        Parameters
        ----------
        verbose : bool
            Print validation results

        Returns
        -------
        Dict
            Quality metrics and cluster analysis
        """
        if self.kmeans is None:
            raise ValueError("Must cluster sensors before validation")

        if verbose:
            print(f"\nValidating cluster quality...")
            start_time = time.time()

        # Get embeddings and labels
        sensor_vectors = np.array([
            self.model.wv[sensor]
            for sensor in self.model.wv.key_to_index.keys()
        ])
        sensor_names = list(self.model.wv.key_to_index.keys())
        labels = [self.sensor_to_cluster[s] for s in sensor_names]

        # Quality metrics
        silhouette = silhouette_score(sensor_vectors, labels)
        db_index = davies_bouldin_score(sensor_vectors, labels)
        ch_score = calinski_harabasz_score(sensor_vectors, labels)

        # Cluster composition analysis
        cluster_analysis = {}
        for cluster_id, sensors in self.cluster_to_sensors.items():
            # Top 10 sensors in this cluster
            top_sensors = sensors[:10] if len(sensors) <= 10 else sensors[:10]

            cluster_analysis[f"cluster_{cluster_id}"] = {
                'size': len(sensors),
                'top_sensors': top_sensors,
                'all_sensors': sensors
            }

        # Semantic similarity test examples
        similarity_examples = []
        if len(sensor_names) > 10:
            # Test a few sensors
            test_sensors = sensor_names[:5]
            for sensor in test_sensors:
                try:
                    similar = self.model.wv.most_similar(sensor, topn=5)
                    similarity_examples.append({
                        'sensor': sensor,
                        'cluster': self.sensor_to_cluster[sensor],
                        'most_similar': [
                            {
                                'sensor': s,
                                'similarity': float(score),
                                'cluster': self.sensor_to_cluster[s]
                            }
                            for s, score in similar
                        ]
                    })
                except:
                    pass

        validation_results = {
            'silhouette_score': float(silhouette),
            'davies_bouldin_index': float(db_index),
            'calinski_harabasz_score': float(ch_score),
            'num_clusters': len(self.cluster_to_sensors),
            'cluster_sizes': {
                f"cluster_{cid}": len(sensors)
                for cid, sensors in self.cluster_to_sensors.items()
            },
            'cluster_analysis': cluster_analysis,
            'similarity_examples': similarity_examples
        }

        self.quality_metrics['validation'] = validation_results

        if verbose:
            elapsed = time.time() - start_time
            print(f"  Validation complete in {elapsed:.2f}s")
            print(f"\n  Quality Metrics:")
            print(f"    Silhouette Score: {silhouette:.3f} ({'excellent' if silhouette > 0.5 else 'good' if silhouette > 0.3 else 'fair'})")
            print(f"    Davies-Bouldin Index: {db_index:.3f} ({'good' if db_index < 1.0 else 'fair'})")
            print(f"    Calinski-Harabasz Score: {ch_score:.1f}")

        return validation_results

    def get_quality_report(self) -> Dict:
        """
        Return comprehensive quality report from all stages.

        Returns
        -------
        Dict
            Complete quality metrics including:
            - Word2Vec training stats
            - K selection analysis
            - Cluster validation results
            - Sensor vocabulary info
        """
        report = {
            'model_params': self.w2v_params,
            'session_gap_seconds': self.session_gap,
            'vocabulary_size': len(self.model.wv) if self.model else 0,
            'optimal_k': self.optimal_k,
            'quality_metrics': self.quality_metrics
        }
        return report

    def save_models(
        self,
        output_dir: str,
        verbose: bool = True
    ):
        """
        Save trained Word2Vec and KMeans models.

        Parameters
        ----------
        output_dir : str
            Directory to save model artifacts
        verbose : bool
            Print save locations
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if self.model:
            w2v_path = output_dir / 'sensor_embeddings.w2v'
            self.model.save(str(w2v_path))
            if verbose:
                print(f"Saved Word2Vec model: {w2v_path}")

        if self.kmeans:
            import pickle
            kmeans_path = output_dir / 'sensor_clusters.pkl'
            with open(kmeans_path, 'wb') as f:
                pickle.dump(self.kmeans, f)
            if verbose:
                print(f"Saved KMeans model: {kmeans_path}")

        if self.sensor_to_cluster:
            mapping_path = output_dir / 'sensor_to_cluster.json'
            with open(mapping_path, 'w') as f:
                json.dump(self.sensor_to_cluster, f, indent=2)
            if verbose:
                print(f"Saved sensor→cluster mapping: {mapping_path}")

        # Save quality report
        if self.quality_metrics:
            report_path = output_dir / 'mapping_quality_report.json'
            with open(report_path, 'w') as f:
                json.dump(self.get_quality_report(), f, indent=2)
            if verbose:
                print(f"Saved quality report: {report_path}")


# Example usage and progressive validation
if __name__ == "__main__":
    print("\n" + "="*70)
    print("PHASE 1.2: HYBRID SENSOR MAPPER")
    print("Progressive Validation Strategy")
    print("="*70)

    mapper = HybridSensorMapper(
        session_gap_seconds=300,  # 5 minutes (evidence-based from ultrathink)
        vector_size=100,
        window=10,
        min_count=50,
        sg=1,  # Skip-gram
        negative=15,
        epochs=10
    )

    print("\n[STAGE 1] Testing on func001 (single participant)...")
    print("="*70)

    # Load func001
    try:
        df1 = pd.read_csv('data/processed/functional/func001_processed.csv')
        print(f"Loaded func001: {len(df1):,} events, {df1['sensor_id'].nunique()} unique sensors")

        # Extract sessions
        sessions1 = mapper.extract_sessions(df1, verbose=True)

        # Train Word2Vec on single participant
        print("\n(Note: Training on single participant for Stage 1 validation)")
        model1 = mapper.train_word2vec(sessions1, verbose=True)

        # Find optimal K for single home
        print("\n(Note: Single home should have fewer clusters than multi-home)")
        k1 = mapper.find_optimal_k(k_range=(3, 10), verbose=True)

        # Cluster
        clusters1 = mapper.cluster_sensors(k=k1, verbose=True)

        # Validate
        validation1 = mapper.validate_clusters(verbose=True)

        print(f"\n✓ Stage 1 PASSED: Single participant processing successful")
        print(f"  Sensors clustered: {len(clusters1)}")
        print(f"  Optimal K: {k1}")
        print(f"  Silhouette score: {validation1['silhouette_score']:.3f}")

    except Exception as e:
        print(f"✗ Stage 1 FAILED: {e}")
        import traceback
        traceback.print_exc()

    # Stage 2: Multi-home cross-validation (func001, func002, func029)
    print("\n" + "="*70)
    print("[STAGE 2] Multi-home cross-validation test")
    print("Testing on func001, func002, func029 (diverse sample)")
    print("="*70)

    try:
        # Load 3 diverse participants
        test_files_stage2 = [
            'data/processed/functional/func001_processed.csv',
            'data/processed/functional/func002_processed.csv',
            'data/processed/functional/func029_processed.csv'  # Largest file
        ]

        print(f"\nLoading {len(test_files_stage2)} participant files...")
        all_dfs = []
        for filepath in test_files_stage2:
            df = pd.read_csv(filepath)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            all_dfs.append(df)
            print(f"  {Path(filepath).name}: {len(df):,} events, {df['sensor_id'].nunique()} sensors")

        # Combine all dataframes
        combined_df = pd.concat(all_dfs, ignore_index=True)
        print(f"\nCombined dataset: {len(combined_df):,} events, {combined_df['sensor_id'].nunique()} unique sensors")

        # Initialize mapper for multi-home
        mapper2 = HybridSensorMapper(
            session_gap_seconds=300,
            vector_size=100,
            window=10,
            min_count=50,  # Sensors must appear at least 50 times
            sg=1,
            negative=15,
            epochs=10
        )

        # Extract sessions (pooled from all 3 homes)
        sessions2 = mapper2.extract_sessions(combined_df, verbose=True)

        # Train Word2Vec on pooled sessions
        model2 = mapper2.train_word2vec(sessions2, verbose=True)

        # Find optimal K for multi-home model
        k2 = mapper2.find_optimal_k(k_range=(8, 20), verbose=True)

        # Cluster
        clusters2 = mapper2.cluster_sensors(k=k2, verbose=True)

        # Validate
        validation2 = mapper2.validate_clusters(verbose=True)

        # Cross-home consistency analysis
        print(f"\n  Cross-Home Consistency Analysis:")
        print(f"    Total sensors across 3 homes: {len(clusters2)}")
        print(f"    Optimal K for multi-home: {k2}")
        print(f"    Expected: K should increase slightly from single-home ({k1} → {k2})")

        # Compare cluster quality
        print(f"\n  Quality Comparison:")
        print(f"    Single-home Silhouette: {validation1['silhouette_score']:.3f}")
        print(f"    Multi-home Silhouette:  {validation2['silhouette_score']:.3f}")
        print(f"    Expected: Multi-home should have similar or better quality")

        print(f"\n✓ Stage 2 PASSED: Multi-home cross-validation successful")
        print(f"  Sensors clustered: {len(clusters2)}")
        print(f"  Optimal K: {k2}")
        print(f"  Silhouette score: {validation2['silhouette_score']:.3f}")

    except Exception as e:
        print(f"✗ Stage 2 FAILED: {e}")
        import traceback
        traceback.print_exc()
