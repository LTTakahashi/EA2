"""
PHASE 1.2 STAGE 3: Production Batch Processing
Create global Word2Vec model and sensor clusters from all 39 valid participants.

From Phase 1.1 batch_quality_report.json:
- Valid participants: 40/42 processed successfully
- func003: FAILED (9.5M null sensor_type values)
- func040: MISSING (file not found)
- func022: EMPTY (0 events, but valid CSV)
- Total valid with data: 39 participants

Progressive Validation Strategy:
- Stage 1: func001 (single participant) ✓ PASSED
- Stage 2: func001, func002, func029 (multi-home) ✓ PASSED
- Stage 3: All 39 participants (production model) ← CURRENT
"""

import pandas as pd
import numpy as np
from pathlib import Path
import time
import json
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from casas_ssm.data.hybrid_sensor_mapper import HybridSensorMapper


def extract_sessions_from_participants(data_dir='data/processed/functional', session_gap_seconds=300):
    """
    Extract sessions from all participants WITHOUT loading all data into memory.

    Memory-efficient approach: Process one participant at a time, extract sessions,
    then discard the dataframe.

    Excludes:
    - func003 (corrupted: 9.5M null sensor_type)
    - func022 (empty: 0 events)
    - func040 (missing file)
    """
    data_dir = Path(data_dir)

    # Load batch quality report to identify valid files
    with open(data_dir / 'batch_quality_report.json', 'r') as f:
        quality_report = json.load(f)

    # Identify valid participants
    valid_participants = []
    for participant_id, report in quality_report.items():
        # Skip if error or no events
        if 'error' in report:
            print(f"  Skipping {participant_id}: {report['error']}")
            continue
        if report.get('num_events', 0) == 0:
            print(f"  Skipping {participant_id}: Empty file (0 events)")
            continue

        valid_participants.append(participant_id)

    print(f"\nValid participants identified: {len(valid_participants)}")
    total_events = sum(quality_report[pid]['num_events'] for pid in valid_participants)
    print(f"Total events across all participants: {total_events:,}")

    # Extract sessions participant by participant (memory-efficient)
    print(f"\nExtracting sessions from {len(valid_participants)} participants...")
    all_sessions = []
    all_sensors = set()

    for i, participant_id in enumerate(sorted(valid_participants), 1):
        filepath = data_dir / f"{participant_id}_processed.csv"

        try:
            # Load only this participant
            df = pd.read_csv(filepath)
            df['timestamp'] = pd.to_datetime(df['timestamp'])

            # Extract sessions using time-based windowing
            time_diffs = df['timestamp'].diff().dt.total_seconds()
            session_boundaries = time_diffs > session_gap_seconds
            session_boundaries.iloc[0] = True
            session_ids = session_boundaries.cumsum()

            participant_sessions = []
            for session_id, group in df.groupby(session_ids):
                session = group['sensor_id'].tolist()
                if len(session) > 1:  # Only keep sessions with 2+ events
                    participant_sessions.append(session)
                    all_sensors.update(session)

            all_sessions.extend(participant_sessions)

            print(f"  [{i}/{len(valid_participants)}] {participant_id}: {len(df):,} events → {len(participant_sessions):,} sessions ({len(df['sensor_id'].unique())} sensors)")

            # Free memory
            del df

        except Exception as e:
            print(f"  ERROR loading {participant_id}: {e}")

    print(f"\nSession extraction complete:")
    print(f"  Total sessions: {len(all_sessions):,}")
    print(f"  Unique sensors: {len(all_sensors)}")
    print(f"  Average session length: {sum(len(s) for s in all_sessions) / len(all_sessions):.1f} events")

    return all_sessions, valid_participants, len(all_sensors)


def main():
    print("\n" + "="*80)
    print("PHASE 1.2 STAGE 3: Production Batch Processing")
    print("Global Word2Vec Model + K-Means Clustering for All Participants")
    print("="*80)

    start_time_total = time.time()

    # Step 1: Extract sessions from all participants (memory-efficient)
    print("\n" + "-"*80)
    print("STEP 1: Extracting Sessions from All Participants (Memory-Efficient)")
    print("-"*80)

    sessions, valid_participants, num_unique_sensors = extract_sessions_from_participants(
        data_dir='data/processed/functional',
        session_gap_seconds=300
    )

    # Step 2: Initialize HybridSensorMapper with production parameters
    print("\n" + "-"*80)
    print("STEP 2: Initializing HybridSensorMapper")
    print("-"*80)

    mapper = HybridSensorMapper(
        session_gap_seconds=300,      # 5 minutes (from Phase 1.0 analysis)
        vector_size=100,               # 100-dimensional embeddings
        window=10,                     # Context window of 10 sensors
        min_count=50,                  # Sensor must appear 50+ times
        sg=1,                          # Skip-gram (better for rare sensors)
        negative=15,                   # Negative sampling
        epochs=10                      # Training iterations
    )

    print(f"  Session gap: {mapper.session_gap}s (5 minutes)")
    print(f"  Vector size: {mapper.w2v_params['vector_size']}")
    print(f"  Window: {mapper.w2v_params['window']}")
    print(f"  Min count: {mapper.w2v_params['min_count']}")
    print(f"  Algorithm: {'Skip-gram' if mapper.w2v_params['sg'] == 1 else 'CBOW'}")

    # Step 3: Train Word2Vec
    print("\n" + "-"*80)
    print("STEP 3: Training Word2Vec Model")
    print("-"*80)

    model = mapper.train_word2vec(sessions, verbose=True)

    # Step 4: Find optimal K
    print("\n" + "-"*80)
    print("STEP 4: Finding Optimal K")
    print("-"*80)

    optimal_k = mapper.find_optimal_k(k_range=(10, 30), verbose=True)

    # Step 5: Cluster sensors
    print("\n" + "-"*80)
    print("STEP 5: Clustering Sensors")
    print("-"*80)

    sensor_to_cluster = mapper.cluster_sensors(k=optimal_k, verbose=True)

    # Step 6: Validate clusters
    print("\n" + "-"*80)
    print("STEP 6: Validating Cluster Quality")
    print("-"*80)

    validation_results = mapper.validate_clusters(verbose=True)

    # Step 7: Save models and results
    print("\n" + "-"*80)
    print("STEP 7: Saving Models and Results")
    print("-"*80)

    output_dir = Path('data/models/hybrid_sensor_mapper')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save Word2Vec model
    mapper.save_models(str(output_dir), verbose=True)

    # Save comprehensive quality report
    quality_report = mapper.get_quality_report()
    quality_report['metadata'] = {
        'num_participants': len(valid_participants),
        'participant_ids': valid_participants,
        'num_sessions': len(sessions),
        'unique_sensors_before_filtering': num_unique_sensors,
        'unique_sensors_after_filtering': len(sensor_to_cluster)
    }

    report_path = output_dir / 'quality_report.json'
    with open(report_path, 'w') as f:
        json.dump(quality_report, f, indent=2)

    print(f"  Quality report saved to: {report_path}")

    # Save sensor→cluster mapping as CSV
    mapping_df = pd.DataFrame([
        {'sensor_id': sensor, 'cluster_id': cluster}
        for sensor, cluster in sensor_to_cluster.items()
    ])
    mapping_path = output_dir / 'sensor_cluster_mapping.csv'
    mapping_df.to_csv(mapping_path, index=False)
    print(f"  Sensor→cluster mapping saved to: {mapping_path}")

    # Summary statistics
    print("\n" + "="*80)
    print("STAGE 3 COMPLETE: Production Model Summary")
    print("="*80)

    elapsed_total = time.time() - start_time_total

    print(f"\nProcessing Summary:")
    print(f"  Participants processed: {len(valid_participants)}")
    print(f"  Sessions extracted: {len(sessions):,}")
    print(f"  Unique sensors (before filter): {num_unique_sensors}")
    print(f"  Unique sensors (in vocabulary): {len(sensor_to_cluster)}")
    print(f"  Optimal K: {optimal_k}")
    print(f"  Total processing time: {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")

    print(f"\nModel Quality:")
    print(f"  Silhouette Score: {validation_results['silhouette_score']:.3f}")
    print(f"  Davies-Bouldin Index: {validation_results['davies_bouldin_index']:.3f}")
    print(f"  Calinski-Harabasz Score: {validation_results['calinski_harabasz_score']:.1f}")

    print(f"\nCluster Sizes:")
    for cluster_id, size in sorted(validation_results['cluster_sizes'].items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {cluster_id}: {size} sensors")
    if len(validation_results['cluster_sizes']) > 10:
        print(f"  ... ({len(validation_results['cluster_sizes']) - 10} more clusters)")

    print(f"\nOutput Files:")
    print(f"  Word2Vec model: {output_dir / 'word2vec_model.bin'}")
    print(f"  KMeans model: {output_dir / 'kmeans_model.pkl'}")
    print(f"  Sensor mapping: {output_dir / 'sensor_cluster_mapping.csv'}")
    print(f"  Quality report: {output_dir / 'quality_report.json'}")

    print(f"\n✓ STAGE 3 PASSED: Production model training complete")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
