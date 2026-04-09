
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple

class NBackLoader:
    """
    Loader for N-back cognitive score data.
    Parses 'func_shape_tests' (session level) and 'func_individual_shapes' (trial level).
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.shape_tests_path = self.data_dir / "n-back_cognitive_scores" / "func_shape_tests_20251117.xlsx"
        self.individual_shapes_path = self.data_dir / "n-back_cognitive_scores" / "func_individual_shapes_20251117.csv"

    def load_shape_tests(self) -> pd.DataFrame:
        """Loads session-level shape test data."""
        if not self.shape_tests_path.exists():
            raise FileNotFoundError(f"Shape tests file not found: {self.shape_tests_path}")
        
        df = pd.read_excel(self.shape_tests_path)
        # Extract func_id from 'Device' column (e.g., 'func001-w1w' -> 'func001')
        df['func_id'] = df['Device'].apply(lambda x: x.split('-')[0] if isinstance(x, str) else x)
        return df

    def load_individual_shapes(self) -> pd.DataFrame:
        """Loads trial-level individual shape data."""
        if not self.individual_shapes_path.exists():
            raise FileNotFoundError(f"Individual shapes file not found: {self.individual_shapes_path}")
        
        # Read CSV with low_memory=False to handle mixed types if necessary, though structure seems clean
        df = pd.read_csv(self.individual_shapes_path)
        
        # Merge with shape tests to get func_id if tag_id links them?
        # Inspection showed 'tag_id' is shared. We might need to join to get func_id.
        return df

    def get_aggregated_metrics(self) -> pd.DataFrame:
        """
        Computes aggregated N-back metrics per participant.
        
        Metrics:
        - Mean Reaction Time (Correct vs Wrong)
        - Accuracy (Score / Attempted)
        - Intra-individual Variability (IIV) of Reaction Time (SD)
        """
        tests_df = self.load_shape_tests()
        
        # Cleaning
        tests_df['Score'] = pd.to_numeric(tests_df['Score'], errors='coerce')
        tests_df['Number Attempted'] = pd.to_numeric(tests_df['Number Attempted'], errors='coerce')
        
        # Valid sessions only (at least one attempt)
        valid_tests = tests_df[tests_df['Number Attempted'] > 0].copy()
        
        # Compute accuracy per session
        valid_tests['accuracy'] = valid_tests['Score'] / valid_tests['Number Attempted']
        
        # Aggregation by func_id
        agg_metrics = valid_tests.groupby('func_id').agg({
            'accuracy': ['mean', 'std'],
            'All Mean Reaction': 'mean',
            'All Std Reaction': 'mean', # Average of SDs (IIV proxy)
            'Score': 'sum',
            'Number Attempted': 'sum'
        })
        
        # Flatten columns
        agg_metrics.columns = ['_'.join(col).strip() for col in agg_metrics.columns.values]
        agg_metrics = agg_metrics.reset_index()
        
        # Rename for clarity
        agg_metrics = agg_metrics.rename(columns={
            'accuracy_mean': 'nback_accuracy_mean',
            'accuracy_std': 'nback_accuracy_std',
            'All Mean Reaction_mean': 'nback_rt_mean',
            'All Std Reaction_mean': 'nback_iiv_mean'
        })
        
        return agg_metrics

    def get_joined_data(self) -> pd.DataFrame:
        """
        Joins individual shapes with test metadata to get func_id for every trial.
        Useful for detailed trial-level analysis.
        """
        tests_df = self.load_shape_tests()
        shapes_df = self.load_individual_shapes()
        
        # 'tag_id' seems to be the join key based on file description.
        # Let's verify column names match. 
        # Inspection of shapes_df showed 'tag_id'.
        # Inspection of tests_df showed 'tag_id' wasn't explicitly printed in script output (truncated),
        # but typical schema implies a common key. Let's assume 'Device' + 'Finish Date/Time' or similar unique ID matches 'tag_id'.
        # Wait, the prompt description said: "The shapes from the same test ... can be identified using the “tag_id”, which will be the same for all shapes from the same test."
        # It implies tag_id exists in both? Or tests_df IS the metadata for the tag_id group.
        
        # Actually, looking at the provided inspection output for `func_individual_shapes`:
        # Columns: ['tag_id', 'test_id', 'device_id', 'trigger', 'finish_time', 'time_zone', 'utc_offset', 'duration', 'shape_number', 'previous_shape', 'current_shape', 'score', 'reaction_time', ...?]
        
        # And `func_shape_tests`:
        # Columns: [..., 'Device', 'Prompt trigger', ...]
        
        # It's likely we can extract 'func_id' directly from 'device_id' in shapes_df if it exists.
        # Let's check the inspection output again to be safe.
        pass 
