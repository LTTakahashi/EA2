#!/usr/bin/env python3
"""
Batch processing script for Phase I Data Pipeline.
Converts raw CASAS text files to optimized HDF5 format.
"""

import os
import glob
from pathlib import Path
from casas_ssm.data.functional_parser import FunctionalDataParser

def process_all(raw_dir="data/raw", processed_dir="data/processed"):
    """
    Process all .txt files in raw_dir and save to processed_dir.
    """
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    
    # Find all txt files
    files = sorted(list(raw_path.glob("*.txt")))
    print(f"Found {len(files)} raw files in {raw_path}")
    
    parser = FunctionalDataParser(validate=True, optimize_memory=True)
    
    for i, fpath in enumerate(files):
        # Skip Zone.Identifier files
        if "Zone.Identifier" in fpath.name:
            continue
            
        out_name = fpath.stem + ".h5"
        out_path = proc_path / out_name
        
        if out_path.exists():
            print(f"[{i+1}/{len(files)}] Reprocessing {out_name} (schema update)...")
            # continue  <-- Force reprocess for Phase 1.3 schema update
            
        print(f"[{i+1}/{len(files)}] Processing {fpath.name}...")
        
        try:
            # Parse
            df = parser.parse_file(str(fpath), verbose=False)
            
            # Save HDF5 (now with timestamp index)
            parser.save_hdf5(df, str(out_path), verbose=True)
            
            # Save Audit Log (if any inferences were made)
            if parser.audit_log:
                audit_path = proc_path / f"{fpath.stem}_audit.json"
                parser.save_audit_log(str(audit_path), verbose=True)
                # Clear log for next file
                parser.audit_log = []
            
        except Exception as e:
            print(f"ERROR processing {fpath.name}: {e}")

if __name__ == "__main__":
    # Ensure we can import from src
    import sys
    sys.path.append("src")
    process_all()
