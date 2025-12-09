#!/usr/bin/env python3
"""
Data Ingestion Script
Converts raw JSON profiles from FaaSInfer into ML-ready CSVs.
"""
import argparse
import os
import sys
from pathlib import Path

# --- PATH SETUP (FIXED) ---
# 1. Identify the script's directory (Ecosystem/SimFaaSInfer/scripts)
CURRENT_DIR = Path(__file__).resolve().parent
# 2. Point to the Project Root (Ecosystem/SimFaaSInfer)
# This allows us to do "from simfaasinfer.ingestion..."
SIM_ROOT = CURRENT_DIR.parent
sys.path.insert(0, str(SIM_ROOT))

try:
    from simfaasinfer.ingestion.standardizer import DataStandardizer
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print(f"   PYTHONPATH is: {sys.path}")
    sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Profiler Data for SimFaaSInfer")
    parser.add_argument("--input", required=True, help="Path to campaign results")
    parser.add_argument("--output", required=True, help="Path to save CSV files")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"❌ Input path does not exist: {args.input}")
        sys.exit(1)

    print(f"🚀 Ingesting from: {args.input}")
    print(f"📂 Output to:    {args.output}")
    
    std = DataStandardizer(args.input, args.output)
    std.process()