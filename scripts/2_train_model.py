#!/usr/bin/env python3
"""
Train Random Forest Models for SimFaaSInfer.
"""
import argparse
import os
import sys
from pathlib import Path

# --- PATH SETUP (FIXED) ---
CURRENT_DIR = Path(__file__).resolve().parent
SIM_ROOT = CURRENT_DIR.parent
sys.path.insert(0, str(SIM_ROOT))

try:
    from simfaasinfer.ml.predictor import OperatorPredictor
except ImportError as e:
    print(f"❌ Import Error: {e}")
    sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Performance Models")
    parser.add_argument("--data", required=True, help="Path to ml_ready CSV files")
    parser.add_argument("--models-dir", required=True, help="Output path for .pkl models")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data):
        print(f"❌ Data path not found: {args.data}")
        sys.exit(1)

    print(f"📂 Input Data: {args.data}")
    print(f"💾 Saving Models to: {args.models_dir}")
    
    trainer = OperatorPredictor(args.models_dir)
    trainer.train(args.data)