#!/usr/bin/env python3
"""
4_validate_fidelity.py
Validates the Simulator's accuracy (MAPE, R2) against Ground Truth data.
[FIX] DEBUG MODE ENABLED: Prints exact reason for skipped rows.
"""
import argparse
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_percentage_error, mean_squared_error

# --- PATH SETUP ---
CURRENT_DIR = Path(__file__).resolve().parent
SIM_ROOT = CURRENT_DIR.parent
sys.path.insert(0, str(SIM_ROOT))

ECOSYSTEM_ROOT = SIM_ROOT.parent
FAASINFER_ROOT = ECOSYSTEM_ROOT / "FaaSinfer"
if FAASINFER_ROOT.exists():
    sys.path.insert(0, str(FAASINFER_ROOT))
else:
    sys.path.insert(0, str(ECOSYSTEM_ROOT / "src" / "faasinfer"))

try:
    from simfaasinfer.planner.core import CapacityPlanner
    from faasinfer.model.model_descriptor import load_model_descriptor
except ImportError as e:
    print(f"❌ Import Error: {e}")
    sys.exit(1)

class WorkloadContext:
    def __init__(self, spec, prompt_len, gen_len):
        self._spec = spec
        self.prompt_len = prompt_len
        self.gen_len = gen_len

    def __getattr__(self, name):
        return getattr(self._spec, name)

def evaluate(models_dir, gt_csv, output_dir):
    print(f"📉 Loading Ground Truth: {gt_csv}")
    try:
        df = pd.read_csv(gt_csv)
    except Exception as e:
        print(f"❌ Failed to read CSV: {e}")
        return

    if df.empty:
        print("❌ CSV is empty.")
        return

    print(f"🧠 Initializing Simulator from {models_dir}...")
    planner = CapacityPlanner(models_dir)
    
    predictions = []
    actuals = []
    
    print(f"🚀 Simulating {len(df)} requests...")
    
    for i, row in df.iterrows():
        model_id = row['model']
        
        # 1. Load Model Spec (With Debugging)
        try:
            spec = load_model_descriptor(model_id)
        except Exception as e:
            print(f"⚠️ Row {i}: Failed to load model '{model_id}'. Error: {e}")
            continue

        # 2. Setup System Config
        # Pandas Series.get returns the value if exists, else default
        sys_conf = {
            "tp": int(row.get('tp', 1)),
            "pp": int(row.get('pp', 1)), 
            "batch_size": int(row.get('batch_size', 1)),
        }
        
        # 3. Workload Wrapper
        actual_gen = int(row.get('actual_gen_len', row.get('gen_len', 128)))
        prompt_len = int(row['prompt_len'])

        sim_context = WorkloadContext(spec, prompt_len, actual_gen)
        
        # 4. Simulate
        try:
            result = planner.simulate_request(sys_conf, sim_context)
            sim_lat = result['Total_Latency_ms']
            real_lat = row['real_latency_ms']
            
            if real_lat > 0 and sim_lat > 0:
                predictions.append(sim_lat)
                actuals.append(real_lat)
            else:
                print(f"⚠️ Row {i} ignored: Invalid latency (Sim={sim_lat:.2f}, Real={real_lat:.2f})")
                
        except Exception as e:
            print(f"⚠️ Row {i} Crashed during simulation: {e}")

    # --- REPORTING ---
    y_true = np.array(actuals)
    y_pred = np.array(predictions)
    
    if len(y_true) < 2:
        print(f"❌ Not enough valid predictions ({len(y_true)}). Check the warnings above.")
        return

    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    corr = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else 0

    print("\n" + "="*30 + " FIDELITY REPORT " + "="*30)
    print(f"Samples        : {len(y_true)}")
    print(f"MAPE (%)       : {mape:.4f}")
    print(f"RMSE (ms)      : {rmse:.4f}")
    print(f"R2 Score       : {r2:.4f}")
    print(f"Correlation    : {corr:.4f}")
    print("="*77)

    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.5, label='Samples')
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([0, max_val], [0, max_val], 'r--', label='Perfect Fidelity')
    plt.xlabel("Real Latency (ms)")
    plt.ylabel("Simulated Latency (ms)")
    plt.title(f"SimFaaSInfer Fidelity\n(R2={r2:.2f}, MAPE={mape:.1f}%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, "fidelity_scatter.png"))
    print(f"✅ Saved Plot: {os.path.join(output_dir, 'fidelity_scatter.png')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--output", default="results/validation")
    args = parser.parse_args()
    evaluate(args.models_dir, args.ground_truth, args.output)