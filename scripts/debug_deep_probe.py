#!/usr/bin/env python3
import pandas as pd
import sys
import os
from pathlib import Path

# Setup Paths
CURRENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT_DIR.parent))
sys.path.insert(0, str(CURRENT_DIR.parent.parent / "FaaSinfer"))

from simfaasinfer.planner.core import CapacityPlanner
from faasinfer.model.model_descriptor import load_model_descriptor

class WorkloadContext:
    def __init__(self, spec, prompt_len, gen_len):
        self._spec = spec
        self.prompt_len = prompt_len
        self.gen_len = gen_len
    def __getattr__(self, name):
        return getattr(self._spec, name)

def probe():
    print("🔎 STARTING DEEP PROBE (WITH SAFE SCALING CHECK)...")
    
    csv_path = "Ecosystem/SimFaaSInfer/data/ground_truth.csv"
    if not os.path.exists(csv_path):
        print("❌ CSV not found.")
        return
    
    df = pd.read_csv(csv_path)
    row = df.iloc[0]
    
    planner = CapacityPlanner("Ecosystem/SimFaaSInfer/models")
    spec = load_model_descriptor(row['model'])
    
    # [FIX] Use actual_gen_len if available, else fallback to gen_len
    actual_gen = int(row.get('actual_gen_len', row.get('gen_len', 128)))
    sim_context = WorkloadContext(spec, int(row['prompt_len']), actual_gen)
    
    tp = int(row['tp'])
    bs = int(row['batch_size'])
    hidden_dim = spec.embedding_dim
    
    print(f"🧠 MODEL: {spec.model_id} (Hidden={hidden_dim})")
    print("-" * 80)
    print(f"{'OPERATOR':<20} | {'SEQ':<5} | {'RAW PREDICT (ms)':<18} | {'SAFE PREDICT (ms)':<18}")
    print("-" * 80)

    # Test Helper
    def test_op(op_name, seq_len):
        feat = {"tp": tp, "pp": 1, "batch_size": bs, "hidden_dim": hidden_dim, "seq_len": seq_len}
        
        # 1. Raw RF Prediction
        raw = planner.predictor.predict_latency(op_name, feat)
        
        # 2. Safe Scaling (Manually replicating core.py logic)
        safe_val = 0
        if seq_len >= 64:
            safe_val = raw
        else:
            # Scale from 128
            feat_128 = feat.copy()
            feat_128["seq_len"] = 128
            ref = planner.predictor.predict_latency(op_name, feat_128)
            safe_val = (ref / 128.0) * seq_len
            safe_val = max(safe_val, 0.005)

        print(f"{op_name:<20} | {seq_len:<5} | {raw:<18.4f} | {safe_val:<18.4f}")

    # 1. Check Normal Prefill
    test_op("mlp_up_proj", int(row['prompt_len']))
    
    # 2. Check The Problematic Decode (Seq=1)
    print("-" * 80)
    test_op("mlp_up_proj", 1)
    test_op("mlp_activation", 1)
    test_op("add", 1)
    test_op("input_layernorm", 1)
    
    # 3. Check the Anchor (Seq=128)
    print("-" * 80)
    print("Checking Anchor Points (Seq=128):")
    test_op("mlp_up_proj", 128)
    test_op("add", 128)

    # 4. Run Core
    print("-" * 80)
    result = planner.simulate_request({"tp": tp, "batch_size": bs}, sim_context)
    print(f"🔮 CORE SIMULATION TOTAL: {result['Total_Latency_ms']:.4f} ms")
    print(f"✅ GROUND TRUTH         : {row['real_latency_ms']:.4f} ms")

if __name__ == "__main__":
    probe()