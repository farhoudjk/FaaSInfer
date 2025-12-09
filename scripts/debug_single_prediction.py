#!/usr/bin/env python3
import pandas as pd
import sys
import os
from pathlib import Path

# Setup Paths
CURRENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT_DIR.parent)) # SimFaaSInfer
sys.path.insert(0, str(CURRENT_DIR.parent.parent / "FaaSinfer")) # FaaSinfer

from simfaasinfer.planner.core import CapacityPlanner
from faasinfer.model.model_descriptor import load_model_descriptor

# Workload Wrapper
class WorkloadContext:
    def __init__(self, spec, prompt_len, gen_len):
        self._spec = spec
        self.prompt_len = prompt_len
        self.gen_len = gen_len
    def __getattr__(self, name):
        return getattr(self._spec, name)

def debug_simulation():
    # 1. Load Data
    csv_path = "Ecosystem/SimFaaSInfer/data/ground_truth.csv"
    if not os.path.exists(csv_path):
        print("❌ Ground truth CSV not found.")
        return
    
    df = pd.read_csv(csv_path)
    if df.empty:
        print("❌ CSV is empty.")
        return
        
    row = df.iloc[0]
    print(f"\n🔎 DEBUGGING ROW 0:\n{row}\n")
    
    # 2. Setup Simulator
    planner = CapacityPlanner("Ecosystem/SimFaaSInfer/models")
    spec = load_model_descriptor(row['model'])
    
    # 3. Prepare Inputs
    sys_conf = {"tp": int(row['tp']), "pp": 1, "batch_size": int(row['batch_size'])}
    sim_context = WorkloadContext(spec, int(row['prompt_len']), int(row['gen_len']))
    
    print("🧠 SIMULATOR INPUTS:")
    print(f"   Model: {spec.model_id} (Layers: {spec.num_layers}, Dim: {spec.embedding_dim})")
    print(f"   Workload: Prompt={sim_context.prompt_len}, Gen={sim_context.gen_len}")
    print(f"   System: TP={sys_conf['tp']}, BS={sys_conf['batch_size']}")
    
    # 4. Run with Manual Trace
    print("\n🧮 INTERNAL CALCULATIONS:")
    
    # Replicating core.py logic to print intermediates
    layers = spec.num_layers
    hidden_dim = spec.embedding_dim
    
    base_feat = {"tp": sys_conf['tp'], "pp": 1, "batch_size": sys_conf['batch_size'], "hidden_dim": hidden_dim, "seq_len": 0}
    
    # Prefill
    feat_prefill = base_feat.copy()
    feat_prefill["seq_len"] = sim_context.prompt_len
    t_prefill = planner.predictor.predict_latency("attn_prefill", feat_prefill)
    print(f"   [Prefill] Seq={feat_prefill['seq_len']} -> Latency per layer: {t_prefill:.4f} ms")
    
    # Compute
    t_mlp = planner.predictor.predict_latency("mlp_up_proj", feat_prefill)
    print(f"   [MLP] Latency per layer block: {t_mlp:.4f} ms")
    
    # Decode
    feat_decode = base_feat.copy()
    feat_decode["seq_len"] = sim_context.prompt_len + sim_context.gen_len
    t_decode = planner.predictor.predict_latency("attn_decode", feat_decode)
    print(f"   [Decode] Seq={feat_decode['seq_len']} -> Latency per layer: {t_decode:.4f} ms")
    
    # Final Result
    result = planner.simulate_request(sys_conf, sim_context)
    print(f"\n🔮 FINAL PREDICTION: {result['Total_Latency_ms']:.4f} ms")
    print(f"✅ REAL REALITY   : {row['real_latency_ms']:.4f} ms")
    
    diff = result['Total_Latency_ms'] - row['real_latency_ms']
    print(f"📉 ERROR          : {diff:.4f} ms")

if __name__ == "__main__":
    debug_simulation()