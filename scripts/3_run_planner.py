#!/usr/bin/env python3
import argparse
import sys
import os
import yaml
from pathlib import Path
from faasinfer.model import load_model_descriptor

# ... (imports setup) ...
try:
    from simfaasinfer.planner.core import CapacityPlanner
except ImportError:
    print("❌ Error: SimFaaSInfer core not found.")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="planner_config.yaml")
    parser.add_argument("--models-dir", default="models")
    # Allow user to specify model ID directly
    parser.add_argument("--model-id", help="Override model in config (e.g. llama-2-70b)")
    args = parser.parse_args()

    # 1. Load Planner Config
    with open(args.config, 'r') as f:
        conf = yaml.safe_load(f)

    # 2. Initialize Simulator
    planner = CapacityPlanner(args.models_dir)

    # 3. Load Model Spec (The New Way)
    # Prioritize CLI arg, then Config file name
    target_model = args.model_id or conf['model_config'].get('name')
    
    print(f"🧠 Loading Declarative Spec for: {target_model}")
    try:
        # This now returns a typed ModelSpec object
        model_spec = load_model_descriptor(target_model)
        
        # Inject workload specific attributes dynamically for the simulation run
        # (Since Schema is immutable data, we can attach runtime attrs to a wrapper or object if needed, 
        # but for this script we can just set attributes if Pydantic allows or pass separately)
        # For this simple script, we will just monkey-patch relevant workload attrs for the simulator
        model_spec.prompt_len = 512 
        model_spec.gen_len = 128
        
    except Exception as e:
        print(f"❌ Failed to load model spec: {e}")
        return

    # 4. Run Simulation
    sys_conf = {
        "tp": conf['parallelism']['min_tp'],
        "pp": 1,
        "batch_size": 32
    }
    
    print(f"\n🚀 Running Simulation for {model_spec.name}...")
    print(f"   Architecture: {model_spec.num_layers}L, {model_spec.num_q_heads}H, {model_spec.embedding_dim}D")
    
    result = planner.simulate_request(sys_conf, model_spec)
    
    print(f"\n📊 Results:")
    print(f"   TTFT: {result['TTFT_ms']:.2f} ms")
    print(f"   TPOT: {result['TPOT_ms']:.2f} ms")

if __name__ == "__main__":
    main()