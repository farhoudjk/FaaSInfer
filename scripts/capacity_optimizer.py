#!/usr/bin/env python3
"""
Capacity Optimizer for SimFaaSInfer.
Determines the optimal GPU configuration (TP/DP) to meet SLOs at minimum cost.
"""

import argparse
import json
import logging
import sys
import os
import yaml
from pathlib import Path

# Ensure simfaasinfer is in path
CURRENT_DIR = Path(__file__).resolve().parent
SIM_ROOT = CURRENT_DIR.parent
sys.path.insert(0, str(SIM_ROOT))

try:
    from simfaasinfer.planner.core import CapacityPlanner
except ImportError:
    print("❌ Error: SimFaaSInfer core not found. Check PYTHONPATH.")
    sys.exit(1)

logger = logging.getLogger("CapacityOptimizer")

# --- DATASET REGISTRY (Workload Presets) ---
DATASET_STATS = {
    "synthetic": {
        "prompt_mean": 128, "prompt_std": 0,
        "gen_mean": 128,    "gen_std": 0
    },
    "sharegpt": { # Chatbot: Long prompts, variable generation
        "prompt_mean": 1024, "prompt_std": 350,
        "gen_mean": 256,     "gen_std": 100
    },
    "gsm8k": { # Reasoning: Short prompt, medium generation
        "prompt_mean": 256, "prompt_std": 50,
        "gen_mean": 128,    "gen_std": 20
    },
    "code_alpaca": { # Coding: Medium prompt, long generation
        "prompt_mean": 512,  "prompt_std": 120,
        "gen_mean": 512,     "gen_std": 200
    }
}

def hydrate_workload_preset(config):
    """Translates high-level presets (e.g. 'sharegpt') into statistical params."""
    preset_name = config['workload'].get('dataset_preset', 'synthetic')
    stats = DATASET_STATS.get(preset_name, DATASET_STATS['synthetic'])
    
    # Allow overrides from config
    p_mean = config['workload'].get('prompt_len_mean', stats['prompt_mean'])
    g_mean = config['workload'].get('gen_len_mean', stats['gen_mean'])
    
    return {
        "prompt_len": p_mean,
        "gen_len": g_mean,
        "prompt_std": stats['prompt_std'],
        "gen_std": stats['gen_std'],
        "arrival_pattern": config['workload'].get('arrival_pattern', 'poisson'),
        "cv": config['workload'].get('burstiness_cv', 1.0),
        "rps": config['workload'].get('req_per_sec', 1.0)
    }

def run_simulation(planner, sys_config, model_config, workload_config):
    """Interface to the Simulator Core."""
    # Combine configs for the simulator
    request_config = {
        **sys_config,
        **model_config,
        "arrival_cv": workload_config['cv'],
        "rps": workload_config['rps'],
        "prompt_len": workload_config['prompt_len'],
        "gen_len": workload_config['gen_len']
    }
    
    try:
        # Call the Core Simulator
        result = planner.simulate_request(sys_config, request_config)
        return result
    except Exception as e:
        logger.error(f"Simulation failed for {sys_config}: {e}")
        return None

def sweep_configurations(config, planner):
    """
    Sweeps the design space based on CONFIG KNOBS.
    Iterates through GPU counts and TP/DP splits.
    """
    results = []
    
    # 1. Parse Parallelism Constraints
    p_conf = config['parallelism']
    valid_tp = p_conf.get('valid_tp_sizes', [1, 2, 4, 8])
    min_tp = p_conf.get('min_tp', 1)
    max_tp = p_conf.get('max_tp', 8)
    
    # 2. Parse Workload
    workload_stats = hydrate_workload_preset(config)
    model_spec = config['model_config']
    target_rps = workload_stats['rps']
    avg_gen_len = workload_stats['gen_len']
    
    # 3. Define Search Space
    max_gpus = 16 
    gpu_counts = range(min_tp, max_gpus + 1)
    
    print(f"\n🔍 Starting Optimization for {model_spec['name']}...")
    print(f"   Workload: {config['workload']['dataset_preset']} (RPS={target_rps:.1f})")
    print(f"   SLOs: TTFT < {config['slos']['ttft_ms']}ms | TPOT < {config['slos']['tpot_ms']}ms")
    print("-" * 75)

    for total_gpus in gpu_counts:
        for tp in valid_tp:
            # Constraint Checks
            if tp < min_tp or tp > max_tp: continue
            if total_gpus % tp != 0: continue # Must partition evenly
                
            dp_replicas = total_gpus // tp
            
            sys_conf = {
                "tp": tp,
                "pp": 1, 
                "dp_replicas": dp_replicas,
                "total_gpus": total_gpus,
                "batch_size": 32 # Can be made dynamic in future
            }
            
            # Run Sim
            sim_result = run_simulation(planner, sys_conf, model_spec, workload_stats)
            
            if sim_result:
                # --- FIX 1: Sanitize numpy types to python types for JSON serialization ---
                sim_result = {k: float(v) for k, v in sim_result.items()}
                
                # --- FIX 2: Add Capacity (Throughput) Constraint ---
                # Simulator returns Throughput in Tokens/Sec for ONE replica
                token_capacity_per_replica = sim_result['Throughput']
                
                # System Capacity = (Tokens/Sec/Replica * Num_Replicas) / Tokens_Per_Request
                # Note: We use generation length as the primary bottleneck for throughput
                total_token_capacity = token_capacity_per_replica * dp_replicas
                system_rps_capacity = total_token_capacity / max(1, avg_gen_len)
                
                capacity_ok = system_rps_capacity >= target_rps
                
                # Latency Checks
                ttft_slo = config['slos']['ttft_ms']
                tpot_slo = config['slos']['tpot_ms']
                
                ttft_ok = sim_result['TTFT_ms'] <= ttft_slo
                tpot_ok = sim_result['TPOT_ms'] <= tpot_slo
                
                # Combined Compliance
                is_compliant = bool(ttft_ok and tpot_ok and capacity_ok)
                
                results.append({
                    "config": sys_conf,
                    "metrics": sim_result,
                    "compliant": is_compliant,
                    "capacity_rps": system_rps_capacity,
                    "cost": total_gpus * config['hardware']['cost_per_hour']
                })
                
                status = "✅" if is_compliant else "❌"
                
                # Determine Failure Reason
                reasons = []
                if not ttft_ok: reasons.append(f"TTFT {sim_result['TTFT_ms']:.0f}>{ttft_slo}")
                if not tpot_ok: reasons.append(f"TPOT {sim_result['TPOT_ms']:.1f}>{tpot_slo}")
                if not capacity_ok: reasons.append(f"Cap {system_rps_capacity:.1f}<{target_rps} RPS")
                
                reason_str = f"({', '.join(reasons)})" if reasons else ""

                print(f"   [GPUs={total_gpus:<2}] {dp_replicas}x(TP={tp}) -> "
                      f"TTFT:{sim_result['TTFT_ms']:.0f}ms | Cap:{system_rps_capacity:.1f} RPS {status} {reason_str}")

    return results

def generate_report(results, output_file):
    """Selects and saves the best configuration."""
    compliant = [r for r in results if r['compliant']]
    
    if not compliant:
        print("\n⚠️  NO CONFIGURATION MET THE SLOs!")
        # Save even failed results for debugging
        with open(output_file, 'w') as f: json.dump(results, f, indent=2)
        return

    # Sort by Cost (Ascending), then Latency
    compliant.sort(key=lambda x: (x['cost'], x['metrics']['TTFT_ms']))
    best = compliant[0]
    
    print("\n" + "="*60)
    print("🏆 OPTIMAL CAPACITY RECOMMENDATION")
    print("="*60)
    print(f"Topology:       {best['config']['total_gpus']} GPUs "
          f"({best['config']['dp_replicas']} Replicas of TP={best['config']['tp']})")
    print(f"Projected Cost: ${best['cost']:.2f} / hour")
    print(f"Performance:    TTFT={best['metrics']['TTFT_ms']:.0f}ms")
    print(f"Capacity:       {best['capacity_rps']:.1f} RPS (Target: {best['metrics'].get('rps', 'N/A')})")
    print("-" * 60)
    
    with open(output_file, 'w') as f:
        json.dump(best, f, indent=2)
    print(f"Detailed recommendation saved to {output_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="../planner_config.yaml", help="Path to planner_config.yaml")
    parser.add_argument("--models-dir", default="../models", help="Path to trained RF models")
    parser.add_argument("--output", default="optimization_result.json")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        logger.error(f"Config file not found: {args.config}")
        sys.exit(1)
        
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    planner = CapacityPlanner(args.models_dir)
    
    # Execute Optimizer
    results = sweep_configurations(config, planner)
    generate_report(results, args.output)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    main()