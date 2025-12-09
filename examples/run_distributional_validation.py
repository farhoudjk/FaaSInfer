"""
End-to-end example of distributional fidelity validation.
This replaces point-wise validation and demonstrates distributional validation.
"""
import sys
import os
sys.path.insert(0, os.path.abspath('..'))  # so simfaasinfer package is importable if run from examples/
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
from simfaasinfer.simulation.trace_generator import TraceRequestGenerator
from simfaasinfer.simulation.discrete_event_sim import DiscreteEventSimulator
from simfaasinfer.validation.distributional_evaluator import DistributionalFidelityEvaluator

# Simple model spec class
class ModelSpec:
    def __init__(self, num_layers, embedding_dim):
        self.num_layers = num_layers
        self.embedding_dim = embedding_dim
        self.prompt_len = 512  # Will be overridden per request
        self.gen_len = 128     # Will be overridden per request

# Fallback mock CapacityPlanner in case the repo doesn't have one available at runtime.
class MockCapacityPlanner:
    """
    Lightweight mock planner. Replace with your real CapacityPlanner.
    This mock returns synthetic ms-based latencies.
    """
    def __init__(self, models_dir=None):
        self.models_dir = models_dir

    def simulate_request(self, system_config, model_spec, is_cold_start=False):
        # Very simple cost model:
        base_prefill_ms = 0.05 * model_spec.prompt_len
        base_decode_ms = 0.02 * model_spec.gen_len
        layer_penalty = 0.1 * (model_spec.num_layers / 32.0) * (model_spec.embedding_dim / 4096.0)
        tpot_ms = base_decode_ms * (1.0 + layer_penalty)
        ttft_ms = 30.0 + base_prefill_ms * (1.0 + 0.5 * layer_penalty)
        total_ms = ttft_ms + tpot_ms * model_spec.gen_len / max(1, model_spec.gen_len)  # crude
        if is_cold_start:
            total_ms += 200.0
            ttft_ms += 100.0
        return {
            'TTFT_ms': float(ttft_ms),
            'TPOT_ms': float(tpot_ms),
            'Total_Latency_ms': float(total_ms)
        }

def main():
    print("="*70)
    print(" "*15 + "DISTRIBUTIONAL FIDELITY VALIDATION")
    print("="*70)

    # ================ STEP 1: Initialize Capacity Planner ====================
    print("\n[1/5] Initializing Capacity Planner...")
    try:
        # Try to import your real capacity planner (adjust path as needed)
        from simfaasinfer.planner.core import CapacityPlanner  # noqa
        planner = CapacityPlanner("./trained_models")
        print("   ✅ Capacity planner (real) loaded")
    except Exception as e:
        print("   ⚠️ Real CapacityPlanner not found or failed to import. Using MockCapacityPlanner.")
        planner = MockCapacityPlanner(models_dir="./trained_models")

    # ================ STEP 2: System Configuration ====================
    print("\n[2/5] Setting up system configuration...")
    system_config = {
        "tp": 1,
        "pp": 1,
        "batch_size": 1
    }

    model_spec = ModelSpec(num_layers=32, embedding_dim=4096)
    print(f"   ✅ System: TP={system_config['tp']}, PP={system_config['pp']}, BS={system_config['batch_size']}")
    print(f"   ✅ Model: {model_spec.num_layers} layers, {model_spec.embedding_dim}D")

    # ================ STEP 3: Load Trace and Run Simulation ====================
    print("\n[3/5] Loading trace and running simulation...")

    trace_file = "data/traces/azure_trace_vidur_format.csv"
    trace_gen = TraceRequestGenerator(trace_file=trace_file,
                                      prefill_scale=1.0,
                                      decode_scale=1.0,
                                      time_scale=1.0)

    simulator = DiscreteEventSimulator(
        capacity_planner=planner,
        system_config=system_config,
        model_spec=model_spec,
        num_replicas=4,   # adjust to test queuing
        cold_start_prob=0.05
    )

    completed_requests = simulator.run_simulation(trace_gen)

    # Save simulated results for inspection
    out_dir = "../validation_results"
    os.makedirs(out_dir, exist_ok=True)
    import csv
    out_csv = os.path.join(out_dir, "simulated_results.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["request_id", "arrived_at", "completed_at", "ttft_ms", "tpot_ms", "e2e_latency_ms", "queuing_delay_ms"])
        for r in completed_requests:
            writer.writerow([
                r.request_id,
                r.arrived_at,
                r.completed_at,
                r.ttft * 1000.0,
                r.tpot * 1000.0,
                r.e2e_latency * 1000.0,
                r.queuing_delay * 1000.0
            ])
    print(f"   ✅ Simulated results saved to {out_csv}")

    # ================ STEP 4: Load Real-World Metrics ====================
    print("\n[4/5] Loading real-world baseline metrics...")
    real_metrics_file = "data/validation/real_world_trace_results.csv"
    evaluator = DistributionalFidelityEvaluator()
    evaluator.load_simulation_results(completed_requests)
    evaluator.load_real_world_metrics(real_metrics_file)

    # ================ STEP 5: Compare and Generate Report ====================
    print("\n[5/5] Comparing distributions and generating report...")
    comparison_results = evaluator.compare_distributions()
    evaluator.generate_report(output_dir=out_dir)

    print("\n" + "="*70)
    print(" "*25 + "VALIDATION COMPLETE")
    print("="*70)
    print(f"\n📁 Results saved to: {out_dir}/")
    e2e_results = comparison_results.get('e2e_latency', {})
    if e2e_results:
        print(f"   E2E Latency P50 Error: {e2e_results['p50_error_pct']:.2f}%")
        print(f"   E2E Latency P95 Error: {e2e_results['p95_error_pct']:.2f}%")
        print(f"   KS Test p-value: {e2e_results['ks_pvalue']:.4f} "
              f"({'PASS' if e2e_results['ks_pvalue'] > 0.05 else 'FAIL'} at α=0.05)")

if __name__ == "__main__":
    main()
