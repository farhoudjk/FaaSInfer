"""
Fair Simulator Validation Framework

This script implements a two-phase validation approach:
1. Phase 1: Generate workload and run against real inference engine
2. Phase 2: Convert real results to trace and run simulator
3. Phase 3: Compare distributions for fidelity assessment

This ensures fair comparison using identical workload patterns.
"""
import sys
import os
sys.path.insert(0, os.path.abspath('..'))
sys.path.insert(0, os.path.abspath('.'))

import yaml
import asyncio
import argparse
from pathlib import Path
from datetime import datetime

from simfaasinfer.validation.workload_generator import WorkloadGenerator
from simfaasinfer.validation.inference_client import InferenceClient
from simfaasinfer.validation.trace_converter import TraceConverter
from simfaasinfer.simulation.trace_generator import TraceRequestGenerator
from simfaasinfer.simulation.discrete_event_sim import DiscreteEventSimulator
from simfaasinfer.validation.distributional_evaluator import DistributionalFidelityEvaluator


class ModelSpec:
    """Simple model specification class."""
    def __init__(self, num_layers, embedding_dim):
        self.num_layers = num_layers
        self.embedding_dim = embedding_dim
        self.prompt_len = 512  # Will be overridden per request
        self.gen_len = 128     # Will be overridden per request


class MockCapacityPlanner:
    """Mock capacity planner for testing."""
    def __init__(self, models_dir=None):
        self.models_dir = models_dir

    def simulate_request(self, system_config, model_spec, is_cold_start=False):
        base_prefill_ms = 0.05 * model_spec.prompt_len
        base_decode_ms = 0.02 * model_spec.gen_len
        layer_penalty = 0.1 * (model_spec.num_layers / 32.0) * (model_spec.embedding_dim / 4096.0)
        tpot_ms = base_decode_ms * (1.0 + layer_penalty)
        ttft_ms = 30.0 + base_prefill_ms * (1.0 + 0.5 * layer_penalty)
        total_ms = ttft_ms + tpot_ms * model_spec.gen_len / max(1, model_spec.gen_len)
        if is_cold_start:
            total_ms += 200.0
            ttft_ms += 100.0
        return {
            'TTFT_ms': float(ttft_ms),
            'TPOT_ms': float(tpot_ms),
            'Total_Latency_ms': float(total_ms)
        }


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def print_header(title: str):
    """Print a formatted header."""
    print("\n" + "="*80)
    print(f"{title:^80}")
    print("="*80)


def print_phase(phase_num: int, total_phases: int, description: str):
    """Print phase information."""
    print(f"\n[Phase {phase_num}/{total_phases}] {description}")
    print("-" * 80)


async def run_validation(config_path: str):
    """
    Run the complete fair validation workflow.

    Args:
        config_path: Path to configuration YAML file
    """
    # Load configuration
    print_header("FAIR SIMULATOR VALIDATION FRAMEWORK")
    print(f"\nLoading configuration from: {config_path}")
    config = load_config(config_path)

    # Setup output directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_output_dir = Path(config['output']['base_dir']) / timestamp
    real_results_dir = base_output_dir / config['output']['real_results_dir']
    sim_results_dir = base_output_dir / config['output']['simulator_results_dir']
    comparison_dir = base_output_dir / config['output']['comparison_dir']

    for dir_path in [real_results_dir, sim_results_dir, comparison_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {base_output_dir}")

    # =========================================================================
    # PHASE 1: Generate Workload and Run Real Inference
    # =========================================================================
    print_phase(1, 3, "Generate Workload and Run Real Inference")

    print("\n1.1 Generating workload...")
    workload_gen = WorkloadGenerator(
        dataset_path=config['workload']['dataset_path'],
        workload_type=config['workload']['type'],
        requests_per_second=config['workload']['requests_per_second'],
        total_requests=config['workload']['total_requests'],
        max_prompt_tokens=config['model']['max_prompt_tokens'],
        max_decode_tokens=config['model']['max_decode_tokens'],
        sampling_strategy=config['workload']['sampling_strategy']
    )

    requests = workload_gen.get_requests()

    # Save workload plan
    workload_plan_path = real_results_dir / "workload_plan.json"
    workload_gen.save_workload_plan(str(workload_plan_path))

    # Print workload statistics
    stats = workload_gen.get_statistics()
    print(f"\n   Workload Statistics:")
    print(f"      Total requests: {stats['total_requests']}")
    print(f"      Duration: {stats['duration_seconds']:.2f} seconds")
    print(f"      Target RPS: {stats['target_rps']:.2f}")
    print(f"      Prompt tokens (mean): {stats['prompt_length_stats']['mean']:.0f}")
    print(f"      Expected output tokens (mean): {stats['expected_tokens_stats']['mean']:.0f}")

    print("\n1.2 Running real inference workload...")
    print(f"   Backend: {config['real_inference']['backend']}")
    print(f"   Endpoint: {config['real_inference']['endpoint']}")

    client = InferenceClient(
        backend=config['real_inference']['backend'],
        endpoint=config['real_inference']['endpoint'],
        model_id=config['real_inference'].get('model_id'),  # For FaaSInfer
        tenant_id=config['real_inference'].get('tenant_id', 'validation_test'),  # For FaaSInfer
        api_key=config['real_inference'].get('api_key'),
        timeout=config['real_inference']['timeout_seconds'],
        max_retries=config['real_inference']['max_retries'],
        retry_delay=config['real_inference']['retry_delay_seconds'],
        temperature=config['real_inference']['temperature'],
        top_p=config['real_inference']['top_p'],
        max_tokens=config['model']['max_decode_tokens']
    )

    real_results = await client.run_workload(requests)

    # =========================================================================
    # PHASE 2: Convert Results to Trace and Run Simulator
    # =========================================================================
    print_phase(2, 3, "Convert Results to Trace and Run Simulator")

    print("\n2.1 Converting real results to simulator trace...")
    converter = TraceConverter()
    converter.load_real_results(real_results)
    trace_df = converter.convert_to_trace()

    # Save trace and baseline
    trace_path = converter.get_trace_file_path(sim_results_dir)
    baseline_path = converter.get_baseline_file_path(comparison_dir)

    converter.save_trace(trace_path)
    converter.save_real_results(baseline_path)
    converter.generate_summary(real_results_dir)

    print("\n2.2 Running simulator with converted trace...")

    # Initialize capacity planner
    try:
        from simfaasinfer.planner.core import CapacityPlanner
        planner = CapacityPlanner(config['simulator']['planner']['models_dir'])
        print("   ✅ Using real CapacityPlanner")
    except Exception as e:
        print(f"   ⚠️  Real CapacityPlanner not available, using mock")
        planner = MockCapacityPlanner(config['simulator']['planner']['models_dir'])

    # Setup model and system config
    model_spec = ModelSpec(
        num_layers=config['model']['num_layers'],
        embedding_dim=config['model']['embedding_dim']
    )

    system_config = {
        'tp': config['simulator']['system']['tensor_parallel'],
        'pp': config['simulator']['system']['pipeline_parallel'],
        'batch_size': config['simulator']['system']['batch_size']
    }

    print(f"   System config: TP={system_config['tp']}, PP={system_config['pp']}, BS={system_config['batch_size']}")
    print(f"   Model: {model_spec.num_layers} layers, {model_spec.embedding_dim}D")

    # Run simulator
    trace_gen = TraceRequestGenerator(
        trace_file=trace_path,
        prefill_scale=1.0,
        decode_scale=1.0,
        time_scale=1.0
    )

    simulator = DiscreteEventSimulator(
        capacity_planner=planner,
        system_config=system_config,
        model_spec=model_spec,
        num_replicas=config['simulator']['num_replicas'],
        cold_start_prob=config['simulator']['cold_start_probability']
    )

    completed_requests = simulator.run_simulation(trace_gen)

    # Save simulator results
    sim_output_path = sim_results_dir / "simulated_results.csv"
    import csv
    with open(sim_output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "request_id", "arrived_at", "completed_at",
            "ttft_ms", "tpot_ms", "e2e_latency_ms", "queuing_delay_ms"
        ])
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

    print(f"   ✅ Saved simulator results to {sim_output_path}")

    # =========================================================================
    # PHASE 3: Compare Distributions
    # =========================================================================
    print_phase(3, 3, "Compare Distributions and Generate Report")

    evaluator = DistributionalFidelityEvaluator()
    evaluator.load_simulation_results(completed_requests)
    evaluator.load_real_world_metrics(baseline_path)

    comparison_results = evaluator.compare_distributions()
    evaluator.generate_report(output_dir=str(comparison_dir))

    # =========================================================================
    # Final Summary
    # =========================================================================
    print_header("VALIDATION COMPLETE")

    print(f"\n📁 All results saved to: {base_output_dir}/")
    print(f"\n📊 Key Metrics:")

    for metric_name in ['e2e_latency', 'ttft', 'tpot']:
        if metric_name in comparison_results:
            result = comparison_results[metric_name]
            print(f"\n   {metric_name.upper().replace('_', ' ')}:")
            print(f"      P50 Error: {result['p50_error_pct']:>6.2f}%")
            print(f"      P95 Error: {result['p95_error_pct']:>6.2f}%")
            print(f"      Mean Error: {result['mean_error_pct']:>6.2f}%")
            print(f"      KS Test p-value: {result['ks_pvalue']:>6.4f} "
                  f"({'PASS ✓' if result['ks_pvalue'] > 0.05 else 'FAIL ✗'})")

    # Check if validation passed
    thresholds = config['validation']['thresholds']
    passed = True

    print(f"\n🎯 Validation Thresholds:")
    for metric_name in ['e2e_latency', 'ttft', 'tpot']:
        if metric_name not in comparison_results:
            continue

        result = comparison_results[metric_name]
        p50_pass = result['p50_error_pct'] <= thresholds['p50_error_pct']
        p95_pass = result['p95_error_pct'] <= thresholds['p95_error_pct']

        print(f"   {metric_name}: P50 {'✓' if p50_pass else '✗'}, P95 {'✓' if p95_pass else '✗'}")

        if not (p50_pass and p95_pass):
            passed = False

    print("\n" + "="*80)
    if passed:
        print(f"{'✅ VALIDATION PASSED':^80}")
    else:
        print(f"{'⚠️  VALIDATION FAILED - Errors exceed thresholds':^80}")
    print("="*80 + "\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run fair simulator validation with real inference comparison"
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/workload_config.yaml',
        help='Path to configuration YAML file'
    )

    args = parser.parse_args()

    # Run validation
    asyncio.run(run_validation(args.config))


if __name__ == "__main__":
    main()
