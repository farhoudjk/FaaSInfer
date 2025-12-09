# Fair Simulator Validation Framework

A comprehensive framework for validating simulator fidelity through fair comparison with real inference systems.

## Overview

This framework implements a **two-phase validation approach** that ensures fair comparison between simulator predictions and real inference performance:

1. **Phase 1: Real Inference Testing**
   - Generate workload from datasets (ShareGPT, GSM8K)
   - Run against actual inference engine (vLLM, TGI)
   - Collect ground truth metrics (TTFT, TPOT, E2E latency)

2. **Phase 2: Simulator Testing**
   - Convert real results into simulator trace format
   - Run simulator with identical workload patterns
   - Preserves: arrival times, token distributions, request characteristics

3. **Phase 3: Statistical Comparison**
   - Distributional fidelity analysis
   - Kolmogorov-Smirnov tests
   - Percentile error metrics
   - Visual comparison plots

## Why This Approach?

Traditional validation often uses **pre-existing traces** with **assumed baseline metrics**, which can lead to:
- Unfair comparisons due to workload mismatches
- Unverifiable ground truth
- Circular validation (simulator validating itself)

Our approach ensures:
- **Ground truth from real systems**: Metrics come from actual inference
- **Identical workload patterns**: Same requests, arrival times, token distributions
- **Reproducible results**: Configuration-driven, deterministic
- **Statistical rigor**: Multiple tests for distribution comparison

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Fair Validation Framework                     │
└─────────────────────────────────────────────────────────────────┘

Phase 1: Real Inference
┌──────────────────┐      ┌──────────────────┐      ┌──────────────┐
│ Workload         │ ---> │ Inference        │ ---> │ Real Results │
│ Generator        │      │ Client           │      │ (Ground      │
│ (ShareGPT/GSM8K) │      │ (vLLM/TGI)       │      │  Truth)      │
└──────────────────┘      └──────────────────┘      └──────────────┘

Phase 2: Simulator Testing
┌──────────────────┐      ┌──────────────────┐      ┌──────────────┐
│ Trace            │ ---> │ Discrete Event   │ ---> │ Sim Results  │
│ Converter        │      │ Simulator        │      │              │
│ (Real -> Trace)  │      │                  │      │              │
└──────────────────┘      └──────────────────┘      └──────────────┘

Phase 3: Validation
┌──────────────────┐      ┌──────────────────┐      ┌──────────────┐
│ Distributional   │ ---> │ Statistical      │ ---> │ Fidelity     │
│ Evaluator        │      │ Tests            │      │ Report       │
│                  │      │ (KS, EMD)        │      │ + Plots      │
└──────────────────┘      └──────────────────┘      └──────────────┘
```

## Directory Structure

```
examples/
├── run_fair_validation.py        # Main orchestrator script
├── configs/
│   ├── workload_config.yaml      # Default configuration
│   ├── gsm8k_example.yaml        # GSM8K workload example
│   └── high_load_example.yaml    # High-load stress test
└── README_FAIR_VALIDATION.md     # This file

simfaasinfer/validation/
├── workload_generator.py         # Generates requests from datasets
├── inference_client.py           # Real inference API client
├── trace_converter.py            # Converts results to trace format
└── distributional_evaluator.py   # Statistical comparison
```

## Quick Start

### 1. Prerequisites

Install required dependencies:
```bash
pip install aiohttp pandas numpy scipy matplotlib pyyaml
```

### 2. Prepare Dataset

Download ShareGPT or GSM8K dataset:
```bash
# Example: ShareGPT
wget https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json \
  -O data/datasets/sharegpt.json

# Example: GSM8K
wget https://huggingface.co/datasets/gsm8k/resolve/main/data/train.jsonl \
  -O data/datasets/gsm8k.json
```

### 3. Start Inference Server

Start your inference backend (example with vLLM):
```bash
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-2-7b-hf \
  --port 8000
```

### 4. Configure Validation

Edit `configs/workload_config.yaml`:
```yaml
workload:
  type: "sharegpt"
  dataset_path: "data/datasets/sharegpt.json"
  requests_per_second: 2.0
  total_requests: 100

real_inference:
  backend: "vllm"
  endpoint: "http://localhost:8000"
```

### 5. Run Validation

```bash
cd examples
python run_fair_validation.py --config configs/workload_config.yaml
```

## Configuration Guide

### Workload Configuration

```yaml
workload:
  type: "sharegpt"              # Dataset type: sharegpt, gsm8k, custom
  dataset_path: "path/to/data"  # Path to dataset file
  requests_per_second: 2.0      # Target request rate (Poisson arrival)
  total_requests: 100           # Number of requests to generate
  sampling_strategy: "random"   # random, sequential, or stratified
```

**Sampling Strategies:**
- `random`: Random sampling from dataset
- `sequential`: First N requests in order
- `stratified`: Stratified by prompt length (preserves length distribution)

### Model Configuration

```yaml
model:
  name: "meta-llama/Llama-2-7b-hf"
  num_layers: 32
  embedding_dim: 4096
  max_prompt_tokens: 2048
  max_decode_tokens: 512
```

### Real Inference Configuration

```yaml
real_inference:
  backend: "vllm"              # vllm, tgi, or openai
  endpoint: "http://localhost:8000"
  timeout_seconds: 300
  max_retries: 3
  temperature: 1.0
  top_p: 1.0
```

**Supported Backends:**
- `vllm`: vLLM OpenAI-compatible API
- `tgi`: HuggingFace Text-Generation-Inference
- `openai`: OpenAI API or compatible

### Simulator Configuration

```yaml
simulator:
  system:
    tensor_parallel: 1
    pipeline_parallel: 1
    batch_size: 1
  num_replicas: 4
  cold_start_probability: 0.05
```

### Validation Thresholds

```yaml
validation:
  thresholds:
    p50_error_pct: 10.0   # P50 latency error threshold
    p95_error_pct: 15.0   # P95 latency error threshold
    mean_error_pct: 10.0  # Mean latency error threshold
```

## Output Structure

After running validation, results are organized as:

```
validation_results/
└── 20231209_143022/              # Timestamp
    ├── real_inference/
    │   ├── workload_plan.json    # Generated workload details
    │   └── trace_conversion_summary.json
    ├── simulator/
    │   ├── simulator_trace.csv   # Converted trace for simulator
    │   └── simulated_results.csv
    └── comparison/
        ├── real_world_trace_results.csv
        ├── distributional_fidelity_report.txt
        ├── distribution_comparison.png
        ├── qq_plots.png
        └── percentile_comparison.png
```

## Interpreting Results

### Distributional Fidelity Report

```
📊 Percentile Error Summary:
Metric               P50 Err%     P95 Err%     Mean Err%
e2e_latency           5.23%        8.45%        6.12%
ttft                  3.45%        7.89%        4.23%
tpot                  2.11%        5.67%        3.45%

📈 Statistical Tests:
Metric               KS Stat      KS p-value   EMD
e2e_latency          0.0456       0.3456       12.34
```

**Interpretation:**

- **Percentile Errors**: Lower is better (< 10% is good)
- **KS Test p-value**: > 0.05 means distributions are similar (PASS)
- **EMD (Earth Mover's Distance)**: Lower is better, measures distribution distance

### Visualization

1. **Distribution Comparison**: Overlaid histograms of real vs simulated
2. **Q-Q Plots**: Points near diagonal = good match
3. **Percentile Comparison**: Bar charts of P50, P95, Mean

## Example Workflows

### Example 1: Basic Validation (ShareGPT)

```bash
# Use default config
python run_fair_validation.py
```

### Example 2: GSM8K Workload

```bash
python run_fair_validation.py --config configs/gsm8k_example.yaml
```

### Example 3: High-Load Stress Test

```bash
python run_fair_validation.py --config configs/high_load_example.yaml
```

### Example 4: Custom Dataset

Create custom dataset in JSON format:
```json
[
  {
    "prompt": "Your custom prompt here",
    "expected_tokens": 150
  },
  ...
]
```

Configure:
```yaml
workload:
  type: "custom"
  dataset_path: "data/my_custom_dataset.json"
```

## Advanced Usage

### Programmatic API

```python
from simfaasinfer.validation.workload_generator import WorkloadGenerator
from simfaasinfer.validation.inference_client import InferenceClient
import asyncio

# Generate workload
workload = WorkloadGenerator(
    dataset_path="data/sharegpt.json",
    workload_type="sharegpt",
    requests_per_second=2.0,
    total_requests=50
)

# Run real inference
client = InferenceClient(
    backend="vllm",
    endpoint="http://localhost:8000"
)

async def run():
    results = await client.run_workload(workload.get_requests())
    return results

results = asyncio.run(run())
```

### Custom Backend Integration

Extend `InferenceClient` for custom backends:

```python
def _prepare_request_body(self, prompt: str, max_tokens: int) -> Dict:
    if self.backend == "my_custom_backend":
        return {
            "input": prompt,
            "max_length": max_tokens,
            # ... custom fields
        }
```

## Troubleshooting

### Connection Errors

```
Error: Connection refused to http://localhost:8000
```

**Solution**: Ensure inference server is running:
```bash
# Check if server is up
curl http://localhost:8000/health
```

### Timeout Errors

```
Error: Request timeout
```

**Solution**: Increase timeout in config:
```yaml
real_inference:
  timeout_seconds: 600  # Increase timeout
```

### Dataset Format Errors

```
Error: Trace file missing columns
```

**Solution**: Ensure dataset matches expected format. See examples in configs.

### Low Fidelity Scores

If validation fails with high errors:

1. **Check capacity planner**: Ensure using real planner, not mock
2. **Verify model config**: Ensure model specs match real deployment
3. **Review system config**: TP, PP, batch size should match
4. **Increase sample size**: More requests = better distribution estimates

## Best Practices

1. **Use adequate sample size**: At least 100 requests for statistical validity
2. **Match configurations**: Ensure simulator config matches real deployment
3. **Use real capacity planner**: Mock planner is for testing only
4. **Stratified sampling**: Better representation of workload diversity
5. **Multiple runs**: Run validation multiple times for confidence
6. **Document assumptions**: Keep track of configuration choices

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{faasinfer_fair_validation,
  title = {Fair Simulator Validation Framework for FaaSInfer},
  author = {FaaSInfer Team},
  year = {2024},
  url = {https://github.com/HaniehKashfii/FaaSInfer}
}
```

## Contributing

Contributions welcome! Areas for improvement:
- Additional dataset formats
- More inference backends
- Enhanced statistical tests
- Better visualization

## License

Same as FaaSInfer main project.