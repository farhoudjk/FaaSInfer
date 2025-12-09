# Quick Start Guide - Fair Validation Framework

Get started with fair simulator validation in 5 minutes!

## Installation

```bash
cd /home/ubuntu/FaaSInfer/Ecosystem/SimFaaSInfer
pip install -r requirements_validation.txt
```

## Option 1: Quick Test (No Real Inference Required)

Test the framework with mock inference backend:

```bash
cd examples
python run_fair_validation.py --config configs/quick_test.yaml
```

This will:
- Use sample dataset (5 requests)
- Skip real inference (mock mode)
- Generate example outputs
- Good for testing installation

## Option 2: Real Validation (Recommended)

### Step 1: Start Inference Server

```bash
# Terminal 1: Start vLLM server
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-2-7b-hf \
  --port 8000
```

### Step 2: Prepare Dataset

Download ShareGPT dataset:
```bash
cd examples/data/datasets
wget https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json \
  -O sharegpt.json
```

Or use the sample dataset for quick testing:
```bash
# Already included: sample_sharegpt.json
```

### Step 3: Update Configuration

Edit `configs/workload_config.yaml`:

```yaml
workload:
  dataset_path: "data/datasets/sample_sharegpt.json"  # Use sample
  total_requests: 10  # Start small

real_inference:
  endpoint: "http://localhost:8000"  # Your vLLM endpoint

simulator:
  planner:
    use_mock: false  # Set to true if no trained planner available
```

### Step 4: Run Validation

```bash
cd examples
python run_fair_validation.py --config configs/workload_config.yaml
```

## Understanding Output

After completion, check:

```bash
cd validation_results/[timestamp]/comparison/

# View text report
cat distributional_fidelity_report.txt

# View plots
open distribution_comparison.png
open qq_plots.png
open percentile_comparison.png
```

## Example Output

```
======================================================================
                  DISTRIBUTIONAL FIDELITY REPORT
======================================================================

📊 Percentile Error Summary:
Metric               P50 Err%     P95 Err%     Mean Err%
e2e_latency           5.23%        8.45%        6.12%
ttft                  3.45%        7.89%        4.23%
tpot                  2.11%        5.67%        3.45%

📈 Statistical Tests:
Metric               KS Stat      KS p-value   EMD
e2e_latency          0.0456       0.3456       12.34

🎯 Validation Thresholds:
   e2e_latency: P50 ✓, P95 ✓
   ttft: P50 ✓, P95 ✓
   tpot: P50 ✓, P95 ✓

======================================================================
                       ✅ VALIDATION PASSED
======================================================================
```

## Common Issues

### Issue: vLLM Not Installed

```bash
pip install vllm
```

### Issue: Connection Refused

Check if server is running:
```bash
curl http://localhost:8000/health
```

### Issue: Out of Memory

Reduce batch size or use smaller model:
```yaml
model:
  name: "meta-llama/Llama-2-7b-hf"  # Instead of 13b/70b
```

## Next Steps

1. **Increase sample size**: Change `total_requests` to 100-500
2. **Try different workloads**: Use `configs/gsm8k_example.yaml`
3. **Stress test**: Use `configs/high_load_example.yaml`
4. **Tune thresholds**: Adjust validation thresholds based on your needs

## Configuration Presets

### Low Load (Development)
```yaml
requests_per_second: 1.0
total_requests: 50
num_replicas: 2
```

### Medium Load (Testing)
```yaml
requests_per_second: 5.0
total_requests: 200
num_replicas: 4
```

### High Load (Production)
```yaml
requests_per_second: 10.0
total_requests: 500
num_replicas: 8
```

## Tips for Best Results

1. **Sample size matters**: Use at least 100 requests for statistical validity
2. **Match configurations**: Ensure simulator config matches real deployment
3. **Warm up servers**: Run a few requests before starting validation
4. **Use stratified sampling**: Better representation of workload diversity
5. **Check logs**: Monitor both inference server and validation script

## Getting Help

- Check [README_FAIR_VALIDATION.md](README_FAIR_VALIDATION.md) for detailed docs
- Review example configs in `configs/`
- Check inference server logs if requests fail

## Troubleshooting Checklist

- [ ] Inference server is running and healthy
- [ ] Dataset path is correct
- [ ] Endpoint URL is accessible
- [ ] Python dependencies installed
- [ ] Sufficient disk space for results
- [ ] Configuration file is valid YAML