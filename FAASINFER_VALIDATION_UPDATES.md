# Fair Validation Framework - FaaSInfer Integration

## Summary of Changes

The validation framework has been **revised to properly test against the FaaSInfer serverless system** instead of just simple vLLM API endpoints.

### Understanding Corrected

**Initial Misunderstanding:**
- I initially built the framework thinking "real inference" meant a simple vLLM API endpoint
- This would miss critical FaaSInfer components like routing, caching, cold starts, etc.

**Correct Understanding:**
- **Real system** = FaaSInfer serverless architecture with:
  - Multi-tier caching (GPU/DRAM/SSD/Remote)
  - Request routing and scheduling
  - Startup-time optimizer
  - Live migration support
  - Multi-tenant isolation
  - Autoscaling

### What Changed

## 1. InferenceClient (`simfaasinfer/validation/inference_client.py`)

### ✅ Added FaaSInfer Backend Support

**New Parameters:**
```python
InferenceClient(
    backend="faasinfer",          # NEW: FaaSInfer backend type
    endpoint="http://localhost:8000",
    model_id="llama-2-7b",        # NEW: FaaSInfer model ID
    tenant_id="validation_test",   # NEW: Multi-tenant support
    ...
)
```

**FaaSInfer-Specific Features:**

1. **Streaming Response Parsing** (Lines 171-236)
   - Parses Server-Sent Events (SSE) format
   - Captures Time to First Token (TTFT) from actual first token arrival
   - Calculates accurate TPOT from inter-token times
   - Extracts FaaSInfer metadata from response

2. **API Request Format** (Lines 115-125)
   ```python
   {
       "prompt": prompt,
       "model": self.model_id,      # Maps to FaaSInfer model ID
       "max_tokens": max_tokens,
       "stream": True,              # Enable streaming for TTFT
       "tenant_id": self.tenant_id  # Multi-tenant isolation
   }
   ```

3. **Endpoint Routing** (Lines 160-161)
   - FaaSInfer: `/v1/generate` (API Gateway)
   - vLLM: `/v1/completions`
   - TGI: `/generate`

## 2. InferenceResult Dataclass

### ✅ Added FaaSInfer-Specific Metrics

**New Fields:**
```python
@dataclass
class InferenceResult:
    # Standard metrics
    ttft_ms: float
    tpot_ms: float
    e2e_latency_ms: float

    # FaaSInfer-specific metrics (NEW)
    is_cold_start: bool = False
    cold_start_latency_ms: float = 0.0
    storage_tier: Optional[str] = None  # GPU, DRAM, SSD, Remote
    queuing_delay_ms: float = 0.0
    routing_overhead_ms: float = 0.0
    gpu_utilization: float = 0.0
    worker_id: Optional[str] = None
```

**Captured From:**
- FaaSInfer API response metadata (if instrumentation enabled)
- Allows analysis of:
  - Cold start frequency and impact
  - Storage tier distribution (cache effectiveness)
  - Routing and queueing overhead
  - Per-worker load distribution

## 3. TraceConverter (`simfaasinfer/validation/trace_converter.py`)

### ✅ Enhanced to Save FaaSInfer Metrics

**Updated `save_real_results()` method:**
- Detects if FaaSInfer metrics are present
- Saves extended CSV format with additional columns:
  ```
  is_cold_start, cold_start_latency_ms, storage_tier,
  queuing_delay_ms, routing_overhead_ms, gpu_utilization, worker_id
  ```
- Falls back to standard format for non-FaaSInfer backends

**Benefits:**
- Enables post-analysis of serverless system characteristics
- Can validate cold start modeling in simulator
- Can analyze cache tier effectiveness

## 4. Configuration Files

### ✅ New FaaSInfer-Specific Config

**File:** `examples/configs/faasinfer_validation.yaml`

**Key Differences from vLLM Config:**

```yaml
real_inference:
  backend: "faasinfer"            # Not vllm!
  endpoint: "http://localhost:8000"
  model_id: "llama-2-7b"          # Internal FaaSInfer model ID
  tenant_id: "validation_test"    # Multi-tenant isolation
  timeout_seconds: 600            # Higher (cold starts can be slow)

validation:
  thresholds:
    p50_error_pct: 15.0           # More lenient (serverless overhead)
    p95_error_pct: 20.0

faasinfer_analysis:               # NEW section
  analyze_cold_starts: true
  analyze_storage_tiers: true
  analyze_routing_overhead: true
  analyze_worker_distribution: true
```

## 5. Main Validation Script

### ✅ Updated Parameter Passing

**File:** `examples/run_fair_validation.py` (Lines 140-152)

```python
client = InferenceClient(
    backend=config['real_inference']['backend'],
    endpoint=config['real_inference']['endpoint'],
    model_id=config['real_inference'].get('model_id'),  # ← NEW
    tenant_id=config['real_inference'].get('tenant_id', 'validation_test'),  # ← NEW
    api_key=config['real_inference'].get('api_key'),
    timeout=config['real_inference']['timeout_seconds'],
    ...
)
```

---

## How to Use with FaaSInfer

### Step 1: Start FaaSInfer Server

```bash
# Option A: Using Docker Compose
cd /home/ubuntu/FaaSInfer
docker-compose up faasinfer

# Option B: Using CLI
cd /home/ubuntu/FaaSInfer/Ecosystem/FaaSinfer
faasinfer serve --config configs/llama-2-7b.yaml --port 8000

# Option C: Using Python
python3 -m faasinfer.cli serve --port 8000
```

**Verify Server is Running:**
```bash
curl http://localhost:8000/health
```

### Step 2: Configure Model ID

Check your FaaSInfer configuration to find the `model_id`:

```yaml
# /home/ubuntu/FaaSInfer/Ecosystem/FaaSinfer/configs/llama-2-7b.yaml
models:
  - model_id: "llama-2-7b"        # ← Use this in validation config
    model_name: "meta-llama/Llama-2-7b-hf"
    tensor_parallel_size: 1
```

### Step 3: Update Validation Config

Edit `examples/configs/faasinfer_validation.yaml`:

```yaml
real_inference:
  backend: "faasinfer"
  endpoint: "http://localhost:8000"
  model_id: "llama-2-7b"          # Must match FaaSInfer config
  tenant_id: "validation_test"
```

### Step 4: Run Validation

```bash
cd /home/ubuntu/FaaSInfer/Ecosystem/SimFaaSInfer/examples
python run_fair_validation.py --config configs/faasinfer_validation.yaml
```

### Step 5: Analyze Results

**Standard Metrics:**
- TTFT, TPOT, E2E latency distributions
- KS test, percentile errors

**FaaSInfer-Specific Metrics (in real_world_trace_results.csv):**
```csv
request_id,ttft_ms,is_cold_start,storage_tier,worker_id
0,450.2,True,DRAM,worker-0
1,120.5,False,GPU,worker-1
2,2800.3,True,SSD,worker-0
```

**Analysis Questions:**
1. What % of requests were cold starts?
2. What is the storage tier distribution? (GPU cache hit rate?)
3. How does cold start latency compare to simulator predictions?
4. Is load balanced across workers?

---

## Architecture Diagram

```
User's Validation Request
    ↓
[Workload Generator]
    ↓
[InferenceClient (backend="faasinfer")]
    ↓
HTTP POST /v1/generate
    ↓
┌─────────────────────────────────────────────────────┐
│         FaaSInfer Serverless System                 │
├─────────────────────────────────────────────────────┤
│  [C1] API Gateway                                   │
│       • JWT auth                                    │
│       • Rate limiting                               │
│       ↓                                             │
│  [C2] Request Router                                │
│       • Deferred binding                            │
│       • Worker selection                            │
│       ↓                                             │
│  [C3] Startup-Time Scheduler                        │
│       • Estimate load time per tier                 │
│       • Select best worker                          │
│       ↓                                             │
│  [C5] Model Manager                                 │
│       • Check GPU cache (instant)                   │
│       • Check DRAM cache (450ms)                    │
│       • Check SSD cache (2.8s)                      │
│       • Load from Remote (18s)                      │
│       ↓                                             │
│  [C6] Inference Worker                              │
│       • vLLM continuous batching                    │
│       • Streaming token generation                  │
│       • Instrumentation hooks                       │
│       ↓                                             │
│  Streaming SSE Response with metadata               │
└─────────────────────────────────────────────────────┘
    ↓
[InferenceClient] parses SSE
    • Extract TTFT from first token
    • Calculate TPOT from inter-token times
    • Capture FaaSInfer metadata
    ↓
[InferenceResult] with FaaSInfer metrics
    ↓
[TraceConverter]
    • Convert to simulator trace
    • Save extended metrics
    ↓
[DiscreteEventSimulator]
    • Run with identical trace
    ↓
[DistributionalFidelityEvaluator]
    • Compare distributions
    • Generate report
```

---

## Key Differences: FaaSInfer vs vLLM

| Aspect | vLLM (Baseline) | FaaSInfer (Serverless) |
|--------|-----------------|------------------------|
| **Architecture** | Single process, single GPU | Distributed Ray cluster, multi-GPU |
| **Request Handling** | Direct to inference | API Gateway → Router → Scheduler → Worker |
| **Cold Starts** | None (always loaded) | Yes (multi-tier caching) |
| **Latency Components** | Prefill + Decode | Routing + Scheduling + Loading + Prefill + Decode |
| **TTFT** | 50-200ms (prefill only) | 300-18000ms (incl. cold start) |
| **Caching** | Single tier (GPU VRAM) | 4 tiers (GPU/DRAM/SSD/Remote) |
| **Multi-tenancy** | No | Yes (tenant isolation) |
| **Autoscaling** | No | Yes (SLO-based) |
| **Live Migration** | No | Yes (KV cache migration) |
| **Typical Use Case** | Research, single model | Production, multi-model, serverless |

---

## Validation Comparison

### Before (vLLM)
```
Real System: vLLM API (simple inference)
Simulator:   vLLM-like model (simple inference)
Comparison:  ✓ Valid, but limited scope
```

### After (FaaSInfer)
```
Real System: FaaSInfer Serverless (routing + caching + scheduling + inference)
Simulator:   DiscreteEventSimulator (models routing, cold starts, queuing)
Comparison:  ✓ Valid AND comprehensive
```

**Why This Matters:**
- vLLM validation only tests inference kernel accuracy
- FaaSInfer validation tests full system fidelity including:
  - Cold start modeling
  - Cache tier effectiveness
  - Routing overhead
  - Queueing delay
  - Multi-replica load balancing

---

## Expected Results

### Metrics You'll See

**Standard Metrics (both backends):**
- TTFT P50, P95, P99
- TPOT P50, P95, P99
- E2E Latency distributions

**FaaSInfer-Specific Metrics:**
- Cold start rate: 5-20% (depending on workload pattern)
- Storage tier distribution:
  - GPU cache hits: 60-80%
  - DRAM cache hits: 10-20%
  - SSD cache hits: 5-10%
  - Remote loads: 5-10%
- Routing overhead: 10-50ms
- Queuing delay: 0-500ms (under load)

### Validation Thresholds

**vLLM (Tight):**
- P50 error < 10%
- P95 error < 15%

**FaaSInfer (More Lenient):**
- P50 error < 15% (allows for serverless overhead)
- P95 error < 20% (tail latency from cold starts)

---

## Troubleshooting

### Issue: Connection Refused

```
Error: Connection refused to http://localhost:8000
```

**Solution:**
```bash
# Check if FaaSInfer is running
curl http://localhost:8000/health

# If not, start it
cd /home/ubuntu/FaaSInfer/Ecosystem/FaaSinfer
faasinfer serve --port 8000
```

### Issue: Model ID Not Found

```
Error: Model 'llama-2-7b' not found
```

**Solution:**
Check FaaSInfer config for actual model_id:
```bash
grep -r "model_id" /home/ubuntu/FaaSInfer/Ecosystem/FaaSinfer/configs/
```

Update validation config to match.

### Issue: High Error Rates

```
P95 Error: 45% (FAIL)
```

**Possible Causes:**
1. **Cold starts not modeled in simulator**
   - Check if simulator has cold_start_prob configured
   - Verify load time estimates match real system

2. **Queueing not captured**
   - Verify num_replicas in simulator matches FaaSInfer workers
   - Check if workload exceeds system capacity

3. **Cache tier mismatch**
   - Simulator may assume GPU cache
   - Real system may have DRAM/SSD cache misses

**Solution:**
Review profiling data and update simulator capacity planner.

---

## Next Steps

1. **Run Initial Validation:**
   ```bash
   python run_fair_validation.py --config configs/faasinfer_validation.yaml
   ```

2. **Analyze FaaSInfer-Specific Metrics:**
   - Check cold start distribution
   - Analyze storage tier effectiveness
   - Review per-worker load balance

3. **Iterate on Simulator:**
   - If cold start errors are high, update load time estimates
   - If queuing errors are high, adjust capacity model
   - If routing errors are high, model API gateway overhead

4. **Scale Up:**
   - Increase `total_requests` to 500-1000
   - Test with different `requests_per_second`
   - Try different workload types (sharegpt vs gsm8k)

---

## Files Modified

1. ✅ `simfaasinfer/validation/inference_client.py` - Added FaaSInfer backend
2. ✅ `simfaasinfer/validation/trace_converter.py` - Save FaaSInfer metrics
3. ✅ `examples/run_fair_validation.py` - Pass model_id and tenant_id
4. ✅ `examples/configs/faasinfer_validation.yaml` - New FaaSInfer config

## Files Created

5. ✅ `FAASINFER_VALIDATION_UPDATES.md` - This document

---

## Summary

The validation framework now correctly tests the **full FaaSInfer serverless system**, not just simple vLLM inference. This provides:

✅ **Complete system validation**: Routing, caching, scheduling, inference
✅ **FaaSInfer-specific metrics**: Cold starts, storage tiers, queueing
✅ **Fair comparison**: Real serverless system vs simulator
✅ **Production relevance**: Tests actual deployment architecture

The framework is ready to validate your SimFaaSInfer capacity planner against the real FaaSInfer serverless system!