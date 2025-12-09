"""
Real inference client for testing against actual inference systems.
Supports FaaSInfer serverless system, vLLM, Text-Generation-Inference (TGI), and custom backends.
"""
import time
import asyncio
import aiohttp
import requests
import json
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from datetime import datetime
import numpy as np


@dataclass
class InferenceResult:
    """Result from a single inference request."""
    request_id: int
    prompt: str
    response: str
    prompt_tokens: int
    decode_tokens: int
    ttft_ms: float  # Time to first token
    tpot_ms: float  # Time per output token (average)
    e2e_latency_ms: float  # End-to-end latency
    arrived_at: float  # When request was sent (seconds from start)
    completed_at: float  # When request completed (seconds from start)
    success: bool
    error: Optional[str] = None
    metadata: Dict = field(default_factory=dict)

    # FaaSInfer-specific metrics (captured from streaming response metadata)
    is_cold_start: bool = False
    cold_start_latency_ms: float = 0.0
    storage_tier: Optional[str] = None  # GPU, DRAM, SSD, Remote
    queuing_delay_ms: float = 0.0
    routing_overhead_ms: float = 0.0
    gpu_utilization: float = 0.0
    worker_id: Optional[str] = None


class InferenceClient:
    """
    Client for sending requests to real inference systems.
    Supports FaaSInfer serverless system, vLLM, TGI, and custom OpenAI-compatible APIs.
    """

    def __init__(
        self,
        backend: str,
        endpoint: str,
        model_id: Optional[str] = None,
        tenant_id: str = "validation_test",
        api_key: Optional[str] = None,
        timeout: float = 300.0,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_tokens: int = 512
    ):
        """
        Initialize inference client.

        Args:
            backend: Backend type (faasinfer, vllm, tgi, openai)
            endpoint: API endpoint URL
            model_id: Model identifier (required for FaaSInfer)
            tenant_id: Tenant ID for multi-tenant systems
            api_key: API key if required
            timeout: Request timeout in seconds
            max_retries: Maximum number of retries
            retry_delay: Delay between retries in seconds
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            max_tokens: Maximum tokens to generate
        """
        self.backend = backend.lower()
        self.endpoint = endpoint.rstrip('/')
        self.model_id = model_id
        self.tenant_id = tenant_id
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

        self.start_time = None
        self.session = None

    async def initialize(self):
        """Initialize async session."""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.timeout)
        )
        self.start_time = time.time()

    async def close(self):
        """Close async session."""
        if self.session:
            await self.session.close()

    def _get_headers(self) -> Dict[str, str]:
        """Get request headers."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _prepare_request_body(self, prompt: str, max_tokens: int) -> Dict:
        """Prepare request body based on backend type."""
        if self.backend == "faasinfer":
            # FaaSInfer API format (FastAPI /v1/generate endpoint)
            return {
                "prompt": prompt,
                "model": self.model_id,
                "max_tokens": max_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "stream": True,  # Enable streaming to get TTFT
                "tenant_id": self.tenant_id
            }
        elif self.backend == "vllm":
            # vLLM OpenAI-compatible format
            return {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "stream": False
            }
        elif self.backend == "tgi":
            # Text-Generation-Inference format
            return {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": max_tokens,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "do_sample": True
                }
            }
        elif self.backend == "openai":
            # OpenAI API format
            return {
                "model": self.model_id or "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p
            }
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def _get_endpoint_url(self) -> str:
        """Get the full endpoint URL based on backend."""
        if self.backend == "faasinfer":
            return f"{self.endpoint}/v1/generate"
        elif self.backend == "vllm":
            return f"{self.endpoint}/v1/completions"
        elif self.backend == "tgi":
            return f"{self.endpoint}/generate"
        elif self.backend == "openai":
            return f"{self.endpoint}/v1/chat/completions"
        else:
            return self.endpoint

    async def _parse_faasinfer_streaming_response(
        self,
        response: aiohttp.ClientResponse,
        request_start: float
    ) -> Dict:
        """
        Parse FaaSInfer streaming SSE response.
        Captures TTFT from first token and metadata from final chunk.
        """
        full_text = ""
        first_token_time = None
        token_timestamps = []
        metadata = {}

        async for line in response.content:
            line_str = line.decode('utf-8').strip()

            if not line_str or line_str.startswith(':'):
                continue

            if line_str.startswith('data: '):
                data_str = line_str[6:]  # Remove "data: " prefix

                if data_str == '[DONE]':
                    break

                try:
                    chunk = json.loads(data_str)

                    # Extract token
                    if 'choices' in chunk and len(chunk['choices']) > 0:
                        choice = chunk['choices'][0]
                        delta = choice.get('delta', {})
                        content = delta.get('content', '')

                        if content:
                            if first_token_time is None:
                                first_token_time = time.time()
                            full_text += content
                            token_timestamps.append(time.time())

                    # Extract FaaSInfer-specific metadata (if present)
                    if 'metadata' in chunk:
                        metadata.update(chunk['metadata'])

                except json.JSONDecodeError:
                    continue

        # Calculate metrics
        ttft_ms = (first_token_time - request_start) * 1000 if first_token_time else 0

        # Calculate TPOT from token timestamps
        if len(token_timestamps) > 1:
            inter_token_times = np.diff(token_timestamps) * 1000  # ms
            tpot_ms = float(np.mean(inter_token_times))
        else:
            tpot_ms = 0.0

        return {
            "text": full_text,
            "prompt_tokens": metadata.get("prompt_tokens", 0),
            "completion_tokens": len(token_timestamps),
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "metadata": metadata
        }

    def _parse_response(self, response_data: Dict, request_start: float, first_token_time: Optional[float]) -> Dict:
        """Parse response based on backend type (for non-streaming backends)."""
        if self.backend == "vllm":
            # vLLM response format
            choice = response_data.get("choices", [{}])[0]
            text = choice.get("text", "")
            usage = response_data.get("usage", {})

            return {
                "text": text,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0)
            }

        elif self.backend == "tgi":
            # TGI response format
            generated_text = response_data.get("generated_text", "")
            details = response_data.get("details", {})

            prompt_tokens = details.get("prompt_tokens", 0)
            completion_tokens = details.get("generated_tokens", len(generated_text.split()))

            return {
                "text": generated_text,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens
            }

        elif self.backend == "openai":
            # OpenAI response format
            choice = response_data.get("choices", [{}])[0]
            message = choice.get("message", {})
            text = message.get("content", "")
            usage = response_data.get("usage", {})

            return {
                "text": text,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0)
            }

        return {"text": "", "prompt_tokens": 0, "completion_tokens": 0}

    async def send_request(
        self,
        request_id: int,
        prompt: str,
        max_tokens: int,
        arrival_time: float
    ) -> InferenceResult:
        """
        Send a single inference request and measure latency.

        Args:
            request_id: Unique request identifier
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            arrival_time: Scheduled arrival time (seconds from start)

        Returns:
            InferenceResult with timing metrics
        """
        # Wait until scheduled arrival time
        current_time = time.time() - self.start_time
        if arrival_time > current_time:
            await asyncio.sleep(arrival_time - current_time)

        request_start = time.time()
        arrived_at = request_start - self.start_time

        url = self._get_endpoint_url()
        headers = self._get_headers()
        body = self._prepare_request_body(prompt, max_tokens)

        for attempt in range(self.max_retries):
            try:
                async with self.session.post(url, json=body, headers=headers) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        if attempt < self.max_retries - 1:
                            await asyncio.sleep(self.retry_delay)
                            continue
                        else:
                            return InferenceResult(
                                request_id=request_id,
                                prompt=prompt,
                                response="",
                                prompt_tokens=0,
                                decode_tokens=0,
                                ttft_ms=0,
                                tpot_ms=0,
                                e2e_latency_ms=0,
                                arrived_at=arrived_at,
                                completed_at=time.time() - self.start_time,
                                success=False,
                                error=f"HTTP {response.status}: {error_text}"
                            )

                    # Handle FaaSInfer streaming response
                    if self.backend == "faasinfer":
                        parsed = await self._parse_faasinfer_streaming_response(response, request_start)
                        request_end = time.time()

                        e2e_latency_ms = (request_end - request_start) * 1000
                        ttft_ms = parsed["ttft_ms"]
                        tpot_ms = parsed["tpot_ms"]

                        # Extract FaaSInfer-specific metadata
                        faasinfer_metadata = parsed.get("metadata", {})

                        return InferenceResult(
                            request_id=request_id,
                            prompt=prompt,
                            response=parsed["text"],
                            prompt_tokens=parsed["prompt_tokens"],
                            decode_tokens=parsed["completion_tokens"],
                            ttft_ms=ttft_ms,
                            tpot_ms=tpot_ms,
                            e2e_latency_ms=e2e_latency_ms,
                            arrived_at=arrived_at,
                            completed_at=request_end - self.start_time,
                            success=True,
                            # FaaSInfer-specific fields
                            is_cold_start=faasinfer_metadata.get("is_cold_start", False),
                            cold_start_latency_ms=faasinfer_metadata.get("cold_start_latency_ms", 0.0),
                            storage_tier=faasinfer_metadata.get("storage_tier"),
                            queuing_delay_ms=faasinfer_metadata.get("queuing_delay_ms", 0.0),
                            routing_overhead_ms=faasinfer_metadata.get("routing_overhead_ms", 0.0),
                            gpu_utilization=faasinfer_metadata.get("gpu_utilization", 0.0),
                            worker_id=faasinfer_metadata.get("worker_id"),
                            metadata={
                                "attempt": attempt + 1,
                                "backend": self.backend,
                                **faasinfer_metadata
                            }
                        )

                    # Handle non-streaming responses (vLLM, TGI, OpenAI)
                    else:
                        first_byte_time = time.time()
                        ttft_ms = (first_byte_time - request_start) * 1000

                        response_data = await response.json()
                        parsed = self._parse_response(response_data, request_start, first_byte_time)
                        request_end = time.time()

                        e2e_latency_ms = (request_end - request_start) * 1000
                        decode_tokens = parsed["completion_tokens"]

                        # Calculate TPOT (average time per output token)
                        decode_time_ms = e2e_latency_ms - ttft_ms
                        tpot_ms = decode_time_ms / decode_tokens if decode_tokens > 0 else 0

                        return InferenceResult(
                            request_id=request_id,
                            prompt=prompt,
                            response=parsed["text"],
                            prompt_tokens=parsed["prompt_tokens"],
                            decode_tokens=decode_tokens,
                            ttft_ms=ttft_ms,
                            tpot_ms=tpot_ms,
                            e2e_latency_ms=e2e_latency_ms,
                            arrived_at=arrived_at,
                            completed_at=request_end - self.start_time,
                            success=True,
                            metadata={
                                "attempt": attempt + 1,
                                "backend": self.backend
                            }
                        )

            except asyncio.TimeoutError:
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay)
                    continue
                else:
                    return InferenceResult(
                        request_id=request_id,
                        prompt=prompt,
                        response="",
                        prompt_tokens=0,
                        decode_tokens=0,
                        ttft_ms=0,
                        tpot_ms=0,
                        e2e_latency_ms=0,
                        arrived_at=arrived_at,
                        completed_at=time.time() - self.start_time,
                        success=False,
                        error="Request timeout"
                    )

            except Exception as e:
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay)
                    continue
                else:
                    return InferenceResult(
                        request_id=request_id,
                        prompt=prompt,
                        response="",
                        prompt_tokens=0,
                        decode_tokens=0,
                        ttft_ms=0,
                        tpot_ms=0,
                        e2e_latency_ms=0,
                        arrived_at=arrived_at,
                        completed_at=time.time() - self.start_time,
                        success=False,
                        error=str(e)
                    )

    async def run_workload(self, requests: List) -> List[InferenceResult]:
        """
        Run a complete workload with multiple requests.

        Args:
            requests: List of WorkloadRequest objects

        Returns:
            List of InferenceResult objects
        """
        print(f"\nStarting workload with {len(requests)} requests...")
        print(f"Backend: {self.backend}")
        print(f"Endpoint: {self.endpoint}")
        if self.backend == "faasinfer":
            print(f"Model ID: {self.model_id}")
            print(f"Tenant ID: {self.tenant_id}")

        await self.initialize()

        # Create tasks for all requests
        tasks = [
            self.send_request(
                request_id=req.request_id,
                prompt=req.prompt,
                max_tokens=req.expected_tokens,
                arrival_time=req.timestamp
            )
            for req in requests
        ]

        # Run all requests concurrently
        results = await asyncio.gather(*tasks)

        await self.close()

        # Calculate statistics
        successful = [r for r in results if r.success]
        failed = [r for r in results if not r.success]

        print(f"\nWorkload completed:")
        print(f"   Successful: {len(successful)}/{len(results)}")
        print(f"   Failed: {len(failed)}/{len(results)}")

        if successful:
            avg_ttft = np.mean([r.ttft_ms for r in successful])
            avg_tpot = np.mean([r.tpot_ms for r in successful])
            avg_e2e = np.mean([r.e2e_latency_ms for r in successful])
            p95_e2e = np.percentile([r.e2e_latency_ms for r in successful], 95)

            print(f"   Avg TTFT: {avg_ttft:.2f} ms")
            print(f"   Avg TPOT: {avg_tpot:.2f} ms")
            print(f"   Avg E2E Latency: {avg_e2e:.2f} ms")
            print(f"   P95 E2E Latency: {p95_e2e:.2f} ms")

            # FaaSInfer-specific statistics
            if self.backend == "faasinfer":
                cold_starts = [r for r in successful if r.is_cold_start]
                if cold_starts:
                    print(f"   Cold starts: {len(cold_starts)} ({len(cold_starts)/len(successful)*100:.1f}%)")
                    print(f"   Avg cold start latency: {np.mean([r.cold_start_latency_ms for r in cold_starts]):.2f} ms")

                tiers = {}
                for r in successful:
                    if r.storage_tier:
                        tiers[r.storage_tier] = tiers.get(r.storage_tier, 0) + 1
                if tiers:
                    print(f"   Storage tier distribution: {tiers}")

        return results