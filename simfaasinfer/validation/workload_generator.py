"""
Workload generator for real inference testing.
Generates requests from ShareGPT, GSM8K, or custom datasets.
"""
import json
import random
import time
from dataclasses import dataclass
from typing import List, Dict, Iterator, Optional
from pathlib import Path
import numpy as np


@dataclass
class WorkloadRequest:
    """Represents a single request to be sent to the inference engine."""
    request_id: int
    prompt: str
    expected_tokens: int  # Expected number of output tokens
    timestamp: float  # When to send this request (seconds from start)
    metadata: Optional[Dict] = None


class WorkloadGenerator:
    """
    Generates workload requests from datasets for real inference testing.
    Supports ShareGPT, GSM8K, and custom formats.
    """

    def __init__(
        self,
        dataset_path: str,
        workload_type: str,
        requests_per_second: float,
        total_requests: int,
        max_prompt_tokens: int = 2048,
        max_decode_tokens: int = 512,
        sampling_strategy: str = "random",
        seed: int = 42
    ):
        """
        Initialize workload generator.

        Args:
            dataset_path: Path to the dataset file
            workload_type: Type of dataset (sharegpt, gsm8k, custom)
            requests_per_second: Target request rate
            total_requests: Total number of requests to generate
            max_prompt_tokens: Maximum prompt length
            max_decode_tokens: Maximum output length
            sampling_strategy: How to sample from dataset (random, sequential, stratified)
            seed: Random seed for reproducibility
        """
        self.dataset_path = Path(dataset_path)
        self.workload_type = workload_type.lower()
        self.requests_per_second = requests_per_second
        self.total_requests = total_requests
        self.max_prompt_tokens = max_prompt_tokens
        self.max_decode_tokens = max_decode_tokens
        self.sampling_strategy = sampling_strategy
        self.seed = seed

        random.seed(seed)
        np.random.seed(seed)

        self.dataset = self._load_dataset()
        self.requests = self._generate_requests()

    def _load_dataset(self) -> List[Dict]:
        """Load and parse the dataset file."""
        print(f"Loading {self.workload_type} dataset from {self.dataset_path}...")

        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")

        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Handle different dataset formats
        if self.workload_type == "sharegpt":
            dataset = self._parse_sharegpt(data)
        elif self.workload_type == "gsm8k":
            dataset = self._parse_gsm8k(data)
        else:
            # Custom format: expects list of dicts with 'prompt' and 'expected_tokens'
            dataset = data

        print(f"   Loaded {len(dataset)} samples from dataset")
        return dataset

    def _parse_sharegpt(self, data: List[Dict]) -> List[Dict]:
        """
        Parse ShareGPT format.
        Expected format: list of conversations with turns.
        """
        parsed = []
        for item in data:
            conversations = item.get("conversations", [])
            if not conversations:
                continue

            # Use first user turn as prompt
            for turn in conversations:
                if turn.get("from") == "human" or turn.get("from") == "user":
                    prompt = turn.get("value", "")
                    if prompt:
                        # Estimate expected tokens from next assistant turn if available
                        expected_tokens = 100  # default
                        idx = conversations.index(turn)
                        if idx + 1 < len(conversations):
                            next_turn = conversations[idx + 1]
                            if next_turn.get("from") in ["gpt", "assistant"]:
                                # Rough estimate: 4 chars per token
                                expected_tokens = min(
                                    len(next_turn.get("value", "")) // 4,
                                    self.max_decode_tokens
                                )

                        parsed.append({
                            "prompt": prompt,
                            "expected_tokens": expected_tokens
                        })
                    break

        return parsed

    def _parse_gsm8k(self, data: List[Dict]) -> List[Dict]:
        """
        Parse GSM8K format.
        Expected format: list of math problems with questions and answers.
        """
        parsed = []
        for item in data:
            question = item.get("question", "")
            answer = item.get("answer", "")

            if question:
                # Estimate output tokens from answer length
                expected_tokens = min(
                    len(answer) // 4 if answer else 150,
                    self.max_decode_tokens
                )

                parsed.append({
                    "prompt": question,
                    "expected_tokens": expected_tokens
                })

        return parsed

    def _sample_dataset(self) -> List[Dict]:
        """Sample requests from the dataset based on sampling strategy."""
        if len(self.dataset) <= self.total_requests:
            # If dataset is smaller, use all and repeat if needed
            sampled = self.dataset * (self.total_requests // len(self.dataset) + 1)
            return sampled[:self.total_requests]

        if self.sampling_strategy == "random":
            return random.sample(self.dataset, self.total_requests)
        elif self.sampling_strategy == "sequential":
            return self.dataset[:self.total_requests]
        elif self.sampling_strategy == "stratified":
            # Stratified sampling based on prompt length
            # Divide dataset into bins and sample proportionally
            return self._stratified_sample()
        else:
            raise ValueError(f"Unknown sampling strategy: {self.sampling_strategy}")

    def _stratified_sample(self) -> List[Dict]:
        """Perform stratified sampling based on prompt length."""
        # Sort by prompt length
        sorted_data = sorted(self.dataset, key=lambda x: len(x["prompt"]))

        # Divide into 5 bins
        n_bins = 5
        bin_size = len(sorted_data) // n_bins
        samples = []

        samples_per_bin = self.total_requests // n_bins
        remainder = self.total_requests % n_bins

        for i in range(n_bins):
            start_idx = i * bin_size
            end_idx = start_idx + bin_size if i < n_bins - 1 else len(sorted_data)
            bin_data = sorted_data[start_idx:end_idx]

            # Sample from this bin
            n_samples = samples_per_bin + (1 if i < remainder else 0)
            bin_samples = random.sample(bin_data, min(n_samples, len(bin_data)))
            samples.extend(bin_samples)

        # Shuffle to avoid length-based ordering
        random.shuffle(samples)
        return samples[:self.total_requests]

    def _generate_requests(self) -> List[WorkloadRequest]:
        """Generate timed requests based on target RPS."""
        print(f"Generating {self.total_requests} requests at {self.requests_per_second} RPS...")

        sampled_data = self._sample_dataset()
        requests = []

        # Generate arrival times using Poisson process
        inter_arrival_times = np.random.exponential(
            scale=1.0 / self.requests_per_second,
            size=self.total_requests
        )
        arrival_times = np.cumsum(inter_arrival_times)

        for idx, (data_item, arrival_time) in enumerate(zip(sampled_data, arrival_times)):
            request = WorkloadRequest(
                request_id=idx,
                prompt=data_item["prompt"],
                expected_tokens=data_item["expected_tokens"],
                timestamp=arrival_time,
                metadata={
                    "prompt_length": len(data_item["prompt"]),
                    "expected_tokens": data_item["expected_tokens"]
                }
            )
            requests.append(request)

        print(f"   Generated {len(requests)} requests")
        print(f"   Total duration: {arrival_times[-1]:.2f} seconds")
        print(f"   Average inter-arrival time: {np.mean(inter_arrival_times):.3f} seconds")

        return requests

    def get_requests(self) -> List[WorkloadRequest]:
        """Return the generated list of requests."""
        return self.requests

    def get_request_iterator(self) -> Iterator[WorkloadRequest]:
        """Return an iterator over requests."""
        return iter(self.requests)

    def save_workload_plan(self, output_path: str):
        """Save the workload plan to a JSON file for reproducibility."""
        plan = {
            "workload_type": self.workload_type,
            "dataset_path": str(self.dataset_path),
            "requests_per_second": self.requests_per_second,
            "total_requests": self.total_requests,
            "sampling_strategy": self.sampling_strategy,
            "seed": self.seed,
            "requests": [
                {
                    "request_id": req.request_id,
                    "timestamp": req.timestamp,
                    "prompt_length": len(req.prompt),
                    "expected_tokens": req.expected_tokens
                }
                for req in self.requests
            ]
        }

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w') as f:
            json.dump(plan, f, indent=2)

        print(f"   Saved workload plan to {output_path}")

    def get_statistics(self) -> Dict:
        """Return statistics about the generated workload."""
        prompt_lengths = [len(req.prompt) for req in self.requests]
        expected_tokens = [req.expected_tokens for req in self.requests]
        inter_arrival = np.diff([0] + [req.timestamp for req in self.requests])

        return {
            "total_requests": len(self.requests),
            "duration_seconds": self.requests[-1].timestamp if self.requests else 0,
            "target_rps": self.requests_per_second,
            "actual_avg_rps": len(self.requests) / self.requests[-1].timestamp if self.requests and self.requests[-1].timestamp > 0 else 0,
            "prompt_length_stats": {
                "min": int(np.min(prompt_lengths)) if prompt_lengths else 0,
                "max": int(np.max(prompt_lengths)) if prompt_lengths else 0,
                "mean": float(np.mean(prompt_lengths)) if prompt_lengths else 0,
                "median": float(np.median(prompt_lengths)) if prompt_lengths else 0,
                "std": float(np.std(prompt_lengths)) if prompt_lengths else 0
            },
            "expected_tokens_stats": {
                "min": int(np.min(expected_tokens)) if expected_tokens else 0,
                "max": int(np.max(expected_tokens)) if expected_tokens else 0,
                "mean": float(np.mean(expected_tokens)) if expected_tokens else 0,
                "median": float(np.median(expected_tokens)) if expected_tokens else 0,
                "std": float(np.std(expected_tokens)) if expected_tokens else 0
            },
            "inter_arrival_stats": {
                "min": float(np.min(inter_arrival)) if len(inter_arrival) > 0 else 0,
                "max": float(np.max(inter_arrival)) if len(inter_arrival) > 0 else 0,
                "mean": float(np.mean(inter_arrival)) if len(inter_arrival) > 0 else 0,
                "std": float(np.std(inter_arrival)) if len(inter_arrival) > 0 else 0
            }
        }
