"""
Trace converter: transforms real inference results into simulator trace format.
Ensures fair comparison by using actual request patterns.
"""
import pandas as pd
import csv
from pathlib import Path
from typing import List, Dict
from .inference_client import InferenceResult


class TraceConverter:
    """
    Converts real inference results into simulator-compatible trace format.
    Preserves arrival patterns, token distributions, and other characteristics.
    """

    def __init__(self):
        self.real_results = None
        self.trace_df = None

    def load_real_results(self, results: List[InferenceResult]):
        """Load real inference results."""
        self.real_results = results
        print(f"\nLoaded {len(results)} real inference results for conversion")

    def convert_to_trace(self) -> pd.DataFrame:
        """
        Convert real results to simulator trace format.

        Returns:
            DataFrame with columns: arrived_at, num_prefill_tokens, num_decode_tokens
        """
        if not self.real_results:
            raise ValueError("No real results loaded. Call load_real_results() first.")

        print("Converting real results to simulator trace format...")

        # Filter successful results only
        successful = [r for r in self.real_results if r.success]

        if len(successful) < len(self.real_results):
            print(f"   Warning: Excluding {len(self.real_results) - len(successful)} failed requests")

        trace_data = []
        for result in successful:
            trace_data.append({
                'arrived_at': result.arrived_at,
                'num_prefill_tokens': result.prompt_tokens,
                'num_decode_tokens': result.decode_tokens,
                'request_id': result.request_id
            })

        self.trace_df = pd.DataFrame(trace_data)
        self.trace_df = self.trace_df.sort_values('arrived_at').reset_index(drop=True)

        print(f"   ✅ Converted {len(self.trace_df)} requests to trace format")
        self._print_trace_statistics()

        return self.trace_df

    def _print_trace_statistics(self):
        """Print statistics about the converted trace."""
        if self.trace_df is None or len(self.trace_df) == 0:
            return

        print("\n   Trace Statistics:")
        print(f"      Total requests: {len(self.trace_df)}")
        print(f"      Duration: {self.trace_df['arrived_at'].max():.2f} seconds")
        print(f"      Avg RPS: {len(self.trace_df) / self.trace_df['arrived_at'].max():.2f}")

        print(f"\n      Prefill tokens:")
        print(f"         Min: {self.trace_df['num_prefill_tokens'].min()}")
        print(f"         Max: {self.trace_df['num_prefill_tokens'].max()}")
        print(f"         Mean: {self.trace_df['num_prefill_tokens'].mean():.1f}")
        print(f"         Median: {self.trace_df['num_prefill_tokens'].median():.1f}")

        print(f"\n      Decode tokens:")
        print(f"         Min: {self.trace_df['num_decode_tokens'].min()}")
        print(f"         Max: {self.trace_df['num_decode_tokens'].max()}")
        print(f"         Mean: {self.trace_df['num_decode_tokens'].mean():.1f}")
        print(f"         Median: {self.trace_df['num_decode_tokens'].median():.1f}")

    def save_trace(self, output_path: str):
        """
        Save the converted trace to CSV file.

        Args:
            output_path: Path to output CSV file
        """
        if self.trace_df is None:
            raise ValueError("No trace data available. Call convert_to_trace() first.")

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        self.trace_df.to_csv(output_file, index=False)
        print(f"\n   ✅ Saved simulator trace to {output_path}")

    def save_real_results(self, output_path: str):
        """
        Save real inference results for comparison.
        This is the baseline for validation.

        Args:
            output_path: Path to output CSV file
        """
        if not self.real_results:
            raise ValueError("No real results loaded.")

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Save in format expected by DistributionalFidelityEvaluator
        # Include FaaSInfer-specific metrics if available
        with open(output_file, 'w', newline='') as f:
            writer = csv.writer(f)

            # Check if we have FaaSInfer-specific metrics
            has_faasinfer_metrics = any(
                hasattr(r, 'is_cold_start') and r.is_cold_start is not None
                for r in self.real_results
            )

            if has_faasinfer_metrics:
                writer.writerow([
                    "request_id",
                    "arrived_at",
                    "completed_at",
                    "ttft_ms",
                    "tpot_ms",
                    "e2e_latency_ms",
                    "prompt_tokens",
                    "decode_tokens",
                    # FaaSInfer-specific columns
                    "is_cold_start",
                    "cold_start_latency_ms",
                    "storage_tier",
                    "queuing_delay_ms",
                    "routing_overhead_ms",
                    "gpu_utilization",
                    "worker_id"
                ])

                for result in self.real_results:
                    if result.success:
                        writer.writerow([
                            result.request_id,
                            result.arrived_at,
                            result.completed_at,
                            result.ttft_ms,
                            result.tpot_ms,
                            result.e2e_latency_ms,
                            result.prompt_tokens,
                            result.decode_tokens,
                            # FaaSInfer-specific fields
                            getattr(result, 'is_cold_start', False),
                            getattr(result, 'cold_start_latency_ms', 0.0),
                            getattr(result, 'storage_tier', ''),
                            getattr(result, 'queuing_delay_ms', 0.0),
                            getattr(result, 'routing_overhead_ms', 0.0),
                            getattr(result, 'gpu_utilization', 0.0),
                            getattr(result, 'worker_id', '')
                        ])
            else:
                # Standard format without FaaSInfer metrics
                writer.writerow([
                    "request_id",
                    "arrived_at",
                    "completed_at",
                    "ttft_ms",
                    "tpot_ms",
                    "e2e_latency_ms",
                    "prompt_tokens",
                    "decode_tokens"
                ])

                for result in self.real_results:
                    if result.success:
                        writer.writerow([
                            result.request_id,
                            result.arrived_at,
                            result.completed_at,
                            result.ttft_ms,
                            result.tpot_ms,
                            result.e2e_latency_ms,
                            result.prompt_tokens,
                            result.decode_tokens
                        ])

        print(f"   ✅ Saved real results baseline to {output_path}")

    def get_trace_dataframe(self) -> pd.DataFrame:
        """Return the trace DataFrame."""
        if self.trace_df is None:
            raise ValueError("No trace data available. Call convert_to_trace() first.")
        return self.trace_df

    def get_trace_file_path(self, output_dir: str) -> str:
        """
        Get the standard trace file path.

        Args:
            output_dir: Output directory

        Returns:
            Path to trace file
        """
        return str(Path(output_dir) / "simulator_trace.csv")

    def get_baseline_file_path(self, output_dir: str) -> str:
        """
        Get the standard baseline file path.

        Args:
            output_dir: Output directory

        Returns:
            Path to baseline file
        """
        return str(Path(output_dir) / "real_world_trace_results.csv")

    def generate_summary(self, output_dir: str):
        """
        Generate a summary report of the conversion.

        Args:
            output_dir: Output directory
        """
        if not self.real_results or self.trace_df is None:
            return

        summary = {
            "total_requests_submitted": len(self.real_results),
            "successful_requests": len([r for r in self.real_results if r.success]),
            "failed_requests": len([r for r in self.real_results if not r.success]),
            "trace_requests": len(self.trace_df),
            "duration_seconds": float(self.trace_df['arrived_at'].max()),
            "prefill_tokens": {
                "min": int(self.trace_df['num_prefill_tokens'].min()),
                "max": int(self.trace_df['num_prefill_tokens'].max()),
                "mean": float(self.trace_df['num_prefill_tokens'].mean()),
                "median": float(self.trace_df['num_prefill_tokens'].median())
            },
            "decode_tokens": {
                "min": int(self.trace_df['num_decode_tokens'].min()),
                "max": int(self.trace_df['num_decode_tokens'].max()),
                "mean": float(self.trace_df['num_decode_tokens'].mean()),
                "median": float(self.trace_df['num_decode_tokens'].median())
            }
        }

        output_file = Path(output_dir) / "trace_conversion_summary.json"
        import json
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"   ✅ Saved conversion summary to {output_file}")
