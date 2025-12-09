"""
Distributional fidelity evaluator - compares distributions rather than points.
Follows Vidur's validation methodology.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from typing import Dict, List
import os

class DistributionalFidelityEvaluator:
    """
    Validates simulator by comparing distributions of metrics against real data.
    This is the Vidur-style validation approach.
    """

    def __init__(self):
        self.sim_metrics = {}
        self.real_metrics = {}
        self.comparison_results = {}

    def load_simulation_results(self, completed_requests: List) -> Dict:
        """Extract distributional metrics from simulation results."""
        print("\n📊 Extracting simulation metrics...")

        # Convert to arrays for easier processing
        e2e_latencies = np.array([r.e2e_latency * 1000 for r in completed_requests])  # ms
        ttfts = np.array([r.ttft * 1000 for r in completed_requests])  # ms
        tpots = np.array([r.tpot * 1000 for r in completed_requests])  # ms
        queuing_delays = np.array([r.queuing_delay * 1000 for r in completed_requests])  # ms

        # Calculate throughput over time windows
        arrival_times = np.array([r.arrived_at for r in completed_requests])
        completion_times = np.array([r.completed_at for r in completed_requests])

        # Window-based throughput (requests per second in 10-second windows)
        max_time = completion_times.max() if len(completion_times) > 0 else 0.0
        window_size = 10.0  # seconds
        num_windows = int(np.ceil(max_time / window_size)) if max_time > 0 else 1
        throughputs = []

        for i in range(num_windows):
            window_start = i * window_size
            window_end = (i + 1) * window_size
            completed_in_window = np.sum((completion_times >= window_start) &
                                         (completion_times < window_end))
            throughput = completed_in_window / window_size  # requests/sec
            throughputs.append(throughput)

        throughputs = np.array(throughputs)

        self.sim_metrics = {
            'e2e_latency': {
                'p50': np.percentile(e2e_latencies, 50),
                'p95': np.percentile(e2e_latencies, 95),
                'p99': np.percentile(e2e_latencies, 99),
                'mean': np.mean(e2e_latencies),
                'std': np.std(e2e_latencies),
                'distribution': e2e_latencies
            },
            'ttft': {
                'p50': np.percentile(ttfts, 50),
                'p95': np.percentile(ttfts, 95),
                'p99': np.percentile(ttfts, 99),
                'mean': np.mean(ttfts),
                'std': np.std(ttfts),
                'distribution': ttfts
            },
            'tpot': {
                'p50': np.percentile(tpots, 50),
                'p95': np.percentile(tpots, 95),
                'p99': np.percentile(tpots, 99),
                'mean': np.mean(tpots),
                'std': np.std(tpots),
                'distribution': tpots
            },
            'queuing_delay': {
                'p50': np.percentile(queuing_delays, 50),
                'p95': np.percentile(queuing_delays, 95),
                'p99': np.percentile(queuing_delays, 99),
                'mean': np.mean(queuing_delays),
                'std': np.std(queuing_delays),
                'distribution': queuing_delays
            },
            'throughput': {
                'mean': np.mean(throughputs),
                'p50': np.percentile(throughputs, 50),
                'p95': np.percentile(throughputs, 95),
                'std': np.std(throughputs),
                'distribution': throughputs
            }
        }

        print(f"   ✅ Extracted metrics from {len(completed_requests)} requests")
        return self.sim_metrics

    def load_real_world_metrics(self, real_trace_path: str) -> Dict:
        """
        Load real-world metrics from a trace file.
        Expected columns: arrived_at, completed_at, ttft_ms, tpot_ms,
                         e2e_latency_ms, [queuing_delay_ms]
        """
        print(f"\n📂 Loading real-world metrics from {real_trace_path}...")
        df = pd.read_csv(real_trace_path)

        # Extract distributions
        e2e_latencies = df['e2e_latency_ms'].values
        ttfts = df['ttft_ms'].values if 'ttft_ms' in df.columns else None
        tpots = df['tpot_ms'].values if 'tpot_ms' in df.columns else None
        queuing_delays = df['queuing_delay_ms'].values if 'queuing_delay_ms' in df.columns else None

        # Calculate throughput
        arrival_times = df['arrived_at'].values
        completion_times = df['completed_at'].values

        window_size = 10.0
        max_time = completion_times.max() if len(completion_times) > 0 else 0.0
        num_windows = int(np.ceil(max_time / window_size)) if max_time > 0 else 1
        throughputs = []

        for i in range(num_windows):
            window_start = i * window_size
            window_end = (i + 1) * window_size
            completed_in_window = np.sum((completion_times >= window_start) &
                                         (completion_times < window_end))
            throughput = completed_in_window / window_size
            throughputs.append(throughput)

        throughputs = np.array(throughputs)

        self.real_metrics = {
            'e2e_latency': {
                'p50': np.percentile(e2e_latencies, 50),
                'p95': np.percentile(e2e_latencies, 95),
                'p99': np.percentile(e2e_latencies, 99),
                'mean': np.mean(e2e_latencies),
                'std': np.std(e2e_latencies),
                'distribution': e2e_latencies
            },
            'throughput': {
                'mean': np.mean(throughputs),
                'p50': np.percentile(throughputs, 50),
                'p95': np.percentile(throughputs, 95),
                'std': np.std(throughputs),
                'distribution': throughputs
            }
        }

        if ttfts is not None:
            self.real_metrics['ttft'] = {
                'p50': np.percentile(ttfts, 50),
                'p95': np.percentile(ttfts, 95),
                'p99': np.percentile(ttfts, 99),
                'mean': np.mean(ttfts),
                'std': np.std(ttfts),
                'distribution': ttfts
            }

        if tpots is not None:
            self.real_metrics['tpot'] = {
                'p50': np.percentile(tpots, 50),
                'p95': np.percentile(tpots, 95),
                'p99': np.percentile(tpots, 99),
                'mean': np.mean(tpots),
                'std': np.std(tpots),
                'distribution': tpots
            }

        print(f"   ✅ Loaded metrics from {len(df)} requests")
        return self.real_metrics

    def compare_distributions(self) -> Dict:
        """
        Compare simulated vs real distributions using multiple statistical tests.
        Returns comparison metrics.
        """
        print("\n🔬 Comparing distributions...")

        results = {}

        for metric_name in ['e2e_latency', 'ttft', 'tpot', 'throughput']:
            if metric_name not in self.real_metrics:
                continue

            sim = self.sim_metrics[metric_name]
            real = self.real_metrics[metric_name]

            # Percentile errors
            p50_error = abs(sim['p50'] - real['p50']) / real['p50'] * 100 if real['p50'] != 0 else float('inf')
            p95_error = abs(sim['p95'] - real['p95']) / real['p95'] * 100 if real['p95'] != 0 else float('inf')
            p99_error = abs(sim.get('p99', 0) - real.get('p99', 0)) / real.get('p99', 1) * 100 if 'p99' in real else None
            mean_error = abs(sim['mean'] - real['mean']) / real['mean'] * 100 if real['mean'] != 0 else float('inf')

            # Kolmogorov-Smirnov test (tests if distributions are the same)
            ks_stat, ks_pvalue = stats.ks_2samp(sim['distribution'], real['distribution'])

            # Earth Mover's Distance (Wasserstein distance)
            try:
                emd = stats.wasserstein_distance(sim['distribution'], real['distribution'])
            except Exception:
                emd = float('nan')

            # Coefficient of variation similarity
            cv_sim = sim['std'] / sim['mean'] if sim['mean'] > 0 else 0
            cv_real = real['std'] / real['mean'] if real['mean'] > 0 else 0
            cv_error = abs(cv_sim - cv_real) / max(cv_real, 0.001) * 100

            results[metric_name] = {
                'p50_error_pct': p50_error,
                'p95_error_pct': p95_error,
                'p99_error_pct': p99_error,
                'mean_error_pct': mean_error,
                'ks_statistic': ks_stat,
                'ks_pvalue': ks_pvalue,
                'earth_movers_distance': emd,
                'cv_error_pct': cv_error,
                'sim_p50': sim['p50'],
                'real_p50': real['p50'],
                'sim_p95': sim['p95'],
                'real_p95': real['p95'],
                'sim_mean': sim['mean'],
                'real_mean': real['mean']
            }

        self.comparison_results = results
        return results

    def generate_report(self, output_dir: str):
        """Generate comprehensive distributional fidelity report."""
        os.makedirs(output_dir, exist_ok=True)

        print("\n" + "="*70)
        print(" "*20 + "DISTRIBUTIONAL FIDELITY REPORT")
        print("="*70)

        # Summary table
        summary_lines = []
        summary_lines.append("\n📊 Percentile Error Summary:")
        summary_lines.append("-" * 70)
        summary_lines.append(f"{'Metric':<20} {'P50 Err%':<12} {'P95 Err%':<12} {'Mean Err%':<12}")
        summary_lines.append("-" * 70)

        for metric_name, results in self.comparison_results.items():
            summary_lines.append(
                f"{metric_name:<20} {results['p50_error_pct']:>10.2f}%  "
                f"{results['p95_error_pct']:>10.2f}%  {results['mean_error_pct']:>10.2f}%"
            )

        summary_lines.append("-" * 70)
        summary_lines.append("\n📈 Statistical Tests:")
        summary_lines.append("-" * 70)
        summary_lines.append(f"{'Metric':<20} {'KS Stat':<12} {'KS p-value':<12} {'EMD':<15}")
        summary_lines.append("-" * 70)

        for metric_name, results in self.comparison_results.items():
            summary_lines.append(
                f"{metric_name:<20} {results['ks_statistic']:>10.4f}  "
                f"{results['ks_pvalue']:>10.4f}  {results['earth_movers_distance']:>12.2f}"
            )

        summary_lines.append("-" * 70)

        # Print and save
        summary_text = "\n".join(summary_lines)
        print(summary_text)

        with open(os.path.join(output_dir, "distributional_fidelity_report.txt"), "w") as f:
            f.write(summary_text)

        # Generate plots
        self._plot_distributions(output_dir)
        self._plot_qq_plots(output_dir)
        self._plot_percentile_comparison(output_dir)

        print(f"\n✅ Report saved to {output_dir}/")

    def _plot_distributions(self, output_dir: str):
        """Plot distribution comparisons."""
        metrics_to_plot = ['e2e_latency', 'ttft', 'tpot', 'throughput']
        available_metrics = [m for m in metrics_to_plot if m in self.real_metrics]

        n_metrics = len(available_metrics)
        fig, axes = plt.subplots(n_metrics, 1, figsize=(12, 4 * n_metrics))

        if n_metrics == 1:
            axes = [axes]

        for idx, metric_name in enumerate(available_metrics):
            ax = axes[idx]

            sim_dist = self.sim_metrics[metric_name]['distribution']
            real_dist = self.real_metrics[metric_name]['distribution']

            # Plot histograms
            ax.hist(real_dist, bins=50, alpha=0.5, label='Real', density=True, color='blue')
            ax.hist(sim_dist, bins=50, alpha=0.5, label='Simulated', density=True, color='red')

            ax.set_xlabel(f"{metric_name} ({'ms' if 'latency' in metric_name or 'ttft' in metric_name or 'tpot' in metric_name else 'req/s'})")
            ax.set_ylabel('Density')
            ax.set_title(f'{metric_name.replace("_", " ").title()} Distribution Comparison')
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'distribution_comparison.png'), dpi=150)
        print(f"   📊 Saved: distribution_comparison.png")
        plt.close()

    def _plot_qq_plots(self, output_dir: str):
        """Generate Q-Q plots for distribution comparison."""
        metrics_to_plot = ['e2e_latency', 'ttft', 'tpot']
        available_metrics = [m for m in metrics_to_plot if m in self.real_metrics]

        n_metrics = len(available_metrics)
        if n_metrics == 0:
            return

        fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))

        if n_metrics == 1:
            axes = [axes]

        for idx, metric_name in enumerate(available_metrics):
            ax = axes[idx]

            sim_dist = np.sort(self.sim_metrics[metric_name]['distribution'])
            real_dist = np.sort(self.real_metrics[metric_name]['distribution'])

            # Interpolate to same length for Q-Q plot
            quantiles = np.linspace(0, 1, min(len(sim_dist), len(real_dist)))
            sim_quantiles = np.quantile(sim_dist, quantiles)
            real_quantiles = np.quantile(real_dist, quantiles)

            # Q-Q plot
            ax.scatter(real_quantiles, sim_quantiles, alpha=0.5, s=10)

            # Perfect correlation line
            min_val = min(real_quantiles.min(), sim_quantiles.min())
            max_val = max(real_quantiles.max(), sim_quantiles.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Match')

            ax.set_xlabel(f'Real {metric_name} (ms)')
            ax.set_ylabel(f'Simulated {metric_name} (ms)')
            ax.set_title(f'Q-Q Plot: {metric_name.replace("_", " ").title()}')
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'qq_plots.png'), dpi=150)
        print(f"   📊 Saved: qq_plots.png")
        plt.close()

    def _plot_percentile_comparison(self, output_dir: str):
        """Bar chart comparing percentiles."""
        metrics_to_plot = ['e2e_latency', 'ttft', 'tpot']
        available_metrics = [m for m in metrics_to_plot if m in self.real_metrics and m in self.comparison_results]

        if not available_metrics:
            return

        fig, axes = plt.subplots(1, len(available_metrics), figsize=(6 * len(available_metrics), 5))

        if len(available_metrics) == 1:
            axes = [axes]

        for idx, metric_name in enumerate(available_metrics):
            ax = axes[idx]
            results = self.comparison_results[metric_name]

            categories = ['P50', 'P95', 'Mean']
            real_values = [results['real_p50'], results['real_p95'], results['real_mean']]
            sim_values = [results['sim_p50'], results['sim_p95'], results['sim_mean']]

            x = np.arange(len(categories))
            width = 0.35

            ax.bar(x - width/2, real_values, width, label='Real', color='blue', alpha=0.7)
            ax.bar(x + width/2, sim_values, width, label='Simulated', color='red', alpha=0.7)

            ax.set_ylabel('Latency (ms)')
            ax.set_title(f'{metric_name.replace("_", " ").title()}')
            ax.set_xticks(x)
            ax.set_xticklabels(categories)
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'percentile_comparison.png'), dpi=150)
        print(f"   📊 Saved: percentile_comparison.png")
        plt.close()
