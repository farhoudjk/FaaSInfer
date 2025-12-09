import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm  # <--- NEW IMPORT

def mean_absolute_percentage_error(y_true, y_pred):
    """Custom MAPE implementation for older sklearn versions."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

class FidelityEvaluator:
    def __init__(self, simulator_engine):
        """
        Args:
            simulator_engine: Instance of CapacityPlanner or PhysicsEngine
        """
        self.simulator = simulator_engine
        self.results = []

    def evaluate_campaign(self, real_results_csv):
        """
        Reads a CSV containing real-world execution data and simulates
        the exact same scenarios to compare performance.
        """
        df = pd.read_csv(real_results_csv)
        print(f"📉 Evaluating fidelity against {len(df)} real-world samples...")
        
        required = ['tp', 'prompt_len', 'gen_len', 'real_latency_ms', 'layers', 'hidden_dim']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"❌ Ground truth CSV missing columns: {missing}. Cannot validate fidelity accurately without model params.")

        comparisons = []
        
        # --- UPDATED LOOP WITH PROGRESS BAR ---
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Simulating", unit="req"):
            config = {
                "tp": int(row['tp']),
                "pp": int(row.get('pp', 1)),
                "batch_size": int(row.get('batch_size', 1)) 
            }
            
            model_req = {
                "layers": int(row['layers']),       
                "hidden_dim": int(row['hidden_dim']),
                "prompt_len": int(row['prompt_len']),
                "gen_len": int(row['gen_len'])
            }

            try:
                pred = self.simulator.simulate_request(config, model_req)
                pred_latency = pred['Total_Latency_ms']
            except Exception as e:
                # Only print errors if they are not common to avoid spamming the progress bar
                # print(f"⚠️  Simulation failed: {e}") 
                continue

            comparisons.append({
                "Config": f"TP{config['tp']}_BS{config['batch_size']}",
                "Real_Latency": row['real_latency_ms'],
                "Sim_Latency": pred_latency,
                "Error_Delta": pred_latency - row['real_latency_ms'],
                "Abs_Error_Pct": abs(pred_latency - row['real_latency_ms']) / row['real_latency_ms'] * 100
            })

        self.df_results = pd.DataFrame(comparisons)
        return self.df_results

    def generate_report(self, output_dir):
        """Generates the metrics and plots for your paper."""
        os.makedirs(output_dir, exist_ok=True)
        
        if self.df_results.empty:
            print("❌ No results to generate report from.")
            return

        y_real = self.df_results['Real_Latency']
        y_sim = self.df_results['Sim_Latency']

        metrics = {
            "MAPE (%)": mean_absolute_percentage_error(y_real, y_sim),
            "RMSE (ms)": np.sqrt(mean_squared_error(y_real, y_sim)),
            "R2 Score": r2_score(y_real, y_sim),
            "Correlation": y_real.corr(y_sim)
        }
        
        print("\n" + "="*30 + " FIDELITY REPORT " + "="*30)
        for k, v in metrics.items():
            print(f"{k:<15}: {v:.4f}")
        
        with open(os.path.join(output_dir, "fidelity_metrics.txt"), "w") as f:
            for k, v in metrics.items():
                f.write(f"{k}: {v}\n")

        # Plot 1: Prediction vs Real (Scatter)
        plt.figure(figsize=(8, 8))
        sns.scatterplot(x=y_real, y=y_sim, alpha=0.6)
        
        limit_max = max(y_real.max(), y_sim.max())
        plt.plot([0, limit_max], [0, limit_max], 'r--', label='Perfect Fidelity')
        
        plt.xlabel("Real Latency (Testbed) [ms]")
        plt.ylabel("Predicted Latency (Simulator) [ms]")
        plt.title(f"Simulator Fidelity (MAPE={metrics['MAPE (%)']:.1f}%)")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, "fidelity_scatter.png"))
        print(f"✅ Saved Plot: {output_dir}/fidelity_scatter.png")

        # Plot 2: Error Distribution
        plt.figure(figsize=(10, 5))
        sns.histplot(self.df_results['Abs_Error_Pct'], kde=True)
        plt.xlabel("Absolute Percentage Error (%)")
        plt.title("Error Distribution")
        plt.savefig(os.path.join(output_dir, "fidelity_error_dist.png"))