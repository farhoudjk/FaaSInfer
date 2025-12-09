import os
import json
import pandas as pd
import logging

class DataStandardizer:
    def __init__(self, raw_dir, output_dir):
        self.raw_dir = raw_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def process(self):
        """Scans raw profiles and converts them to a unified DataFrame."""
        records = []
        
        print(f"🔍 Scanning {self.raw_dir} for profile artifacts...")
        for root, _, files in os.walk(self.raw_dir):
            for file in files:
                if file.endswith(".json"):
                    try:
                        with open(os.path.join(root, file), 'r') as f:
                            data = json.load(f)
                            
                        # Extract features (Flattening the structure)
                        record = {
                            "operator": data.get("operator"),
                            "tp": data.get("tp", 1),
                            "pp": data.get("pp", 1),
                            "batch_size": data.get("input", {}).get("batch_size", 0),
                            "seq_len": data.get("input", {}).get("seq_len", 0),
                            "hidden_dim": data.get("input", {}).get("hidden_dim", 0),
                            # Target Variable
                            "runtime_ms": data.get("runtime_ms", 0.0)
                        }
                        records.append(record)
                    except Exception as e:
                        logging.warning(f"Skipping {file}: {e}")

        if not records:
            print("❌ No valid data found.")
            return

        df = pd.DataFrame(records)
        
        # Save separate datasets for each operator type (Improves RF accuracy)
        # e.g., 'attn_decode.csv', 'mlp_up_proj.csv'
        unique_ops = df['operator'].unique()
        print(f"✅ Found {len(records)} data points across {len(unique_ops)} operators.")
        
        for op in unique_ops:
            op_df = df[df['operator'] == op]
            out_path = os.path.join(self.output_dir, f"{op}.csv")
            op_df.to_csv(out_path, index=False)
            print(f"   -> Exported {op} ({len(op_df)} rows)")