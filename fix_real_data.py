import pandas as pd
import os

# 1. Load your current real-world file
input_path = "data/validation/real_world_trace_results.csv"

# Ensure path exists
if not os.path.exists(input_path):
    print(f"❌ Error: File not found at {input_path}")
    exit(1)

df = pd.read_csv(input_path)
print("📂 Loaded real-world data (MS)...")
print(df.head(2))

# 2. Convert MS columns to Seconds (Divide by 1000)
# We handle the columns you provided: ttft_ms, tpot_ms, e2e_latency_ms
df['ttft'] = df['ttft_ms'] / 1000.0
df['tpot'] = df['tpot_ms'] / 1000.0
df['request_e2e_latency'] = df['e2e_latency_ms'] / 1000.0

# 3. Keep only the columns the evaluator expects (in Seconds)
# Note: 'arrived_at' is typically passed through if needed
df_final = df[['arrived_at', 'ttft', 'tpot', 'request_e2e_latency']]

# 4. Save back to the same file
df_final.to_csv(input_path, index=False)

print("\n✅ Converted to Seconds and Saved!")
print(df_final.head(2))