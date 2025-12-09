import pandas as pd
import os

# 1. Define the file path
trace_path = "data/traces/azure_trace_vidur_format.csv"

print(f"📂 Loading {trace_path}...")

# 2. Read the CSV
try:
    df = pd.read_csv(trace_path)
except FileNotFoundError:
    print(f"❌ Error: Could not find file at {trace_path}")
    print("   Make sure you are running this from the SimFaaSInfer directory.")
    exit(1)

print(f"   Found columns: {list(df.columns)}")

# 3. Rename columns if they still use the old names
# Use a mapping that covers likely variations
rename_map = {
    "timestamp": "arrived_at",
    "TIMESTAMP": "arrived_at",
    "prompt_len": "num_prefill_tokens",
    "ContextTokens": "num_prefill_tokens",
    "output_len": "num_decode_tokens",
    "GeneratedTokens": "num_decode_tokens"
}
df = df.rename(columns=rename_map)

# 4. Check if required columns exist
required = ['arrived_at', 'num_prefill_tokens', 'num_decode_tokens']
missing = [c for c in required if c not in df.columns]
if missing:
    print(f"❌ Error: Missing columns after renaming: {missing}")
    print("   Please check your CSV header row manually.")
    exit(1)

# 5. CONVERT TIMESTAMPS TO FLOATS (This fixes your TypeError)
# We convert the datetime string to a datetime object, then calculate
# the difference from the first request in seconds.
if df['arrived_at'].dtype == 'object' or not pd.api.types.is_numeric_dtype(df['arrived_at']):
    print("   Converting datetime strings to relative seconds (floats)...")
    try:
        # parsed dates
        dates = pd.to_datetime(df['arrived_at'])
        start_time = dates.min()
        # timestamps = (date - start_date).total_seconds()
        df['arrived_at'] = (dates - start_time).dt.total_seconds()
    except Exception as e:
        print(f"❌ Error converting dates: {e}")
        exit(1)

# 6. Save the fixed file
df.to_csv(trace_path, index=False)
print("✅ Conversion Complete!")
print("   The 'arrived_at' column is now numeric (0.0, 4.31, ...).")
print(f"   Saved to: {trace_path}")