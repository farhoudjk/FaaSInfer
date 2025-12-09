#!/usr/bin/env python3
"""
5_construct_ground_truth.py
Aggregates profiling logs into a CSV for validation.
- Supports .json (Hardware/Microbench profiles)
- Supports .jsonl (Campaign Request Logs)
- [FIX] Parses nested 'routing' metrics from vLLM
- [FIX] Extracts 'pp' and 'tp' properly for all file types
"""
import pandas as pd
import glob
import os
import argparse
import json
import sys
import re
from pathlib import Path

# --- PATH SETUP ---
CURRENT_DIR = Path(__file__).resolve().parent
ECOSYSTEM_ROOT = CURRENT_DIR.parent.parent
FAASINFER_ROOT = ECOSYSTEM_ROOT / "FaaSinfer"
if FAASINFER_ROOT.exists():
    sys.path.insert(0, str(FAASINFER_ROOT))

try:
    from faasinfer.model.model_descriptor import load_model_descriptor
except ImportError:
    load_model_descriptor = None

def normalize_model_id(raw_name):
    if not load_model_descriptor: return raw_name
    try:
        spec = load_model_descriptor(raw_name)
        return spec.model_id
    except:
        return raw_name

def extract_metadata_from_path(fpath):
    """Extracts tp, pp, and model from filename structure."""
    meta = {"model": "unknown", "tp": 1, "pp": 1}
    parts = fpath.split(os.sep)
    for part in parts:
        part_lower = part.lower()
        if "llama" in part_lower or "opt" in part_lower or "falcon" in part_lower:
             # Try to parse tp/pp from string like '..._tp2_pp1...'
             if "_tp" in part_lower:
                 try:
                     # Regex to find tpX and ppY
                     tp_match = re.search(r'tp(\d+)', part_lower)
                     if tp_match: meta['tp'] = int(tp_match.group(1))
                     
                     pp_match = re.search(r'pp(\d+)', part_lower)
                     if pp_match: meta['pp'] = int(pp_match.group(1))
                 except: pass
             
             clean = part.replace("cli_manual_", "").split("_tp")[0]
             meta["model"] = clean
    return meta

def process_logs(input_root, output_csv):
    records = []
    
    if not os.path.exists(input_root):
        print(f"❌ Input directory not found: {input_root}")
        sys.exit(1)

    print(f"📂 Scanning {input_root} for .json and .jsonl files...")

    json_files = glob.glob(os.path.join(input_root, "**", "*.json"), recursive=True)
    jsonl_files = glob.glob(os.path.join(input_root, "**", "*.jsonl"), recursive=True)
    all_files = json_files + jsonl_files
    
    print(f"   Found {len(all_files)} files.")
    
    for fpath in all_files:
        try:
            path_meta = extract_metadata_from_path(fpath)
            
            # --- STRATEGY A: Handle JSONL (Request Logs) ---
            if fpath.endswith(".jsonl"):
                with open(fpath, 'r') as f:
                    for line in f:
                        if not line.strip(): continue
                        row = json.loads(line)
                        
                        lat = 0.0
                        if "latency" in row: lat = row["latency"]
                        elif "request_latency" in row: lat = row["request_latency"]
                        elif "routing" in row and "total_latency" in row["routing"]:
                            lat = row["routing"]["total_latency"]
                        
                        if lat < 100 and lat > 0: lat *= 1000 
                        
                        prompt = row.get("prompt_len", row.get("prompt_tokens", 512))
                        gen = row.get("gen_len", row.get("output_len", row.get("completion_tokens", 0)))
                        if gen == 0 and "text" in row:
                            gen = max(1, len(row["text"]) // 4)
                        if gen == 0: gen = 10

                        model_id = row.get("model", path_meta["model"])
                        
                        if lat > 0:
                            records.append({
                                "model": normalize_model_id(model_id),
                                "tp": row.get("tp", path_meta["tp"]), 
                                "pp": row.get("pp", path_meta["pp"]), # [FIX] Added PP
                                "batch_size": 1, 
                                "prompt_len": prompt,
                                "gen_len": 128,
                                "actual_gen_len": gen,
                                "real_latency_ms": lat,
                                "source": "jsonl_trace"
                            })
                continue

            # --- STRATEGY B: Handle JSON (Summary Reports) ---
            with open(fpath, 'r') as f:
                data = json.load(f)
            
            if "runtime_ms" in data and "operator" in data: continue
            if "request_latency_p50" not in data: continue
            if "exp3" in fpath or "high_load" in fpath: continue 

            records.append({
                "model": normalize_model_id(data.get("model_name", "unknown")),
                "tp": data.get("tp_size", 1),
                "pp": data.get("pp_size", 1), # [FIX] Added PP
                "batch_size": data.get("batch_size", 1),
                "prompt_len": data.get("prompt_len", 512),
                "gen_len": data.get("gen_len", 128),
                "actual_gen_len": data.get("gen_len", 128),
                "real_latency_ms": data.get("request_latency_p50", 0), 
                "source": "json_summary"
            })
            
        except Exception as e:
            pass

    if not records:
        print("❌ No valid validation points found.")
        return

    df = pd.DataFrame(records)
    
    out_dir = os.path.dirname(output_csv)
    if out_dir: os.makedirs(out_dir, exist_ok=True)
        
    df.to_csv(output_csv, index=False)
    print(f"✅ Extracted {len(df)} valid validation points.")
    print(f"💾 Saved to: {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    
    process_logs(args.input, args.output)