import os
import json
import numpy as np
from simfaasinfer.ml.predictor import OperatorPredictor

class CapacityPlanner:
    def __init__(self, models_dir, hardware_profile_path=None):
        self.predictor = OperatorPredictor(models_dir)
        self.predictor.load_models()
        self.io_profile = self._load_io_profile(hardware_profile_path)

    def _load_io_profile(self, path):
        default_io = {"weight_load_mbps": 500.0}
        if path and os.path.exists(path):
            try:
                with open(path, 'r') as f: return json.load(f)
            except: pass
        return default_io

    def _predict_safe(self, op_name, features, reference_seq_len=128):
        """
        Predicts latency safely. 
        If seq_len is very small (1), ML models might hallucinate huge values.
        We predict for a known safe seq_len (128) and scale down linearly.
        """
        target_seq = features["seq_len"]
        
        # If target is large, trust the ML model directly
        if target_seq >= 64:
            return self.predictor.predict_latency(op_name, features)
            
        # If target is small (Decode), use Linear Scaling from a safe anchor
        safe_feat = features.copy()
        safe_feat["seq_len"] = reference_seq_len
        
        ref_latency = self.predictor.predict_latency(op_name, safe_feat)
        
        # Linear scaling: (Ref Time / Ref Seq) * Target Seq
        # We add a small overhead floor (0.005ms) for kernel launch overhead
        scaled_latency = (ref_latency / reference_seq_len) * target_seq
        return max(scaled_latency, 0.005)

    def simulate_request(self, system_config: dict, model_spec, is_cold_start=False):
        # 1. Extract Inputs
        tp = system_config.get("tp", 1)
        pp = system_config.get("pp", 1)
        bs = system_config.get("batch_size", 1)
        
        layers = model_spec.num_layers
        hidden_dim = model_spec.embedding_dim
        
        prompt_len = getattr(model_spec, "prompt_len", 512)
        gen_len = getattr(model_spec, "gen_len", 128)

        # --- PHASE A: PREFILL (TTFT) ---
        feat_prefill = {
            "tp": tp, "pp": pp, "batch_size": bs, 
            "hidden_dim": hidden_dim, "seq_len": prompt_len
        }
        
        # 1. Attention Prefill (Trust ML for large prompts)
        t_attn_pre = self.predictor.predict_latency("attn_prefill", feat_prefill)
        
        # 2. MLP Prefill
        t_mlp_up = self.predictor.predict_latency("mlp_up_proj", feat_prefill)
        t_mlp_down = self.predictor.predict_latency("mlp_down_proj", feat_prefill)
        t_act = self.predictor.predict_latency("mlp_activation", feat_prefill)
        t_mlp_total = (t_mlp_up * 2) + t_mlp_down + t_act # Approx 2x UP for Gate
        
        # 3. Overhead
        t_norm = self.predictor.predict_latency("input_layernorm", feat_prefill)
        t_add = self.predictor.predict_latency("add", feat_prefill)
        t_overhead = (t_norm * 2) + (t_add * 2)
        
        t_emb = self.predictor.predict_latency("emb", feat_prefill)
        
        layer_cost_prefill = t_attn_pre + t_mlp_total + t_overhead
        ttft_ms = (layer_cost_prefill * layers) + t_emb

        # --- PHASE B: DECODE (TPOT) ---
        # 1. Attention Decode (Trust ML, it was trained on this)
        avg_ctx_len = prompt_len + (gen_len / 2)
        feat_decode_attn = feat_prefill.copy()
        feat_decode_attn["seq_len"] = avg_ctx_len
        t_attn_decode = self.predictor.predict_latency("attn_decode", feat_decode_attn)
        
        # 2. MLP Decode (Use SAFE SCALING)
        feat_decode_mlp = feat_prefill.copy()
        feat_decode_mlp["seq_len"] = 1 
        
        t_mlp_up_1 = self._predict_safe("mlp_up_proj", feat_decode_mlp)
        t_mlp_down_1 = self._predict_safe("mlp_down_proj", feat_decode_mlp)
        t_act_1 = self._predict_safe("mlp_activation", feat_decode_mlp)
        t_mlp_decode = (t_mlp_up_1 * 2) + t_mlp_down_1 + t_act_1
        
        # 3. Overhead Decode (Use SAFE SCALING)
        t_norm_1 = self._predict_safe("input_layernorm", feat_decode_mlp)
        t_add_1 = self._predict_safe("add", feat_decode_mlp)
        t_overhead_decode = (t_norm_1 * 2) + (t_add_1 * 2)
        
        layer_cost_decode = t_attn_decode + t_mlp_decode + t_overhead_decode
        tpot_ms = layer_cost_decode * layers

        # --- PHASE C: COLD START ---
        cold_start_overhead_ms = 0.0
        if is_cold_start:
            params = 12 * layers * (hidden_dim ** 2)
            model_size_mb = (params * 2) / 1e6
            load_speed = self.io_profile.get("weight_load_mbps", 1000.0)
            if load_speed > 0:
                cold_start_overhead_ms = (model_size_mb / load_speed) * 1000
            ttft_ms += cold_start_overhead_ms
        
        # [FIX] Multiply by full gen_len, not gen_len - 1
        total_latency = ttft_ms + (tpot_ms * max(0, gen_len))

        return {
            "TTFT_ms": ttft_ms,
            "TPOT_ms": tpot_ms,
            "Cold_Start_Overhead_ms": cold_start_overhead_ms,
            "Total_Latency_ms": total_latency,
            "Throughput": (bs / tpot_ms * 1000) if tpot_ms > 0 else 0
        }