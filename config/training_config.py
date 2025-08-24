import torch

# decent sized model that won't break your gpu
GEMMA3_SCANDINAVIAN_CONFIG = {
    "vocab_size": 65536,  # gets updated after tokenizer training
    "context_length": 4096,
    "emb_dim": 1024,
    "n_heads": 16,
    "n_layers": 24,
    "hidden_dim": 4096,
    "head_dim": 64,
    "qk_norm": True,
    "n_kv_groups": 8,  # grouped query attention for speed
    "rope_local_base": 10_000.0,
    "rope_base": 1_000_000.0,
    "sliding_window": 1024,
    "layer_types": [
        "sliding_attention" if i % 4 != 3 else "full_attention" 
        for i in range(24)
    ],
    "dtype": torch.bfloat16,
    "query_pre_attn_scalar": 64,
}

# smaller model for testing if you're broke
GEMMA3_SMALL_CONFIG = {
    "vocab_size": 32768,
    "context_length": 2048,
    "emb_dim": 512,
    "n_heads": 8,
    "n_layers": 12,
    "hidden_dim": 2048,
    "head_dim": 64,
    "qk_norm": True,
    "n_kv_groups": 4,
    "rope_local_base": 10_000.0,
    "rope_base": 1_000_000.0,
    "sliding_window": 512,
    "layer_types": ["full_attention"] * 12,
    "dtype": torch.float32,
    "query_pre_attn_scalar": 64,
}