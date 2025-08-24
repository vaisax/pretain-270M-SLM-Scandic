import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import GroupedQueryAttention
from .layers import FeedForward, RMSNorm
from .rope import compute_rope_params


class TransformerBlock(nn.Module):
    """one transformer block with pre/post norms like gemma"""
    
    def __init__(self, cfg: dict, attn_type: str):
        super().__init__()
        self.attn_type = attn_type
        
        self.att = GroupedQueryAttention(
            d_in=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            num_kv_groups=cfg["n_kv_groups"],
            head_dim=cfg["head_dim"],
            qk_norm=cfg["qk_norm"],
            query_pre_attn_scalar=cfg["query_pre_attn_scalar"],
            dtype=cfg["dtype"],
        )
        self.ff = FeedForward(cfg)
        
        # gemma uses 4 norm layers per block
        self.input_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.post_attention_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.pre_feedforward_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.post_feedforward_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)

    def forward(self, x, mask_global, mask_local, cos_global, sin_global, cos_local, sin_local):
        # attention with residual
        shortcut = x
        x = self.input_layernorm(x)
        
        # choose attention type and mask
        if self.attn_type == "sliding_attention":
            attn_mask = mask_local
            cos, sin = cos_local, sin_local
        else:
            attn_mask = mask_global
            cos, sin = cos_global, sin_global
            
        x_attn = self.att(x, attn_mask, cos, sin)
        x_attn = self.post_attention_layernorm(x_attn)
        x = shortcut + x_attn
        
        # ffn with residual
        shortcut = x
        x_ffn = self.pre_feedforward_layernorm(x)
        x_ffn = self.ff(x_ffn)
        x_ffn = self.post_feedforward_layernorm(x_ffn)
        x = shortcut + x_ffn
        
        return x


class Gemma3Model(nn.Module):
    """the actual model - gemma3 architecture with scandinavian flair"""
    
    def __init__(self, cfg):
        super().__init__()
        assert cfg["layer_types"] is not None and len(cfg["layer_types"]) == cfg["n_layers"]
        
        self.cfg = cfg
        
        # embeddings
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])
        
        # transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg, attn_type) for attn_type in cfg["layer_types"]
        ])
        
        # final norm and output
        self.final_norm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])
        
        # precompute rope parameters
        cos_local, sin_local = compute_rope_params(
            head_dim=cfg["head_dim"],
            theta_base=cfg["rope_local_base"],
            context_length=cfg["context_length"],
            dtype=torch.float32,
        )
        cos_global, sin_global = compute_rope_params(
            head_dim=cfg["head_dim"],
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"],
            dtype=torch.float32,
        )
        
        # register as buffers so they move with the model
        self.register_buffer("cos_local", cos_local, persistent=False)
        self.register_buffer("sin_local", sin_local, persistent=False)
        self.register_buffer("cos_global", cos_global, persistent=False)
        self.register_buffer("sin_global", sin_global, persistent=False)
        
        # init weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """simple weight init that usually works"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _create_masks(self, seq_len, device):
        """create causal and sliding window masks"""
        ones = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
        
        # causal mask
        mask_global = torch.triu(ones, diagonal=1)
        
        # sliding window mask (causal + far past)
        far_past = torch.triu(ones, diagonal=self.cfg["sliding_window"]).T
        mask_local = mask_global | far_past
        
        return mask_global, mask_local

    def forward(self, input_ids, targets=None):
        b, seq_len = input_ids.shape
        
        # embeddings with scaling
        x = self.tok_emb(input_ids) * (self.cfg["emb_dim"] ** 0.5)
        
        # create attention masks
        mask_global, mask_local = self._create_masks(seq_len, x.device)
        
        # run through transformer blocks
        for block in self.blocks:
            x = block(
                x,
                mask_global=mask_global,
                mask_local=mask_local,
                cos_global=self.cos_global,
                sin_global=self.sin_global,
                cos_local=self.cos_local,
                sin_local=self.sin_local,
            )
        
        # final norm and output projection
        x = self.final_norm(x)
        logits = self.out_head(x.to(self.cfg["dtype"]))
        
        # compute loss if targets provided
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
                label_smoothing=0.1  # helps with overconfidence
            )
            return logits, loss
        
        return logits