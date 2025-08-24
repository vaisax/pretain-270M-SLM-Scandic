import torch
import pytest
from scandinavian_gemma3.model.gemma3 import Gemma3Model
from config.model_config import GEMMA3_SMALL_CONFIG


def test_model_forward():
    """test basic model forward pass"""
    config = GEMMA3_SMALL_CONFIG.copy()
    config["n_layers"] = 2  # keep it small for testing
    
    model = Gemma3Model(config)
    
    batch_size = 2
    seq_len = 64
    input_ids = torch.randint(0, config["vocab_size"], (batch_size, seq_len))
    
    # forward pass without targets
    logits = model(input_ids)
    assert logits.shape == (batch_size, seq_len, config["vocab_size"])
    
    # forward pass with targets
    targets = torch.randint(0, config["vocab_size"], (batch_size, seq_len))
    logits, loss = model(input_ids, targets)
    assert logits.shape == (batch_size, seq_len, config["vocab_size"])
    assert loss.item() > 0


def test_model_generation():
    """test model can generate text"""
    config = GEMMA3_SMALL_CONFIG.copy()
    config["n_layers"] = 2
    
    model = Gemma3Model(config)
    model.eval()
    
    # simple generation test
    input_ids = torch.randint(0, config["vocab_size"], (1, 10))
    
    with torch.no_grad():
        logits = model(input_ids)
        next_token = torch.argmax(logits[0, -1, :])
        assert 0 <= next_token.item() < config["vocab_size"]


def test_model_params():
    """test model has reasonable number of parameters"""
    config = GEMMA3_SMALL_CONFIG.copy()
    model = Gemma3Model(config)
    
    total_params = sum(p.numel() for p in model.parameters())
    
    # should be in the hundreds of millions for small config
    assert total_params > 100_000_000
    assert total_params < 1_000_000_000