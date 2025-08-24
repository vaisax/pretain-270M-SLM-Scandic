#!/usr/bin/env python3
"""main training script - run this to train the model"""

import os
import sys
import torch
import random
import numpy as np
import argparse
import logging
from pathlib import Path
from torch.utils.data import DataLoader

# add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config.model_config import GEMMA3_SCANDINAVIAN_CONFIG, GEMMA3_SMALL_CONFIG
from config.training_config import TRAINING_CONFIG, DEBUG_TRAINING_CONFIG
from scandinavian_gemma3.model.gemma3 import Gemma3Model
from scandinavian_gemma3.data.tokenizer import load_or_create_tokenizer
from scandinavian_gemma3.data.processor import ScandinavianDataProcessor
from scandinavian_gemma3.data.dataset import ScandinavianIterableDataset
from scandinavian_gemma3.training.trainer import Gemma3Trainer
from scandinavian_gemma3.utils.generation import generate_text

# setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="train scandinavian gemma3")
    parser.add_argument("--model-size", choices=["small", "medium"], default="medium",
                       help="model size to train")
    parser.add_argument("--debug", action="store_true", 
                       help="use debug config for testing")
    parser.add_argument("--resume", type=str, default=None,
                       help="resume from checkpoint")
    parser.add_argument("--tokenizer-path", type=str, default="scandinavian_tokenizer.json",
                       help="tokenizer file path")
    return parser.parse_args()


def setup_device():
    """figure out what device to use"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"using gpu: {torch.cuda.get_device_name()}")
        logger.info(f"gpu memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} gb")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("using apple silicon gpu")
    else:
        device = torch.device("cpu")
        logger.info("using cpu - this will be slow!")
    return device


def main():
    args = parse_args()
    
    # set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    device = setup_device()
    
    # choose configs
    if args.model_size == "small":
        model_config = GEMMA3_SMALL_CONFIG.copy()
    else:
        model_config = GEMMA3_SCANDINAVIAN_CONFIG.copy()
    
    train_config = DEBUG_TRAINING_CONFIG if args.debug else TRAINING_CONFIG
    
    # load or create tokenizer
    logger.info("setting up tokenizer...")
    tokenizer = load_or_create_tokenizer(args.tokenizer_path, model_config["vocab_size"])
    
    # update vocab size in config
    model_config["vocab_size"] = tokenizer.get_vocab_size()
    logger.info(f"vocab size: {model_config['vocab_size']}")
    
    # setup data
    logger.info("loading datasets...")
    data_processor = ScandinavianDataProcessor(tokenizer, model_config["context_length"])
    text_generator = data_processor.create_text_generator()
    
    dataset = ScandinavianIterableDataset(
        text_generator, 
        tokenizer, 
        max_length=model_config["context_length"]
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=train_config["batch_size"],
        num_workers=0,  # streaming datasets don't play nice with multiprocessing
        pin_memory=True if device.type == "cuda" else False,
    )
    
    # create model
    logger.info("creating model...")
    model = Gemma3Model(model_config)
    
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"total parameters: {total_params:,}")
    logger.info(f"model size: {total_params * 2 / 1e9:.2f} gb (bfloat16)")
    
    # create trainer
    trainer = Gemma3Trainer(model, train_config, device)
    
    # train the model
    logger.info("starting training...")
    trained_model = trainer.train(data_loader, resume_checkpoint=args.resume)
    
    # save final model
    trainer.save_final_model("final_scandinavian_gemma3.pt")
    
    # test generation
    logger.info("testing generation...")
    test_prompts = [
        "Norge er et land",
        "Sverige är ett vackert", 
        "Danmark har mange",
        "I dag skal vi"
    ]
    
    for prompt in test_prompts:
        try:
            generated = generate_text(
                trained_model, tokenizer, prompt, 
                max_length=50, device=device
            )
            logger.info(f"'{prompt}' -> '{generated}'")
        except Exception as e:
            logger.error(f"generation failed for '{prompt}': {e}")
    
    logger.info("training complete!")


if __name__ == "__main__":
    # pytorch optimizations
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    
    main()