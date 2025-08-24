#!/usr/bin/env python3
"""text generation script - have fun with your trained model"""

import sys
import torch
import argparse
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from scandinavian_gemma3.model.gemma3 import Gemma3Model
from scandinavian_gemma3.utils.generation import generate_text
from tokenizers import Tokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="generate text with scandinavian gemma3")
    parser.add_argument("--model", type=str, default="final_scandinavian_gemma3.pt",
                       help="model checkpoint")
    parser.add_argument("--tokenizer", type=str, default="scandinavian_tokenizer.json",
                       help="tokenizer file")
    parser.add_argument("--prompt", type=str, default=None,
                       help="text prompt")
    parser.add_argument("--max-length", type=int, default=200,
                       help="max generation length")
    parser.add_argument("--temperature", type=float, default=0.8,
                       help="sampling temperature")
    parser.add_argument("--top-k", type=int, default=50,
                       help="top-k sampling")
    return parser.parse_args()


def load_model_and_tokenizer(model_path, tokenizer_path):
    """load the trained model and tokenizer"""
    print(f"loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu")
    
    model = Gemma3Model(checkpoint['config'])
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"loading tokenizer from {tokenizer_path}")
    tokenizer = Tokenizer.from_file(tokenizer_path)
    
    return model, tokenizer


def interactive_mode(model, tokenizer, device, args):
    """interactive text generation"""
    print("interactive mode - type 'quit' to exit")
    
    while True:
        try:
            prompt = input("\nprompt: ")
            if prompt.lower() in ['quit', 'exit', 'q']:
                break
                
            generated = generate_text(
                model, tokenizer, prompt,
                max_length=args.max_length,
                temperature=args.temperature,
                top_k=args.top_k,
                device=device
            )
            
            print(f"generated: {generated}")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"error: {e}")


def main():
    args = parse_args()
    
    # setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"using device: {device}")
    
    # load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(args.model, args.tokenizer)
    model.to(device)
    model.eval()
    
    if args.prompt:
        # single generation
        generated = generate_text(
            model, tokenizer, args.prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device
        )
        print(f"prompt: {args.prompt}")
        print(f"generated: {generated}")
    else:
        # interactive mode
        interactive_mode(model, tokenizer, device, args)


if __name__ == "__main__":
    main()