import torch
import torch.nn.functional as F


def generate_text(model, tokenizer, prompt, max_length=200, temperature=0.8, top_k=50, device='cpu'):
    """generate text with the trained model - pretty standard stuff"""
    
    model.eval()
    
    # tokenize the prompt
    tokens = tokenizer.encode(prompt).ids
    input_ids = torch.tensor([tokens], device=device)
    
    generated = input_ids
    
    with torch.no_grad():
        for _ in range(max_length):
            # forward pass
            logits = model(generated)
            next_token_logits = logits[0, -1, :] / temperature
            
            # top-k sampling for better quality
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                next_token_logits = torch.full_like(next_token_logits, -float('inf'))
                next_token_logits.scatter_(-1, top_k_indices, top_k_logits)
            
            # sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            
            # add to sequence
            generated = torch.cat([generated, next_token], dim=1)
            
            # stop if we hit max length or end token
            if generated.size(1) >= model.cfg["context_length"] - 1:
                break
                
            if next_token.item() == tokenizer.token_to_id("</s>"):
                break
    
    # decode back to text
    generated_tokens = generated[0].tolist()
    return tokenizer.decode(generated_tokens)


def batch_generate(model, tokenizer, prompts, **kwargs):
    """generate multiple texts at once"""
    results = []
    for prompt in prompts:
        result = generate_text(model, tokenizer, prompt, **kwargs)
        results.append(result)
    return results