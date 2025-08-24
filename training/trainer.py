import os
import time
import logging
import gc
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

logger = logging.getLogger(__name__)


class Gemma3Trainer:
    """handles the actual training loop with all the fancy optimizations"""
    
    def __init__(self, model, config, device):
        self.model = model
        self.config = config
        self.device = device
        self.step = 0
        
        # move model to device
        self.model.to(device)
        
        # compile model if pytorch 2.0+
        if config.get("compile_model", False) and hasattr(torch, 'compile'):
            logger.info("compiling model for speed...")
            self.model = torch.compile(self.model)
        
        # optimizer with weight decay
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
            betas=(0.9, 0.95),
            eps=1e-8
        )
        
        # cosine scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config["max_steps"],
            eta_min=config["min_learning_rate"]
        )
        
        # mixed precision for speed
        self.scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None
        
    def train(self, data_loader, resume_checkpoint=None):
        """main training loop"""
        
        # resume from checkpoint if provided
        if resume_checkpoint:
            self.load_checkpoint(resume_checkpoint)
        
        self.model.train()
        total_loss = 0.0
        log_interval = 100
        start_time = time.time()
        
        logger.info(f"starting training from step {self.step}")
        
        # main training loop
        data_iter = iter(data_loader)
        
        while self.step < self.config["max_steps"]:
            accum_loss = 0.0
            
            # gradient accumulation loop
            for micro_step in range(self.config["gradient_accumulation_steps"]):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(data_loader)
                    batch = next(data_iter)
                
                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                targets = batch["targets"].to(self.device, non_blocking=True)
                
                # forward pass with mixed precision
                if self.scaler is not None:
                    with torch.amp.autocast('cuda'):
                        _, loss = self.model(input_ids, targets)
                        loss = loss / self.config["gradient_accumulation_steps"]
                    
                    self.scaler.scale(loss).backward()
                else:
                    _, loss = self.model(input_ids, targets)
                    loss = loss / self.config["gradient_accumulation_steps"]
                    loss.backward()
                
                accum_loss += loss.item()
            
            # optimizer step
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config["max_grad_norm"]
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config["max_grad_norm"]
                )
                self.optimizer.step()
            
            self.scheduler.step()
            self.optimizer.zero_grad()
            self.step += 1
            total_loss += accum_loss
            
            # logging
            if self.step % log_interval == 0:
                elapsed = time.time() - start_time
                avg_loss = total_loss / log_interval
                lr = self.scheduler.get_last_lr()[0]
                tokens_per_sec = (
                    log_interval * 
                    self.config["batch_size"] * 
                    self.config["gradient_accumulation_steps"] * 
                    self.model.cfg["context_length"]
                ) / elapsed
                
                logger.info(
                    f"step {self.step:6d} | loss: {avg_loss:.4f} | "
                    f"lr: {lr:.2e} | tokens/sec: {tokens_per_sec:.0f}"
                )
                total_loss = 0.0
                start_time = time.time()
            
            # save checkpoint
            if self.step % self.config["save_interval"] == 0:
                self.save_checkpoint(f"checkpoint_step_{self.step}.pt")
            
            # memory cleanup
            if self.step % 1000 == 0:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
        
        logger.info("training complete!")
        return self.model
    
    def save_checkpoint(self, filename):
        """save training state"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'step': self.step,
            'config': self.model.cfg,
            'training_config': self.config
        }
        
        # atomic save
        temp_file = f"{filename}.tmp"
        torch.save(checkpoint, temp_file)
        os.rename(temp_file, filename)
        logger.info(f"saved checkpoint: {filename}")
    
    def load_checkpoint(self, filename):
        """load training state"""
        checkpoint = torch.load(filename, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.step = checkpoint['step']
        logger.info(f"resumed from step {self.step}")
    
    def save_final_model(self, filename):
        """save just the model for inference"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'config': self.model.cfg,
            'step': self.step,
        }
        torch.save(checkpoint, filename)
        logger.info(f"saved final model: {filename}")