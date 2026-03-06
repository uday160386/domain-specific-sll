"""
trainer.py — Training loop for the Small Language Model.

Features:
  - AdamW optimizer with cosine LR schedule + warmup
  - Gradient clipping
  - Periodic evaluation on validation set
  - Checkpoint saving / loading
  - Live loss logging
"""

import os
import math
import time
import json
import torch
import torch.nn as nn
from pathlib import Path
from dataclasses import dataclass, asdict
from torch.utils.data import DataLoader

from model import SmallLanguageModel, SLMConfig


# ---------------------------------------------------------------------------
# Training Config
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    # Optimization
    max_epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 100

    # Evaluation & Checkpointing
    eval_every: int = 200  # evaluate every N steps
    save_every: int = 500  # save checkpoint every N steps
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"

    # Data
    seq_len: int = 128
    val_split: float = 0.1

    # Generation (during training)
    generate_every: int = 400  # show a sample generation every N steps
    generate_prompt: str = "To be"
    generate_tokens: int = 150


# ---------------------------------------------------------------------------
# Learning Rate Schedule
# ---------------------------------------------------------------------------

def cosine_lr_schedule(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float = 1e-5) -> float:
    """Cosine decay with linear warmup."""
    if step < warmup_steps:
        return max_lr * step / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    def __init__(
            self,
            model: SmallLanguageModel,
            train_loader: DataLoader,
            val_loader: DataLoader,
            train_config: TrainConfig,
            tokenizer=None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = train_config
        self.tokenizer = tokenizer

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        print(f"[Trainer] Using device: {self.device}")
        self.model.to(self.device)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_config.learning_rate,
            weight_decay=train_config.weight_decay,
            betas=(0.9, 0.95),
        )

        # State
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []

        # Setup dirs
        Path(self.cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(self.cfg.log_dir).mkdir(parents=True, exist_ok=True)

        n_params = self.model.config.num_params(self.model)
        print(f"[Trainer] Model parameters: {n_params}")

    # ------------------------------------------------------------------
    # Core training
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full training loop."""
        total_steps = len(self.train_loader) * self.cfg.max_epochs
        print(f"\n{'=' * 60}")
        print(f"  Starting Training")
        print(f"  Epochs       : {self.cfg.max_epochs}")
        print(f"  Total steps  : {total_steps:,}")
        print(f"  Batch size   : {self.cfg.batch_size}")
        print(f"  Seq length   : {self.cfg.seq_len}")
        print(f"{'=' * 60}\n")

        t_start = time.time()

        for epoch in range(1, self.cfg.max_epochs + 1):
            self.model.train()
            epoch_loss = 0.0

            for batch_idx, (x, y) in enumerate(self.train_loader):
                x, y = x.to(self.device), y.to(self.device)

                # Update learning rate
                lr = cosine_lr_schedule(
                    self.global_step,
                    self.cfg.warmup_steps,
                    total_steps,
                    self.cfg.learning_rate,
                )
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = lr

                # Forward + backward
                _, loss = self.model(x, targets=y)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()

                loss_val = loss.item()
                epoch_loss += loss_val
                self.train_losses.append(loss_val)
                self.global_step += 1

                # Logging
                if self.global_step % 50 == 0:
                    elapsed = time.time() - t_start
                    print(
                        f"  Epoch {epoch:>3} | Step {self.global_step:>6,} | "
                        f"Loss {loss_val:.4f} | LR {lr:.2e} | "
                        f"Elapsed {elapsed:.0f}s"
                    )

                # Validation
                if self.global_step % self.cfg.eval_every == 0:
                    val_loss = self.evaluate()
                    self.val_losses.append(val_loss)
                    print(f"\n  >> Val Loss: {val_loss:.4f} (best: {self.best_val_loss:.4f})\n")
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.save_checkpoint("best_model.pt")
                    self.model.train()

                # Sample generation
                if self.global_step % self.cfg.generate_every == 0 and self.tokenizer:
                    self._show_sample()
                    self.model.train()

                # Periodic checkpoint
                if self.global_step % self.cfg.save_every == 0:
                    self.save_checkpoint(f"step_{self.global_step}.pt")

            avg_epoch_loss = epoch_loss / len(self.train_loader)
            print(f"\n  [Epoch {epoch}] Avg Loss: {avg_epoch_loss:.4f}\n")

        # Final save
        self.save_checkpoint("final_model.pt")
        self._save_loss_log()
        total_time = time.time() - t_start
        print(f"\n{'=' * 60}")
        print(f"  Training complete! Total time: {total_time:.0f}s")
        print(f"  Best val loss: {self.best_val_loss:.4f}")
        print(f"{'=' * 60}\n")

    @torch.no_grad()
    def evaluate(self) -> float:
        """Compute average loss on the validation set."""
        self.model.eval()
        total_loss = 0.0
        for x, y in self.val_loader:
            x, y = x.to(self.device), y.to(self.device)
            _, loss = self.model(x, targets=y)
            total_loss += loss.item()
        return total_loss / max(len(self.val_loader), 1)

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def save_checkpoint(self, filename: str) -> None:
        path = os.path.join(self.cfg.checkpoint_dir, filename)
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "model_config": asdict(self.model.config),
        }, path)
        print(f"  [Checkpoint] Saved → {path}")

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.global_step = ckpt.get("global_step", 0)
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"  [Checkpoint] Loaded from {path} (step {self.global_step})")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _show_sample(self) -> None:
        """Generate a sample during training to monitor progress."""
        if self.tokenizer is None:
            return
        self.model.eval()
        prompt_ids = self.tokenizer.encode(self.cfg.generate_prompt)
        input_ids = torch.tensor([prompt_ids], device=self.device)
        output_ids = self.model.generate(
            input_ids,
            max_new_tokens=self.cfg.generate_tokens,
            temperature=0.8,
            top_k=40,
            eos_id=self.tokenizer.eos_id,
        )
        generated = self.tokenizer.decode(output_ids[0].tolist())
        print(f"\n  ✨ Sample @ step {self.global_step}:")
        print(f"  {'-' * 50}")
        print(f"  {generated[:300]}")
        print(f"  {'-' * 50}\n")

    def _save_loss_log(self) -> None:
        """Save loss history to JSON."""
        log_path = os.path.join(self.cfg.log_dir, "loss_log.json")
        with open(log_path, "w") as f:
            json.dump({
                "train_losses": self.train_losses,
                "val_losses": self.val_losses,
            }, f)
        print(f"  [Log] Loss history saved → {log_path}")
