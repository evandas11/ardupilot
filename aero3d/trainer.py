"""
trainer.py
==========
Training loop for behavior cloning models.

Features:
  - MSE loss on all action dimensions
  - Cosine LR scheduler with warmup
  - Gradient clipping
  - Early stopping
  - TensorBoard-compatible logging (via plain CSV if TB unavailable)
  - Best model checkpoint saving
  - Per-action loss breakdown in logs

CLI usage::

    python -m aero3d.trainer \\
        --data data/labeled/ \\
        --maneuver hover \\
        --epochs 200 \\
        --output models/ \\
        --arch lstm_bc
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import os
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    from .dataset import build_datasets, RunningNormalizer
    from .model import build_model, save_checkpoint, count_parameters

    # -----------------------------------------------------------------------
    # Loss
    # -----------------------------------------------------------------------

    class BehaviorCloningLoss(nn.Module):
        """
        Weighted MSE loss across action dimensions.

        Throttle gets lower weight because it's smoother and easier to learn.
        Control surfaces get higher weight because precision matters more.
        """

        def __init__(self, weights: Optional[list[float]] = None):
            super().__init__()
            # [throttle, aileron, elevator, rudder]
            default_w = [0.5, 1.0, 1.0, 0.8]
            w = weights or default_w
            self.register_buffer("weights", torch.tensor(w, dtype=torch.float32))

        def forward(self, pred: torch.Tensor,
                    target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """
            Returns:
                total_loss : scalar
                per_dim    : (4,) per-action losses for logging
            """
            per_dim = ((pred - target) ** 2).mean(dim=0)   # (4,)
            total   = (per_dim * self.weights).sum()
            return total, per_dim

    # -----------------------------------------------------------------------
    # LR scheduler with linear warmup
    # -----------------------------------------------------------------------

    def _cosine_schedule_with_warmup(optimizer, warmup_steps: int,
                                     total_steps: int):
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # -----------------------------------------------------------------------
    # Training metrics logger (CSV)
    # -----------------------------------------------------------------------

    class MetricsLogger:
        def __init__(self, path: str | Path):
            self.path = Path(path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "w", newline="")
            self._writer = csv.writer(self._fh)
            self._writer.writerow([
                "epoch", "train_loss", "val_loss",
                "val_throttle", "val_aileron", "val_elevator", "val_rudder",
                "lr", "epoch_time_s",
            ])

        def log(self, epoch: int, train_loss: float, val_loss: float,
                val_per_dim: list[float], lr: float, epoch_time: float) -> None:
            self._writer.writerow([
                epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                *[f"{v:.6f}" for v in val_per_dim],
                f"{lr:.2e}", f"{epoch_time:.1f}",
            ])
            self._fh.flush()

        def close(self) -> None:
            self._fh.close()

    # -----------------------------------------------------------------------
    # Trainer
    # -----------------------------------------------------------------------

    class Trainer:
        """
        Behavior cloning trainer.

        Args:
            maneuver        : maneuver class name (e.g. 'hover')
            data_dir        : directory with labeled CSVs
            output_dir      : where to save checkpoints and logs
            architecture    : 'lstm_bc' | 'mlp_bc' | 'transformer_bc'
            epochs          : max training epochs
            batch_size      : mini-batch size
            lr              : peak learning rate
            weight_decay    : AdamW weight decay
            grad_clip       : gradient clipping norm
            patience        : early stopping patience (epochs)
            seq_len         : LSTM sequence length
            hidden_dim      : model hidden dimension
            num_layers      : model depth
            dropout         : dropout rate
            device          : 'cpu' | 'cuda' | 'mps'
            val_fraction    : fraction of data for validation
            num_workers     : DataLoader workers
        """

        def __init__(
            self,
            maneuver: str,
            data_dir: str | Path,
            output_dir: str | Path,
            architecture: str = "lstm_bc",
            epochs: int = 200,
            batch_size: int = 256,
            lr: float = 3e-4,
            weight_decay: float = 1e-5,
            grad_clip: float = 1.0,
            patience: int = 20,
            seq_len: int = 20,
            hidden_dim: int = 256,
            num_layers: int = 4,
            dropout: float = 0.1,
            device: str = "cpu",
            val_fraction: float = 0.15,
            num_workers: int = 0,
            augment: bool = True,
            noise_std: float = 0.02,
            dropout_state: float = 0.05,
        ):
            self.maneuver    = maneuver
            self.data_dir    = Path(data_dir)
            self.output_dir  = Path(output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.epochs      = epochs
            self.batch_size  = batch_size
            self.lr          = lr
            self.weight_decay = weight_decay
            self.grad_clip   = grad_clip
            self.patience    = patience
            self.seq_len     = seq_len
            self.device      = torch.device(device)
            self.num_workers = num_workers

            # Build datasets
            logger.info("Building datasets for maneuver='%s'", maneuver)
            train_ds, val_ds, self.normalizer = build_datasets(
                data_dir=data_dir,
                maneuver=maneuver,
                seq_len=seq_len,
                val_fraction=val_fraction,
                augment=augment,
                noise_std=noise_std,
                dropout_state=dropout_state,
            )

            self.train_loader = DataLoader(
                train_ds, batch_size=batch_size, shuffle=True,
                num_workers=num_workers, pin_memory=(device != "cpu"),
                drop_last=True,
            )
            self.val_loader = DataLoader(
                val_ds, batch_size=batch_size * 2, shuffle=False,
                num_workers=num_workers,
            )

            # Build model
            self.model = build_model(
                architecture=architecture,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                seq_len=seq_len,
            ).to(self.device)

            logger.info(
                "Model: %s | params=%d | device=%s",
                architecture, count_parameters(self.model), device,
            )

            # Optimizer and scheduler
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
            total_steps = epochs * len(self.train_loader)
            warmup_steps = min(500, total_steps // 10)
            self.scheduler = _cosine_schedule_with_warmup(
                self.optimizer, warmup_steps, total_steps
            )

            self.criterion = BehaviorCloningLoss()

            # Metrics
            self._metrics = MetricsLogger(
                self.output_dir / f"{maneuver}_metrics.csv"
            )

            # State
            self._best_val_loss = float("inf")
            self._patience_counter = 0
            self._best_ckpt_path = str(
                self.output_dir / f"{maneuver}_best.pt"
            )

        # ------------------------------------------------------------------
        # Training
        # ------------------------------------------------------------------

        def train(self) -> None:
            logger.info("Starting training: maneuver=%s, epochs=%d",
                        self.maneuver, self.epochs)

            for epoch in range(1, self.epochs + 1):
                t0 = time.time()
                train_loss = self._train_epoch()
                val_loss, val_per_dim = self._val_epoch()
                epoch_time = time.time() - t0

                lr = self.optimizer.param_groups[0]["lr"]
                self._metrics.log(
                    epoch, train_loss, val_loss,
                    val_per_dim.tolist(), lr, epoch_time,
                )

                logger.info(
                    "Epoch %3d/%d | train=%.4f | val=%.4f "
                    "[thr=%.4f ail=%.4f ele=%.4f rud=%.4f] | lr=%.2e | %.1fs",
                    epoch, self.epochs, train_loss, val_loss,
                    *val_per_dim.tolist(), lr, epoch_time,
                )

                # Early stopping + best checkpoint
                if val_loss < self._best_val_loss:
                    self._best_val_loss = val_loss
                    self._patience_counter = 0
                    save_checkpoint(
                        self.model, self.optimizer, epoch, val_loss,
                        self._best_ckpt_path,
                        extra={"maneuver": self.maneuver,
                               "normalizer_path": str(
                                   self.output_dir / f"{self.maneuver}_norm.npz"
                               )},
                    )
                    # Save normalizer alongside checkpoint
                    self.normalizer.save(
                        self.output_dir / f"{self.maneuver}_norm.npz"
                    )
                else:
                    self._patience_counter += 1
                    if self._patience_counter >= self.patience:
                        logger.info(
                            "Early stopping at epoch %d (patience=%d).",
                            epoch, self.patience,
                        )
                        break

            self._metrics.close()
            logger.info(
                "Training complete. Best val_loss=%.4f → %s",
                self._best_val_loss, self._best_ckpt_path,
            )

        def _train_epoch(self) -> float:
            self.model.train()
            total_loss = 0.0
            n_batches = 0
            for states, actions in self.train_loader:
                states  = states.to(self.device)
                actions = actions.to(self.device)

                self.optimizer.zero_grad()
                pred, _ = self.model(states)
                loss, _ = self.criterion(pred, actions)
                loss.backward()

                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )

                self.optimizer.step()
                self.scheduler.step()

                total_loss += loss.item()
                n_batches  += 1

            return total_loss / max(1, n_batches)

        @torch.no_grad()
        def _val_epoch(self) -> tuple[float, "torch.Tensor"]:
            self.model.eval()
            total_loss = 0.0
            total_per_dim = torch.zeros(4, device=self.device)
            n_batches = 0
            for states, actions in self.val_loader:
                states  = states.to(self.device)
                actions = actions.to(self.device)
                pred, _ = self.model(states)
                loss, per_dim = self.criterion(pred, actions)
                total_loss    += loss.item()
                total_per_dim += per_dim
                n_batches     += 1
            return (total_loss / max(1, n_batches),
                    total_per_dim / max(1, n_batches))

    # -----------------------------------------------------------------------
    # CLI
    # -----------------------------------------------------------------------

    def _build_parser() -> argparse.ArgumentParser:
        p = argparse.ArgumentParser(
            description="Train behavior cloning model for a maneuver."
        )
        p.add_argument("--data", required=True,
                       help="Directory with labeled CSV files")
        p.add_argument("--maneuver", required=True,
                       help="Maneuver class to train (e.g. hover)")
        p.add_argument("--output", default="models/",
                       help="Output directory for checkpoints")
        p.add_argument("--arch", default="lstm_bc",
                       choices=["lstm_bc", "mlp_bc", "transformer_bc"])
        p.add_argument("--epochs", type=int, default=200)
        p.add_argument("--batch-size", type=int, default=256)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--hidden-dim", type=int, default=256)
        p.add_argument("--num-layers", type=int, default=4)
        p.add_argument("--seq-len", type=int, default=20)
        p.add_argument("--dropout", type=float, default=0.1)
        p.add_argument("--patience", type=int, default=20)
        p.add_argument("--device", default="cpu",
                       choices=["cpu", "cuda", "mps"])
        p.add_argument("--val-fraction", type=float, default=0.15)
        p.add_argument("--no-augment", action="store_true")
        p.add_argument("--num-workers", type=int, default=0)
        p.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])
        return p

    def main(argv: list[str] | None = None) -> None:
        args = _build_parser().parse_args(argv)
        logging.basicConfig(
            level=getattr(logging, args.log_level),
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
        trainer = Trainer(
            maneuver=args.maneuver,
            data_dir=args.data,
            output_dir=args.output,
            architecture=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            seq_len=args.seq_len,
            dropout=args.dropout,
            patience=args.patience,
            device=args.device,
            val_fraction=args.val_fraction,
            augment=not args.no_augment,
            num_workers=args.num_workers,
        )
        trainer.train()

    if __name__ == "__main__":
        main()

except ImportError as _e:
    logger.warning("PyTorch not installed. Trainer unavailable: %s", _e)
