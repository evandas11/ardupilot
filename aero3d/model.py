"""
model.py
========
Neural network architectures for behavior cloning.

Three architectures available:
  - LSTMBehaviorCloner   : LSTM encoder + MLP head (default, best for temporal)
  - MLPBehaviorCloner    : Flat MLP on concatenated sequence (fast, baseline)
  - TransformerBC        : Causal transformer (highest capacity, needs more data)

All models:
  - Input  : (batch, seq_len, STATE_DIM)
  - Output : (batch, ACTION_DIM) — raw logits/values in [-1, 1] via tanh
             throttle output is in [0, 1] via sigmoid

Action output layout:
  [0] throttle  → sigmoid → [0, 1]
  [1] aileron   → tanh    → [-1, 1]
  [2] elevator  → tanh    → [-1, 1]
  [3] rudder    → tanh    → [-1, 1]
"""

from __future__ import annotations

import math
import logging
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    # -----------------------------------------------------------------------
    # Shared output head
    # -----------------------------------------------------------------------

    class ActionHead(nn.Module):
        """
        Maps hidden features → 4 action outputs with correct activations.
        throttle: sigmoid [0,1], others: tanh [-1,1]
        """

        def __init__(self, in_dim: int, action_dim: int = 4,
                     hidden_dim: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, action_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raw = self.net(x)                          # (B, 4)
            throttle = torch.sigmoid(raw[:, :1])       # [0, 1]
            controls = torch.tanh(raw[:, 1:])          # [-1, 1]
            return torch.cat([throttle, controls], dim=1)

    # -----------------------------------------------------------------------
    # LSTM Behavior Cloner (primary architecture)
    # -----------------------------------------------------------------------

    class LSTMBehaviorCloner(nn.Module):
        """
        LSTM-based behavior cloning model.

        Architecture:
            Input projection → Stacked LSTM → LayerNorm → ActionHead

        The LSTM captures temporal dependencies critical for:
          - Torque roll (continuous rotation state)
          - Tic-toc (alternating pitch momentum)
          - Waterfall (pitch rate history)
        """

        def __init__(
            self,
            state_dim: int = 15,
            action_dim: int = 4,
            hidden_dim: int = 256,
            num_layers: int = 4,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.state_dim  = state_dim
            self.action_dim = action_dim
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers

            # Input projection
            self.input_proj = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )

            # Stacked LSTM
            self.lstm = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )

            self.norm = nn.LayerNorm(hidden_dim)
            self.head = ActionHead(hidden_dim, action_dim, hidden_dim // 2)

            self._init_weights()

        def _init_weights(self) -> None:
            for name, p in self.lstm.named_parameters():
                if "weight_ih" in name:
                    nn.init.xavier_uniform_(p)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(p)
                elif "bias" in name:
                    nn.init.zeros_(p)
                    # Forget gate bias = 1 (helps with long sequences)
                    n = p.size(0)
                    p.data[n // 4 : n // 2].fill_(1.0)

        def forward(
            self,
            x: torch.Tensor,
            hidden: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            """
            Args:
                x      : (batch, seq_len, state_dim)
                hidden : optional LSTM hidden state for streaming inference

            Returns:
                actions : (batch, action_dim)
                hidden  : updated LSTM hidden state
            """
            proj = self.input_proj(x)                  # (B, T, H)
            lstm_out, hidden = self.lstm(proj, hidden)  # (B, T, H)
            last = self.norm(lstm_out[:, -1, :])        # (B, H) — last timestep
            actions = self.head(last)                   # (B, A)
            return actions, hidden

        def init_hidden(self, batch_size: int,
                        device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
            """Initialize zero hidden state."""
            h = torch.zeros(self.num_layers, batch_size,
                            self.hidden_dim, device=device)
            c = torch.zeros(self.num_layers, batch_size,
                            self.hidden_dim, device=device)
            return h, c

    # -----------------------------------------------------------------------
    # MLP Behavior Cloner (fast baseline)
    # -----------------------------------------------------------------------

    class MLPBehaviorCloner(nn.Module):
        """
        Flat MLP: concatenates entire sequence → action.
        Faster than LSTM but ignores temporal ordering.
        Good baseline and for maneuvers with short memory requirements.
        """

        def __init__(
            self,
            state_dim: int = 15,
            action_dim: int = 4,
            seq_len: int = 20,
            hidden_dim: int = 256,
            num_layers: int = 4,
            dropout: float = 0.1,
        ):
            super().__init__()
            in_dim = state_dim * seq_len
            layers: list[nn.Module] = [
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            ]
            for _ in range(num_layers - 1):
                layers += [
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            self.backbone = nn.Sequential(*layers)
            self.head = ActionHead(hidden_dim, action_dim, hidden_dim // 2)

        def forward(self, x: torch.Tensor, hidden=None):
            B, T, S = x.shape
            flat = x.reshape(B, T * S)
            feat = self.backbone(flat)
            return self.head(feat), None

    # -----------------------------------------------------------------------
    # Transformer Behavior Cloner (high capacity)
    # -----------------------------------------------------------------------

    class TransformerBC(nn.Module):
        """
        Causal transformer for behavior cloning.
        Uses causal masking so each position only attends to past.
        Higher capacity than LSTM — needs ≥500K timesteps to shine.
        """

        def __init__(
            self,
            state_dim: int = 15,
            action_dim: int = 4,
            seq_len: int = 20,
            hidden_dim: int = 256,
            num_layers: int = 4,
            num_heads: int = 8,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.seq_len = seq_len

            self.input_proj = nn.Linear(state_dim, hidden_dim)
            self.pos_embed  = nn.Embedding(seq_len, hidden_dim)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,   # Pre-LN for stability
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers
            )
            self.head = ActionHead(hidden_dim, action_dim, hidden_dim // 2)

            # Causal mask (upper triangular)
            self.register_buffer(
                "causal_mask",
                torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
            )

        def forward(self, x: torch.Tensor, hidden=None):
            B, T, _ = x.shape
            pos = torch.arange(T, device=x.device)
            h = self.input_proj(x) + self.pos_embed(pos)
            mask = self.causal_mask[:T, :T]
            out = self.transformer(h, mask=mask)
            return self.head(out[:, -1, :]), None

    # -----------------------------------------------------------------------
    # Factory
    # -----------------------------------------------------------------------

    def build_model(
        architecture: str = "lstm_bc",
        state_dim: int = 15,
        action_dim: int = 4,
        hidden_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.1,
        seq_len: int = 20,
    ) -> nn.Module:
        """Build a model by architecture name."""
        arch = architecture.lower()
        if arch == "lstm_bc":
            return LSTMBehaviorCloner(
                state_dim=state_dim, action_dim=action_dim,
                hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
            )
        elif arch == "mlp_bc":
            return MLPBehaviorCloner(
                state_dim=state_dim, action_dim=action_dim, seq_len=seq_len,
                hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
            )
        elif arch == "transformer_bc":
            return TransformerBC(
                state_dim=state_dim, action_dim=action_dim, seq_len=seq_len,
                hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

    def count_parameters(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    # -----------------------------------------------------------------------
    # Checkpoint I/O
    # -----------------------------------------------------------------------

    def save_checkpoint(
        model: nn.Module,
        optimizer,
        epoch: int,
        val_loss: float,
        path: str,
        extra: Optional[dict] = None,
    ) -> None:
        payload = {
            "epoch": epoch,
            "val_loss": val_loss,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "model_class": model.__class__.__name__,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)
        logger.info("Checkpoint saved: %s (epoch=%d, val_loss=%.4f)",
                    path, epoch, val_loss)

    def load_checkpoint(path: str, model: nn.Module,
                        optimizer=None, device: str = "cpu") -> dict:
        ckpt = torch.load(path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if optimizer and "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        logger.info("Checkpoint loaded: %s (epoch=%d, val_loss=%.4f)",
                    path, ckpt.get("epoch", -1), ckpt.get("val_loss", float("inf")))
        return ckpt

except ImportError:
    logger.warning("PyTorch not installed. Model classes unavailable.")
    LSTMBehaviorCloner = None  # type: ignore
    MLPBehaviorCloner  = None  # type: ignore
    TransformerBC      = None  # type: ignore
    build_model        = None  # type: ignore
