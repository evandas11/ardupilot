"""
dataset.py
==========
PyTorch Dataset for behavior cloning from labeled flight CSV files.

Features:
  - Sequence-based (LSTM): returns (state_seq, action) pairs
  - Data augmentation: roll mirroring, Gaussian noise, time warping
  - Per-maneuver filtering
  - Normalization with running statistics
  - Handles multiple CSV files transparently
"""

from __future__ import annotations

import csv
import logging
import math
import random
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STATE_DIM = 15
ACTION_DIM = 4

STATE_COLS = [
    "roll_rad", "pitch_rad", "yaw_rad",
    "roll_rate_rads", "pitch_rate_rads", "yaw_rate_rads",
    "airspeed_ms", "altitude_m",
    "accel_x_ms2", "accel_y_ms2", "accel_z_ms2",
    "throttle_pct",
    "cmd_aileron",    # previous action (autoregressive)
    "cmd_elevator",
    "cmd_rudder",
]

ACTION_COLS = [
    "cmd_throttle",
    "cmd_aileron",
    "cmd_elevator",
    "cmd_rudder",
]

MANEUVER_CLASSES = {
    "hover": 0, "inverted_hover": 1, "torque_roll": 2,
    "tic_toc": 3, "waterfall": 4, "harrier": 5,
    "knife_edge_spin": 6, "rolling_harrier": 7,
    "transition": 8, "unknown": 9,
}


# ---------------------------------------------------------------------------
# Normalization statistics
# ---------------------------------------------------------------------------

class RunningNormalizer:
    """
    Computes and stores per-feature mean/std for z-score normalization.
    Can be saved/loaded alongside model checkpoints.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self.mean = np.zeros(dim, dtype=np.float32)
        self.std  = np.ones(dim, dtype=np.float32)
        self._fitted = False

    def fit(self, data: np.ndarray) -> "RunningNormalizer":
        """data: (N, dim)"""
        self.mean = data.mean(axis=0).astype(np.float32)
        self.std  = data.std(axis=0).astype(np.float32)
        self.std[self.std < 1e-6] = 1.0   # avoid division by zero
        self._fitted = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean

    def save(self, path: str | Path) -> None:
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: str | Path) -> "RunningNormalizer":
        data = np.load(path)
        obj = cls(len(data["mean"]))
        obj.mean = data["mean"]
        obj.std  = data["std"]
        obj._fitted = True
        return obj


# ---------------------------------------------------------------------------
# Raw data loading
# ---------------------------------------------------------------------------

def _load_csv(path: Path, maneuver_filter: Optional[str] = None,
              min_confidence: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a labeled CSV file.
    Returns (states, actions) as float32 arrays of shape (N, STATE_DIM) and (N, ACTION_DIM).
    """
    states_list: list[list[float]] = []
    actions_list: list[list[float]] = []

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("auto_label", row.get("maneuver_label", "unknown"))
            conf  = float(row.get("confidence", 1.0))

            if maneuver_filter and label != maneuver_filter:
                continue
            if conf < min_confidence:
                continue

            try:
                state  = [float(row[c]) for c in STATE_COLS]
                action = [float(row[c]) for c in ACTION_COLS]
            except (KeyError, ValueError) as e:
                logger.debug("Skipping row: %s", e)
                continue

            states_list.append(state)
            actions_list.append(action)

    if not states_list:
        return np.empty((0, STATE_DIM), dtype=np.float32), \
               np.empty((0, ACTION_DIM), dtype=np.float32)

    return (np.array(states_list, dtype=np.float32),
            np.array(actions_list, dtype=np.float32))


def load_dataset(
    data_dir: str | Path,
    maneuver_filter: Optional[str] = None,
    min_confidence: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load all labeled CSVs from data_dir.
    Returns concatenated (states, actions).
    """
    data_dir = Path(data_dir)
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    all_states, all_actions = [], []
    for f in csv_files:
        s, a = _load_csv(f, maneuver_filter, min_confidence)
        if len(s) > 0:
            all_states.append(s)
            all_actions.append(a)
            logger.info("Loaded %d rows from %s", len(s), f.name)

    if not all_states:
        raise ValueError(f"No data found for maneuver='{maneuver_filter}'")

    states  = np.concatenate(all_states, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    logger.info("Total dataset: %d timesteps, state_dim=%d, action_dim=%d",
                len(states), states.shape[1], actions.shape[1])
    return states, actions


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def augment_mirror_roll(states: np.ndarray,
                        actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Mirror roll axis: negate roll, roll_rate, aileron, rudder.
    Doubles the dataset size.
    """
    # State indices: roll_rad=0, roll_rate_rads=3, cmd_aileron=12, cmd_rudder=14
    s_mirror = states.copy()
    s_mirror[:, 0]  *= -1   # roll_rad
    s_mirror[:, 3]  *= -1   # roll_rate_rads
    s_mirror[:, 12] *= -1   # cmd_aileron (prev action)
    s_mirror[:, 14] *= -1   # cmd_rudder  (prev action)

    # Action indices: cmd_aileron=1, cmd_rudder=3
    a_mirror = actions.copy()
    a_mirror[:, 1] *= -1    # cmd_aileron
    a_mirror[:, 3] *= -1    # cmd_rudder

    return (np.concatenate([states, s_mirror], axis=0),
            np.concatenate([actions, a_mirror], axis=0))


def augment_noise(states: np.ndarray, std: float = 0.02) -> np.ndarray:
    """Add Gaussian noise to state inputs."""
    noise = np.random.normal(0, std, states.shape).astype(np.float32)
    return states + noise


def augment_time_warp(states: np.ndarray, actions: np.ndarray,
                      warp_range: float = 0.10
                      ) -> tuple[np.ndarray, np.ndarray]:
    """
    Random temporal stretching/compression by ±warp_range fraction.
    Implemented via linear interpolation on the time axis.
    """
    n = len(states)
    factor = 1.0 + random.uniform(-warp_range, warp_range)
    new_n = max(10, int(n * factor))
    old_idx = np.linspace(0, n - 1, new_n)
    new_states  = np.zeros((new_n, states.shape[1]),  dtype=np.float32)
    new_actions = np.zeros((new_n, actions.shape[1]), dtype=np.float32)
    for d in range(states.shape[1]):
        new_states[:, d]  = np.interp(old_idx, np.arange(n), states[:, d])
    for d in range(actions.shape[1]):
        new_actions[:, d] = np.interp(old_idx, np.arange(n), actions[:, d])
    return new_states, new_actions


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

try:
    import torch
    from torch.utils.data import Dataset

    class AeroDataset(Dataset):
        """
        Sequence dataset for behavior cloning.

        Each item: (state_sequence, target_action)
            state_sequence : (seq_len, STATE_DIM) float32 tensor
            target_action  : (ACTION_DIM,) float32 tensor — action at t=seq_len

        Args:
            states          : (N, STATE_DIM) array
            actions         : (N, ACTION_DIM) array
            seq_len         : LSTM lookback window
            normalizer      : RunningNormalizer for states (fitted externally)
            augment_noise_std : if > 0, add noise during __getitem__
            augment_dropout : fraction of state dims to randomly zero
        """

        def __init__(
            self,
            states: np.ndarray,
            actions: np.ndarray,
            seq_len: int = 20,
            normalizer: Optional[RunningNormalizer] = None,
            augment_noise_std: float = 0.0,
            augment_dropout: float = 0.0,
        ):
            assert len(states) == len(actions), "states/actions length mismatch"
            assert len(states) >= seq_len, \
                f"Dataset too small ({len(states)}) for seq_len={seq_len}"

            self.seq_len = seq_len
            self.normalizer = normalizer
            self.augment_noise_std = augment_noise_std
            self.augment_dropout = augment_dropout

            # Normalize states
            if normalizer is not None:
                states = normalizer.transform(states)

            self.states  = torch.from_numpy(states)
            self.actions = torch.from_numpy(actions)

        def __len__(self) -> int:
            return len(self.states) - self.seq_len

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            seq = self.states[idx : idx + self.seq_len].clone()   # (seq_len, S)
            act = self.actions[idx + self.seq_len].clone()         # (A,)

            # Augmentation (training only)
            if self.augment_noise_std > 0:
                seq = seq + torch.randn_like(seq) * self.augment_noise_std

            if self.augment_dropout > 0:
                mask = torch.rand(seq.shape[-1]) > self.augment_dropout
                seq = seq * mask.float()

            return seq, act

    class MultiManeuverDataset(Dataset):
        """
        Combined dataset across multiple maneuver classes.
        Returns (state_seq, action, maneuver_id) triples.
        """

        def __init__(self, datasets: dict[str, AeroDataset]):
            self._datasets = list(datasets.items())
            self._lengths  = [len(d) for _, d in self._datasets]
            self._cumlen   = []
            total = 0
            for l in self._lengths:
                total += l
                self._cumlen.append(total)
            self._total = total

        def __len__(self) -> int:
            return self._total

        def __getitem__(self, idx: int):
            for i, cum in enumerate(self._cumlen):
                if idx < cum:
                    local_idx = idx - (self._cumlen[i - 1] if i > 0 else 0)
                    name, ds = self._datasets[i]
                    seq, act = ds[local_idx]
                    mid = torch.tensor(
                        MANEUVER_CLASSES.get(name, 9), dtype=torch.long
                    )
                    return seq, act, mid
            raise IndexError(idx)

except ImportError:
    logger.warning("PyTorch not installed. AeroDataset unavailable.")
    AeroDataset = None  # type: ignore
    MultiManeuverDataset = None  # type: ignore


# ---------------------------------------------------------------------------
# Dataset builder helper
# ---------------------------------------------------------------------------

def build_datasets(
    data_dir: str | Path,
    maneuver: str,
    seq_len: int = 20,
    val_fraction: float = 0.15,
    augment: bool = True,
    noise_std: float = 0.02,
    dropout_state: float = 0.05,
    min_confidence: float = 0.50,
) -> tuple["AeroDataset", "AeroDataset", RunningNormalizer]:
    """
    Build train/val AeroDatasets for a single maneuver.

    Returns:
        train_ds, val_ds, normalizer
    """
    if AeroDataset is None:
        raise ImportError("PyTorch required for build_datasets()")

    states, actions = load_dataset(data_dir, maneuver, min_confidence)

    # Mirror augmentation (doubles data before split)
    if augment:
        states, actions = augment_mirror_roll(states, actions)

    # Train/val split (chronological — no shuffle to preserve temporal structure)
    n = len(states)
    val_n = max(seq_len + 1, int(n * val_fraction))
    train_n = n - val_n

    train_states  = states[:train_n]
    train_actions = actions[:train_n]
    val_states    = states[train_n:]
    val_actions   = actions[train_n:]

    # Fit normalizer on training data only
    normalizer = RunningNormalizer(STATE_DIM)
    normalizer.fit(train_states)

    train_ds = AeroDataset(
        train_states, train_actions,
        seq_len=seq_len,
        normalizer=normalizer,
        augment_noise_std=noise_std if augment else 0.0,
        augment_dropout=dropout_state if augment else 0.0,
    )
    val_ds = AeroDataset(
        val_states, val_actions,
        seq_len=seq_len,
        normalizer=normalizer,
        augment_noise_std=0.0,
        augment_dropout=0.0,
    )

    logger.info(
        "Dataset built: train=%d, val=%d, maneuver=%s",
        len(train_ds), len(val_ds), maneuver,
    )
    return train_ds, val_ds, normalizer
