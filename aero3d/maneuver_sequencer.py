"""
maneuver_sequencer.py
=====================
Composes multiple trained maneuver models into autonomous choreography.

The sequencer:
  1. Holds a list of (maneuver_name, duration_s) pairs
  2. Loads the corresponding trained model for each maneuver
  3. Transitions between models at the right time
  4. Handles LSTM hidden state reset between maneuvers
  5. Provides a unified infer() interface to companion_controller

This enables sequences like:
    hover(5s) → torque_roll(10s) → tic_toc(8s) → waterfall(6s) → hover(5s)

...that are more extreme than any human pilot can execute manually.

Usage::

    seq = ManeuverSequencer(models_dir="models/")
    seq.add("hover",       duration_s=5.0)
    seq.add("torque_roll", duration_s=10.0)
    seq.add("tic_toc",     duration_s=8.0)
    seq.add("waterfall",   duration_s=6.0)
    seq.add("hover",       duration_s=5.0)
    seq.load_all()
    seq.start()

    # In 100Hz loop:
    action = seq.infer(state_vector)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sequence step
# ---------------------------------------------------------------------------

@dataclass
class SequenceStep:
    maneuver: str
    duration_s: float
    engine: Optional[object] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Transition handler
# ---------------------------------------------------------------------------

class TransitionHandler:
    """
    Smooth transition between two maneuver models.

    During transition_duration_s, linearly interpolates between
    the outgoing model's last output and the incoming model's first output.
    """

    def __init__(self, transition_duration_s: float = 1.0):
        self.duration = transition_duration_s
        self._active = False
        self._t_start: float = 0.0
        self._from_action: list[float] = [0.0, 0.0, 0.0, 0.0]

    def begin(self, from_action: list[float]) -> None:
        self._active = True
        self._t_start = time.monotonic()
        self._from_action = from_action
        logger.debug("Transition started.")

    def blend(self, to_action: list[float]) -> tuple[list[float], bool]:
        """
        Returns (blended_action, transition_complete).
        """
        if not self._active:
            return to_action, True

        elapsed = time.monotonic() - self._t_start
        alpha = min(1.0, elapsed / self.duration)

        blended = [
            self._from_action[i] * (1 - alpha) + to_action[i] * alpha
            for i in range(4)
        ]

        if alpha >= 1.0:
            self._active = False
            return blended, True

        return blended, False

    @property
    def is_active(self) -> bool:
        return self._active


# ---------------------------------------------------------------------------
# Sequencer
# ---------------------------------------------------------------------------

class ManeuverSequencer:
    """
    Composes multiple trained maneuver models into a choreography sequence.
    """

    def __init__(
        self,
        models_dir: str | Path,
        device: str = "cpu",
        seq_len: int = 20,
        smoothing_alpha: float = 0.3,
        transition_duration_s: float = 1.0,
        loop: bool = False,
    ):
        self.models_dir = Path(models_dir)
        self.device = device
        self.seq_len = seq_len
        self.smoothing_alpha = smoothing_alpha
        self.loop = loop

        self._steps: list[SequenceStep] = []
        self._current_idx: int = 0
        self._step_start_t: float = 0.0
        self._started = False
        self._transition = TransitionHandler(transition_duration_s)
        self._last_action: list[float] = [0.0, 0.0, 0.0, 0.0]

    def add(self, maneuver: str, duration_s: float) -> "ManeuverSequencer":
        """Add a maneuver step to the sequence."""
        self._steps.append(SequenceStep(maneuver=maneuver, duration_s=duration_s))
        return self

    def load_all(self) -> None:
        """Load inference engines for all steps."""
        from .inference_engine import InferenceEngine

        loaded_engines: dict[str, object] = {}

        for step in self._steps:
            if step.maneuver in loaded_engines:
                step.engine = loaded_engines[step.maneuver]
                continue

            model_path = self.models_dir / f"{step.maneuver}_best.pt"
            norm_path  = self.models_dir / f"{step.maneuver}_norm.npz"

            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model not found: {model_path}\n"
                    f"Train it first: python -m aero3d.trainer "
                    f"--maneuver {step.maneuver}"
                )
            if not norm_path.exists():
                raise FileNotFoundError(f"Normalizer not found: {norm_path}")

            engine = InferenceEngine(
                model_path=str(model_path),
                normalizer_path=str(norm_path),
                device=self.device,
                seq_len=self.seq_len,
                smoothing_alpha=self.smoothing_alpha,
            )
            engine.start()
            step.engine = engine
            loaded_engines[step.maneuver] = engine
            logger.info("Loaded engine for maneuver: %s", step.maneuver)

    def start(self) -> None:
        """Begin sequence execution."""
        if not self._steps:
            raise ValueError("No steps in sequence. Call add() first.")
        self._current_idx = 0
        self._step_start_t = time.monotonic()
        self._started = True
        logger.info(
            "Sequencer started: %d steps, loop=%s",
            len(self._steps), self.loop,
        )
        self._log_current_step()

    def infer(self, state_vector: list[float]) -> list[float]:
        """
        Get action for current state. Handles step transitions automatically.

        Returns:
            [throttle, aileron, elevator, rudder] in normalized units
        """
        if not self._started:
            return [0.0, 0.0, 0.0, 0.0]

        # Check if current step has elapsed
        elapsed = time.monotonic() - self._step_start_t
        current_step = self._steps[self._current_idx]

        if elapsed >= current_step.duration_s:
            self._advance_step()
            current_step = self._steps[self._current_idx]

        # Run inference on current engine
        engine = current_step.engine
        if engine is None:
            return [0.0, 0.0, 0.0, 0.0]

        action_obj = engine.infer(state_vector)
        raw_action = action_obj.to_list()

        # Apply transition blending
        blended, done = self._transition.blend(raw_action)
        self._last_action = blended
        return blended

    def _advance_step(self) -> None:
        """Move to next step in sequence."""
        prev_step = self._steps[self._current_idx]

        # Begin transition from last action
        self._transition.begin(self._last_action)

        # Reset hidden state of outgoing engine
        if prev_step.engine:
            prev_step.engine.reset_hidden()

        # Advance index
        next_idx = self._current_idx + 1
        if next_idx >= len(self._steps):
            if self.loop:
                next_idx = 0
                logger.info("Sequence looping.")
            else:
                logger.info("Sequence complete.")
                self._started = False
                return

        self._current_idx = next_idx
        self._step_start_t = time.monotonic()
        self._log_current_step()

    def _log_current_step(self) -> None:
        step = self._steps[self._current_idx]
        logger.info(
            "Sequencer: step %d/%d → maneuver=%s duration=%.1fs",
            self._current_idx + 1, len(self._steps),
            step.maneuver, step.duration_s,
        )

    def stop(self) -> None:
        """Stop all engines."""
        seen = set()
        for step in self._steps:
            if step.engine and id(step.engine) not in seen:
                step.engine.stop()
                seen.add(id(step.engine))
        self._started = False

    @property
    def current_maneuver(self) -> str:
        if not self._steps or not self._started:
            return "idle"
        return self._steps[self._current_idx].maneuver

    @property
    def step_elapsed_s(self) -> float:
        return time.monotonic() - self._step_start_t

    @property
    def step_remaining_s(self) -> float:
        if not self._steps:
            return 0.0
        return max(0.0, self._steps[self._current_idx].duration_s - self.step_elapsed_s)

    @property
    def is_complete(self) -> bool:
        return not self._started and not self.loop

    def status(self) -> dict:
        return {
            "current_maneuver": self.current_maneuver,
            "step_idx": self._current_idx,
            "total_steps": len(self._steps),
            "step_elapsed_s": self.step_elapsed_s,
            "step_remaining_s": self.step_remaining_s,
            "in_transition": self._transition.is_active,
            "is_complete": self.is_complete,
        }
