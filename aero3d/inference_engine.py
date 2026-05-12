"""
inference_engine.py
===================
100Hz non-blocking inference engine for trained behavior cloning models.

Design goals:
  - Inference must complete within 15ms (watchdog threshold)
  - Maintains LSTM hidden state across cycles (streaming)
  - Exponential smoothing on outputs to reduce jitter
  - Thread-safe: inference runs in dedicated thread, outputs via queue
  - Graceful degradation: returns last valid output if inference is slow

Usage::

    engine = InferenceEngine(
        model_path="models/hover_best.pt",
        normalizer_path="models/hover_norm.npz",
        device="cpu",
    )
    engine.start()

    # In 100Hz loop:
    action = engine.infer(state_vector)   # non-blocking, <1ms
    # action: [throttle, aileron, elevator, rudder]

    engine.stop()
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Action output
# ---------------------------------------------------------------------------

@dataclass
class ActionOutput:
    """Decoded action from model inference."""
    throttle: float  # [0, 1]
    aileron:  float  # [-1, 1]
    elevator: float  # [-1, 1]
    rudder:   float  # [-1, 1]
    latency_ms: float = 0.0
    is_valid: bool = True

    @classmethod
    def neutral(cls) -> "ActionOutput":
        return cls(throttle=0.0, aileron=0.0, elevator=0.0, rudder=0.0,
                   is_valid=False)

    def to_list(self) -> list[float]:
        return [self.throttle, self.aileron, self.elevator, self.rudder]

    def to_rc_pct(self) -> dict[str, float]:
        """Return as percentage values for MAVLink RC override."""
        return {
            "throttle": self.throttle * 100.0,
            "aileron":  self.aileron  * 100.0,
            "elevator": self.elevator * 100.0,
            "rudder":   self.rudder   * 100.0,
        }


# ---------------------------------------------------------------------------
# Inference engine
# ---------------------------------------------------------------------------

try:
    import torch

    from .dataset import RunningNormalizer
    from .model import load_checkpoint, LSTMBehaviorCloner, build_model

    class InferenceEngine:
        """
        Streaming inference engine for behavior cloning models.

        Maintains a rolling state buffer of length seq_len.
        On each call to infer(), appends new state and runs forward pass.
        LSTM hidden state is preserved across calls for temporal continuity.

        Thread model:
            - Main thread calls infer() → puts state in queue
            - Inference thread reads queue → runs model → puts result in output queue
            - Main thread reads output queue (non-blocking, returns last valid)
        """

        WATCHDOG_MS = 15.0

        def __init__(
            self,
            model_path: str,
            normalizer_path: str,
            device: str = "cpu",
            seq_len: int = 20,
            smoothing_alpha: float = 0.3,
            max_latency_ms: float = 15.0,
        ):
            self.device = torch.device(device)
            self.seq_len = seq_len
            self.smoothing_alpha = smoothing_alpha
            self.max_latency_ms = max_latency_ms

            # Load normalizer
            self.normalizer = RunningNormalizer.load(normalizer_path)

            # Load model
            logger.info("Loading model from %s", model_path)
            ckpt = torch.load(model_path, map_location=device)
            model_class = ckpt.get("model_class", "LSTMBehaviorCloner")

            # Reconstruct model from checkpoint metadata
            self.model = self._reconstruct_model(ckpt, model_class)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            self.model.to(self.device)

            # Optimize for inference
            if device == "cpu":
                try:
                    self.model = torch.jit.script(self.model)
                    logger.info("Model compiled with TorchScript.")
                except Exception as e:
                    logger.debug("TorchScript failed (ok): %s", e)

            # State buffer (rolling window)
            self._state_buffer: deque[list[float]] = deque(maxlen=seq_len)
            self._buffer_lock = threading.Lock()

            # LSTM hidden state
            self._hidden: Optional[tuple[torch.Tensor, torch.Tensor]] = None

            # Threading
            self._input_queue:  queue.Queue = queue.Queue(maxsize=2)
            self._output_queue: queue.Queue = queue.Queue(maxsize=2)
            self._thread: Optional[threading.Thread] = None
            self._running = False

            # Smoothing state
            self._last_action = ActionOutput.neutral()

            # Warm up
            self._warmup()

        def _reconstruct_model(self, ckpt: dict, class_name: str):
            """Reconstruct model architecture from checkpoint."""
            # Try to get config from checkpoint
            cfg = ckpt.get("config", {})
            return build_model(
                architecture=cfg.get("architecture", "lstm_bc"),
                state_dim=cfg.get("state_dim", 15),
                action_dim=cfg.get("action_dim", 4),
                hidden_dim=cfg.get("hidden_dim", 256),
                num_layers=cfg.get("num_layers", 4),
                dropout=0.0,   # no dropout at inference
                seq_len=cfg.get("seq_len", self.seq_len),
            )

        def _warmup(self) -> None:
            """Run a few dummy inferences to warm up JIT/CUDA."""
            dummy = np.zeros(15, dtype=np.float32)
            for _ in range(5):
                self._state_buffer.append(dummy.tolist())
            if len(self._state_buffer) == self.seq_len:
                self._run_inference_sync(list(self._state_buffer))
            self._state_buffer.clear()
            self._hidden = None
            logger.info("Inference engine warmed up.")

        # ------------------------------------------------------------------
        # Public API
        # ------------------------------------------------------------------

        def start(self) -> None:
            """Start background inference thread."""
            self._running = True
            self._thread = threading.Thread(
                target=self._inference_loop, daemon=True, name="aero3d-inference"
            )
            self._thread.start()
            logger.info("Inference engine started (device=%s).", self.device)

        def stop(self) -> None:
            """Stop background inference thread."""
            self._running = False
            if self._thread:
                self._thread.join(timeout=1.0)
            logger.info("Inference engine stopped.")

        def infer(self, state_vector: list[float]) -> ActionOutput:
            """
            Non-blocking inference call.

            Appends state to buffer. If buffer is full, submits to inference
            thread and returns latest available result.

            Args:
                state_vector : 15-element state list

            Returns:
                ActionOutput (may be last valid if inference is in progress)
            """
            with self._buffer_lock:
                self._state_buffer.append(state_vector)
                if len(self._state_buffer) < self.seq_len:
                    return ActionOutput.neutral()
                buf_snapshot = list(self._state_buffer)

            # Submit to inference thread (drop if queue full — prefer freshness)
            try:
                self._input_queue.put_nowait(buf_snapshot)
            except queue.Full:
                pass

            # Read latest result (non-blocking)
            try:
                result = self._output_queue.get_nowait()
                self._last_action = self._smooth(result)
            except queue.Empty:
                pass

            return self._last_action

        def infer_sync(self, state_vector: list[float]) -> ActionOutput:
            """
            Synchronous inference (blocking). Use for testing only.
            Not suitable for 100Hz loop.
            """
            with self._buffer_lock:
                self._state_buffer.append(state_vector)
                if len(self._state_buffer) < self.seq_len:
                    return ActionOutput.neutral()
                buf = list(self._state_buffer)
            result = self._run_inference_sync(buf)
            self._last_action = self._smooth(result)
            return self._last_action

        def reset_hidden(self) -> None:
            """Reset LSTM hidden state (call between maneuvers)."""
            self._hidden = None
            self._state_buffer.clear()
            self._last_action = ActionOutput.neutral()
            logger.debug("Inference hidden state reset.")

        # ------------------------------------------------------------------
        # Internal
        # ------------------------------------------------------------------

        def _inference_loop(self) -> None:
            """Background thread: consume state buffers, produce actions."""
            while self._running:
                try:
                    buf = self._input_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                result = self._run_inference_sync(buf)

                try:
                    self._output_queue.put_nowait(result)
                except queue.Full:
                    # Drain old result and put new one
                    try:
                        self._output_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self._output_queue.put_nowait(result)
                    except queue.Full:
                        pass

        @torch.no_grad()
        def _run_inference_sync(self, state_buffer: list[list[float]]) -> ActionOutput:
            """Run one forward pass. Returns ActionOutput."""
            t0 = time.perf_counter()

            # Normalize
            arr = np.array(state_buffer, dtype=np.float32)   # (seq_len, 15)
            arr = self.normalizer.transform(arr)

            # To tensor
            x = torch.from_numpy(arr).unsqueeze(0).to(self.device)  # (1, T, 15)

            # Forward
            try:
                out, self._hidden = self.model(x, self._hidden)
            except Exception as e:
                logger.warning("Inference error: %s", e)
                return ActionOutput.neutral()

            # Decode
            out_np = out.squeeze(0).cpu().numpy()   # (4,)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            if latency_ms > self.max_latency_ms:
                logger.warning("Inference latency %.1fms > %.1fms threshold",
                               latency_ms, self.max_latency_ms)

            return ActionOutput(
                throttle=float(np.clip(out_np[0], 0.0, 1.0)),
                aileron= float(np.clip(out_np[1], -1.0, 1.0)),
                elevator=float(np.clip(out_np[2], -1.0, 1.0)),
                rudder=  float(np.clip(out_np[3], -1.0, 1.0)),
                latency_ms=latency_ms,
                is_valid=True,
            )

        def _smooth(self, new: ActionOutput) -> ActionOutput:
            """Exponential smoothing to reduce output jitter."""
            if not self._last_action.is_valid:
                return new
            a = self.smoothing_alpha
            return ActionOutput(
                throttle=a * new.throttle + (1 - a) * self._last_action.throttle,
                aileron= a * new.aileron  + (1 - a) * self._last_action.aileron,
                elevator=a * new.elevator + (1 - a) * self._last_action.elevator,
                rudder=  a * new.rudder   + (1 - a) * self._last_action.rudder,
                latency_ms=new.latency_ms,
                is_valid=True,
            )

        # ------------------------------------------------------------------
        # Diagnostics
        # ------------------------------------------------------------------

        @property
        def buffer_fill(self) -> int:
            return len(self._state_buffer)

        @property
        def is_ready(self) -> bool:
            return len(self._state_buffer) >= self.seq_len

except ImportError:
    logger.warning("PyTorch not installed. InferenceEngine unavailable.")

    class InferenceEngine:  # type: ignore
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch required for InferenceEngine")
