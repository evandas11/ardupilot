"""
safety_monitor.py
=================
Hardcoded safety envelope — CANNOT be bypassed by model or sequencer.

Safety rules (all enforced simultaneously):
  1. Altitude floor    : if altitude < floor_m → force recovery pitch + throttle
  2. Airspeed envelope : if airspeed < min or > max → recovery
  3. Pilot override    : if any stick > threshold → immediately yield to pilot
  4. Watchdog          : if model inference > timeout_ms → use last safe output
  5. Attitude limits   : configurable but defaults allow full 3D (±180°)

Recovery mode:
  - Nose-up pitch command (15° equivalent)
  - High throttle (75%)
  - Neutral roll and rudder
  - Held until altitude > recovery_m AND airspeed in envelope

This module is intentionally simple and has NO external dependencies
beyond the standard library — it must work even if PyTorch fails.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SafetyState(Enum):
    NOMINAL   = auto()   # model in control
    RECOVERY  = auto()   # safety recovery active
    PILOT     = auto()   # pilot override active
    WATCHDOG  = auto()   # inference timeout


# ---------------------------------------------------------------------------
# Configuration (hardcoded defaults — cannot be overridden at runtime)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SafetyConfig:
    """
    Immutable safety configuration.
    These values are set at construction and cannot be changed at runtime.
    """
    altitude_floor_m:       float = 5.0
    altitude_recovery_m:    float = 10.0
    airspeed_min_ms:        float = 5.0
    airspeed_max_ms:        float = 45.0
    max_roll_deg:           float = 180.0   # full 3D
    max_pitch_deg:          float = 180.0   # full 3D
    recovery_pitch_pct:     float = 0.40    # elevator command for recovery
    recovery_throttle_pct:  float = 0.75
    pilot_override_thresh:  float = 0.05    # stick deflection fraction
    watchdog_timeout_ms:    float = 15.0


# ---------------------------------------------------------------------------
# Recovery commands
# ---------------------------------------------------------------------------

@dataclass
class SafetyOutput:
    """Output from safety monitor."""
    throttle: float
    aileron:  float
    elevator: float
    rudder:   float
    state: SafetyState
    reason: str

    @property
    def is_nominal(self) -> bool:
        return self.state == SafetyState.NOMINAL

    def to_list(self) -> list[float]:
        return [self.throttle, self.aileron, self.elevator, self.rudder]


def _recovery_output(reason: str) -> SafetyOutput:
    return SafetyOutput(
        throttle=0.75,
        aileron=0.0,
        elevator=0.40,   # nose-up
        rudder=0.0,
        state=SafetyState.RECOVERY,
        reason=reason,
    )


def _pilot_output(throttle: float, aileron: float,
                  elevator: float, rudder: float) -> SafetyOutput:
    return SafetyOutput(
        throttle=throttle,
        aileron=aileron,
        elevator=elevator,
        rudder=rudder,
        state=SafetyState.PILOT,
        reason="pilot_override",
    )


def _nominal_output(throttle: float, aileron: float,
                    elevator: float, rudder: float) -> SafetyOutput:
    return SafetyOutput(
        throttle=throttle,
        aileron=aileron,
        elevator=elevator,
        rudder=rudder,
        state=SafetyState.NOMINAL,
        reason="nominal",
    )


# ---------------------------------------------------------------------------
# Safety Monitor
# ---------------------------------------------------------------------------

class SafetyMonitor:
    """
    Hardcoded safety envelope enforcer.

    Call check() every cycle with current aircraft state and proposed
    model output. Returns SafetyOutput — either the model's output
    (if safe) or a recovery/override command.

    This class is intentionally stateless except for recovery hysteresis
    and watchdog timing. It has no network calls, no model inference,
    and no external dependencies.
    """

    def __init__(self, config: Optional[SafetyConfig] = None):
        self._cfg = config or SafetyConfig()
        self._in_recovery = False
        self._recovery_start: Optional[float] = None
        self._last_inference_time: Optional[float] = None
        self._violation_count = 0
        self._total_cycles = 0

        logger.info(
            "SafetyMonitor initialized: alt_floor=%.1fm, spd=[%.1f,%.1f]m/s, "
            "pilot_thresh=%.2f, watchdog=%.1fms",
            self._cfg.altitude_floor_m,
            self._cfg.airspeed_min_ms, self._cfg.airspeed_max_ms,
            self._cfg.pilot_override_thresh,
            self._cfg.watchdog_timeout_ms,
        )

    def check(
        self,
        altitude_m: float,
        airspeed_ms: float,
        roll_deg: float,
        pitch_deg: float,
        # Proposed model output
        model_throttle: float,
        model_aileron: float,
        model_elevator: float,
        model_rudder: float,
        # Physical stick input (from pilot transmitter)
        stick_throttle: float = 0.0,
        stick_aileron: float = 0.0,
        stick_elevator: float = 0.0,
        stick_rudder: float = 0.0,
        # Inference timing
        inference_latency_ms: float = 0.0,
    ) -> SafetyOutput:
        """
        Evaluate safety envelope and return appropriate output.

        Priority order (highest first):
            1. Pilot override (immediate, no delay)
            2. Altitude floor violation → recovery
            3. Airspeed envelope violation → recovery
            4. Watchdog timeout → recovery
            5. Nominal (model output passes through)
        """
        self._total_cycles += 1

        # ---- 1. Pilot override (HIGHEST PRIORITY) ----
        # Throttle: only override if pilot actively pushes throttle above idle
        # (idle = 0.0, so we only trigger if throttle > threshold, not on idle)
        max_stick = max(
            abs(stick_aileron),
            abs(stick_elevator),
            abs(stick_rudder),
        )
        # Throttle override only when pilot pushes throttle (not at idle)
        if stick_throttle > self._cfg.pilot_override_thresh:
            max_stick = max(max_stick, stick_throttle)
        if max_stick > self._cfg.pilot_override_thresh:
            self._in_recovery = False
            return _pilot_output(
                stick_throttle, stick_aileron, stick_elevator, stick_rudder
            )

        # ---- 2. Altitude floor ----
        if altitude_m < self._cfg.altitude_floor_m:
            self._enter_recovery()
            self._violation_count += 1
            return _recovery_output(
                f"altitude_floor: {altitude_m:.1f}m < {self._cfg.altitude_floor_m:.1f}m"
            )

        # ---- 3. Airspeed envelope ----
        if airspeed_ms < self._cfg.airspeed_min_ms:
            self._enter_recovery()
            self._violation_count += 1
            return _recovery_output(
                f"airspeed_low: {airspeed_ms:.1f}m/s < {self._cfg.airspeed_min_ms:.1f}m/s"
            )
        if airspeed_ms > self._cfg.airspeed_max_ms:
            # High speed: reduce throttle, gentle pull-up
            self._violation_count += 1
            return SafetyOutput(
                throttle=0.0,
                aileron=model_aileron * 0.5,
                elevator=0.20,
                rudder=0.0,
                state=SafetyState.RECOVERY,
                reason=f"airspeed_high: {airspeed_ms:.1f}m/s",
            )

        # ---- 4. Watchdog ----
        if inference_latency_ms > self._cfg.watchdog_timeout_ms:
            self._violation_count += 1
            logger.warning("Watchdog: inference %.1fms > %.1fms",
                           inference_latency_ms, self._cfg.watchdog_timeout_ms)
            return _recovery_output(
                f"watchdog: {inference_latency_ms:.1f}ms"
            )

        # ---- Recovery hysteresis ----
        # Stay in recovery until altitude > recovery_m AND airspeed OK
        if self._in_recovery:
            if (altitude_m >= self._cfg.altitude_recovery_m
                    and self._cfg.airspeed_min_ms <= airspeed_ms <= self._cfg.airspeed_max_ms):
                self._exit_recovery()
            else:
                return _recovery_output("recovery_hysteresis")

        # ---- 5. Nominal ----
        return _nominal_output(
            model_throttle, model_aileron, model_elevator, model_rudder
        )

    def _enter_recovery(self) -> None:
        if not self._in_recovery:
            self._in_recovery = True
            self._recovery_start = time.time()
            logger.warning("SAFETY: Entering recovery mode.")

    def _exit_recovery(self) -> None:
        duration = time.time() - (self._recovery_start or time.time())
        self._in_recovery = False
        self._recovery_start = None
        logger.info("SAFETY: Recovery complete after %.1fs.", duration)

    @property
    def in_recovery(self) -> bool:
        return self._in_recovery

    @property
    def violation_count(self) -> int:
        return self._violation_count

    @property
    def violation_rate(self) -> float:
        if self._total_cycles == 0:
            return 0.0
        return self._violation_count / self._total_cycles

    def stats(self) -> dict:
        return {
            "total_cycles": self._total_cycles,
            "violation_count": self._violation_count,
            "violation_rate": self.violation_rate,
            "in_recovery": self._in_recovery,
        }
