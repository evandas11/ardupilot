"""
companion_controller.py
=======================
MAVLink bridge for companion computer deployment.

Runs on Raspberry Pi / Jetson Nano alongside Pixhawk running ArduPlane.

Architecture:
    ┌─────────────────────────────────────────────────────────┐
    │  companion_controller.py                                │
    │                                                         │
    │  MAVLink reader thread                                  │
    │    ← ATTITUDE msg  → roll, pitch, yaw, rates           │
    │    ← VFR_HUD msg   → airspeed, altitude, throttle      │
    │    ← RC_CHANNELS   → pilot stick (override detection)  │
    │                                                         │
    │  Main loop @ 50Hz                                       │
    │    → build state vector from latest telemetry           │
    │    → InferenceEngine.infer(state)                       │
    │    → SafetyMonitor.check(state, model_output, stick)    │
    │    → MAVLink RC_CHANNELS_OVERRIDE → Pixhawk             │
    │                                                         │
    │  Heartbeat thread @ 1Hz                                 │
    └─────────────────────────────────────────────────────────┘

CLI usage::

    python -m aero3d.companion_controller \\
        --model models/hover_best.pt \\
        --normalizer models/hover_norm.npz \\
        --connect udp:127.0.0.1:14550 \\
        --maneuver hover \\
        --device cpu
"""

from __future__ import annotations

import argparse
import logging
import math
import signal
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Telemetry state (shared between MAVLink reader and main loop)
# ---------------------------------------------------------------------------

@dataclass
class TelemetryState:
    """Latest aircraft state from MAVLink telemetry."""
    # ATTITUDE message
    roll_rad:       float = 0.0
    pitch_rad:      float = 0.0
    yaw_rad:        float = 0.0
    roll_rate_rads: float = 0.0
    pitch_rate_rads:float = 0.0
    yaw_rate_rads:  float = 0.0

    # VFR_HUD message
    airspeed_ms:    float = 0.0
    altitude_m:     float = 0.0
    throttle_pct:   float = 0.0   # [0, 100] from ArduPlane

    # RC_CHANNELS (pilot stick)
    rc_throttle:    float = 0.0   # [0, 1]
    rc_aileron:     float = 0.0   # [-1, 1]
    rc_elevator:    float = 0.0   # [-1, 1]
    rc_rudder:      float = 0.0   # [-1, 1]

    # Previous model output (autoregressive state)
    prev_aileron:   float = 0.0
    prev_elevator:  float = 0.0
    prev_rudder:    float = 0.0

    # Timestamps
    attitude_ts:    float = 0.0
    vfrhud_ts:      float = 0.0

    # Synthetic body accelerations (estimated from rate changes)
    accel_x_ms2:    float = 0.0
    accel_y_ms2:    float = 0.0
    accel_z_ms2:    float = 0.0

    _lock: threading.Lock = field(default_factory=threading.Lock,
                                  repr=False, compare=False)

    def to_state_vector(self) -> list[float]:
        """Build 15-element state vector for model input."""
        return [
            self.roll_rad,
            self.pitch_rad,
            self.yaw_rad,
            self.roll_rate_rads,
            self.pitch_rate_rads,
            self.yaw_rate_rads,
            self.airspeed_ms,
            self.altitude_m,
            self.accel_x_ms2,
            self.accel_y_ms2,
            self.accel_z_ms2,
            self.throttle_pct / 100.0,   # normalize to [0,1]
            self.prev_aileron,
            self.prev_elevator,
            self.prev_rudder,
        ]

    def is_stale(self, timeout_s: float = 1.0) -> bool:
        now = time.time()
        return (now - self.attitude_ts > timeout_s or
                now - self.vfrhud_ts  > timeout_s)


# ---------------------------------------------------------------------------
# PWM helpers
# ---------------------------------------------------------------------------

def _pwm_to_norm(pwm: int, center: int = 1500, half_range: int = 500) -> float:
    """Convert PWM microseconds to normalized [-1, 1]."""
    return max(-1.0, min(1.0, (pwm - center) / half_range))


def _norm_to_pwm(v: float, center: int = 1500, half_range: int = 500) -> int:
    """Convert normalized [-1, 1] to PWM microseconds."""
    return int(center + v * half_range)


def _throttle_to_pwm(v: float) -> int:
    """Convert throttle [0, 1] to PWM [1000, 2000]."""
    return int(1000 + max(0.0, min(1.0, v)) * 1000)


# ---------------------------------------------------------------------------
# Companion controller
# ---------------------------------------------------------------------------

class CompanionController:
    """
    Main companion computer controller.

    Reads MAVLink telemetry, runs inference, applies safety, sends RC override.
    """

    LOOP_RATE_HZ = 50
    LOOP_PERIOD_S = 1.0 / LOOP_RATE_HZ
    HEARTBEAT_RATE_HZ = 1.0
    TELEMETRY_TIMEOUT_S = 1.0

    def __init__(
        self,
        model_path: str,
        normalizer_path: str,
        connection_string: str = "udp:127.0.0.1:14550",
        maneuver: str = "hover",
        device: str = "cpu",
        seq_len: int = 20,
        smoothing_alpha: float = 0.3,
        system_id: int = 1,
        component_id: int = 191,
    ):
        self.connection_string = connection_string
        self.maneuver = maneuver
        self.system_id = system_id
        self.component_id = component_id

        # Telemetry state (shared)
        self._telem = TelemetryState()

        # Safety monitor
        from .safety_monitor import SafetyMonitor, SafetyConfig
        self._safety = SafetyMonitor(SafetyConfig())

        # Inference engine
        from .inference_engine import InferenceEngine
        self._engine = InferenceEngine(
            model_path=model_path,
            normalizer_path=normalizer_path,
            device=device,
            seq_len=seq_len,
            smoothing_alpha=smoothing_alpha,
        )

        # MAVLink connection
        self._mav = None
        self._running = False

        # Stats
        self._cycle_count = 0
        self._safety_violations = 0
        self._pilot_overrides = 0

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Connect to ArduPlane via MAVLink."""
        try:
            from pymavlink import mavutil
        except ImportError:
            raise ImportError(
                "pymavlink required: pip install pymavlink"
            )

        logger.info("Connecting to %s ...", self.connection_string)
        self._mav = mavutil.mavlink_connection(
            self.connection_string,
            source_system=self.component_id,
            source_component=mavutil.mavlink.MAV_COMP_ID_ONBOARD_COMPUTER,
        )
        self._mav.wait_heartbeat(timeout=10)
        logger.info(
            "Connected: system=%d component=%d",
            self._mav.target_system, self._mav.target_component,
        )

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Start all threads and run main control loop."""
        self.connect()
        self._engine.start()
        self._running = True

        # Graceful shutdown
        def _stop(sig, frame):
            logger.info("Shutdown signal received.")
            self._running = False

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)

        # Start background threads
        reader_thread = threading.Thread(
            target=self._mavlink_reader_loop, daemon=True, name="mav-reader"
        )
        heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, daemon=True, name="mav-heartbeat"
        )
        reader_thread.start()
        heartbeat_thread.start()

        logger.info(
            "Companion controller running: maneuver=%s @ %dHz",
            self.maneuver, self.LOOP_RATE_HZ,
        )

        try:
            while self._running:
                t_loop = time.monotonic()
                self._control_cycle()
                elapsed = time.monotonic() - t_loop
                sleep_t = self.LOOP_PERIOD_S - elapsed
                if sleep_t > 0:
                    time.sleep(sleep_t)
        finally:
            self._shutdown()

    def _control_cycle(self) -> None:
        """Single control cycle: infer → safety check → send RC override."""
        self._cycle_count += 1

        with self._telem._lock:
            telem = TelemetryState(
                roll_rad=self._telem.roll_rad,
                pitch_rad=self._telem.pitch_rad,
                yaw_rad=self._telem.yaw_rad,
                roll_rate_rads=self._telem.roll_rate_rads,
                pitch_rate_rads=self._telem.pitch_rate_rads,
                yaw_rate_rads=self._telem.yaw_rate_rads,
                airspeed_ms=self._telem.airspeed_ms,
                altitude_m=self._telem.altitude_m,
                throttle_pct=self._telem.throttle_pct,
                rc_throttle=self._telem.rc_throttle,
                rc_aileron=self._telem.rc_aileron,
                rc_elevator=self._telem.rc_elevator,
                rc_rudder=self._telem.rc_rudder,
                prev_aileron=self._telem.prev_aileron,
                prev_elevator=self._telem.prev_elevator,
                prev_rudder=self._telem.prev_rudder,
                accel_x_ms2=self._telem.accel_x_ms2,
                accel_y_ms2=self._telem.accel_y_ms2,
                accel_z_ms2=self._telem.accel_z_ms2,
                attitude_ts=self._telem.attitude_ts,
                vfrhud_ts=self._telem.vfrhud_ts,
            )

        # Stale telemetry → recovery
        if telem.is_stale(self.TELEMETRY_TIMEOUT_S):
            logger.warning("Stale telemetry — holding recovery.")
            self._send_rc_override(0.5, 0.0, 0.30, 0.0)
            return

        # Build state vector and run inference
        state_vec = telem.to_state_vector()
        action = self._engine.infer(state_vec)

        # Safety check
        safety_out = self._safety.check(
            altitude_m=telem.altitude_m,
            airspeed_ms=telem.airspeed_ms,
            roll_deg=math.degrees(telem.roll_rad),
            pitch_deg=math.degrees(telem.pitch_rad),
            model_throttle=action.throttle,
            model_aileron=action.aileron,
            model_elevator=action.elevator,
            model_rudder=action.rudder,
            stick_throttle=telem.rc_throttle,
            stick_aileron=telem.rc_aileron,
            stick_elevator=telem.rc_elevator,
            stick_rudder=telem.rc_rudder,
            inference_latency_ms=action.latency_ms,
        )

        # Track stats
        if not safety_out.is_nominal:
            self._safety_violations += 1
            if safety_out.state.name == "PILOT":
                self._pilot_overrides += 1

        # Send RC override
        self._send_rc_override(
            safety_out.throttle,
            safety_out.aileron,
            safety_out.elevator,
            safety_out.rudder,
        )

        # Update autoregressive state
        with self._telem._lock:
            self._telem.prev_aileron  = safety_out.aileron
            self._telem.prev_elevator = safety_out.elevator
            self._telem.prev_rudder   = safety_out.rudder

        # Periodic status log
        if self._cycle_count % (self.LOOP_RATE_HZ * 10) == 0:
            logger.info(
                "Cycle %d | state=%s | alt=%.1fm spd=%.1fm/s | "
                "thr=%.2f ail=%.2f ele=%.2f rud=%.2f | violations=%d",
                self._cycle_count, safety_out.state.name,
                telem.altitude_m, telem.airspeed_ms,
                safety_out.throttle, safety_out.aileron,
                safety_out.elevator, safety_out.rudder,
                self._safety_violations,
            )

    # ------------------------------------------------------------------
    # MAVLink I/O
    # ------------------------------------------------------------------

    def _send_rc_override(self, throttle: float, aileron: float,
                          elevator: float, rudder: float) -> None:
        """Send MAVLink RC_CHANNELS_OVERRIDE to Pixhawk."""
        if self._mav is None:
            return

        # Channel mapping (ArduPlane default):
        # CH1=aileron, CH2=elevator, CH3=throttle, CH4=rudder
        ch1 = _norm_to_pwm(aileron)
        ch2 = _norm_to_pwm(elevator)
        ch3 = _throttle_to_pwm(throttle)
        ch4 = _norm_to_pwm(rudder)
        PASSTHROUGH = 0   # 0 = don't override this channel

        try:
            self._mav.mav.rc_channels_override_send(
                self._mav.target_system,
                self._mav.target_component,
                ch1, ch2, ch3, ch4,
                PASSTHROUGH, PASSTHROUGH, PASSTHROUGH, PASSTHROUGH,
            )
        except Exception as e:
            logger.warning("RC override send failed: %s", e)

    def _mavlink_reader_loop(self) -> None:
        """Background thread: read MAVLink messages and update telemetry."""
        while self._running:
            try:
                msg = self._mav.recv_match(
                    type=["ATTITUDE", "VFR_HUD", "RC_CHANNELS"],
                    blocking=True, timeout=0.1,
                )
                if msg is None:
                    continue

                mtype = msg.get_type()

                if mtype == "ATTITUDE":
                    with self._telem._lock:
                        self._telem.roll_rad        = msg.roll
                        self._telem.pitch_rad       = msg.pitch
                        self._telem.yaw_rad         = msg.yaw
                        self._telem.roll_rate_rads  = msg.rollspeed
                        self._telem.pitch_rate_rads = msg.pitchspeed
                        self._telem.yaw_rate_rads   = msg.yawspeed
                        self._telem.attitude_ts     = time.time()

                elif mtype == "VFR_HUD":
                    with self._telem._lock:
                        self._telem.airspeed_ms  = msg.airspeed
                        self._telem.altitude_m   = msg.alt
                        self._telem.throttle_pct = msg.throttle
                        self._telem.vfrhud_ts    = time.time()

                elif mtype == "RC_CHANNELS":
                    # Channels 1-4: aileron, elevator, throttle, rudder
                    with self._telem._lock:
                        self._telem.rc_aileron  = _pwm_to_norm(msg.chan1_raw)
                        self._telem.rc_elevator = _pwm_to_norm(msg.chan2_raw)
                        self._telem.rc_throttle = (msg.chan3_raw - 1000) / 1000.0
                        self._telem.rc_rudder   = _pwm_to_norm(msg.chan4_raw)

            except Exception as e:
                if self._running:
                    logger.warning("MAVLink reader error: %s", e)
                    time.sleep(0.01)

    def _heartbeat_loop(self) -> None:
        """Send MAVLink heartbeat at 1Hz."""
        from pymavlink import mavutil
        while self._running:
            try:
                self._mav.mav.heartbeat_send(
                    mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                    mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                    0, 0, 0,
                )
            except Exception as e:
                logger.debug("Heartbeat error: %s", e)
            time.sleep(1.0 / self.HEARTBEAT_RATE_HZ)

    def _shutdown(self) -> None:
        self._running = False
        self._engine.stop()
        # Send neutral RC to release override
        if self._mav:
            try:
                self._send_rc_override(0.0, 0.0, 0.0, 0.0)
            except Exception:
                pass
        logger.info(
            "Shutdown complete. cycles=%d violations=%d pilot_overrides=%d",
            self._cycle_count, self._safety_violations, self._pilot_overrides,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run companion computer controller (MAVLink ↔ inference)."
    )
    p.add_argument("--model", required=True,
                   help="Path to trained model checkpoint (.pt)")
    p.add_argument("--normalizer", required=True,
                   help="Path to normalizer file (.npz)")
    p.add_argument("--connect", default="udp:127.0.0.1:14550",
                   help="MAVLink connection string")
    p.add_argument("--maneuver", default="hover",
                   help="Active maneuver class")
    p.add_argument("--device", default="cpu",
                   choices=["cpu", "cuda", "mps"])
    p.add_argument("--seq-len", type=int, default=20)
    p.add_argument("--smoothing", type=float, default=0.3)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    controller = CompanionController(
        model_path=args.model,
        normalizer_path=args.normalizer,
        connection_string=args.connect,
        maneuver=args.maneuver,
        device=args.device,
        seq_len=args.seq_len,
        smoothing_alpha=args.smoothing,
    )
    controller.run()


if __name__ == "__main__":
    main()
