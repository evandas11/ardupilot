"""
data_collector.py
=================
Synchronized stick input + aircraft state recorder.

Records every FlightAxis cycle (100Hz) as a row:
    timestamp, maneuver_label, [state_fields...], [action_fields...]

Stick input is read from a joystick device (Linux evdev / pygame) or
injected programmatically for replay/testing.

CLI usage::

    python -m aero3d.data_collector \\
        --maneuver hover \\
        --duration 300 \\
        --output data/raw/hover_001.csv \\
        --host 127.0.0.1 --port 18083
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Optional

from .flightaxis_client import FlightAxisClient, FlightState, RCInput

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Joystick abstraction
# ---------------------------------------------------------------------------

class JoystickReader:
    """
    Reads stick input from a Linux joystick device (/dev/input/jsX).
    Falls back to zero input if no device is available (useful for testing).

    Axis mapping (standard Mode 2 transmitter):
        Axis 0 = Aileron  (roll)
        Axis 1 = Elevator (pitch, inverted)
        Axis 2 = Throttle (0=idle, 1=full)
        Axis 3 = Rudder   (yaw)
    """

    def __init__(self, device: str = "/dev/input/js0"):
        self.device = device
        self._js = None
        self._axes: list[float] = [0.0] * 8
        self._available = False
        self._open()

    def _open(self) -> None:
        try:
            import struct
            import threading

            self._js = open(self.device, "rb")
            self._available = True
            t = threading.Thread(target=self._read_loop, daemon=True)
            t.start()
            logger.info("Joystick opened: %s", self.device)
        except (FileNotFoundError, PermissionError) as e:
            logger.warning("Joystick not available (%s). Using zero input.", e)
            self._available = False

    def _read_loop(self) -> None:
        """Background thread: continuously read joystick events."""
        import struct
        EVENT_FMT = "IhBB"
        EVENT_SIZE = struct.calcsize(EVENT_FMT)
        try:
            while True:
                data = self._js.read(EVENT_SIZE)
                if not data:
                    break
                _, value, etype, number = struct.unpack(EVENT_FMT, data)
                if etype & 0x02:  # axis event
                    if number < len(self._axes):
                        self._axes[number] = value / 32767.0
        except Exception:
            pass

    def read(self) -> RCInput:
        """Return current stick state as RCInput."""
        if not self._available:
            return RCInput()
        a = self._axes
        # Throttle: axis 2 is typically [-1, 1] with -1=idle → remap to [0,1]
        throttle = (1.0 - a[2]) / 2.0 if len(a) > 2 else 0.0
        return RCInput(
            throttle=max(0.0, min(1.0, throttle)),
            aileron=max(-1.0, min(1.0, a[0] if len(a) > 0 else 0.0)),
            elevator=max(-1.0, min(1.0, -(a[1]) if len(a) > 1 else 0.0)),  # invert
            rudder=max(-1.0, min(1.0, a[3] if len(a) > 3 else 0.0)),
        )

    def close(self) -> None:
        if self._js:
            self._js.close()


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

STATE_FIELDS = [
    "roll_rad", "pitch_rad", "yaw_rad",
    "roll_rate_rads", "pitch_rate_rads", "yaw_rate_rads",
    "airspeed_ms", "altitude_m",
    "accel_x_ms2", "accel_y_ms2", "accel_z_ms2",
    "throttle_pct",
]

ACTION_FIELDS = [
    "cmd_throttle", "cmd_aileron", "cmd_elevator", "cmd_rudder",
]

CSV_HEADER = (
    ["timestamp", "maneuver_label", "cycle_idx"]
    + STATE_FIELDS
    + ACTION_FIELDS
)


class FlightLogger:
    """Writes flight data rows to CSV with periodic flushing."""

    def __init__(self, path: str | Path, flush_interval: int = 100):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._flush_interval = flush_interval
        self._row_count = 0
        self._fh = open(self.path, "w", newline="")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(CSV_HEADER)
        logger.info("FlightLogger writing to %s", self.path)

    def write(self, state: FlightState, rc: RCInput,
              maneuver_label: str, cycle_idx: int) -> None:
        row = [
            f"{state.timestamp:.6f}",
            maneuver_label,
            cycle_idx,
            # state
            state.roll_rad,
            state.pitch_rad,
            state.yaw_rad,
            state.roll_rate_rads,
            state.pitch_rate_rads,
            state.yaw_rate_rads,
            state.airspeed_ms,
            state.altitude_m,
            state.accel_x_ms2,
            state.accel_y_ms2,
            state.accel_z_ms2,
            state.throttle_pct,
            # actions
            rc.throttle,
            rc.aileron,
            rc.elevator,
            rc.rudder,
        ]
        self._writer.writerow(row)
        self._row_count += 1
        if self._row_count % self._flush_interval == 0:
            self._fh.flush()

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()
        logger.info("FlightLogger closed. %d rows written to %s",
                    self._row_count, self.path)

    @property
    def row_count(self) -> int:
        return self._row_count


# ---------------------------------------------------------------------------
# Data collector main loop
# ---------------------------------------------------------------------------

class DataCollector:
    """
    Orchestrates FlightAxis ↔ joystick ↔ CSV logging at 100Hz.

    The loop:
        1. Read joystick → RCInput
        2. Send RCInput to FlightAxis → FlightState
        3. Log (state, action) pair to CSV
        4. Sleep to maintain 100Hz
    """

    RATE_HZ = 100
    PERIOD_S = 1.0 / RATE_HZ

    def __init__(
        self,
        maneuver_label: str,
        output_path: str | Path,
        host: str = "127.0.0.1",
        port: int = 18083,
        joystick_device: str = "/dev/input/js0",
        duration_s: Optional[float] = None,
        flush_interval: int = 100,
    ):
        self.maneuver_label = maneuver_label
        self.duration_s = duration_s
        self._client = FlightAxisClient(host=host, port=port)
        self._joystick = JoystickReader(joystick_device)
        self._logger = FlightLogger(output_path, flush_interval)
        self._running = False
        self._cycle = 0

    def start(self) -> None:
        """Connect and begin recording. Blocks until stopped or duration elapsed."""
        self._client.connect()
        self._running = True
        t_start = time.monotonic()

        # Graceful shutdown on Ctrl+C / SIGTERM
        def _stop(sig, frame):
            logger.info("Stop signal received.")
            self._running = False

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)

        logger.info(
            "Recording maneuver='%s' at %dHz. Press Ctrl+C to stop.",
            self.maneuver_label, self.RATE_HZ,
        )

        try:
            while self._running:
                t_loop = time.monotonic()

                # Duration check
                if self.duration_s and (t_loop - t_start) >= self.duration_s:
                    logger.info("Duration %.1fs elapsed. Stopping.", self.duration_s)
                    break

                # Read stick
                rc = self._joystick.read()

                # Exchange with FlightAxis
                try:
                    state = self._client.exchange(rc)
                except Exception as e:
                    logger.warning("FlightAxis exchange error: %s", e)
                    time.sleep(self.PERIOD_S)
                    continue

                # Log
                self._logger.write(state, rc, self.maneuver_label, self._cycle)
                self._cycle += 1

                # Rate limiting
                elapsed = time.monotonic() - t_loop
                sleep_time = self.PERIOD_S - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

                # Progress report every 10s
                if self._cycle % (self.RATE_HZ * 10) == 0:
                    actual_hz = self._client.actual_rate_hz
                    logger.info(
                        "Cycle %d | %.1f Hz | %.1f rows | maneuver=%s",
                        self._cycle, actual_hz,
                        self._logger.row_count, self.maneuver_label,
                    )

        finally:
            self._stop()

    def _stop(self) -> None:
        self._running = False
        self._logger.close()
        self._client.disconnect()
        self._joystick.close()
        logger.info(
            "Collection complete. %d timesteps recorded.",
            self._logger.row_count,
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Collect synchronized stick+state data from RealFlight."
    )
    p.add_argument("--maneuver", required=True,
                   help="Maneuver label (e.g. hover, torque_roll)")
    p.add_argument("--duration", type=float, default=None,
                   help="Recording duration in seconds (default: unlimited)")
    p.add_argument("--output", default=None,
                   help="Output CSV path (default: data/raw/<maneuver>_<ts>.csv)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18083)
    p.add_argument("--joystick", default="/dev/input/js0",
                   help="Joystick device path")
    p.add_argument("--flush-interval", type=int, default=100)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.output is None:
        ts = int(time.time())
        args.output = f"data/raw/{args.maneuver}_{ts}.csv"

    collector = DataCollector(
        maneuver_label=args.maneuver,
        output_path=args.output,
        host=args.host,
        port=args.port,
        joystick_device=args.joystick,
        duration_s=args.duration,
        flush_interval=args.flush_interval,
    )
    collector.start()


if __name__ == "__main__":
    main()
