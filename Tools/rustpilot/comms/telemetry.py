"""
TelemetryStreamer – streams MAVLink telemetry at configurable rates.

Each stream has an independent rate.  Call update() from the main loop
with the current autopilot state; the streamer decides which messages
to send based on elapsed time.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from rustpilot.comms.mavlink_interface import MAVLinkInterface
    from rustpilot.estimation.eskf import ErrorStateEKF
    from rustpilot.navigation.l1 import L1Guidance
    from rustpilot.navigation.tecs import TECS


class _RateTimer:
    """Helper: fires at a given rate."""
    def __init__(self, rate_hz: float) -> None:
        self._interval = 1.0 / rate_hz if rate_hz > 0 else float('inf')
        self._last = 0.0

    def ready(self, t: float) -> bool:
        if t - self._last >= self._interval:
            self._last = t
            return True
        return False


class TelemetryStreamer:
    """
    Streams MAVLink telemetry messages at configurable rates.

    Default rates match ArduPlane defaults:
      attitude        : 10 Hz
      position        : 3 Hz
      vfr_hud         : 4 Hz
      gps_raw         : 2 Hz
      nav_output      : 4 Hz
    """

    def __init__(
        self,
        mav: 'MAVLinkInterface',
        attitude_hz:   float = 10.0,
        position_hz:   float = 3.0,
        vfr_hud_hz:    float = 4.0,
        gps_raw_hz:    float = 2.0,
        nav_output_hz: float = 4.0,
    ) -> None:
        self._mav = mav
        self._att_timer = _RateTimer(attitude_hz)
        self._pos_timer = _RateTimer(position_hz)
        self._hud_timer = _RateTimer(vfr_hud_hz)
        self._gps_timer = _RateTimer(gps_raw_hz)
        self._nav_timer = _RateTimer(nav_output_hz)

        self._t0 = time.monotonic()

    def update(
        self,
        t: float,
        # EKF state
        roll_rad:    float = 0.0,
        pitch_rad:   float = 0.0,
        yaw_rad:     float = 0.0,
        roll_rate:   float = 0.0,
        pitch_rate:  float = 0.0,
        yaw_rate:    float = 0.0,
        lat:         float = 0.0,
        lon:         float = 0.0,
        alt_amsl:    float = 0.0,
        alt_rel:     float = 0.0,
        vel_n:       float = 0.0,
        vel_e:       float = 0.0,
        vel_d:       float = 0.0,
        airspeed:    float = 0.0,
        throttle:    float = 0.0,
        # Navigation
        nav_roll:    float = 0.0,
        nav_pitch:   float = 0.0,
        xtrack_err:  float = 0.0,
        alt_error:   float = 0.0,
        aspd_error:  float = 0.0,
        wp_dist:     int   = 0,
        # GPS
        gps_fix:     int   = 3,
        gps_sats:    int   = 12,
    ) -> None:
        t_ms = int(t * 1000)
        gs = math.sqrt(vel_n ** 2 + vel_e ** 2)
        hdg_deg = int(math.degrees(yaw_rad)) % 360
        climb = -vel_d  # positive = climbing

        if self._att_timer.ready(t):
            self._mav.send_attitude(
                t_ms, roll_rad, pitch_rad, yaw_rad,
                roll_rate, pitch_rate, yaw_rate,
            )

        if self._pos_timer.ready(t):
            self._mav.send_global_position(
                t_ms, lat, lon, alt_amsl, alt_rel,
                vel_n, vel_e, vel_d, yaw_rad,
            )

        if self._hud_timer.ready(t):
            self._mav.send_vfr_hud(
                airspeed, gs, hdg_deg,
                int(throttle * 100),
                alt_amsl, climb,
            )

        if self._gps_timer.ready(t):
            self._mav.send_gps_raw(
                lat, lon, alt_amsl,
                fix_type=gps_fix, sats=gps_sats,
                vel=gs, cog=hdg_deg,
            )

        if self._nav_timer.ready(t):
            self._mav.send_nav_output(
                nav_roll, nav_pitch,
                hdg_deg, hdg_deg, wp_dist,
                alt_error, aspd_error, xtrack_err,
            )
