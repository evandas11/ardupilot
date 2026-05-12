"""
Mission planning and execution.

Waypoint  – a single mission item (position + optional speed/altitude)
Mission   – ordered list of waypoints
MissionRunner – executes a mission using L1 + TECS
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from rustpilot.navigation.l1 import L1Guidance
from rustpilot.navigation.tecs import TECS
from rustpilot.control.cascade import AttitudeSetpoint


@dataclass
class Waypoint:
    """A single mission waypoint."""
    lat: float          # degrees
    lon: float          # degrees
    alt_amsl: float     # m AMSL
    airspeed_ms: float = 22.0   # desired airspeed at this waypoint
    acceptance_radius_m: float = 30.0
    loiter_radius_m: float = 0.0   # 0 = no loiter
    loiter_turns: int = 0

    # NED position (filled in by MissionRunner after home is set)
    ned_n: float = 0.0
    ned_e: float = 0.0


@dataclass
class Mission:
    """Ordered list of waypoints."""
    waypoints: list[Waypoint] = field(default_factory=list)
    home_lat: float = 0.0
    home_lon: float = 0.0
    home_alt: float = 0.0

    def add_waypoint(self, wp: Waypoint) -> None:
        self.waypoints.append(wp)

    def set_home(self, lat: float, lon: float, alt: float) -> None:
        self.home_lat = lat
        self.home_lon = lon
        self.home_alt = alt
        self._compute_ned()

    def _compute_ned(self) -> None:
        """Pre-compute NED positions for all waypoints."""
        R_earth = 6378137.0
        lat0_r = math.radians(self.home_lat)
        for wp in self.waypoints:
            d_lat = math.radians(wp.lat - self.home_lat)
            d_lon = math.radians(wp.lon - self.home_lon)
            wp.ned_n = d_lat * R_earth
            wp.ned_e = d_lon * R_earth * math.cos(lat0_r)

    def __len__(self) -> int:
        return len(self.waypoints)

    def __getitem__(self, idx: int) -> Waypoint:
        return self.waypoints[idx]


class MissionRunner:
    """
    Executes a Mission using L1 lateral guidance and TECS energy control.

    Produces AttitudeSetpoint (roll + pitch) and throttle for the
    CascadePID controller.
    """

    def __init__(
        self,
        l1: Optional[L1Guidance] = None,
        tecs: Optional[TECS] = None,
    ) -> None:
        self._l1   = l1   or L1Guidance()
        self._tecs = tecs or TECS()
        self._mission: Optional[Mission] = None
        self._wp_idx: int = 0
        self._active: bool = False

    # ------------------------------------------------------------------
    # Mission management
    # ------------------------------------------------------------------

    def load_mission(self, mission: Mission) -> None:
        self._mission = mission
        self._wp_idx  = 0
        self._active  = False

    def start(self) -> None:
        if self._mission and len(self._mission) > 0:
            self._active = True
            self._wp_idx = 0

    def abort(self) -> None:
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def current_waypoint_index(self) -> int:
        return self._wp_idx

    @property
    def current_waypoint(self) -> Optional[Waypoint]:
        if self._mission and self._wp_idx < len(self._mission):
            return self._mission[self._wp_idx]
        return None

    # ------------------------------------------------------------------
    # Main update
    # ------------------------------------------------------------------

    def update(
        self,
        pos_ned: tuple[float, float, float],
        vel_ned: tuple[float, float, float],
        airspeed_ms: float,
        altitude_m: float,
        t: float,
    ) -> tuple[AttitudeSetpoint, float]:
        """
        Compute attitude setpoint and throttle for current mission segment.

        Returns
        -------
        (AttitudeSetpoint, throttle)
        """
        if not self._active or not self._mission or len(self._mission) == 0:
            return AttitudeSetpoint(), 0.5

        wp_curr = self._mission[self._wp_idx]

        # Previous waypoint (use home or previous WP)
        if self._wp_idx == 0:
            wp_prev_ned = (0.0, 0.0)
        else:
            wp_prev = self._mission[self._wp_idx - 1]
            wp_prev_ned = (wp_prev.ned_n, wp_prev.ned_e)

        wp_curr_ned = (wp_curr.ned_n, wp_curr.ned_e)

        # L1 lateral guidance → roll command
        roll_cmd = self._l1.update(pos_ned, vel_ned, wp_prev_ned, wp_curr_ned)

        # TECS → throttle + pitch command
        self._tecs.set_target(wp_curr.airspeed_ms, wp_curr.alt_amsl)
        throttle, pitch_cmd = self._tecs.update(airspeed_ms, altitude_m, t)

        # Advance waypoint if reached
        if self._l1.waypoint_reached:
            self._wp_idx += 1
            if self._wp_idx >= len(self._mission):
                self._active = False
                self._wp_idx = len(self._mission) - 1

        sp = AttitudeSetpoint(
            roll=roll_cmd,
            pitch=pitch_cmd,
            yaw=self._l1.state.bearing_to_wp,
        )
        return sp, throttle

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def mission_complete(self) -> bool:
        return (
            self._mission is not None
            and self._wp_idx >= len(self._mission)
            and not self._active
        )

    def progress_str(self) -> str:
        if not self._mission:
            return "No mission loaded"
        return (
            f"WP {self._wp_idx}/{len(self._mission)} | "
            f"XTE={self._l1.cross_track_error:.1f}m | "
            f"Active={self._active}"
        )
