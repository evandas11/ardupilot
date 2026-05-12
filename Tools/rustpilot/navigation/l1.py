"""
L1 Guidance Law – lateral path following for fixed-wing UAV.

The L1 guidance law computes a lateral acceleration command that steers
the aircraft to follow a straight-line path between two waypoints.

Theory
------
The L1 controller defines a reference point on the path at distance L1
ahead of the aircraft.  The lateral acceleration command is:

  a_cmd = 2 * v² / L1 * sin(η)

where η is the angle between the aircraft velocity vector and the
direction to the L1 reference point.

This produces a pure-pursuit-like behaviour with guaranteed stability
properties for constant-speed flight.

Reference: Park, S., Deyst, J., How, J.P. (2004). "A new nonlinear
guidance logic for trajectory tracking." AIAA GNC Conference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class L1State:
    """L1 guidance internal state for logging."""
    cross_track_error: float = 0.0   # m, positive = right of track
    along_track_dist:  float = 0.0   # m, distance along track
    bearing_to_wp:     float = 0.0   # rad
    eta:               float = 0.0   # rad, angle to L1 reference point
    roll_cmd:          float = 0.0   # rad
    wp_reached:        bool  = False


class L1Guidance:
    """
    L1 lateral guidance law for fixed-wing path following.

    Parameters
    ----------
    l1_period_s     : L1 period (s).  Controls the L1 distance via
                      L1 = l1_period * v / π.  Typical: 17-25 s.
    l1_damping      : L1 damping ratio (default 0.75).
    max_bank_rad    : Maximum bank angle command (rad).
    wp_radius_m     : Waypoint acceptance radius (m).
    """

    def __init__(
        self,
        l1_period_s:  float = 20.0,
        l1_damping:   float = 0.75,
        max_bank_rad: float = math.radians(45),
        wp_radius_m:  float = 30.0,
    ) -> None:
        self._l1_period  = l1_period_s
        self._l1_damping = l1_damping
        self._max_bank   = max_bank_rad
        self._wp_radius  = wp_radius_m

        self.state = L1State()

    # ------------------------------------------------------------------
    # Main update
    # ------------------------------------------------------------------

    def update(
        self,
        pos_ned: tuple[float, float, float],
        vel_ned: tuple[float, float, float],
        wp_prev_ned: tuple[float, float],
        wp_next_ned: tuple[float, float],
    ) -> float:
        """
        Compute roll command to follow the path from wp_prev to wp_next.

        Parameters
        ----------
        pos_ned      : Current position NED (m)
        vel_ned      : Current velocity NED (m/s)
        wp_prev_ned  : Previous waypoint (N, E) in NED (m)
        wp_next_ned  : Next waypoint (N, E) in NED (m)

        Returns
        -------
        roll_cmd_rad : Desired bank angle (rad)
        """
        pN, pE = pos_ned[0], pos_ned[1]
        vN, vE = vel_ned[0], vel_ned[1]

        # Ground speed
        gs = math.sqrt(vN ** 2 + vE ** 2)
        if gs < 1.0:
            gs = 1.0  # avoid division by zero at low speed

        # L1 distance
        L1 = self._l1_period * gs / math.pi

        # Track direction vector (unit)
        dN = wp_next_ned[0] - wp_prev_ned[0]
        dE = wp_next_ned[1] - wp_prev_ned[1]
        track_len = math.sqrt(dN ** 2 + dE ** 2)
        if track_len < 0.1:
            self.state.wp_reached = True
            return 0.0

        tN = dN / track_len
        tE = dE / track_len

        # Cross-track error (signed, positive = right of track)
        # XTE = (pos - wp_prev) × track_dir  (2D cross product)
        rN = pN - wp_prev_ned[0]
        rE = pE - wp_prev_ned[1]
        xte = rN * tE - rE * tN   # positive = right of track

        # Along-track distance
        along = rN * tN + rE * tE

        # Check waypoint reached
        dist_to_wp = math.sqrt(
            (pN - wp_next_ned[0]) ** 2 + (pE - wp_next_ned[1]) ** 2
        )
        wp_reached = dist_to_wp < self._wp_radius

        # L1 reference point on the track
        # Project aircraft onto track, then advance by L1
        ref_along = along + math.sqrt(max(0.0, L1 ** 2 - xte ** 2))
        ref_along = max(0.0, min(track_len, ref_along))
        refN = wp_prev_ned[0] + tN * ref_along
        refE = wp_prev_ned[1] + tE * ref_along

        # Direction to L1 reference point
        d_refN = refN - pN
        d_refE = refE - pE
        d_ref_len = math.sqrt(d_refN ** 2 + d_refE ** 2)
        if d_ref_len < 0.1:
            d_ref_len = 0.1

        # Angle η between velocity vector and direction to reference point
        # Using atan2 of cross and dot products
        vel_angle = math.atan2(vE, vN)
        ref_angle = math.atan2(d_refE, d_refN)
        eta = self._wrap_pi(ref_angle - vel_angle)

        # Lateral acceleration command
        a_lat = 2.0 * gs ** 2 / L1 * math.sin(eta)

        # Convert lateral acceleration to bank angle
        g = 9.80665
        roll_cmd = math.atan2(a_lat, g)
        roll_cmd = max(-self._max_bank, min(self._max_bank, roll_cmd))

        # Update state
        self.state.cross_track_error = xte
        self.state.along_track_dist  = along
        self.state.bearing_to_wp     = math.atan2(
            wp_next_ned[1] - pE, wp_next_ned[0] - pN
        )
        self.state.eta      = eta
        self.state.roll_cmd = roll_cmd
        self.state.wp_reached = wp_reached

        return roll_cmd

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _wrap_pi(angle: float) -> float:
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    @property
    def cross_track_error(self) -> float:
        return self.state.cross_track_error

    @property
    def waypoint_reached(self) -> bool:
        return self.state.wp_reached
