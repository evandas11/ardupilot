"""
TECS – Total Energy Control System
====================================
Controls altitude and airspeed simultaneously by managing the total
mechanical energy of the aircraft.

Theory
------
Total specific energy:
  E_total = E_kinetic + E_potential
          = ½v² + g·h

Energy rate:
  Ė_total = v·v̇ + g·ḣ

Throttle controls total energy rate (thrust = energy source).
Pitch controls energy distribution (kinetic ↔ potential).

This implementation follows the ArduPlane TECS formulation but is
written from scratch for clarity and Rust-parity.

Reference: Lambregts, A.A. (1983). "Integrated system design for flight
and propulsion control using total energy principles."
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rustpilot.control.pid import PIDController


@dataclass
class TecsState:
    """TECS internal state for logging/debugging."""
    target_airspeed: float = 0.0    # m/s
    target_altitude: float = 0.0    # m AMSL
    energy_error:    float = 0.0    # J/kg
    energy_rate_error: float = 0.0  # W/kg
    throttle_cmd:    float = 0.0    # [0, 1]
    pitch_cmd:       float = 0.0    # rad
    spdweight:       float = 1.0    # energy distribution weight


class TECS:
    """
    Total Energy Control System for fixed-wing altitude and airspeed control.

    Parameters
    ----------
    cruise_speed_ms     : Nominal cruise airspeed (m/s)
    min_speed_ms        : Minimum airspeed (m/s) – stall protection
    max_speed_ms        : Maximum airspeed (m/s) – structural limit
    max_climb_rate_ms   : Maximum climb rate (m/s)
    max_sink_rate_ms    : Maximum sink rate (m/s)
    throttle_min        : Minimum throttle [0, 1]
    throttle_max        : Maximum throttle [0, 1]
    throttle_cruise     : Cruise throttle (feed-forward) [0, 1]
    pitch_min_rad       : Minimum pitch command (rad, negative = nose down)
    pitch_max_rad       : Maximum pitch command (rad, positive = nose up)
    time_const          : TECS time constant (s) – controls response speed
    spdweight           : Energy distribution weight [0=altitude priority, 2=speed priority]
    """

    def __init__(
        self,
        cruise_speed_ms:   float = 22.0,
        min_speed_ms:      float = 14.0,
        max_speed_ms:      float = 35.0,
        max_climb_rate_ms: float = 5.0,
        max_sink_rate_ms:  float = 5.0,
        throttle_min:      float = 0.0,
        throttle_max:      float = 1.0,
        throttle_cruise:   float = 0.5,
        pitch_min_rad:     float = math.radians(-15),
        pitch_max_rad:     float = math.radians(20),
        time_const:        float = 5.0,
        spdweight:         float = 1.0,
    ) -> None:
        self._v_cruise   = cruise_speed_ms
        self._v_min      = min_speed_ms
        self._v_max      = max_speed_ms
        self._climb_max  = max_climb_rate_ms
        self._sink_max   = max_sink_rate_ms
        self._thr_min    = throttle_min
        self._thr_max    = throttle_max
        self._thr_cruise = throttle_cruise
        self._pitch_min  = pitch_min_rad
        self._pitch_max  = pitch_max_rad
        self._tau        = time_const
        self._spdweight  = spdweight

        self._g = 9.80665

        # Energy error integrators
        self._throttle_integrator: float = throttle_cruise
        self._pitch_integrator:    float = 0.0

        # Low-pass filtered measurements
        self._v_lpf:    float = cruise_speed_ms
        self._alt_lpf:  float = 0.0
        self._vdot_lpf: float = 0.0
        self._hdot_lpf: float = 0.0

        self._last_t: float | None = None
        self.state = TecsState(
            target_airspeed=cruise_speed_ms,
            spdweight=spdweight,
        )

    # ------------------------------------------------------------------
    # Setpoints
    # ------------------------------------------------------------------

    def set_target(self, airspeed_ms: float, altitude_m: float) -> None:
        """Set desired airspeed and altitude."""
        self.state.target_airspeed = max(self._v_min, min(self._v_max, airspeed_ms))
        self.state.target_altitude = altitude_m

    # ------------------------------------------------------------------
    # Main update
    # ------------------------------------------------------------------

    def update(
        self,
        airspeed_ms: float,
        altitude_m: float,
        t: float,
    ) -> tuple[float, float]:
        """
        Compute throttle and pitch commands.

        Parameters
        ----------
        airspeed_ms : Current indicated airspeed (m/s)
        altitude_m  : Current altitude AMSL (m)
        t           : Current time (seconds)

        Returns
        -------
        (throttle, pitch_cmd_rad)
        """
        if self._last_t is None:
            self._last_t = t
            self._v_lpf   = airspeed_ms
            self._alt_lpf = altitude_m
            return self._thr_cruise, 0.0

        dt = t - self._last_t
        if dt <= 0.0 or dt > 1.0:
            self._last_t = t
            return self._thr_cruise, 0.0
        self._last_t = t

        # ------------------------------------------------------------------
        # Low-pass filter measurements
        # ------------------------------------------------------------------
        alpha_v   = self._lpf_alpha(dt, 3.0)   # 3 Hz cutoff
        alpha_alt = self._lpf_alpha(dt, 1.0)   # 1 Hz cutoff

        v_prev   = self._v_lpf
        alt_prev = self._alt_lpf

        self._v_lpf   = alpha_v   * airspeed_ms + (1.0 - alpha_v)   * self._v_lpf
        self._alt_lpf = alpha_alt * altitude_m  + (1.0 - alpha_alt) * self._alt_lpf

        # Rates
        vdot_raw = (self._v_lpf - v_prev) / dt
        hdot_raw = -(self._alt_lpf - alt_prev) / dt  # NED: down positive, alt = -p_D

        alpha_rate = self._lpf_alpha(dt, 1.0)
        self._vdot_lpf = alpha_rate * vdot_raw + (1.0 - alpha_rate) * self._vdot_lpf
        self._hdot_lpf = alpha_rate * hdot_raw + (1.0 - alpha_rate) * self._hdot_lpf

        v   = self._v_lpf
        alt = self._alt_lpf
        v_sp  = self.state.target_airspeed
        h_sp  = self.state.target_altitude

        # ------------------------------------------------------------------
        # Specific energy
        # ------------------------------------------------------------------
        E_kin     = 0.5 * v ** 2
        E_pot     = self._g * alt
        E_kin_sp  = 0.5 * v_sp ** 2
        E_pot_sp  = self._g * h_sp

        E_total     = E_kin + E_pot
        E_total_sp  = E_kin_sp + E_pot_sp
        E_error     = E_total_sp - E_total

        # Energy rate (actual)
        Edot_actual = v * self._vdot_lpf + self._g * self._hdot_lpf

        # Desired energy rate (proportional to error / time constant)
        Edot_sp = E_error / self._tau

        # Clamp desired energy rate to achievable range
        Edot_max =  v * self._climb_max * self._g / v_sp if v_sp > 0 else 50.0
        Edot_min = -v * self._sink_max  * self._g / v_sp if v_sp > 0 else -50.0
        Edot_sp  = max(Edot_min, min(Edot_max, Edot_sp))

        Edot_error = Edot_sp - Edot_actual

        # ------------------------------------------------------------------
        # Energy balance (distribution between speed and altitude)
        # ------------------------------------------------------------------
        # Positive balance → more kinetic (speed up), negative → more potential (climb)
        E_balance    = E_kin_sp - E_kin - (E_pot_sp - E_pot)
        Edot_balance = v * self._vdot_lpf - self._g * self._hdot_lpf

        # ------------------------------------------------------------------
        # Throttle: controls total energy rate
        # ------------------------------------------------------------------
        thr_ff = self._thr_cruise
        thr_p  = Edot_error * 0.1   # proportional gain
        self._throttle_integrator += Edot_error * 0.02 * dt  # integral
        self._throttle_integrator = max(
            self._thr_min - thr_ff,
            min(self._thr_max - thr_ff, self._throttle_integrator),
        )
        throttle = thr_ff + thr_p + self._throttle_integrator
        throttle = max(self._thr_min, min(self._thr_max, throttle))

        # ------------------------------------------------------------------
        # Pitch: controls energy distribution
        # ------------------------------------------------------------------
        # spdweight: 0 = altitude priority, 2 = speed priority
        # Pitch up → climb (increase potential, decrease kinetic)
        w = self._spdweight
        pitch_demand = -(E_balance * (2.0 - w) - Edot_balance * 0.5) / (v * self._g + 1e-6)
        self._pitch_integrator += pitch_demand * 0.1 * dt
        self._pitch_integrator = max(self._pitch_min * 0.5, min(self._pitch_max * 0.5, self._pitch_integrator))
        pitch_cmd = pitch_demand + self._pitch_integrator
        pitch_cmd = max(self._pitch_min, min(self._pitch_max, pitch_cmd))

        # ------------------------------------------------------------------
        # Update state for logging
        # ------------------------------------------------------------------
        self.state.energy_error      = E_error
        self.state.energy_rate_error = Edot_error
        self.state.throttle_cmd      = throttle
        self.state.pitch_cmd         = pitch_cmd

        return throttle, pitch_cmd

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _lpf_alpha(dt: float, cutoff_hz: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff_hz)
        return dt / (dt + tau)

    def reset(self) -> None:
        self._throttle_integrator = self._thr_cruise
        self._pitch_integrator    = 0.0
        self._last_t = None
