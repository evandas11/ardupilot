"""
PIDController – a single-axis PID with anti-windup, derivative filtering,
and feed-forward support.

Features
--------
  - Proportional, integral, derivative terms
  - Derivative low-pass filter (first-order, configurable cutoff)
  - Integral anti-windup via output clamping (back-calculation method)
  - Output saturation with configurable limits
  - Feed-forward term
  - Reset on mode change
"""

from __future__ import annotations

import math


class PIDController:
    """
    Single-axis PID controller.

    Parameters
    ----------
    kp          : Proportional gain
    ki          : Integral gain
    kd          : Derivative gain
    kff         : Feed-forward gain (applied to setpoint)
    output_min  : Minimum output value
    output_max  : Maximum output value
    imax        : Maximum absolute integral term (anti-windup clamp)
    d_lpf_hz    : Derivative low-pass filter cutoff frequency (Hz)
                  Set to 0 to disable filtering.
    """

    def __init__(
        self,
        kp: float = 1.0,
        ki: float = 0.0,
        kd: float = 0.0,
        kff: float = 0.0,
        output_min: float = -1.0,
        output_max: float = 1.0,
        imax: float = 0.5,
        d_lpf_hz: float = 20.0,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.kff = kff
        self.output_min = output_min
        self.output_max = output_max
        self.imax = imax
        self.d_lpf_hz = d_lpf_hz

        self._integrator: float = 0.0
        self._last_error: float = 0.0
        self._d_filtered: float = 0.0
        self._last_t: float | None = None

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(
        self,
        setpoint: float,
        measurement: float,
        t: float,
        measurement_rate: float | None = None,
    ) -> float:
        """
        Compute PID output.

        Parameters
        ----------
        setpoint         : Desired value
        measurement      : Current measured value
        t                : Current time (seconds, monotonic)
        measurement_rate : If provided, use this as the derivative term
                           (avoids derivative kick on setpoint changes).
                           Should be d(measurement)/dt.

        Returns
        -------
        float : Controller output, clamped to [output_min, output_max]
        """
        error = setpoint - measurement

        if self._last_t is None:
            self._last_t = t
            self._last_error = error
            # On first call: return P + FF only (no I or D yet)
            output = self.kp * error + self.kff * setpoint
            return max(self.output_min, min(self.output_max, output))

        dt = t - self._last_t
        if dt <= 0.0:
            return 0.0
        self._last_t = t

        # Proportional
        p_term = self.kp * error

        # Integral with anti-windup
        self._integrator += self.ki * error * dt
        self._integrator = max(-self.imax, min(self.imax, self._integrator))

        # Derivative
        if measurement_rate is not None:
            # Use measured rate (avoids derivative kick)
            raw_d = -measurement_rate
        else:
            raw_d = (error - self._last_error) / dt

        # Low-pass filter on derivative
        if self.d_lpf_hz > 0.0:
            alpha = self._lpf_alpha(dt, self.d_lpf_hz)
            self._d_filtered = alpha * raw_d + (1.0 - alpha) * self._d_filtered
        else:
            self._d_filtered = raw_d

        d_term = self.kd * self._d_filtered

        # Feed-forward
        ff_term = self.kff * setpoint

        # Total output
        output = p_term + self._integrator + d_term + ff_term

        # Clamp output
        output_clamped = max(self.output_min, min(self.output_max, output))

        # Back-calculation anti-windup: reduce integrator if output is saturated
        if self.ki > 0.0:
            saturation_error = output_clamped - output
            self._integrator += saturation_error * 0.1  # back-calc gain

        self._last_error = error
        return output_clamped

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _lpf_alpha(dt: float, cutoff_hz: float) -> float:
        """First-order low-pass filter coefficient."""
        tau = 1.0 / (2.0 * math.pi * cutoff_hz)
        return dt / (dt + tau)

    def reset(self) -> None:
        """Reset integrator and derivative state."""
        self._integrator = 0.0
        self._last_error = 0.0
        self._d_filtered = 0.0
        self._last_t = None

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def integrator(self) -> float:
        return self._integrator

    @property
    def d_filtered(self) -> float:
        return self._d_filtered

    def __repr__(self) -> str:
        return (
            f"PIDController(kp={self.kp}, ki={self.ki}, kd={self.kd}, "
            f"kff={self.kff}, imax={self.imax})"
        )
