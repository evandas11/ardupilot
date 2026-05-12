"""
CascadePID – two-loop cascade controller for fixed-wing attitude control.

Outer loop (attitude):
  Inputs  : roll_cmd (rad), pitch_cmd (rad), yaw_cmd (rad)
  Outputs : roll_rate_cmd (rad/s), pitch_rate_cmd (rad/s), yaw_rate_cmd (rad/s)

Inner loop (rate):
  Inputs  : roll_rate_cmd, pitch_rate_cmd, yaw_rate_cmd
  Outputs : aileron [-1,+1], elevator [-1,+1], rudder [-1,+1]

The outer loop runs at the navigation update rate (~10-50 Hz) and the
inner loop runs at the IMU rate (~200 Hz).  In practice both are called
every IMU step; the outer loop simply holds its output between nav updates.

Default gains are tuned for a typical trainer-class fixed-wing (SA60 class).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rustpilot.control.pid import PIDController
from rustpilot.hal.base import ActuatorOutputs


@dataclass
class AttitudeSetpoint:
    """Desired attitude angles (radians)."""
    roll:  float = 0.0   # rad, positive right wing down
    pitch: float = 0.0   # rad, positive nose up
    yaw:   float = 0.0   # rad, 0 = North (heading hold)


@dataclass
class RateSetpoint:
    """Desired body angular rates (rad/s)."""
    roll_rate:  float = 0.0
    pitch_rate: float = 0.0
    yaw_rate:   float = 0.0


class CascadePID:
    """
    Two-loop cascade PID controller for fixed-wing attitude control.

    Parameters
    ----------
    All gains are keyword arguments with sensible defaults for a
    trainer-class fixed-wing aircraft.
    """

    def __init__(
        self,
        # Outer loop (attitude → rate command)
        roll_att_kp:   float = 6.5,
        pitch_att_kp:  float = 6.5,
        yaw_att_kp:    float = 4.0,
        # Inner loop (rate → surface deflection)
        roll_rate_kp:  float = 0.15,
        roll_rate_ki:  float = 0.10,
        roll_rate_kd:  float = 0.004,
        pitch_rate_kp: float = 0.10,
        pitch_rate_ki: float = 0.08,
        pitch_rate_kd: float = 0.003,
        yaw_rate_kp:   float = 0.08,
        yaw_rate_ki:   float = 0.05,
        yaw_rate_kd:   float = 0.002,
        # Limits
        max_roll_rate:  float = math.radians(120),  # rad/s
        max_pitch_rate: float = math.radians(60),
        max_yaw_rate:   float = math.radians(45),
        surface_limit:  float = 1.0,
        imax:           float = 0.4,
        d_lpf_hz:       float = 20.0,
    ) -> None:
        # ------------------------------------------------------------------
        # Outer loop: attitude error → rate command (P-only, no I/D needed)
        # ------------------------------------------------------------------
        self._roll_att  = PIDController(kp=roll_att_kp,  output_min=-max_roll_rate,  output_max=max_roll_rate)
        self._pitch_att = PIDController(kp=pitch_att_kp, output_min=-max_pitch_rate, output_max=max_pitch_rate)
        self._yaw_att   = PIDController(kp=yaw_att_kp,   output_min=-max_yaw_rate,   output_max=max_yaw_rate)

        # ------------------------------------------------------------------
        # Inner loop: rate error → surface deflection (full PID)
        # ------------------------------------------------------------------
        self._roll_rate  = PIDController(
            kp=roll_rate_kp,  ki=roll_rate_ki,  kd=roll_rate_kd,
            output_min=-surface_limit, output_max=surface_limit,
            imax=imax, d_lpf_hz=d_lpf_hz,
        )
        self._pitch_rate = PIDController(
            kp=pitch_rate_kp, ki=pitch_rate_ki, kd=pitch_rate_kd,
            output_min=-surface_limit, output_max=surface_limit,
            imax=imax, d_lpf_hz=d_lpf_hz,
        )
        self._yaw_rate   = PIDController(
            kp=yaw_rate_kp,   ki=yaw_rate_ki,   kd=yaw_rate_kd,
            output_min=-surface_limit, output_max=surface_limit,
            imax=imax, d_lpf_hz=d_lpf_hz,
        )

        self._att_sp = AttitudeSetpoint()
        self._rate_sp = RateSetpoint()

    # ------------------------------------------------------------------
    # Setpoint injection
    # ------------------------------------------------------------------

    def set_attitude_target(self, sp: AttitudeSetpoint) -> None:
        """Update the attitude setpoint (called by navigation layer)."""
        self._att_sp = sp

    def set_rate_target(self, sp: RateSetpoint) -> None:
        """Override rate setpoint directly (bypasses outer loop)."""
        self._rate_sp = sp

    # ------------------------------------------------------------------
    # Main update (called at IMU rate ~200 Hz)
    # ------------------------------------------------------------------

    def update(
        self,
        roll: float,
        pitch: float,
        yaw: float,
        roll_rate: float,
        pitch_rate: float,
        yaw_rate: float,
        t: float,
    ) -> ActuatorOutputs:
        """
        Compute actuator outputs from current attitude and rates.

        Parameters
        ----------
        roll, pitch, yaw        : Current Euler angles (rad)
        roll_rate, pitch_rate,
        yaw_rate                : Current body angular rates (rad/s)
        t                       : Current time (seconds)

        Returns
        -------
        ActuatorOutputs with aileron, elevator, rudder set.
        Throttle is NOT set here (handled by TECS).
        """
        # ------------------------------------------------------------------
        # Outer loop: attitude error → rate command
        # ------------------------------------------------------------------
        roll_rate_cmd  = self._roll_att.update(self._att_sp.roll,  roll,  t)
        pitch_rate_cmd = self._pitch_att.update(self._att_sp.pitch, pitch, t)

        # Yaw: wrap error to [-π, π]
        yaw_err = self._wrap_pi(self._att_sp.yaw - yaw)
        yaw_rate_cmd = self._yaw_att.update(yaw_err + yaw, yaw, t)

        # ------------------------------------------------------------------
        # Inner loop: rate error → surface deflection
        # ------------------------------------------------------------------
        aileron  = self._roll_rate.update(
            roll_rate_cmd, roll_rate, t,
            measurement_rate=roll_rate,
        )
        elevator = self._pitch_rate.update(
            pitch_rate_cmd, pitch_rate, t,
            measurement_rate=pitch_rate,
        )
        rudder   = self._yaw_rate.update(
            yaw_rate_cmd, yaw_rate, t,
            measurement_rate=yaw_rate,
        )

        return ActuatorOutputs(
            throttle=0.0,   # set by TECS
            aileron=aileron,
            elevator=elevator,
            rudder=rudder,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _wrap_pi(angle: float) -> float:
        """Wrap angle to [-π, π]."""
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def reset(self) -> None:
        """Reset all PID integrators (call on mode change or arm)."""
        for ctrl in (
            self._roll_att, self._pitch_att, self._yaw_att,
            self._roll_rate, self._pitch_rate, self._yaw_rate,
        ):
            ctrl.reset()

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def attitude_setpoint(self) -> AttitudeSetpoint:
        return self._att_sp

    @property
    def rate_setpoint(self) -> RateSetpoint:
        return self._rate_sp

    def pid_states(self) -> dict:
        """Return a dict of all PID integrator states for logging."""
        return {
            'roll_att_i':   self._roll_att.integrator,
            'pitch_att_i':  self._pitch_att.integrator,
            'yaw_att_i':    self._yaw_att.integrator,
            'roll_rate_i':  self._roll_rate.integrator,
            'pitch_rate_i': self._pitch_rate.integrator,
            'yaw_rate_i':   self._yaw_rate.integrator,
        }
