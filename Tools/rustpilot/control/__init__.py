"""
Control layer – Cascade PID for fixed-wing attitude and rate control.

Architecture
------------
  Outer loop (attitude):  roll_cmd, pitch_cmd → roll_rate_cmd, pitch_rate_cmd
  Inner loop (rate):      rate_cmd → aileron, elevator, rudder deflections

Both loops run at the IMU rate (~200 Hz).  The attitude setpoints come
from the navigation layer at a lower rate and are held between updates.
"""

from rustpilot.control.pid import PIDController
from rustpilot.control.cascade import CascadePID, AttitudeSetpoint, RateSetpoint

__all__ = ["PIDController", "CascadePID", "AttitudeSetpoint", "RateSetpoint"]
