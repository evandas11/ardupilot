"""
Estimation layer – 12-state Error-State Extended Kalman Filter.

State vector (error-state, 12 dimensions):
  δφ   [0:3]  – attitude error (rotation vector, rad)
  δv   [3:6]  – velocity error NED (m/s)
  δp   [6:9]  – position error NED (m)
  δb_g [9:12] – gyro bias error (rad/s)

Nominal state (stored separately on SO(3) manifold):
  R_nom  – 3×3 rotation matrix (body→NED)
  v_nom  – velocity NED (m/s)
  p_nom  – position NED (m)
  b_g    – gyro bias estimate (rad/s)
"""

from rustpilot.estimation.eskf import ErrorStateEKF
from rustpilot.estimation.state import NominalState, ErrorState

__all__ = ["ErrorStateEKF", "NominalState", "ErrorState"]
