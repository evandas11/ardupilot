"""
Nominal and error state containers for the Error-State EKF.
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass, field


@dataclass
class NominalState:
    """
    Nominal (reference) state stored on the appropriate manifolds.

    R_bn  : 3×3 rotation matrix, body→NED  (SO(3))
    v_ned : velocity in NED frame (m/s)
    p_ned : position in NED frame relative to home (m)
    b_g   : gyro bias estimate (rad/s)
    """
    R_bn:  np.ndarray = field(default_factory=lambda: np.eye(3))
    v_ned: np.ndarray = field(default_factory=lambda: np.zeros(3))
    p_ned: np.ndarray = field(default_factory=lambda: np.zeros(3))
    b_g:   np.ndarray = field(default_factory=lambda: np.zeros(3))

    def copy(self) -> 'NominalState':
        return NominalState(
            R_bn=self.R_bn.copy(),
            v_ned=self.v_ned.copy(),
            p_ned=self.p_ned.copy(),
            b_g=self.b_g.copy(),
        )

    # ------------------------------------------------------------------
    # Euler angles derived from R_bn
    # ------------------------------------------------------------------

    @property
    def roll_rad(self) -> float:
        """Roll angle (rad), positive right wing down."""
        return math.atan2(self.R_bn[2, 1], self.R_bn[2, 2])

    @property
    def pitch_rad(self) -> float:
        """Pitch angle (rad), positive nose up."""
        return math.asin(-self.R_bn[2, 0])

    @property
    def yaw_rad(self) -> float:
        """Yaw / heading (rad), 0 = North, positive clockwise."""
        return math.atan2(self.R_bn[1, 0], self.R_bn[0, 0])

    @property
    def euler_deg(self) -> tuple[float, float, float]:
        return (
            math.degrees(self.roll_rad),
            math.degrees(self.pitch_rad),
            math.degrees(self.yaw_rad),
        )

    # ------------------------------------------------------------------
    # SO(3) helpers
    # ------------------------------------------------------------------

    def orthonormalise(self) -> None:
        """
        Re-orthonormalise R_bn via SVD to prevent numerical drift.
        Should be called periodically (e.g. every 1000 IMU steps).
        """
        U, _, Vt = np.linalg.svd(self.R_bn)
        self.R_bn = U @ Vt
        # Ensure proper rotation (det = +1)
        if np.linalg.det(self.R_bn) < 0:
            self.R_bn[:, 2] *= -1


@dataclass
class ErrorState:
    """
    12-dimensional error state vector δx.

    Stored as a flat numpy array for efficient matrix operations.
    Indices:
      0:3   δφ   attitude error (rad)
      3:6   δv   velocity error NED (m/s)
      6:9   δp   position error NED (m)
      9:12  δb_g gyro bias error (rad/s)
    """
    vec: np.ndarray = field(default_factory=lambda: np.zeros(12))

    @property
    def d_phi(self) -> np.ndarray:
        return self.vec[0:3]

    @property
    def d_vel(self) -> np.ndarray:
        return self.vec[3:6]

    @property
    def d_pos(self) -> np.ndarray:
        return self.vec[6:9]

    @property
    def d_bias(self) -> np.ndarray:
        return self.vec[9:12]

    def reset(self) -> None:
        self.vec[:] = 0.0

    def copy(self) -> 'ErrorState':
        return ErrorState(vec=self.vec.copy())
