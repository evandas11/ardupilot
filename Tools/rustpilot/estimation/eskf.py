"""
Error-State Extended Kalman Filter (ES-EKF)
============================================

12-state formulation:
  Nominal state  : R_bn (SO(3)), v_ned, p_ned, b_g
  Error state    : δφ, δv, δp, δb_g  (all in R³, total 12 dims)

Predict step  : ~200 Hz  (driven by IMU)
GPS update    : ~5-10 Hz
Baro update   : ~50 Hz

After each measurement update the error state is injected into the
nominal state and reset to zero (the "reset" step of ES-EKF).

References
----------
  Sola, J. (2017). "A micro Lie theory for state estimation in robotics."
  Madyastha et al. (2011). "Extended Kalman filter vs. error state Kalman filter."
"""

from __future__ import annotations

import math
import numpy as np
from typing import Optional

from rustpilot.estimation.state import NominalState, ErrorState
from rustpilot.hal.base import ImuSample, GpsSample, BaroSample


# ---------------------------------------------------------------------------
# SO(3) utilities
# ---------------------------------------------------------------------------

def skew(v: np.ndarray) -> np.ndarray:
    """3×3 skew-symmetric matrix from a 3-vector."""
    return np.array([
        [ 0.0,  -v[2],  v[1]],
        [ v[2],  0.0,  -v[0]],
        [-v[1],  v[0],  0.0 ],
    ])


def exp_so3(phi: np.ndarray) -> np.ndarray:
    """
    Rodrigues' rotation formula: R = exp([φ]×)
    Maps a rotation vector φ ∈ R³ to a rotation matrix R ∈ SO(3).
    """
    angle = np.linalg.norm(phi)
    if angle < 1e-10:
        return np.eye(3) + skew(phi)
    axis = phi / angle
    K = skew(axis)
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def geodetic_to_ned(
    lat: float, lon: float, alt: float,
    lat0: float, lon0: float, alt0: float,
) -> np.ndarray:
    """
    Convert geodetic (lat/lon/alt) to NED position relative to home.
    Uses flat-Earth approximation (valid for distances < ~100 km).
    """
    R_earth = 6378137.0  # WGS-84 equatorial radius (m)
    d_lat = math.radians(lat - lat0)
    d_lon = math.radians(lon - lon0)
    lat_r = math.radians(lat0)
    north = d_lat * R_earth
    east  = d_lon * R_earth * math.cos(lat_r)
    down  = -(alt - alt0)
    return np.array([north, east, down])


# ---------------------------------------------------------------------------
# ES-EKF
# ---------------------------------------------------------------------------

class ErrorStateEKF:
    """
    12-state Error-State Extended Kalman Filter for fixed-wing UAV navigation.

    Parameters
    ----------
    sigma_gyro      : Gyro noise density (rad/s/√Hz)
    sigma_accel     : Accel noise density (m/s²/√Hz)
    sigma_gyro_bias : Gyro bias random walk (rad/s²/√Hz)
    sigma_gps_pos   : GPS position noise (m, 1-sigma)
    sigma_gps_vel   : GPS velocity noise (m/s, 1-sigma)
    sigma_baro      : Barometer altitude noise (m, 1-sigma)
    """

    N = 12  # error-state dimension

    def __init__(
        self,
        sigma_gyro:      float = 0.005,
        sigma_accel:     float = 0.1,
        sigma_gyro_bias: float = 1e-5,
        sigma_gps_pos:   float = 2.0,
        sigma_gps_vel:   float = 0.3,
        sigma_baro:      float = 1.0,
    ) -> None:
        self._sg  = sigma_gyro
        self._sa  = sigma_accel
        self._sgb = sigma_gyro_bias
        self._sgp = sigma_gps_pos
        self._sgv = sigma_gps_vel
        self._sb  = sigma_baro

        # Nominal state
        self.nom = NominalState()

        # Error-state covariance P (12×12)
        self.P = np.diag([
            0.01, 0.01, 0.01,   # δφ  (rad²)
            0.1,  0.1,  0.1,    # δv  (m/s)²
            1.0,  1.0,  1.0,    # δp  (m²)
            1e-4, 1e-4, 1e-4,   # δb_g (rad/s)²
        ])

        # Error state (always near zero between updates)
        self.err = ErrorState()

        # Home position for geodetic→NED conversion
        self._home_lat: Optional[float] = None
        self._home_lon: Optional[float] = None
        self._home_alt: Optional[float] = None

        # Orthonormalisation counter
        self._ortho_counter = 0
        self._ortho_interval = 1000  # steps

        # Gravity vector (NED)
        self._g_ned = np.array([0.0, 0.0, 9.80665])

        # Last IMU timestamp for dt computation
        self._last_imu_t: Optional[float] = None

        # Initialised flag
        self._initialised = False

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def initialise_from_gps(self, gps: GpsSample) -> None:
        """
        Set home position and initialise nominal state from first GPS fix.
        """
        self._home_lat = gps.lat
        self._home_lon = gps.lon
        self._home_alt = gps.alt_amsl
        self.nom.v_ned = np.array([gps.vel_n, gps.vel_e, gps.vel_d])
        self.nom.p_ned = np.zeros(3)
        self._initialised = True

    @property
    def is_initialised(self) -> bool:
        return self._initialised

    # ------------------------------------------------------------------
    # Predict step (IMU driven, ~200 Hz)
    # ------------------------------------------------------------------

    def predict(self, imu: ImuSample) -> None:
        """
        Propagate nominal state and error-state covariance using IMU data.
        """
        if not self._initialised:
            return

        t = imu.timestamp
        if self._last_imu_t is None:
            self._last_imu_t = t
            return
        dt = t - self._last_imu_t
        if dt <= 0.0 or dt > 0.1:
            self._last_imu_t = t
            return
        self._last_imu_t = t

        # Bias-corrected measurements
        omega = np.array(imu.gyro) - self.nom.b_g   # rad/s
        a_b   = np.array(imu.accel)                  # m/s² in body frame

        R = self.nom.R_bn

        # ------------------------------------------------------------------
        # Nominal state propagation
        # ------------------------------------------------------------------
        # Attitude: R_new = R * exp([ω·dt]×)
        dR = exp_so3(omega * dt)
        self.nom.R_bn = R @ dR

        # Velocity: v_new = v + (R*a_b - g) * dt
        a_ned = R @ a_b - self._g_ned
        self.nom.v_ned = self.nom.v_ned + a_ned * dt

        # Position: p_new = p + v * dt  (midpoint would be more accurate)
        self.nom.p_ned = self.nom.p_ned + self.nom.v_ned * dt

        # ------------------------------------------------------------------
        # Error-state covariance propagation  P = F*P*Fᵀ + Q
        # ------------------------------------------------------------------
        # Linearised transition matrix F (12×12)
        F = self._build_F(R, a_b, omega, dt)

        # Process noise matrix Q
        Q = self._build_Q(dt)

        self.P = F @ self.P @ F.T + Q

        # ------------------------------------------------------------------
        # Periodic orthonormalisation
        # ------------------------------------------------------------------
        self._ortho_counter += 1
        if self._ortho_counter >= self._ortho_interval:
            self.nom.orthonormalise()
            self._ortho_counter = 0

    def _build_F(
        self,
        R: np.ndarray,
        a_b: np.ndarray,
        omega: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """
        Build the 12×12 linearised state transition matrix.

        Continuous-time Jacobian (first-order Euler discretisation):
          F_c = [[−[ω]×,  0,  0,  −I ],
                 [−R[a]×, 0,  0,   0 ],
                 [  0,    I,  0,   0 ],
                 [  0,    0,  0,   0 ]]
        F_d ≈ I + F_c * dt
        """
        F = np.eye(self.N)

        # δφ row: ∂δφ/∂δφ = −[ω]×·dt,  ∂δφ/∂δb_g = −I·dt
        F[0:3, 0:3] = np.eye(3) - skew(omega) * dt
        F[0:3, 9:12] = -np.eye(3) * dt

        # δv row: ∂δv/∂δφ = −R[a_b]×·dt,  ∂δv/∂δv = I
        F[3:6, 0:3] = -R @ skew(a_b) * dt

        # δp row: ∂δp/∂δv = I·dt
        F[6:9, 3:6] = np.eye(3) * dt

        # δb_g row: random walk → identity (no coupling)
        # (already set by np.eye initialisation)

        return F

    def _build_Q(self, dt: float) -> np.ndarray:
        """
        Build the 12×12 discrete process noise covariance matrix.
        """
        Q = np.zeros((self.N, self.N))
        sg2  = (self._sg  * dt) ** 2
        sa2  = (self._sa  * dt) ** 2
        sgb2 = (self._sgb * dt) ** 2

        Q[0:3, 0:3]   = np.eye(3) * sg2   # attitude noise from gyro
        Q[3:6, 3:6]   = np.eye(3) * sa2   # velocity noise from accel
        Q[9:12, 9:12] = np.eye(3) * sgb2  # gyro bias random walk
        return Q

    # ------------------------------------------------------------------
    # GPS update (~5-10 Hz)
    # ------------------------------------------------------------------

    def update_gps(self, gps: GpsSample) -> None:
        """
        Fuse a GPS position + velocity measurement.
        Observation: z = [p_ned_meas; v_ned_meas]  (6-dim)
        """
        if not self._initialised:
            self.initialise_from_gps(gps)
            return

        # Convert geodetic to NED
        p_meas = geodetic_to_ned(
            gps.lat, gps.lon, gps.alt_amsl,
            self._home_lat, self._home_lon, self._home_alt,
        )
        v_meas = np.array([gps.vel_n, gps.vel_e, gps.vel_d])

        # Innovation
        z = np.concatenate([
            p_meas - self.nom.p_ned,
            v_meas - self.nom.v_ned,
        ])

        # Observation matrix H (6×12): maps error state to position+velocity
        H = np.zeros((6, self.N))
        H[0:3, 6:9]  = np.eye(3)   # δp
        H[3:6, 3:6]  = np.eye(3)   # δv

        # Measurement noise
        sp2 = self._sgp ** 2
        sv2 = self._sgv ** 2
        R_gps = np.diag([sp2, sp2, sp2 * 2, sv2, sv2, sv2 * 1.5])

        self._measurement_update(z, H, R_gps)

    # ------------------------------------------------------------------
    # Barometer update (~50 Hz)
    # ------------------------------------------------------------------

    def update_baro(self, baro: BaroSample) -> None:
        """
        Fuse a barometer altitude measurement.
        Observation: z = [−p_ned[2] − alt_meas]  (1-dim, NED down is positive)
        """
        if not self._initialised:
            return

        alt_meas = baro.altitude_m
        # NED down: p_ned[2] = −altitude
        alt_nom = -self.nom.p_ned[2] + (self._home_alt or 0.0)
        z = np.array([alt_meas - alt_nom])

        # H: only the down component of position (index 8, negated)
        H = np.zeros((1, self.N))
        H[0, 8] = -1.0  # ∂alt/∂p_D = −1

        R_baro = np.array([[self._sb ** 2]])

        self._measurement_update(z, H, R_baro)

    # ------------------------------------------------------------------
    # Generic EKF measurement update + error injection + reset
    # ------------------------------------------------------------------

    def _measurement_update(
        self,
        z: np.ndarray,
        H: np.ndarray,
        R_meas: np.ndarray,
    ) -> None:
        """
        Standard EKF update:
          S = H*P*Hᵀ + R
          K = P*Hᵀ*S⁻¹
          δx = K*z
          P  = (I − K*H)*P

        Then inject error into nominal state and reset error to zero.
        """
        S = H @ self.P @ H.T + R_meas
        K = self.P @ H.T @ np.linalg.inv(S)

        dx = K @ z
        self.err.vec = dx

        # Joseph form for numerical stability
        I_KH = np.eye(self.N) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_meas @ K.T

        # Inject error into nominal state
        self._inject_and_reset()

    def _inject_and_reset(self) -> None:
        """
        Inject error-state correction into nominal state, then reset error to zero.

        Attitude injection: R_new = R * exp([δφ]×)
        Velocity injection: v_new = v + δv
        Position injection: p_new = p + δp
        Bias injection:     b_new = b + δb_g
        """
        dx = self.err.vec

        # Attitude
        d_phi = dx[0:3]
        self.nom.R_bn = self.nom.R_bn @ exp_so3(d_phi)

        # Velocity
        self.nom.v_ned += dx[3:6]

        # Position
        self.nom.p_ned += dx[6:9]

        # Gyro bias
        self.nom.b_g += dx[9:12]

        # Reset error state
        self.err.reset()

        # Covariance reset (G matrix, identity for small angles)
        # For full ES-EKF correctness we should apply the G reset matrix,
        # but for small errors the identity approximation is sufficient.

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    @property
    def attitude_euler_deg(self) -> tuple[float, float, float]:
        """(roll, pitch, yaw) in degrees."""
        return self.nom.euler_deg

    @property
    def velocity_ned(self) -> np.ndarray:
        """Velocity in NED frame (m/s)."""
        return self.nom.v_ned.copy()

    @property
    def position_ned(self) -> np.ndarray:
        """Position in NED frame relative to home (m)."""
        return self.nom.p_ned.copy()

    @property
    def gyro_bias(self) -> np.ndarray:
        """Estimated gyro bias (rad/s)."""
        return self.nom.b_g.copy()

    @property
    def covariance(self) -> np.ndarray:
        """12×12 error-state covariance matrix."""
        return self.P.copy()

    @property
    def position_uncertainty_m(self) -> np.ndarray:
        """1-sigma position uncertainty (m) in NED."""
        return np.sqrt(np.diag(self.P[6:9, 6:9]))

    @property
    def velocity_uncertainty_ms(self) -> np.ndarray:
        """1-sigma velocity uncertainty (m/s) in NED."""
        return np.sqrt(np.diag(self.P[3:6, 3:6]))
