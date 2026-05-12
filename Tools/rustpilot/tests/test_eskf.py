"""
Unit tests for the 12-state Error-State EKF.

Tests:
  1. Initialisation from GPS
  2. Predict step – covariance grows with time
  3. GPS update – covariance shrinks, position converges
  4. Baro update – altitude converges
  5. Orthonormalisation – R stays on SO(3)
  6. Gyro bias estimation
"""

import math
import sys
import os
import unittest

# Allow running from any directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import numpy as np

from rustpilot.estimation.eskf import ErrorStateEKF, geodetic_to_ned, exp_so3, skew
from rustpilot.hal.base import ImuSample, GpsSample, BaroSample


def make_imu(t: float, gyro=(0.0, 0.0, 0.0), accel=(0.0, 0.0, 9.80665)) -> ImuSample:
    return ImuSample(
        timestamp=t,
        gyro_x=gyro[0], gyro_y=gyro[1], gyro_z=gyro[2],
        accel_x=accel[0], accel_y=accel[1], accel_z=accel[2],
    )


def make_gps(t: float, lat=-43.5, lon=172.5, alt=100.0,
             vn=22.0, ve=0.0, vd=0.0) -> GpsSample:
    return GpsSample(
        timestamp=t, lat=lat, lon=lon, alt_amsl=alt,
        vel_n=vn, vel_e=ve, vel_d=vd,
    )


def make_baro(t: float, alt=100.0) -> BaroSample:
    # Compute pressure from altitude
    P0 = 101325.0
    T0 = 288.15
    L  = 0.0065
    R  = 8.31446
    M  = 0.0289644
    g  = 9.80665
    pressure = P0 * (1.0 - L * alt / T0) ** (M * g / (R * L))
    return BaroSample(timestamp=t, pressure=pressure, temperature=15.0)


class TestSO3Utilities(unittest.TestCase):
    def test_skew_antisymmetric(self):
        v = np.array([1.0, 2.0, 3.0])
        K = skew(v)
        np.testing.assert_allclose(K + K.T, np.zeros((3, 3)), atol=1e-12)

    def test_exp_so3_identity(self):
        R = exp_so3(np.zeros(3))
        np.testing.assert_allclose(R, np.eye(3), atol=1e-10)

    def test_exp_so3_rotation_matrix(self):
        phi = np.array([0.1, 0.2, 0.3])
        R = exp_so3(phi)
        # Check orthogonality: R^T R = I
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-10)
        # Check det = +1
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=10)

    def test_exp_so3_90deg_roll(self):
        phi = np.array([math.pi / 2, 0.0, 0.0])
        R = exp_so3(phi)
        # After 90° roll, body Z should point in NED East direction
        self.assertAlmostEqual(abs(R[1, 2]), 1.0, places=10)

    def test_geodetic_to_ned_home(self):
        ned = geodetic_to_ned(-43.5, 172.5, 100.0, -43.5, 172.5, 100.0)
        np.testing.assert_allclose(ned, np.zeros(3), atol=1e-6)

    def test_geodetic_to_ned_north(self):
        # 1 degree north ≈ 111320 m
        ned = geodetic_to_ned(-42.5, 172.5, 100.0, -43.5, 172.5, 100.0)
        self.assertAlmostEqual(ned[0], 111320.0, delta=500.0)
        self.assertAlmostEqual(ned[1], 0.0, delta=10.0)


class TestEKFInitialisation(unittest.TestCase):
    def test_not_initialised_before_gps(self):
        ekf = ErrorStateEKF()
        self.assertFalse(ekf.is_initialised)

    def test_initialised_after_gps(self):
        ekf = ErrorStateEKF()
        ekf.update_gps(make_gps(0.0))
        self.assertTrue(ekf.is_initialised)

    def test_initial_position_zero(self):
        ekf = ErrorStateEKF()
        ekf.update_gps(make_gps(0.0))
        np.testing.assert_allclose(ekf.position_ned, np.zeros(3), atol=1e-6)

    def test_initial_velocity(self):
        ekf = ErrorStateEKF()
        ekf.update_gps(make_gps(0.0, vn=22.0, ve=0.0, vd=0.0))
        self.assertAlmostEqual(ekf.velocity_ned[0], 22.0, delta=0.1)


class TestEKFPredict(unittest.TestCase):
    def test_covariance_grows_with_time(self):
        ekf = ErrorStateEKF()
        ekf.update_gps(make_gps(0.0))
        P0 = ekf.covariance.copy()

        # Run 100 predict steps without updates
        for i in range(100):
            ekf.predict(make_imu(0.005 * (i + 1)))

        P1 = ekf.covariance
        # Diagonal should grow (uncertainty increases without measurements)
        self.assertTrue(np.all(np.diag(P1) >= np.diag(P0) - 1e-10))

    def test_predict_does_not_crash_uninitialised(self):
        ekf = ErrorStateEKF()
        # Should silently do nothing
        ekf.predict(make_imu(0.005))

    def test_position_propagates_with_velocity(self):
        ekf = ErrorStateEKF()
        ekf.update_gps(make_gps(0.0, vn=10.0, ve=0.0, vd=0.0))

        dt = 0.005
        for i in range(200):  # 1 second at 200 Hz
            ekf.predict(make_imu(dt * (i + 1), accel=(0.0, 0.0, 9.80665)))

        # After 1 second at 10 m/s north, position should be ~10 m north
        pos = ekf.position_ned
        self.assertAlmostEqual(pos[0], 10.0, delta=1.0)


class TestEKFGPSUpdate(unittest.TestCase):
    def test_gps_update_reduces_covariance(self):
        ekf = ErrorStateEKF()
        ekf.update_gps(make_gps(0.0))

        # Inflate covariance with predict steps
        for i in range(50):
            ekf.predict(make_imu(0.005 * (i + 1)))

        P_before = np.trace(ekf.covariance)

        # GPS update should reduce uncertainty
        ekf.update_gps(make_gps(0.25, vn=22.0))
        P_after = np.trace(ekf.covariance)

        self.assertLess(P_after, P_before)

    def test_gps_position_correction(self):
        ekf = ErrorStateEKF()
        ekf.update_gps(make_gps(0.0, lat=-43.5, lon=172.5, alt=100.0))

        # Drift position artificially
        ekf.nom.p_ned += np.array([50.0, 30.0, -5.0])

        # GPS update should pull position back
        ekf.update_gps(make_gps(1.0, lat=-43.5, lon=172.5, alt=100.0))

        pos = ekf.position_ned
        self.assertLess(abs(pos[0]), 50.0)  # should have moved toward 0


class TestEKFBaroUpdate(unittest.TestCase):
    def test_baro_update_reduces_altitude_uncertainty(self):
        ekf = ErrorStateEKF()
        ekf.update_gps(make_gps(0.0, alt=100.0))

        # Inflate altitude uncertainty
        for i in range(20):
            ekf.predict(make_imu(0.005 * (i + 1)))

        P_alt_before = ekf.P[8, 8]

        ekf.update_baro(make_baro(0.1, alt=100.0))

        P_alt_after = ekf.P[8, 8]
        self.assertLessEqual(P_alt_after, P_alt_before + 1e-6)


class TestOrthonormalisation(unittest.TestCase):
    def test_r_stays_orthonormal_after_many_steps(self):
        ekf = ErrorStateEKF()
        ekf.update_gps(make_gps(0.0))

        # Run 2000 predict steps (triggers orthonormalisation twice)
        for i in range(2000):
            ekf.predict(make_imu(0.005 * (i + 1), gyro=(0.01, 0.005, 0.002)))

        R = ekf.nom.R_bn
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-8)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=8)


class TestGyroBiasEstimation(unittest.TestCase):
    def test_bias_estimate_converges(self):
        """
        With a constant gyro bias and frequent GPS updates, the EKF
        should estimate a non-zero bias.
        """
        TRUE_BIAS = np.array([0.01, -0.005, 0.003])
        ekf = ErrorStateEKF(sigma_gyro_bias=1e-3)
        ekf.update_gps(make_gps(0.0))

        dt = 0.005
        for i in range(500):
            t = dt * (i + 1)
            imu = ImuSample(
                timestamp=t,
                gyro_x=TRUE_BIAS[0],
                gyro_y=TRUE_BIAS[1],
                gyro_z=TRUE_BIAS[2],
                accel_x=0.0, accel_y=0.0, accel_z=9.80665,
            )
            ekf.predict(imu)
            if i % 40 == 0:  # GPS at 5 Hz
                ekf.update_gps(make_gps(t))

        # Bias estimate should be non-zero and in the right direction
        bias = ekf.gyro_bias
        # At least the sign should match for the dominant axis
        self.assertGreater(bias[0] * TRUE_BIAS[0], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
