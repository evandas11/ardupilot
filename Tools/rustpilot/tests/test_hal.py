"""
Unit tests for the HAL layer (MockHal and base data-classes).
"""

import math
import sys
import os
import time
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from rustpilot.hal.base import (
    ImuSample, GpsSample, BaroSample, AirspeedSample, ActuatorOutputs
)
from rustpilot.hal.mock import MockHal


class TestImuSample(unittest.TestCase):
    def test_gyro_property(self):
        imu = ImuSample(0.0, 0.1, 0.2, 0.3, 0.0, 0.0, 9.8)
        self.assertEqual(imu.gyro, (0.1, 0.2, 0.3))

    def test_accel_property(self):
        imu = ImuSample(0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0)
        self.assertEqual(imu.accel, (1.0, 2.0, 3.0))


class TestBaroSample(unittest.TestCase):
    def test_altitude_at_sea_level(self):
        baro = BaroSample(0.0, pressure=101325.0, temperature=15.0)
        self.assertAlmostEqual(baro.altitude_m, 0.0, delta=1.0)

    def test_altitude_at_1000m(self):
        # ISA pressure at 1000 m ≈ 89875 Pa
        baro = BaroSample(0.0, pressure=89875.0, temperature=8.5)
        self.assertAlmostEqual(baro.altitude_m, 1000.0, delta=20.0)

    def test_altitude_increases_as_pressure_decreases(self):
        baro_low  = BaroSample(0.0, pressure=101325.0, temperature=15.0)
        baro_high = BaroSample(0.0, pressure=80000.0,  temperature=5.0)
        self.assertGreater(baro_high.altitude_m, baro_low.altitude_m)


class TestAirspeedSample(unittest.TestCase):
    def test_zero_dp_zero_airspeed(self):
        asp = AirspeedSample(0.0, diff_pressure=0.0, temperature=15.0)
        self.assertAlmostEqual(asp.airspeed_ms, 0.0, places=5)

    def test_known_airspeed(self):
        # v = 22 m/s → dp = 0.5 * 1.225 * 22² = 296.45 Pa
        rho = 1.225
        v = 22.0
        dp = 0.5 * rho * v ** 2
        asp = AirspeedSample(0.0, diff_pressure=dp, temperature=15.0)
        self.assertAlmostEqual(asp.airspeed_ms, v, delta=0.01)

    def test_negative_dp_clamped(self):
        asp = AirspeedSample(0.0, diff_pressure=-10.0, temperature=15.0)
        self.assertAlmostEqual(asp.airspeed_ms, 0.0, places=5)


class TestActuatorOutputs(unittest.TestCase):
    def test_defaults(self):
        out = ActuatorOutputs()
        self.assertEqual(out.throttle, 0.0)
        self.assertEqual(out.aileron, 0.0)
        self.assertEqual(out.elevator, 0.0)
        self.assertEqual(out.rudder, 0.0)
        self.assertEqual(len(out.aux), 8)

    def test_aux_independent(self):
        a = ActuatorOutputs()
        b = ActuatorOutputs()
        a.aux[0] = 1.0
        self.assertEqual(b.aux[0], 0.0)


class TestMockHal(unittest.TestCase):
    def setUp(self):
        self.hal = MockHal(
            imu_rate_hz=200.0,
            gps_rate_hz=5.0,
            baro_rate_hz=50.0,
            airspeed_ms=22.0,
            altitude_m=100.0,
            noise_seed=0,
        )
        self.hal.connect()

    def tearDown(self):
        self.hal.disconnect()

    def test_connect_sets_connected(self):
        self.assertTrue(self.hal.is_connected)

    def test_disconnect_clears_connected(self):
        self.hal.disconnect()
        self.assertFalse(self.hal.is_connected)

    def test_time_now_increases(self):
        t0 = self.hal.time_now()
        time.sleep(0.01)
        t1 = self.hal.time_now()
        self.assertGreater(t1, t0)

    def test_imu_returns_sample_after_interval(self):
        # Wait for at least one IMU interval (5 ms at 200 Hz)
        time.sleep(0.01)
        imu = self.hal.read_imu()
        self.assertIsNotNone(imu)
        self.assertIsInstance(imu.gyro_x, float)

    def test_imu_returns_none_before_interval(self):
        # Read once to reset timer
        time.sleep(0.01)
        self.hal.read_imu()
        # Immediately read again – should be None
        imu = self.hal.read_imu()
        self.assertIsNone(imu)

    def test_gps_returns_sample_after_interval(self):
        time.sleep(0.25)  # GPS at 5 Hz = 200 ms interval
        gps = self.hal.read_gps()
        self.assertIsNotNone(gps)
        self.assertEqual(gps.fix_type, 3)

    def test_baro_returns_sample_after_interval(self):
        time.sleep(0.025)  # Baro at 50 Hz = 20 ms interval
        baro = self.hal.read_baro()
        self.assertIsNotNone(baro)
        self.assertGreater(baro.pressure, 0.0)

    def test_baro_altitude_near_target(self):
        time.sleep(0.025)
        baro = self.hal.read_baro()
        if baro:
            self.assertAlmostEqual(baro.altitude_m, 100.0, delta=5.0)

    def test_imu_accel_near_gravity(self):
        time.sleep(0.01)
        imu = self.hal.read_imu()
        if imu:
            # In level flight, accel_z ≈ g
            self.assertAlmostEqual(imu.accel_z, 9.80665, delta=0.5)

    def test_write_actuators_does_not_crash(self):
        out = ActuatorOutputs(throttle=0.5, aileron=0.1, elevator=-0.05, rudder=0.0)
        self.hal.write_actuators(out)  # should not raise

    def test_home_position(self):
        self.hal.set_home(-43.5, 172.5, 10.0)
        lat, lon, alt = self.hal.get_home()
        self.assertAlmostEqual(lat, -43.5)
        self.assertAlmostEqual(lon, 172.5)
        self.assertAlmostEqual(alt, 10.0)

    def test_gps_vel_near_airspeed(self):
        time.sleep(0.25)
        gps = self.hal.read_gps()
        if gps:
            # Aircraft flying north at airspeed
            self.assertAlmostEqual(gps.vel_n, 22.0, delta=1.0)


class TestGpsSample(unittest.TestCase):
    def test_vel_ned_property(self):
        gps = GpsSample(0.0, -43.5, 172.5, 100.0, 10.0, 5.0, -1.0)
        self.assertEqual(gps.vel_ned, (10.0, 5.0, -1.0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
