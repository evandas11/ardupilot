"""
Tests for flightaxis_client.py — no RealFlight required.
"""

import math
import unittest

from aero3d.flightaxis_client import (
    FlightAxisClient,
    FlightState,
    RCInput,
    _quaternion_to_euler,
    _get_text,
)
import xml.etree.ElementTree as ET


class TestRCInput(unittest.TestCase):

    def test_neutral_pwm(self):
        rc = RCInput(throttle=0.5, aileron=0.0, elevator=0.0, rudder=0.0)
        pwm = rc.to_pwm()
        self.assertEqual(pwm["aileron"], 1500)
        self.assertEqual(pwm["elevator"], 1500)
        self.assertEqual(pwm["rudder"], 1500)
        self.assertEqual(pwm["throttle"], 1500)

    def test_full_throttle_pwm(self):
        rc = RCInput(throttle=1.0)
        self.assertEqual(rc.to_pwm()["throttle"], 2000)

    def test_idle_throttle_pwm(self):
        rc = RCInput(throttle=0.0)
        self.assertEqual(rc.to_pwm()["throttle"], 1000)

    def test_full_aileron_right(self):
        rc = RCInput(aileron=1.0)
        self.assertEqual(rc.to_pwm()["aileron"], 2000)

    def test_full_aileron_left(self):
        rc = RCInput(aileron=-1.0)
        self.assertEqual(rc.to_pwm()["aileron"], 1000)


class TestQuaternionToEuler(unittest.TestCase):

    def test_identity(self):
        roll, pitch, yaw = _quaternion_to_euler(1.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(roll, 0.0, places=5)
        self.assertAlmostEqual(pitch, 0.0, places=5)
        self.assertAlmostEqual(yaw, 0.0, places=5)

    def test_90_roll(self):
        # 90° roll: q = (cos45°, sin45°, 0, 0)
        c = math.cos(math.pi / 4)
        s = math.sin(math.pi / 4)
        roll, pitch, yaw = _quaternion_to_euler(c, s, 0.0, 0.0)
        self.assertAlmostEqual(roll, math.pi / 2, places=4)
        self.assertAlmostEqual(pitch, 0.0, places=4)
        self.assertAlmostEqual(yaw, 0.0, places=4)

    def test_90_pitch(self):
        c = math.cos(math.pi / 4)
        s = math.sin(math.pi / 4)
        roll, pitch, yaw = _quaternion_to_euler(c, 0.0, s, 0.0)
        self.assertAlmostEqual(pitch, math.pi / 2, places=4)

    def test_inverted(self):
        # 180° roll (inverted)
        roll, pitch, yaw = _quaternion_to_euler(0.0, 1.0, 0.0, 0.0)
        self.assertAlmostEqual(abs(roll), math.pi, places=4)

    def test_hover_attitude(self):
        # 90° pitch (hover): q = (cos45°, 0, sin45°, 0)
        c = math.cos(math.pi / 4)
        s = math.sin(math.pi / 4)
        roll, pitch, yaw = _quaternion_to_euler(c, 0.0, s, 0.0)
        self.assertAlmostEqual(pitch, math.pi / 2, places=4)


class TestFlightState(unittest.TestCase):

    def test_state_vector_length(self):
        state = FlightState()
        vec = state.to_state_vector()
        self.assertEqual(len(vec), 15)

    def test_state_vector_types(self):
        state = FlightState(
            roll_rad=0.1, pitch_rad=1.5, yaw_rad=-0.3,
            roll_rate_rads=0.5, pitch_rate_rads=-0.2, yaw_rate_rads=0.1,
            airspeed_ms=5.0, altitude_m=10.0,
            accel_x_ms2=0.1, accel_y_ms2=-0.2, accel_z_ms2=9.8,
            throttle_pct=0.7,
            rc_in=RCInput(aileron=0.3, elevator=-0.1, rudder=0.0),
        )
        vec = state.to_state_vector()
        for v in vec:
            self.assertIsInstance(v, float)

    def test_state_vector_values(self):
        rc = RCInput(throttle=0.8, aileron=0.5, elevator=-0.3, rudder=0.1)
        state = FlightState(
            roll_rad=0.2, pitch_rad=1.4, yaw_rad=0.0,
            airspeed_ms=3.0, altitude_m=15.0,
            throttle_pct=0.8,
            rc_in=rc,
        )
        vec = state.to_state_vector()
        self.assertAlmostEqual(vec[0], 0.2)   # roll_rad
        self.assertAlmostEqual(vec[1], 1.4)   # pitch_rad
        self.assertAlmostEqual(vec[6], 3.0)   # airspeed_ms
        self.assertAlmostEqual(vec[7], 15.0)  # altitude_m
        self.assertAlmostEqual(vec[11], 0.8)  # throttle_pct
        self.assertAlmostEqual(vec[12], 0.5)  # prev aileron
        self.assertAlmostEqual(vec[13], -0.3) # prev elevator
        self.assertAlmostEqual(vec[14], 0.1)  # prev rudder


class TestGetText(unittest.TestCase):

    def test_existing_tag(self):
        xml = "<root><m-altitudeASL>123.45</m-altitudeASL></root>"
        root = ET.fromstring(xml)
        val = _get_text(root, "m-altitudeASL")
        self.assertAlmostEqual(val, 123.45)

    def test_missing_tag(self):
        xml = "<root><other>1.0</other></root>"
        root = ET.fromstring(xml)
        val = _get_text(root, "m-altitudeASL", default=99.0)
        self.assertAlmostEqual(val, 99.0)

    def test_namespaced_tag(self):
        xml = '<root xmlns:ns="http://example.com"><ns:m-rollRate>2.5</ns:m-rollRate></root>'
        root = ET.fromstring(xml)
        val = _get_text(root, "m-rollRate")
        self.assertAlmostEqual(val, 2.5)


if __name__ == "__main__":
    unittest.main()
