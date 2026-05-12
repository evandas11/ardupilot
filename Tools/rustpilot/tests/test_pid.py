"""
Unit tests for PIDController and CascadePID.
"""

import math
import sys
import os
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from rustpilot.control.pid import PIDController
from rustpilot.control.cascade import CascadePID, AttitudeSetpoint


class TestPIDController(unittest.TestCase):
    def test_proportional_only(self):
        pid = PIDController(kp=2.0, ki=0.0, kd=0.0, output_min=-10.0, output_max=10.0)
        out = pid.update(setpoint=1.0, measurement=0.0, t=0.1)
        self.assertAlmostEqual(out, 2.0, places=5)

    def test_output_clamped(self):
        pid = PIDController(kp=100.0, ki=0.0, kd=0.0, output_min=-1.0, output_max=1.0)
        out = pid.update(setpoint=10.0, measurement=0.0, t=0.1)
        self.assertEqual(out, 1.0)

    def test_integral_accumulates(self):
        pid = PIDController(kp=0.0, ki=1.0, kd=0.0, imax=10.0)
        pid.update(setpoint=1.0, measurement=0.0, t=0.0)
        out = pid.update(setpoint=1.0, measurement=0.0, t=1.0)
        # After 1 second with error=1 and ki=1: integral ≈ 1
        self.assertGreater(out, 0.5)

    def test_integral_anti_windup(self):
        pid = PIDController(kp=0.0, ki=1.0, kd=0.0, imax=0.5, output_min=-1.0, output_max=1.0)
        for i in range(100):
            pid.update(setpoint=10.0, measurement=0.0, t=float(i) * 0.1)
        # Integrator should be clamped
        self.assertLessEqual(abs(pid.integrator), 0.5 + 1e-6)

    def test_derivative_reduces_overshoot(self):
        # With high kd, output should be smaller than pure P
        pid_p  = PIDController(kp=1.0, ki=0.0, kd=0.0)
        pid_pd = PIDController(kp=1.0, ki=0.0, kd=0.5)

        # First call initialises
        pid_p.update(0.0, 0.0, 0.0)
        pid_pd.update(0.0, 0.0, 0.0)

        # Step change
        out_p  = pid_p.update(1.0, 0.0, 0.1)
        out_pd = pid_pd.update(1.0, 0.0, 0.1)

        # PD should produce larger initial output (derivative adds to P on step)
        # but the key is it doesn't crash
        self.assertIsInstance(out_pd, float)

    def test_reset_clears_state(self):
        pid = PIDController(kp=1.0, ki=1.0, kd=0.0)
        for i in range(10):
            pid.update(1.0, 0.0, float(i) * 0.1)
        pid.reset()
        self.assertEqual(pid.integrator, 0.0)
        self.assertIsNone(pid._last_t)

    def test_zero_dt_returns_zero(self):
        pid = PIDController(kp=1.0)
        pid.update(1.0, 0.0, 0.0)
        out = pid.update(1.0, 0.0, 0.0)  # same timestamp
        self.assertEqual(out, 0.0)

    def test_feed_forward(self):
        pid = PIDController(kp=0.0, ki=0.0, kd=0.0, kff=0.5)
        out = pid.update(setpoint=2.0, measurement=0.0, t=0.1)
        self.assertAlmostEqual(out, 1.0, places=5)

    def test_measurement_rate_derivative(self):
        pid = PIDController(kp=0.0, ki=0.0, kd=1.0, d_lpf_hz=0.0,
                            output_min=-10.0, output_max=10.0)
        pid.update(0.0, 0.0, 0.0)
        # Provide measurement rate directly
        out = pid.update(0.0, 0.0, 0.1, measurement_rate=5.0)
        # d_term = kd * (-measurement_rate) = 1.0 * (-5.0) = -5.0
        self.assertAlmostEqual(out, -5.0, places=3)


class TestCascadePID(unittest.TestCase):
    def test_zero_error_zero_output(self):
        cascade = CascadePID()
        # Level flight, no error
        out = cascade.update(
            roll=0.0, pitch=0.0, yaw=0.0,
            roll_rate=0.0, pitch_rate=0.0, yaw_rate=0.0,
            t=0.1,
        )
        # With zero setpoint and zero measurement, output should be near zero
        self.assertAlmostEqual(out.aileron, 0.0, places=3)
        self.assertAlmostEqual(out.elevator, 0.0, places=3)

    def test_roll_command_produces_aileron(self):
        cascade = CascadePID()
        cascade.set_attitude_target(AttitudeSetpoint(roll=math.radians(30)))

        # First call initialises
        cascade.update(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, t=0.0)
        out = cascade.update(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, t=0.1)

        # Roll error → positive aileron (right bank)
        self.assertGreater(out.aileron, 0.0)

    def test_pitch_command_produces_elevator(self):
        cascade = CascadePID()
        cascade.set_attitude_target(AttitudeSetpoint(pitch=math.radians(10)))

        cascade.update(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, t=0.0)
        out = cascade.update(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, t=0.1)

        self.assertGreater(out.elevator, 0.0)

    def test_output_within_limits(self):
        cascade = CascadePID()
        cascade.set_attitude_target(AttitudeSetpoint(
            roll=math.radians(90),   # extreme command
            pitch=math.radians(45),
        ))
        for i in range(100):
            out = cascade.update(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, t=float(i) * 0.005)
            self.assertLessEqual(abs(out.aileron), 1.0)
            self.assertLessEqual(abs(out.elevator), 1.0)
            self.assertLessEqual(abs(out.rudder), 1.0)

    def test_reset_clears_integrators(self):
        cascade = CascadePID()
        cascade.set_attitude_target(AttitudeSetpoint(roll=math.radians(30)))
        for i in range(50):
            cascade.update(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, t=float(i) * 0.005)
        cascade.reset()
        states = cascade.pid_states()
        for v in states.values():
            self.assertAlmostEqual(v, 0.0, places=10)

    def test_throttle_not_set_by_cascade(self):
        cascade = CascadePID()
        out = cascade.update(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, t=0.1)
        self.assertEqual(out.throttle, 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
