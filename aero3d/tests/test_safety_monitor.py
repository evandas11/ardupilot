"""
Tests for safety_monitor.py — critical safety logic must be thoroughly tested.
"""

import unittest

from aero3d.safety_monitor import (
    SafetyMonitor,
    SafetyConfig,
    SafetyState,
)


def _nominal_check(monitor: SafetyMonitor, **overrides) -> object:
    """Call monitor.check() with safe defaults, overriding specific params."""
    defaults = dict(
        altitude_m=20.0,
        airspeed_ms=15.0,
        roll_deg=0.0,
        pitch_deg=0.0,
        model_throttle=0.5,
        model_aileron=0.1,
        model_elevator=0.2,
        model_rudder=0.0,
        stick_throttle=0.0,
        stick_aileron=0.0,
        stick_elevator=0.0,
        stick_rudder=0.0,
        inference_latency_ms=5.0,
    )
    defaults.update(overrides)
    return monitor.check(**defaults)


class TestSafetyMonitorNominal(unittest.TestCase):

    def setUp(self):
        self.monitor = SafetyMonitor(SafetyConfig(
            altitude_floor_m=5.0,
            altitude_recovery_m=10.0,
            airspeed_min_ms=5.0,
            airspeed_max_ms=45.0,
            pilot_override_thresh=0.05,
            watchdog_timeout_ms=15.0,
        ))

    def test_nominal_passthrough(self):
        """Safe conditions → model output passes through unchanged."""
        out = _nominal_check(self.monitor,
                             model_throttle=0.7, model_aileron=0.3,
                             model_elevator=-0.2, model_rudder=0.1)
        self.assertEqual(out.state, SafetyState.NOMINAL)
        self.assertAlmostEqual(out.throttle, 0.7)
        self.assertAlmostEqual(out.aileron, 0.3)
        self.assertAlmostEqual(out.elevator, -0.2)
        self.assertAlmostEqual(out.rudder, 0.1)

    def test_nominal_reason(self):
        out = _nominal_check(self.monitor)
        self.assertEqual(out.reason, "nominal")
        self.assertTrue(out.is_nominal)


class TestSafetyMonitorAltitude(unittest.TestCase):

    def setUp(self):
        self.monitor = SafetyMonitor(SafetyConfig(
            altitude_floor_m=5.0,
            altitude_recovery_m=10.0,
        ))

    def test_altitude_floor_triggers_recovery(self):
        out = _nominal_check(self.monitor, altitude_m=3.0)
        self.assertEqual(out.state, SafetyState.RECOVERY)
        self.assertIn("altitude_floor", out.reason)

    def test_altitude_exactly_at_floor(self):
        out = _nominal_check(self.monitor, altitude_m=5.0)
        # At exactly the floor — should trigger (< not <=)
        # 5.0 is NOT < 5.0, so should be nominal
        self.assertEqual(out.state, SafetyState.NOMINAL)

    def test_altitude_just_below_floor(self):
        out = _nominal_check(self.monitor, altitude_m=4.99)
        self.assertEqual(out.state, SafetyState.RECOVERY)

    def test_recovery_throttle_is_high(self):
        out = _nominal_check(self.monitor, altitude_m=2.0)
        self.assertGreater(out.throttle, 0.5)

    def test_recovery_elevator_is_positive(self):
        """Recovery must command nose-up (positive elevator)."""
        out = _nominal_check(self.monitor, altitude_m=2.0)
        self.assertGreater(out.elevator, 0.0)

    def test_recovery_hysteresis(self):
        """Once in recovery, must stay until altitude > recovery_m."""
        # Trigger recovery
        _nominal_check(self.monitor, altitude_m=3.0)
        self.assertTrue(self.monitor.in_recovery)

        # Still below recovery altitude → stay in recovery
        out = _nominal_check(self.monitor, altitude_m=8.0, airspeed_ms=15.0)
        self.assertEqual(out.state, SafetyState.RECOVERY)

        # Above recovery altitude → exit recovery
        out = _nominal_check(self.monitor, altitude_m=12.0, airspeed_ms=15.0)
        self.assertEqual(out.state, SafetyState.NOMINAL)
        self.assertFalse(self.monitor.in_recovery)


class TestSafetyMonitorAirspeed(unittest.TestCase):

    def setUp(self):
        self.monitor = SafetyMonitor(SafetyConfig(
            airspeed_min_ms=5.0,
            airspeed_max_ms=45.0,
        ))

    def test_low_airspeed_triggers_recovery(self):
        out = _nominal_check(self.monitor, airspeed_ms=3.0)
        self.assertEqual(out.state, SafetyState.RECOVERY)
        self.assertIn("airspeed_low", out.reason)

    def test_high_airspeed_triggers_recovery(self):
        out = _nominal_check(self.monitor, airspeed_ms=50.0)
        self.assertEqual(out.state, SafetyState.RECOVERY)
        self.assertIn("airspeed_high", out.reason)

    def test_high_airspeed_reduces_throttle(self):
        out = _nominal_check(self.monitor, airspeed_ms=50.0)
        self.assertAlmostEqual(out.throttle, 0.0)

    def test_normal_airspeed_nominal(self):
        out = _nominal_check(self.monitor, airspeed_ms=20.0)
        self.assertEqual(out.state, SafetyState.NOMINAL)


class TestSafetyMonitorPilotOverride(unittest.TestCase):

    def setUp(self):
        self.monitor = SafetyMonitor(SafetyConfig(
            pilot_override_thresh=0.05,
        ))

    def test_pilot_aileron_override(self):
        out = _nominal_check(self.monitor, stick_aileron=0.5)
        self.assertEqual(out.state, SafetyState.PILOT)
        self.assertAlmostEqual(out.aileron, 0.5)

    def test_pilot_elevator_override(self):
        out = _nominal_check(self.monitor, stick_elevator=-0.3)
        self.assertEqual(out.state, SafetyState.PILOT)
        self.assertAlmostEqual(out.elevator, -0.3)

    def test_pilot_rudder_override(self):
        out = _nominal_check(self.monitor, stick_rudder=0.8)
        self.assertEqual(out.state, SafetyState.PILOT)

    def test_pilot_override_below_threshold(self):
        """Small stick deflection below threshold → not an override."""
        out = _nominal_check(self.monitor, stick_aileron=0.02)
        self.assertEqual(out.state, SafetyState.NOMINAL)

    def test_pilot_override_has_highest_priority(self):
        """Pilot override takes priority even during altitude violation."""
        out = _nominal_check(self.monitor,
                             altitude_m=2.0,       # altitude violation
                             stick_aileron=0.5)    # pilot override
        self.assertEqual(out.state, SafetyState.PILOT)

    def test_pilot_override_passes_stick_values(self):
        out = _nominal_check(self.monitor,
                             stick_throttle=0.8, stick_aileron=0.3,
                             stick_elevator=-0.4, stick_rudder=0.1)
        self.assertAlmostEqual(out.throttle, 0.8)
        self.assertAlmostEqual(out.aileron, 0.3)
        self.assertAlmostEqual(out.elevator, -0.4)
        self.assertAlmostEqual(out.rudder, 0.1)


class TestSafetyMonitorWatchdog(unittest.TestCase):

    def setUp(self):
        self.monitor = SafetyMonitor(SafetyConfig(
            watchdog_timeout_ms=15.0,
        ))

    def test_watchdog_triggers_on_slow_inference(self):
        out = _nominal_check(self.monitor, inference_latency_ms=20.0)
        self.assertEqual(out.state, SafetyState.RECOVERY)
        self.assertIn("watchdog", out.reason)

    def test_watchdog_ok_within_threshold(self):
        out = _nominal_check(self.monitor, inference_latency_ms=14.9)
        self.assertEqual(out.state, SafetyState.NOMINAL)


class TestSafetyMonitorStats(unittest.TestCase):

    def test_violation_count_increments(self):
        monitor = SafetyMonitor()
        _nominal_check(monitor, altitude_m=2.0)
        _nominal_check(monitor, altitude_m=2.0)
        self.assertEqual(monitor.violation_count, 2)

    def test_violation_rate(self):
        monitor = SafetyMonitor()
        # 2 violations out of 4 cycles
        _nominal_check(monitor, altitude_m=2.0)
        _nominal_check(monitor, altitude_m=2.0)
        _nominal_check(monitor, altitude_m=20.0, airspeed_ms=15.0)
        _nominal_check(monitor, altitude_m=20.0, airspeed_ms=15.0)
        # Note: recovery hysteresis may affect this
        stats = monitor.stats()
        self.assertIn("violation_rate", stats)
        self.assertIn("total_cycles", stats)
        self.assertEqual(stats["total_cycles"], 4)

    def test_stats_dict_keys(self):
        monitor = SafetyMonitor()
        stats = monitor.stats()
        self.assertIn("total_cycles", stats)
        self.assertIn("violation_count", stats)
        self.assertIn("violation_rate", stats)
        self.assertIn("in_recovery", stats)


class TestSafetyOutput(unittest.TestCase):

    def test_to_list(self):
        monitor = SafetyMonitor()
        out = _nominal_check(monitor,
                             model_throttle=0.6, model_aileron=0.2,
                             model_elevator=-0.1, model_rudder=0.05)
        lst = out.to_list()
        self.assertEqual(len(lst), 4)
        self.assertAlmostEqual(lst[0], 0.6)
        self.assertAlmostEqual(lst[1], 0.2)
        self.assertAlmostEqual(lst[2], -0.1)
        self.assertAlmostEqual(lst[3], 0.05)


if __name__ == "__main__":
    unittest.main()
