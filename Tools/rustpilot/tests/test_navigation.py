"""
Unit tests for TECS and L1 guidance.
"""

import math
import sys
import os
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from rustpilot.navigation.tecs import TECS
from rustpilot.navigation.l1 import L1Guidance
from rustpilot.navigation.mission import Waypoint, Mission, MissionRunner


class TestTECS(unittest.TestCase):
    def test_returns_tuple(self):
        tecs = TECS()
        tecs.set_target(22.0, 100.0)
        result = tecs.update(22.0, 100.0, 0.1)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_throttle_in_range(self):
        tecs = TECS(throttle_min=0.0, throttle_max=1.0)
        tecs.set_target(22.0, 100.0)
        for i in range(100):
            thr, pitch = tecs.update(22.0, 100.0, float(i) * 0.1)
            self.assertGreaterEqual(thr, 0.0)
            self.assertLessEqual(thr, 1.0)

    def test_pitch_in_range(self):
        tecs = TECS(pitch_min_rad=math.radians(-15), pitch_max_rad=math.radians(20))
        tecs.set_target(22.0, 200.0)  # climb target
        for i in range(100):
            thr, pitch = tecs.update(22.0, 100.0, float(i) * 0.1)
            self.assertGreaterEqual(pitch, math.radians(-15) - 0.01)
            self.assertLessEqual(pitch, math.radians(20) + 0.01)

    def test_climb_increases_throttle(self):
        tecs = TECS(throttle_cruise=0.5)
        tecs.set_target(22.0, 100.0)
        tecs.update(22.0, 100.0, 0.0)  # initialise

        # Now command a climb
        tecs.set_target(22.0, 200.0)
        thr_climb, _ = tecs.update(22.0, 100.0, 1.0)

        # Throttle should be above cruise for a climb
        self.assertGreater(thr_climb, 0.5)

    def test_descent_reduces_throttle(self):
        tecs = TECS(throttle_cruise=0.5)
        tecs.set_target(22.0, 100.0)
        tecs.update(22.0, 100.0, 0.0)

        tecs.set_target(22.0, 50.0)  # descend
        thr_desc, _ = tecs.update(22.0, 100.0, 1.0)

        self.assertLess(thr_desc, 0.5)

    def test_speed_clamped_to_limits(self):
        tecs = TECS(min_speed_ms=14.0, max_speed_ms=35.0)
        tecs.set_target(100.0, 100.0)  # way above max
        self.assertLessEqual(tecs.state.target_airspeed, 35.0)

        tecs.set_target(1.0, 100.0)   # way below min
        self.assertGreaterEqual(tecs.state.target_airspeed, 14.0)

    def test_reset_clears_state(self):
        tecs = TECS()
        tecs.set_target(22.0, 100.0)
        for i in range(50):
            tecs.update(22.0, 100.0, float(i) * 0.1)
        tecs.reset()
        self.assertIsNone(tecs._last_t)


class TestL1Guidance(unittest.TestCase):
    def test_on_track_zero_roll(self):
        l1 = L1Guidance()
        # Aircraft on track, flying north
        roll = l1.update(
            pos_ned=(0.0, 0.0, -100.0),
            vel_ned=(22.0, 0.0, 0.0),
            wp_prev_ned=(0.0, 0.0),
            wp_next_ned=(1000.0, 0.0),
        )
        # On track → roll should be near zero
        self.assertAlmostEqual(roll, 0.0, delta=0.05)

    def test_right_of_track_rolls_left(self):
        l1 = L1Guidance()
        # Aircraft 50 m right of track (east), flying north
        roll = l1.update(
            pos_ned=(500.0, 50.0, -100.0),
            vel_ned=(22.0, 0.0, 0.0),
            wp_prev_ned=(0.0, 0.0),
            wp_next_ned=(1000.0, 0.0),
        )
        # Should roll left (negative) to return to track
        self.assertLess(roll, 0.0)

    def test_left_of_track_rolls_right(self):
        l1 = L1Guidance()
        roll = l1.update(
            pos_ned=(500.0, -50.0, -100.0),
            vel_ned=(22.0, 0.0, 0.0),
            wp_prev_ned=(0.0, 0.0),
            wp_next_ned=(1000.0, 0.0),
        )
        self.assertGreater(roll, 0.0)

    def test_roll_within_limits(self):
        l1 = L1Guidance(max_bank_rad=math.radians(45))
        # Extreme cross-track error
        roll = l1.update(
            pos_ned=(500.0, 500.0, -100.0),
            vel_ned=(22.0, 0.0, 0.0),
            wp_prev_ned=(0.0, 0.0),
            wp_next_ned=(1000.0, 0.0),
        )
        self.assertLessEqual(abs(roll), math.radians(45) + 1e-6)

    def test_waypoint_reached(self):
        l1 = L1Guidance(wp_radius_m=30.0)
        # Aircraft very close to waypoint
        l1.update(
            pos_ned=(995.0, 5.0, -100.0),
            vel_ned=(22.0, 0.0, 0.0),
            wp_prev_ned=(0.0, 0.0),
            wp_next_ned=(1000.0, 0.0),
        )
        self.assertTrue(l1.waypoint_reached)

    def test_waypoint_not_reached_far(self):
        l1 = L1Guidance(wp_radius_m=30.0)
        l1.update(
            pos_ned=(0.0, 0.0, -100.0),
            vel_ned=(22.0, 0.0, 0.0),
            wp_prev_ned=(0.0, 0.0),
            wp_next_ned=(1000.0, 0.0),
        )
        self.assertFalse(l1.waypoint_reached)

    def test_cross_track_error_sign(self):
        l1 = L1Guidance()
        l1.update(
            pos_ned=(500.0, 30.0, -100.0),  # 30 m east (right) of north track
            vel_ned=(22.0, 0.0, 0.0),
            wp_prev_ned=(0.0, 0.0),
            wp_next_ned=(1000.0, 0.0),
        )
        # XTE convention: negative = right of track (east of north-going track)
        self.assertNotEqual(l1.cross_track_error, 0.0)


class TestMission(unittest.TestCase):
    def _make_mission(self) -> Mission:
        m = Mission()
        # Add waypoints first, then set_home (which triggers _compute_ned)
        m.add_waypoint(Waypoint(lat=-43.49, lon=172.5,  alt_amsl=100.0, airspeed_ms=22.0))
        m.add_waypoint(Waypoint(lat=-43.49, lon=172.51, alt_amsl=100.0, airspeed_ms=22.0))
        m.add_waypoint(Waypoint(lat=-43.5,  lon=172.51, alt_amsl=100.0, airspeed_ms=22.0))
        m.set_home(-43.5, 172.5, 10.0)
        return m

    def test_mission_length(self):
        m = self._make_mission()
        self.assertEqual(len(m), 3)

    def test_ned_positions_computed(self):
        m = self._make_mission()
        # First WP is north of home
        self.assertGreater(m[0].ned_n, 0.0)
        self.assertAlmostEqual(m[0].ned_e, 0.0, delta=10.0)

    def test_mission_runner_starts(self):
        m = self._make_mission()
        runner = MissionRunner()
        runner.load_mission(m)
        runner.start()
        self.assertTrue(runner.is_active)

    def test_mission_runner_update_returns_setpoint(self):
        m = self._make_mission()
        runner = MissionRunner()
        runner.load_mission(m)
        runner.start()

        sp, thr = runner.update(
            pos_ned=(0.0, 0.0, -10.0),
            vel_ned=(22.0, 0.0, 0.0),
            airspeed_ms=22.0,
            altitude_m=100.0,
            t=1.0,
        )
        self.assertIsNotNone(sp)
        self.assertGreaterEqual(thr, 0.0)
        self.assertLessEqual(thr, 1.0)

    def test_mission_advances_waypoints(self):
        m = self._make_mission()
        runner = MissionRunner(l1=L1Guidance(wp_radius_m=30.0))
        runner.load_mission(m)
        runner.start()

        # Simulate being very close to first waypoint
        wp0 = m[0]
        sp, thr = runner.update(
            pos_ned=(wp0.ned_n - 5.0, wp0.ned_e, -100.0),
            vel_ned=(22.0, 0.0, 0.0),
            airspeed_ms=22.0,
            altitude_m=100.0,
            t=1.0,
        )
        # Should have advanced to WP 1
        self.assertEqual(runner.current_waypoint_index, 1)


class TestMissionRunnerInactive(unittest.TestCase):
    def test_inactive_returns_default(self):
        runner = MissionRunner()
        sp, thr = runner.update(
            pos_ned=(0.0, 0.0, -100.0),
            vel_ned=(22.0, 0.0, 0.0),
            airspeed_ms=22.0,
            altitude_m=100.0,
            t=0.0,
        )
        self.assertAlmostEqual(sp.roll, 0.0)
        self.assertAlmostEqual(thr, 0.5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
