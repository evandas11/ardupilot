"""
Tests for maneuver_segmenter.py
"""

import math
import unittest

from aero3d.maneuver_segmenter import (
    ManeuverClassifier,
    ManeuverSegmenter,
    StateRow,
    MANEUVER_CLASSES,
    _detect_tic_toc_segments,
)


def _make_row(**kwargs) -> StateRow:
    """Create a StateRow with defaults, overriding with kwargs."""
    defaults = dict(
        timestamp=0.0, maneuver_label="unknown", cycle_idx=0,
        roll_rad=0.0, pitch_rad=0.0, yaw_rad=0.0,
        roll_rate_rads=0.0, pitch_rate_rads=0.0, yaw_rate_rads=0.0,
        airspeed_ms=0.0, altitude_m=20.0,
        accel_x_ms2=0.0, accel_y_ms2=0.0, accel_z_ms2=0.0,
        throttle_pct=0.0,
        cmd_throttle=0.0, cmd_aileron=0.0, cmd_elevator=0.0, cmd_rudder=0.0,
    )
    defaults.update(kwargs)
    return StateRow(**defaults)


class TestManeuverClassifier(unittest.TestCase):

    def setUp(self):
        self.clf = ManeuverClassifier()

    def test_hover(self):
        row = _make_row(pitch_rad=math.radians(85), airspeed_ms=2.0,
                        throttle_pct=0.7)
        label, conf = self.clf.classify(row)
        self.assertEqual(label, "hover")
        self.assertGreater(conf, 0.5)

    def test_inverted_hover(self):
        row = _make_row(pitch_rad=math.radians(-80), airspeed_ms=2.0,
                        throttle_pct=0.65)
        label, conf = self.clf.classify(row)
        self.assertEqual(label, "inverted_hover")
        self.assertGreater(conf, 0.5)

    def test_torque_roll(self):
        row = _make_row(pitch_rad=math.radians(82), airspeed_ms=3.0,
                        throttle_pct=0.75, roll_rate_rads=3.5)
        label, conf = self.clf.classify(row)
        self.assertEqual(label, "torque_roll")
        self.assertGreater(conf, 0.5)

    def test_waterfall(self):
        row = _make_row(pitch_rate_rads=4.5, airspeed_ms=10.0)
        label, conf = self.clf.classify(row)
        self.assertEqual(label, "waterfall")
        self.assertGreater(conf, 0.4)

    def test_knife_edge_spin(self):
        row = _make_row(roll_rad=math.radians(85), yaw_rate_rads=2.0,
                        airspeed_ms=12.0)
        label, conf = self.clf.classify(row)
        self.assertEqual(label, "knife_edge_spin")

    def test_harrier(self):
        row = _make_row(pitch_rad=math.radians(50), airspeed_ms=10.0,
                        roll_rad=math.radians(5))
        label, conf = self.clf.classify(row)
        self.assertEqual(label, "harrier")
        self.assertGreater(conf, 0.5)

    def test_rolling_harrier(self):
        row = _make_row(pitch_rad=math.radians(45), airspeed_ms=12.0,
                        roll_rad=math.radians(20), roll_rate_rads=2.0)
        label, conf = self.clf.classify(row)
        self.assertEqual(label, "rolling_harrier")

    def test_unknown_cruise(self):
        row = _make_row(pitch_rad=math.radians(5), airspeed_ms=25.0,
                        roll_rad=math.radians(10))
        label, conf = self.clf.classify(row)
        self.assertEqual(label, "unknown")

    def test_confidence_range(self):
        """All confidence values must be in [0, 1]."""
        test_cases = [
            _make_row(pitch_rad=math.radians(85), airspeed_ms=2.0, throttle_pct=0.7),
            _make_row(pitch_rad=math.radians(-80), airspeed_ms=2.0, throttle_pct=0.65),
            _make_row(pitch_rate_rads=5.0, airspeed_ms=8.0),
            _make_row(airspeed_ms=25.0, pitch_rad=math.radians(3)),
        ]
        for row in test_cases:
            _, conf = self.clf.classify(row)
            self.assertGreaterEqual(conf, 0.0)
            self.assertLessEqual(conf, 1.0)


class TestTicTocDetection(unittest.TestCase):

    def test_detects_alternating_pitch(self):
        """Alternating pitch sign should trigger tic-toc detection."""
        rows = []
        for i in range(200):
            # Alternate pitch every 20 timesteps
            sign = 1 if (i // 20) % 2 == 0 else -1
            rows.append(_make_row(
                pitch_rad=sign * math.radians(65),
                airspeed_ms=4.0,
                pitch_rate_rads=2.0,
            ))
        indices = _detect_tic_toc_segments(rows)
        self.assertGreater(len(indices), 0)

    def test_no_false_positive_steady_hover(self):
        """Steady hover should not trigger tic-toc."""
        rows = [
            _make_row(pitch_rad=math.radians(85), airspeed_ms=2.0)
            for _ in range(200)
        ]
        indices = _detect_tic_toc_segments(rows)
        self.assertEqual(len(indices), 0)


class TestManeuverSegmenter(unittest.TestCase):

    def test_smooth_labels_majority_vote(self):
        """Smoothing should replace isolated labels with majority."""
        segmenter = ManeuverSegmenter(smoothing_window=5)
        rows = []
        # 100 hover rows with 1 isolated "unknown" in the middle
        for i in range(100):
            r = _make_row(pitch_rad=math.radians(85), airspeed_ms=2.0,
                          throttle_pct=0.7)
            r.auto_label = "hover" if i != 50 else "unknown"
            r.auto_label_id = MANEUVER_CLASSES.get(r.auto_label, 9)
            rows.append(r)
        smoothed = segmenter._smooth_labels(rows)
        # The isolated unknown at index 50 should be smoothed to hover
        self.assertEqual(smoothed[50].auto_label, "hover")

    def test_filter_short_segments(self):
        """Segments shorter than min_duration should become 'transition'."""
        segmenter = ManeuverSegmenter(min_duration_s=2.0, rate_hz=100.0)
        rows = []
        # 50 hover rows (0.5s at 100Hz — below 2s threshold)
        for i in range(50):
            r = _make_row()
            r.auto_label = "hover"
            r.auto_label_id = MANEUVER_CLASSES["hover"]
            rows.append(r)
        filtered = segmenter._filter_short_segments(rows)
        # All should be relabeled as transition
        for r in filtered:
            self.assertEqual(r.auto_label, "transition")

    def test_long_segment_preserved(self):
        """Segments longer than min_duration should be preserved."""
        segmenter = ManeuverSegmenter(min_duration_s=2.0, rate_hz=100.0)
        rows = []
        # 300 hover rows (3s at 100Hz — above 2s threshold)
        for i in range(300):
            r = _make_row()
            r.auto_label = "hover"
            r.auto_label_id = MANEUVER_CLASSES["hover"]
            rows.append(r)
        filtered = segmenter._filter_short_segments(rows)
        for r in filtered:
            self.assertEqual(r.auto_label, "hover")


class TestManeuverClasses(unittest.TestCase):

    def test_all_classes_have_ids(self):
        expected = [
            "hover", "inverted_hover", "torque_roll", "tic_toc",
            "waterfall", "harrier", "knife_edge_spin", "rolling_harrier",
            "transition", "unknown",
        ]
        for name in expected:
            self.assertIn(name, MANEUVER_CLASSES)

    def test_ids_are_unique(self):
        ids = list(MANEUVER_CLASSES.values())
        self.assertEqual(len(ids), len(set(ids)))

    def test_ids_are_sequential(self):
        ids = sorted(MANEUVER_CLASSES.values())
        self.assertEqual(ids, list(range(len(ids))))


if __name__ == "__main__":
    unittest.main()
