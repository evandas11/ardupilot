"""
Unit tests for the MAVLink comms layer.
"""

import math
import struct
import sys
import os
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from rustpilot.comms.mavlink_interface import (
    build_mavlink2_frame,
    parse_mavlink2_frames,
    _pack_heartbeat,
    _pack_attitude,
    _pack_vfr_hud,
    _pack_statustext,
    MAVLINK2_MAGIC,
    MAVLinkInterface,
)
from rustpilot.comms.heartbeat import HeartbeatManager
from rustpilot.comms.telemetry import TelemetryStreamer


class TestMAVLink2Frame(unittest.TestCase):
    def test_frame_starts_with_magic(self):
        frame = build_mavlink2_frame(0, b'\x00' * 9, seq=0)
        self.assertEqual(frame[0], MAVLINK2_MAGIC)

    def test_frame_length_field(self):
        payload = b'\x01\x02\x03\x04\x05'
        frame = build_mavlink2_frame(0, payload, seq=0)
        self.assertEqual(frame[1], len(payload))

    def test_frame_seq_field(self):
        frame = build_mavlink2_frame(0, b'\x00' * 9, seq=42)
        self.assertEqual(frame[4], 42)

    def test_frame_seq_wraps(self):
        frame = build_mavlink2_frame(0, b'\x00' * 9, seq=256)
        self.assertEqual(frame[4], 0)

    def test_frame_total_length(self):
        payload = b'\x00' * 9
        frame = build_mavlink2_frame(0, payload, seq=0)
        # header(10) + payload + crc(2)
        self.assertEqual(len(frame), 10 + len(payload) + 2)

    def test_parse_roundtrip(self):
        payload = b'\x01\x02\x03\x04\x05\x06\x07\x08\x09'
        frame = build_mavlink2_frame(0, payload, seq=7)
        frames = parse_mavlink2_frames(frame)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]['msg_id'], 0)
        self.assertEqual(frames[0]['seq'], 7)
        self.assertEqual(frames[0]['payload'], payload)

    def test_parse_multiple_frames(self):
        f1 = build_mavlink2_frame(0, b'\x00' * 9, seq=1)
        f2 = build_mavlink2_frame(30, b'\x00' * 28, seq=2)
        frames = parse_mavlink2_frames(f1 + f2)
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0]['msg_id'], 0)
        self.assertEqual(frames[1]['msg_id'], 30)

    def test_parse_empty_buffer(self):
        frames = parse_mavlink2_frames(b'')
        self.assertEqual(frames, [])

    def test_parse_garbage_skipped(self):
        garbage = b'\x00\x01\x02\x03\x04'
        frame = build_mavlink2_frame(0, b'\x00' * 9, seq=0)
        frames = parse_mavlink2_frames(garbage + frame)
        self.assertEqual(len(frames), 1)


class TestHeartbeatPack(unittest.TestCase):
    def test_heartbeat_parseable(self):
        frame = _pack_heartbeat(seq=0)
        frames = parse_mavlink2_frames(frame)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]['msg_id'], 0)

    def test_heartbeat_payload_length(self):
        frame = _pack_heartbeat(seq=0)
        # HEARTBEAT payload is 9 bytes
        self.assertEqual(frame[1], 9)


class TestAttitudePack(unittest.TestCase):
    def test_attitude_parseable(self):
        frame = _pack_attitude(0, 1000, 0.1, 0.05, 1.57, 0.01, 0.02, 0.0)
        frames = parse_mavlink2_frames(frame)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]['msg_id'], 30)

    def test_attitude_values_roundtrip(self):
        roll, pitch, yaw = 0.314, -0.157, 1.571
        frame = _pack_attitude(0, 5000, roll, pitch, yaw, 0.0, 0.0, 0.0)
        frames = parse_mavlink2_frames(frame)
        payload = frames[0]['payload']
        t_ms, r, p, y, rr, pr, yr = struct.unpack('<Iffffff', payload)
        self.assertAlmostEqual(r, roll,  places=5)
        self.assertAlmostEqual(p, pitch, places=5)
        self.assertAlmostEqual(y, yaw,   places=5)


class TestVFRHudPack(unittest.TestCase):
    def test_vfr_hud_parseable(self):
        frame = _pack_vfr_hud(0, 22.0, 21.5, 90, 55, 100.0, 0.5)
        frames = parse_mavlink2_frames(frame)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]['msg_id'], 74)


class TestStatustextPack(unittest.TestCase):
    def test_statustext_parseable(self):
        frame = _pack_statustext(0, 6, "RustPilot armed")
        frames = parse_mavlink2_frames(frame)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]['msg_id'], 253)

    def test_statustext_text_in_payload(self):
        frame = _pack_statustext(0, 6, "Hello")
        frames = parse_mavlink2_frames(frame)
        payload = frames[0]['payload']
        text = payload[1:51].rstrip(b'\x00').decode('ascii')
        self.assertEqual(text, "Hello")

    def test_statustext_long_text_truncated(self):
        long_text = "A" * 100
        frame = _pack_statustext(0, 6, long_text)
        frames = parse_mavlink2_frames(frame)
        payload = frames[0]['payload']
        # Payload = 1 (severity) + 50 (text)
        self.assertEqual(len(payload), 51)


class TestMAVLinkInterface(unittest.TestCase):
    def test_param_set_get(self):
        mav = MAVLinkInterface()
        mav.set_param('CRUISE_SPEED', 22.0)
        self.assertAlmostEqual(mav.get_param('CRUISE_SPEED'), 22.0)

    def test_param_default(self):
        mav = MAVLinkInterface()
        self.assertAlmostEqual(mav.get_param('NONEXISTENT', 99.0), 99.0)

    def test_load_params(self):
        mav = MAVLinkInterface()
        mav.load_params({'A': 1.0, 'B': 2.0})
        self.assertAlmostEqual(mav.get_param('A'), 1.0)
        self.assertAlmostEqual(mav.get_param('B'), 2.0)

    def test_seq_increments(self):
        mav = MAVLinkInterface()
        s0 = mav._next_seq()
        s1 = mav._next_seq()
        self.assertEqual(s1, s0 + 1)

    def test_seq_wraps_at_256(self):
        mav = MAVLinkInterface()
        mav._seq = 255
        s = mav._next_seq()
        self.assertEqual(s, 255)
        s = mav._next_seq()
        self.assertEqual(s, 0)

    def test_armed_default_false(self):
        mav = MAVLinkInterface()
        self.assertFalse(mav.armed)

    def test_on_command_callback(self):
        mav = MAVLinkInterface()
        received = []
        mav.on_command(lambda cmd: received.append(cmd))
        # Simulate command dispatch
        mav._command_callbacks[0]({'cmd': 400, 'p1': 1.0})
        self.assertEqual(len(received), 1)


class TestHeartbeatManager(unittest.TestCase):
    def test_heartbeat_fires_at_rate(self):
        import time

        class MockMav:
            def __init__(self):
                self.count = 0
            def send_heartbeat(self):
                self.count += 1

        mav = MockMav()
        hb = HeartbeatManager(mav, rate_hz=10.0)

        # Simulate 0.5 seconds at 100 Hz
        for i in range(50):
            hb.tick(float(i) * 0.01)

        # At 10 Hz over 0.5 s, should have fired ~5 times
        self.assertGreaterEqual(mav.count, 4)
        self.assertLessEqual(mav.count, 6)


class TestTelemetryStreamer(unittest.TestCase):
    def test_streamer_does_not_crash(self):
        class MockMav:
            def send_attitude(self, *a, **kw): pass
            def send_global_position(self, *a, **kw): pass
            def send_vfr_hud(self, *a, **kw): pass
            def send_gps_raw(self, *a, **kw): pass
            def send_nav_output(self, *a, **kw): pass

        streamer = TelemetryStreamer(MockMav(), attitude_hz=10.0)
        for i in range(100):
            streamer.update(float(i) * 0.01)


if __name__ == '__main__':
    unittest.main(verbosity=2)
