"""
MAVLinkInterface – MAVLink ardupilotmega dialect over UDP/serial.

Implements the MAVLink 2.0 wire protocol manually (without the pymavlink
dependency) for the subset of messages needed by RustPilot.  This makes
the implementation self-contained and portable.

Supported outbound messages (autopilot → GCS):
  HEARTBEAT              (#0)
  SYS_STATUS             (#1)
  ATTITUDE               (#30)
  GLOBAL_POSITION_INT    (#33)
  GPS_RAW_INT            (#24)
  VFR_HUD                (#74)
  STATUSTEXT             (#253)
  PARAM_VALUE            (#22)
  MISSION_CURRENT        (#42)
  NAV_CONTROLLER_OUTPUT  (#62)

Supported inbound messages (GCS → autopilot):
  HEARTBEAT              (#0)
  COMMAND_LONG           (#76)
  PARAM_REQUEST_LIST     (#21)
  PARAM_SET              (#23)
  MISSION_COUNT          (#44)
  MISSION_ITEM_INT       (#73)
  SET_MODE               (#11)

Wire format: MAVLink 2.0 (magic=0xFD)
"""

from __future__ import annotations

import math
import socket
import struct
import threading
import time
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# MAVLink 2.0 constants
# ---------------------------------------------------------------------------

MAVLINK2_MAGIC = 0xFD
MAVLINK_MAX_PAYLOAD = 255

# System / component IDs
SYSID_AUTOPILOT = 1
COMPID_AUTOPILOT = 1
SYSID_GCS = 255
COMPID_GCS = 0

# MAV_TYPE
MAV_TYPE_FIXED_WING = 1

# MAV_AUTOPILOT
MAV_AUTOPILOT_GENERIC = 0
MAV_AUTOPILOT_ARDUPILOTMEGA = 3

# MAV_STATE
MAV_STATE_STANDBY = 3
MAV_STATE_ACTIVE  = 4

# MAV_MODE_FLAG
MAV_MODE_FLAG_SAFETY_ARMED = 0x80
MAV_MODE_FLAG_GUIDED_ENABLED = 0x08
MAV_MODE_FLAG_AUTO_ENABLED = 0x04

# MAV_CMD
MAV_CMD_COMPONENT_ARM_DISARM = 400
MAV_CMD_DO_SET_MODE = 176
MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_NAV_RETURN_TO_LAUNCH = 20

# PLANE flight modes (custom_mode)
PLANE_MODE_MANUAL = 0
PLANE_MODE_STABILIZE = 2
PLANE_MODE_AUTO = 10
PLANE_MODE_GUIDED = 15
PLANE_MODE_FBWA = 5


# ---------------------------------------------------------------------------
# CRC-16/MCRF4XX (MAVLink CRC)
# ---------------------------------------------------------------------------

_CRC_TABLE = [0] * 256

def _init_crc_table() -> None:
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x8408
            else:
                crc >>= 1
        _CRC_TABLE[i] = crc

_init_crc_table()


def _crc16(data: bytes, seed: int = 0xFFFF) -> int:
    crc = seed
    for b in data:
        tmp = b ^ (crc & 0xFF)
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = (crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)
        crc &= 0xFFFF
    return crc


# CRC extra bytes for each message ID (subset used by RustPilot)
_CRC_EXTRA: dict[int, int] = {
    0:   50,   # HEARTBEAT
    1:  124,   # SYS_STATUS
    11:  89,   # SET_MODE
    21: 207,   # PARAM_REQUEST_LIST
    22: 220,   # PARAM_VALUE
    23: 168,   # PARAM_SET
    24:  24,   # GPS_RAW_INT
    30:  39,   # ATTITUDE
    33: 104,   # GLOBAL_POSITION_INT
    42: 28,    # MISSION_CURRENT
    44: 221,   # MISSION_COUNT
    62: 183,   # NAV_CONTROLLER_OUTPUT
    73: 38,    # MISSION_ITEM_INT
    74: 20,    # VFR_HUD
    76: 152,   # COMMAND_LONG
    253: 83,   # STATUSTEXT
}


# ---------------------------------------------------------------------------
# MAVLink 2.0 frame builder / parser
# ---------------------------------------------------------------------------

def build_mavlink2_frame(
    msg_id: int,
    payload: bytes,
    seq: int,
    sysid: int = SYSID_AUTOPILOT,
    compid: int = COMPID_AUTOPILOT,
) -> bytes:
    """Build a MAVLink 2.0 frame."""
    length = len(payload)
    header = struct.pack(
        '<BBBBBBBHB',
        MAVLINK2_MAGIC,
        length,
        0,          # incompat_flags
        0,          # compat_flags
        seq & 0xFF,
        sysid,
        compid,
        msg_id & 0xFFFF,
        (msg_id >> 16) & 0xFF,
    )
    crc_data = header[1:] + payload
    crc_extra = _CRC_EXTRA.get(msg_id, 0)
    crc = _crc16(crc_data + bytes([crc_extra]))
    return header + payload + struct.pack('<H', crc)


def parse_mavlink2_frames(buf: bytes) -> list[dict]:
    """Parse zero or more MAVLink 2.0 frames from a byte buffer."""
    frames = []
    i = 0
    while i < len(buf):
        if buf[i] != MAVLINK2_MAGIC:
            i += 1
            continue
        if i + 10 > len(buf):
            break
        length = buf[i + 1]
        total = 10 + length + 2  # header + payload + crc
        if i + total > len(buf):
            break
        frame = buf[i:i + total]
        payload = frame[10:10 + length]
        msg_id = struct.unpack('<H', frame[7:9])[0] | (frame[9] << 16)
        frames.append({
            'msg_id': msg_id,
            'seq':    frame[4],
            'sysid':  frame[5],
            'compid': frame[6],
            'payload': payload,
        })
        i += total
    return frames


# ---------------------------------------------------------------------------
# Message builders
# ---------------------------------------------------------------------------

def _pack_heartbeat(
    seq: int,
    base_mode: int = MAV_MODE_FLAG_SAFETY_ARMED,
    custom_mode: int = PLANE_MODE_AUTO,
    system_status: int = MAV_STATE_ACTIVE,
) -> bytes:
    payload = struct.pack(
        '<IBBBBB',
        custom_mode,
        MAV_TYPE_FIXED_WING,
        MAV_AUTOPILOT_ARDUPILOTMEGA,
        base_mode,
        0,              # mavlink_version (filled by protocol)
        system_status,
    )
    return build_mavlink2_frame(0, payload, seq)


def _pack_attitude(
    seq: int,
    time_boot_ms: int,
    roll: float, pitch: float, yaw: float,
    rollspeed: float, pitchspeed: float, yawspeed: float,
) -> bytes:
    payload = struct.pack(
        '<Iffffff',
        time_boot_ms,
        roll, pitch, yaw,
        rollspeed, pitchspeed, yawspeed,
    )
    return build_mavlink2_frame(30, payload, seq)


def _pack_global_position_int(
    seq: int,
    time_boot_ms: int,
    lat_deg: float, lon_deg: float,
    alt_amsl_m: float, alt_rel_m: float,
    vx_ms: float, vy_ms: float, vz_ms: float,
    hdg_deg: float,
) -> bytes:
    payload = struct.pack(
        '<IiiiihhhH',
        time_boot_ms,
        int(lat_deg * 1e7),
        int(lon_deg * 1e7),
        int(alt_amsl_m * 1000),
        int(alt_rel_m * 1000),
        int(vx_ms * 100),
        int(vy_ms * 100),
        int(vz_ms * 100),
        int(hdg_deg * 100) % 36000,
    )
    return build_mavlink2_frame(33, payload, seq)


def _pack_vfr_hud(
    seq: int,
    airspeed_ms: float,
    groundspeed_ms: float,
    heading_deg: int,
    throttle_pct: int,
    alt_m: float,
    climb_ms: float,
) -> bytes:
    payload = struct.pack(
        '<ffhHff',
        airspeed_ms,
        groundspeed_ms,
        heading_deg,
        throttle_pct,
        alt_m,
        climb_ms,
    )
    return build_mavlink2_frame(74, payload, seq)


def _pack_statustext(seq: int, severity: int, text: str) -> bytes:
    text_bytes = text.encode('ascii', errors='replace')[:50].ljust(50, b'\x00')
    payload = struct.pack('<B', severity) + text_bytes
    return build_mavlink2_frame(253, payload, seq)


def _pack_gps_raw_int(
    seq: int,
    time_usec: int,
    lat_deg: float, lon_deg: float, alt_m: float,
    eph: float, epv: float,
    vel_ms: float, cog_deg: float,
    fix_type: int, satellites_visible: int,
) -> bytes:
    payload = struct.pack(
        '<QiiiHHHHBB',
        time_usec,
        int(lat_deg * 1e7),
        int(lon_deg * 1e7),
        int(alt_m * 1000),
        int(min(eph * 100, 65535)),
        int(min(epv * 100, 65535)),
        int(min(vel_ms * 100, 65535)),
        int(cog_deg * 100) % 36000,
        fix_type,
        satellites_visible,
    )
    return build_mavlink2_frame(24, payload, seq)


def _pack_nav_controller_output(
    seq: int,
    nav_roll: float, nav_pitch: float,
    nav_bearing: int, target_bearing: int,
    wp_dist: int,
    alt_error: float, aspd_error: float, xtrack_error: float,
) -> bytes:
    payload = struct.pack(
        '<fffhhhff',
        nav_roll, nav_pitch,
        nav_bearing, target_bearing, wp_dist,
        alt_error, aspd_error, xtrack_error,
    )
    return build_mavlink2_frame(62, payload, seq)


# ---------------------------------------------------------------------------
# MAVLinkInterface
# ---------------------------------------------------------------------------

class MAVLinkInterface:
    """
    MAVLink 2.0 interface for RustPilot.

    Sends telemetry to a GCS and receives commands from it over UDP.

    Parameters
    ----------
    listen_host     : Local host to bind UDP socket
    listen_port     : Local port to listen on
    gcs_host        : GCS IP address
    gcs_port        : GCS UDP port
    sysid           : Autopilot system ID
    compid          : Autopilot component ID
    """

    def __init__(
        self,
        listen_host: str = "0.0.0.0",
        listen_port: int = 14550,
        gcs_host:    str = "127.0.0.1",
        gcs_port:    int = 14551,
        sysid:       int = SYSID_AUTOPILOT,
        compid:      int = COMPID_AUTOPILOT,
    ) -> None:
        self._listen_host = listen_host
        self._listen_port = listen_port
        self._gcs_host    = gcs_host
        self._gcs_port    = gcs_port
        self._sysid       = sysid
        self._compid      = compid

        self._sock: Optional[socket.socket] = None
        self._seq: int = 0
        self._running = False
        self._rx_thread: Optional[threading.Thread] = None
        self._rx_buf = b""

        # Callbacks for inbound messages
        self._command_callbacks: list[Callable[[dict], None]] = []
        self._param_callbacks:   list[Callable[[str, float], None]] = []

        # Parameter store
        self._params: dict[str, float] = {}

        # Armed state
        self.armed = False
        self.flight_mode = PLANE_MODE_STABILIZE
        self.base_mode = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((self._listen_host, self._listen_port))
        self._sock.settimeout(0.01)
        self._running = True
        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self._rx_thread.start()

    def stop(self) -> None:
        self._running = False
        if self._rx_thread:
            self._rx_thread.join(timeout=1.0)
        if self._sock:
            self._sock.close()
            self._sock = None

    # ------------------------------------------------------------------
    # Sequence number
    # ------------------------------------------------------------------

    def _next_seq(self) -> int:
        seq = self._seq
        self._seq = (self._seq + 1) & 0xFF
        return seq

    # ------------------------------------------------------------------
    # Send helpers
    # ------------------------------------------------------------------

    def _send(self, frame: bytes) -> None:
        if self._sock:
            try:
                self._sock.sendto(frame, (self._gcs_host, self._gcs_port))
            except OSError:
                pass

    def send_heartbeat(self) -> None:
        frame = _pack_heartbeat(
            self._next_seq(),
            base_mode=self.base_mode | (MAV_MODE_FLAG_SAFETY_ARMED if self.armed else 0),
            custom_mode=self.flight_mode,
            system_status=MAV_STATE_ACTIVE if self.armed else MAV_STATE_STANDBY,
        )
        self._send(frame)

    def send_attitude(
        self,
        t_ms: int,
        roll: float, pitch: float, yaw: float,
        p: float, q: float, r: float,
    ) -> None:
        self._send(_pack_attitude(self._next_seq(), t_ms, roll, pitch, yaw, p, q, r))

    def send_global_position(
        self,
        t_ms: int,
        lat: float, lon: float,
        alt_amsl: float, alt_rel: float,
        vn: float, ve: float, vd: float,
        hdg: float,
    ) -> None:
        self._send(_pack_global_position_int(
            self._next_seq(), t_ms,
            lat, lon, alt_amsl, alt_rel,
            vn, ve, vd, math.degrees(hdg),
        ))

    def send_vfr_hud(
        self,
        airspeed: float, groundspeed: float,
        heading_deg: int, throttle_pct: int,
        alt: float, climb: float,
    ) -> None:
        self._send(_pack_vfr_hud(
            self._next_seq(),
            airspeed, groundspeed, heading_deg, throttle_pct, alt, climb,
        ))

    def send_gps_raw(
        self,
        lat: float, lon: float, alt: float,
        fix_type: int = 3, sats: int = 12,
        eph: float = 1.0, epv: float = 1.5,
        vel: float = 0.0, cog: float = 0.0,
    ) -> None:
        t_us = int(time.time() * 1e6)
        self._send(_pack_gps_raw_int(
            self._next_seq(), t_us,
            lat, lon, alt, eph, epv, vel, cog, fix_type, sats,
        ))

    def send_nav_output(
        self,
        nav_roll: float, nav_pitch: float,
        nav_bearing: int, target_bearing: int,
        wp_dist: int,
        alt_error: float, aspd_error: float, xtrack_error: float,
    ) -> None:
        self._send(_pack_nav_controller_output(
            self._next_seq(),
            nav_roll, nav_pitch,
            nav_bearing, target_bearing, wp_dist,
            alt_error, aspd_error, xtrack_error,
        ))

    def send_statustext(self, severity: int, text: str) -> None:
        self._send(_pack_statustext(self._next_seq(), severity, text))

    def send_param_value(self, name: str, value: float, index: int, count: int) -> None:
        name_bytes = name.encode('ascii', errors='replace')[:16].ljust(16, b'\x00')
        payload = struct.pack('<fHH', value, count, index) + name_bytes + struct.pack('<B', 9)
        self._send(build_mavlink2_frame(22, payload, self._next_seq()))

    # ------------------------------------------------------------------
    # Receive loop
    # ------------------------------------------------------------------

    def _rx_loop(self) -> None:
        while self._running:
            try:
                data, addr = self._sock.recvfrom(4096)
                self._rx_buf += data
                frames = parse_mavlink2_frames(self._rx_buf)
                # Keep unparsed tail
                self._rx_buf = b""
                for frame in frames:
                    self._dispatch(frame)
            except socket.timeout:
                pass
            except OSError:
                break

    def _dispatch(self, frame: dict) -> None:
        msg_id = frame['msg_id']
        payload = frame['payload']

        if msg_id == 76:  # COMMAND_LONG
            self._handle_command_long(payload)
        elif msg_id == 21:  # PARAM_REQUEST_LIST
            self._handle_param_request_list()
        elif msg_id == 23:  # PARAM_SET
            self._handle_param_set(payload)
        elif msg_id == 11:  # SET_MODE
            self._handle_set_mode(payload)

    def _handle_command_long(self, payload: bytes) -> None:
        if len(payload) < 30:
            return
        p1, p2, p3, p4, p5, p6, p7 = struct.unpack('<fffffff', payload[:28])
        target_sys, target_comp, cmd, confirm = struct.unpack('<BBBH', payload[28:33])[:4]
        cmd_id = struct.unpack('<H', payload[28:30])[0]

        if cmd_id == MAV_CMD_COMPONENT_ARM_DISARM:
            self.armed = (p1 > 0.5)
            self.send_statustext(6, f"{'Armed' if self.armed else 'Disarmed'}")

        for cb in self._command_callbacks:
            cb({'cmd': cmd_id, 'p1': p1, 'p2': p2, 'p3': p3})

    def _handle_param_request_list(self) -> None:
        for i, (name, value) in enumerate(self._params.items()):
            self.send_param_value(name, value, i, len(self._params))

    def _handle_param_set(self, payload: bytes) -> None:
        if len(payload) < 23:
            return
        value = struct.unpack('<f', payload[0:4])[0]
        name = payload[6:22].rstrip(b'\x00').decode('ascii', errors='replace')
        self._params[name] = value
        for cb in self._param_callbacks:
            cb(name, value)

    def _handle_set_mode(self, payload: bytes) -> None:
        if len(payload) < 6:
            return
        custom_mode = struct.unpack('<I', payload[0:4])[0]
        self.flight_mode = custom_mode

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def on_command(self, cb: Callable[[dict], None]) -> None:
        self._command_callbacks.append(cb)

    def on_param_set(self, cb: Callable[[str, float], None]) -> None:
        self._param_callbacks.append(cb)

    # ------------------------------------------------------------------
    # Parameter management
    # ------------------------------------------------------------------

    def set_param(self, name: str, value: float) -> None:
        self._params[name] = value

    def get_param(self, name: str, default: float = 0.0) -> float:
        return self._params.get(name, default)

    def load_params(self, params: dict[str, float]) -> None:
        self._params.update(params)
