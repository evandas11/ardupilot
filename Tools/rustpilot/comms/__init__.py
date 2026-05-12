"""
Comms layer – MAVLink ardupilotmega dialect interface.

Provides:
  MAVLinkInterface  – sends telemetry, receives commands via MAVLink
  HeartbeatManager  – maintains 1 Hz heartbeat
  TelemetryStreamer – streams sensor data at configurable rates
"""

from rustpilot.comms.mavlink_interface import MAVLinkInterface
from rustpilot.comms.heartbeat import HeartbeatManager
from rustpilot.comms.telemetry import TelemetryStreamer

__all__ = ["MAVLinkInterface", "HeartbeatManager", "TelemetryStreamer"]
