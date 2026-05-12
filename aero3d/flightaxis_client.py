"""
flightaxis_client.py
====================
Direct FlightAxis SOAP interface to RealFlight Evolution at 100Hz.

RealFlight exposes a SOAP service on port 18083. This client:
  - Exchanges RC inputs and receives full aircraft state each cycle
  - Parses quaternion → Euler angles
  - Returns a typed FlightState dataclass every call

No ArduPilot middleware — raw FlightAxis only.
"""

from __future__ import annotations

import math
import socket
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RCInput:
    """Normalized RC channel values in [-1, 1] (throttle: [0, 1])."""
    throttle: float = 0.0    # [0, 1]
    aileron: float = 0.0     # roll  [-1, 1]
    elevator: float = 0.0    # pitch [-1, 1]
    rudder: float = 0.0      # yaw   [-1, 1]

    def to_pwm(self) -> dict[str, int]:
        """Convert to PWM microseconds (1000–2000)."""
        def norm_to_pwm(v: float) -> int:
            return int(1500 + v * 500)
        return {
            "throttle": int(1000 + self.throttle * 1000),
            "aileron":  norm_to_pwm(self.aileron),
            "elevator": norm_to_pwm(self.elevator),
            "rudder":   norm_to_pwm(self.rudder),
        }


@dataclass
class FlightState:
    """Complete aircraft state from RealFlight FlightAxis."""
    timestamp: float = 0.0          # seconds since epoch

    # Euler angles (radians)
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    yaw_rad: float = 0.0

    # Body angular rates (rad/s)
    roll_rate_rads: float = 0.0
    pitch_rate_rads: float = 0.0
    yaw_rate_rads: float = 0.0

    # Quaternion (w, x, y, z)
    qw: float = 1.0
    qx: float = 0.0
    qy: float = 0.0
    qz: float = 0.0

    # Velocity (m/s, body frame)
    vx_ms: float = 0.0
    vy_ms: float = 0.0
    vz_ms: float = 0.0

    # Airspeed and altitude
    airspeed_ms: float = 0.0
    altitude_m: float = 0.0

    # Body accelerations (m/s²)
    accel_x_ms2: float = 0.0
    accel_y_ms2: float = 0.0
    accel_z_ms2: float = 0.0

    # Engine / throttle feedback
    throttle_pct: float = 0.0

    # Previous RC input echoed back
    rc_in: RCInput = field(default_factory=RCInput)

    def to_state_vector(self) -> list[float]:
        """Return the 15-element state vector used as model input."""
        return [
            self.roll_rad,
            self.pitch_rad,
            self.yaw_rad,
            self.roll_rate_rads,
            self.pitch_rate_rads,
            self.yaw_rate_rads,
            self.airspeed_ms,
            self.altitude_m,
            self.accel_x_ms2,
            self.accel_y_ms2,
            self.accel_z_ms2,
            self.throttle_pct,
            self.rc_in.aileron,
            self.rc_in.elevator,
            self.rc_in.rudder,
        ]


# ---------------------------------------------------------------------------
# SOAP helpers
# ---------------------------------------------------------------------------

_SOAP_ENVELOPE = """\
<?xml version="1.0" encoding="utf-8"?>
<soap:Envelope
    xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/"
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
    xmlns:xsd="http://www.w3.org/2001/XMLSchema">
  <soap:Body>
    <ExchangeData xmlns="http://www.realflight.com/RealFlightLink">
      <pControlInputs>
        <m-selectedChannels>4095</m-selectedChannels>
        <m-channelValues-0to1>
          <item>{ch1}</item>
          <item>{ch2}</item>
          <item>{ch3}</item>
          <item>{ch4}</item>
          <item>0.5</item>
          <item>0.5</item>
          <item>0.5</item>
          <item>0.5</item>
          <item>0.5</item>
          <item>0.5</item>
          <item>0.5</item>
          <item>0.5</item>
        </m-channelValues-0to1>
      </pControlInputs>
    </ExchangeData>
  </soap:Body>
</soap:Envelope>"""

_SOAP_RESET = """\
<?xml version="1.0" encoding="utf-8"?>
<soap:Envelope
    xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/"
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
    xmlns:xsd="http://www.w3.org/2001/XMLSchema">
  <soap:Body>
    <RestoreOriginalControllerDevice xmlns="http://www.realflight.com/RealFlightLink">
      <pControllerDeviceIdentifier>FlightAxis</pControllerDeviceIdentifier>
    </RestoreOriginalControllerDevice>
  </soap:Body>
</soap:Envelope>"""

_SOAP_INJECT = """\
<?xml version="1.0" encoding="utf-8"?>
<soap:Envelope
    xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/"
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
    xmlns:xsd="http://www.w3.org/2001/XMLSchema">
  <soap:Body>
    <InjectUAVControllerInterface xmlns="http://www.realflight.com/RealFlightLink">
      <pControllerDeviceIdentifier>FlightAxis</pControllerDeviceIdentifier>
    </InjectUAVControllerInterface>
  </soap:Body>
</soap:Envelope>"""


def _quaternion_to_euler(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert quaternion to Euler angles (roll, pitch, yaw) in radians."""
    # Roll (x-axis rotation)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def _get_text(root: ET.Element, tag: str, default: float = 0.0) -> float:
    """Extract float from XML element by local tag name."""
    for elem in root.iter():
        local = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
        if local == tag and elem.text:
            try:
                return float(elem.text)
            except ValueError:
                return default
    return default


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class FlightAxisClient:
    """
    Synchronous FlightAxis SOAP client.

    Usage::

        client = FlightAxisClient(host="127.0.0.1", port=18083)
        client.connect()
        while True:
            state = client.exchange(rc_input)
            # process state ...
        client.disconnect()
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 18083,
                 timeout: float = 5.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._url = f"http://{host}:{port}"
        self._session_active = False
        self._last_state: Optional[FlightState] = None
        self._cycle_count = 0
        self._t0 = 0.0

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Inject FlightAxis controller into RealFlight."""
        logger.info("Connecting to FlightAxis at %s:%d", self.host, self.port)
        self._soap_post(_SOAP_INJECT)
        self._session_active = True
        self._t0 = time.time()
        logger.info("FlightAxis session established.")

    def disconnect(self) -> None:
        """Restore original controller device."""
        if self._session_active:
            try:
                self._soap_post(_SOAP_RESET)
            except Exception:
                pass
            self._session_active = False
            logger.info("FlightAxis session closed.")

    def __enter__(self) -> "FlightAxisClient":
        self.connect()
        return self

    def __exit__(self, *_) -> None:
        self.disconnect()

    # ------------------------------------------------------------------
    # Main exchange loop
    # ------------------------------------------------------------------

    def exchange(self, rc: RCInput) -> FlightState:
        """
        Send RC inputs, receive full aircraft state.
        Blocks until response received (typically <5ms at 100Hz).
        """
        # RealFlight channels are 0-to-1 normalized
        # Channel mapping (RealFlight default 3D plane):
        #   ch1 = aileron  (0=full left, 1=full right)
        #   ch2 = elevator (0=full down, 1=full up)
        #   ch3 = throttle (0=idle, 1=full)
        #   ch4 = rudder   (0=full left, 1=full right)
        ch1 = (rc.aileron + 1.0) / 2.0
        ch2 = (rc.elevator + 1.0) / 2.0
        ch3 = rc.throttle
        ch4 = (rc.rudder + 1.0) / 2.0

        body = _SOAP_ENVELOPE.format(ch1=ch1, ch2=ch2, ch3=ch3, ch4=ch4)
        response_xml = self._soap_post(body)
        state = self._parse_state(response_xml, rc)
        self._last_state = state
        self._cycle_count += 1
        return state

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    def _parse_state(self, xml_text: str, rc_echo: RCInput) -> FlightState:
        """Parse FlightAxis SOAP response into FlightState."""
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as e:
            logger.warning("XML parse error: %s", e)
            return self._last_state or FlightState()

        g = _get_text

        # Quaternion → Euler
        qw = g(root, "m-orientationQuaternion-W", 1.0)
        qx = g(root, "m-orientationQuaternion-X")
        qy = g(root, "m-orientationQuaternion-Y")
        qz = g(root, "m-orientationQuaternion-Z")
        roll, pitch, yaw = _quaternion_to_euler(qw, qx, qy, qz)

        # Velocities (RealFlight uses ft/s internally — convert to m/s)
        FT_TO_M = 0.3048
        vx = g(root, "m-velocityWorldU") * FT_TO_M
        vy = g(root, "m-velocityWorldV") * FT_TO_M
        vz = g(root, "m-velocityWorldW") * FT_TO_M
        airspeed = math.sqrt(vx**2 + vy**2 + vz**2)

        # Altitude (ft → m)
        altitude = g(root, "m-altitudeASL") * FT_TO_M

        # Angular rates (rad/s)
        roll_rate  = g(root, "m-rollRate")
        pitch_rate = g(root, "m-pitchRate")
        yaw_rate   = g(root, "m-yawRate")

        # Accelerations (ft/s² → m/s²)
        ax = g(root, "m-accelerationBodyAX") * FT_TO_M
        ay = g(root, "m-accelerationBodyAY") * FT_TO_M
        az = g(root, "m-accelerationBodyAZ") * FT_TO_M

        # Engine throttle feedback
        throttle_fb = g(root, "m-currentThrottle")

        return FlightState(
            timestamp=time.time(),
            roll_rad=roll,
            pitch_rad=pitch,
            yaw_rad=yaw,
            roll_rate_rads=roll_rate,
            pitch_rate_rads=pitch_rate,
            yaw_rate_rads=yaw_rate,
            qw=qw, qx=qx, qy=qy, qz=qz,
            vx_ms=vx, vy_ms=vy, vz_ms=vz,
            airspeed_ms=airspeed,
            altitude_m=altitude,
            accel_x_ms2=ax,
            accel_y_ms2=ay,
            accel_z_ms2=az,
            throttle_pct=throttle_fb,
            rc_in=rc_echo,
        )

    # ------------------------------------------------------------------
    # HTTP transport
    # ------------------------------------------------------------------

    def _soap_post(self, body: str) -> str:
        """Send SOAP request over raw HTTP (no external deps)."""
        encoded = body.encode("utf-8")
        headers = (
            f"POST / HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Content-Type: text/xml; charset=utf-8\r\n"
            f"Content-Length: {len(encoded)}\r\n"
            f"SOAPAction: \"\"\r\n"
            f"Connection: keep-alive\r\n"
            f"\r\n"
        )
        with socket.create_connection((self.host, self.port),
                                      timeout=self.timeout) as sock:
            sock.sendall(headers.encode("ascii") + encoded)
            response = b""
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                response += chunk
                # Simple HTTP: stop when we have the full body
                if b"</soap:Envelope>" in response:
                    break
        # Strip HTTP headers
        if b"\r\n\r\n" in response:
            response = response.split(b"\r\n\r\n", 1)[1]
        return response.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def cycle_count(self) -> int:
        return self._cycle_count

    @property
    def elapsed_s(self) -> float:
        return time.time() - self._t0 if self._t0 else 0.0

    @property
    def actual_rate_hz(self) -> float:
        elapsed = self.elapsed_s
        return self._cycle_count / elapsed if elapsed > 0 else 0.0
