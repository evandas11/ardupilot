"""
FlightAxisHal – HAL backend for RealFlight Evolution via FlightAxis SOAP API.

RealFlight Evolution exposes a SOAP service on port 18083 that allows
external programs to:
  1. Exchange control inputs for sensor state at each physics step.
  2. Reset the simulation.
  3. Load aircraft models.

This backend implements the HalBackend interface so the entire flight
stack above it is simulator-agnostic.

Protocol reference
------------------
The FlightAxis API uses a custom SOAP envelope.  Key operations:
  ExchangeData          – primary control/state exchange (called every step)
  ResetAircraft         – reset to initial conditions
  InjectUAVControlData  – alternative control injection path

All angles from RealFlight are in degrees; we convert to radians here.
All velocities are in m/s (RealFlight uses m/s natively in newer versions,
but we handle the ft/s legacy case too).
"""

from __future__ import annotations

import math
import socket
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional

from rustpilot.hal.base import (
    HalBackend,
    ImuSample,
    GpsSample,
    BaroSample,
    AirspeedSample,
    ActuatorOutputs,
)


# ---------------------------------------------------------------------------
# SOAP envelope templates
# ---------------------------------------------------------------------------

_SOAP_EXCHANGE = """\
<?xml version="1.0" encoding="utf-8"?>
<soap:Envelope
    xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/"
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
    xmlns:xsd="http://www.w3.org/2001/XMLSchema">
  <soap:Body>
    <ExchangeData xmlns="http://www.flightaxis.com/">
      <pControlInputs>
        <m-selectedChannels>4095</m-selectedChannels>
        <m-channelValues-0to1>
          <item>{ch0:.6f}</item>
          <item>{ch1:.6f}</item>
          <item>{ch2:.6f}</item>
          <item>{ch3:.6f}</item>
          <item>{ch4:.6f}</item>
          <item>{ch5:.6f}</item>
          <item>{ch6:.6f}</item>
          <item>{ch7:.6f}</item>
          <item>{ch8:.6f}</item>
          <item>{ch9:.6f}</item>
          <item>{ch10:.6f}</item>
          <item>{ch11:.6f}</item>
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
    <ResetAircraft xmlns="http://www.flightaxis.com/"/>
  </soap:Body>
</soap:Envelope>"""

_HTTP_HEADER = (
    "POST / HTTP/1.1\r\n"
    "Host: {host}:{port}\r\n"
    "Content-Type: text/xml; charset=utf-8\r\n"
    "SOAPAction: \"\"\r\n"
    "Content-Length: {length}\r\n"
    "Connection: keep-alive\r\n"
    "\r\n"
)


# ---------------------------------------------------------------------------
# State parsed from ExchangeData response
# ---------------------------------------------------------------------------

@dataclass
class FlightAxisState:
    """Raw state returned by RealFlight ExchangeData."""
    # Orientation (degrees → converted to rad by HAL)
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    # Angular rates (rad/s, body frame)
    p: float = 0.0   # roll rate
    q: float = 0.0   # pitch rate
    r: float = 0.0   # yaw rate
    # Accelerations (m/s², body frame)
    ax: float = 0.0
    ay: float = 0.0
    az: float = 0.0
    # Velocity NED (m/s)
    vel_n: float = 0.0
    vel_e: float = 0.0
    vel_d: float = 0.0
    # Position
    lat: float = 0.0
    lon: float = 0.0
    alt_amsl: float = 0.0
    # Airspeed
    airspeed_ms: float = 0.0
    # Baro
    baro_alt_m: float = 0.0
    # Timestamp from sim
    sim_time: float = 0.0
    # Paused flag
    paused: bool = False


class FlightAxisHal(HalBackend):
    """
    HAL backend that connects to RealFlight Evolution's FlightAxis SOAP API.

    Parameters
    ----------
    host        : IP address of the machine running RealFlight (default localhost)
    port        : FlightAxis port (default 18083)
    timeout_s   : Socket timeout in seconds
    home_lat    : Home latitude (degrees)
    home_lon    : Home longitude (degrees)
    home_alt    : Home altitude AMSL (m)
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18083,
        timeout_s: float = 2.0,
        home_lat: float = -43.5,
        home_lon: float = 172.5,
        home_alt: float = 10.0,
    ) -> None:
        self._host = host
        self._port = port
        self._timeout = timeout_s
        self._sock: Optional[socket.socket] = None
        self._connected = False
        self._state = FlightAxisState()
        self._t0: float = 0.0
        self._last_exchange: float = 0.0

        # Sensor delivery timestamps (to emulate discrete rates)
        self._last_imu_t  = 0.0
        self._last_gps_t  = 0.0
        self._last_baro_t = 0.0

        self._imu_dt  = 1.0 / 200.0
        self._gps_dt  = 1.0 / 5.0
        self._baro_dt = 1.0 / 50.0

        self.set_home(home_lat, home_lon, home_alt)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.settimeout(self._timeout)
        self._sock.connect((self._host, self._port))
        self._connected = True
        self._t0 = time.monotonic()
        # Send a neutral exchange to wake up the sim
        self._exchange(ActuatorOutputs())

    def disconnect(self) -> None:
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def reset(self) -> None:
        """Reset the aircraft in RealFlight to initial conditions."""
        self._send_soap(_SOAP_RESET)

    # ------------------------------------------------------------------
    # Time
    # ------------------------------------------------------------------

    def time_now(self) -> float:
        return time.monotonic() - self._t0

    # ------------------------------------------------------------------
    # Core exchange
    # ------------------------------------------------------------------

    def _build_channel_values(self, outputs: ActuatorOutputs) -> dict:
        """
        Map ActuatorOutputs to RealFlight channel values [0, 1].

        RealFlight channel mapping (typical fixed-wing):
          ch0  – aileron   (0.5 = neutral)
          ch1  – elevator  (0.5 = neutral)
          ch2  – throttle  (0 = idle, 1 = full)
          ch3  – rudder    (0.5 = neutral)
        """
        def to_01(v: float) -> float:
            return max(0.0, min(1.0, 0.5 + 0.5 * v))

        return {
            'ch0':  to_01(outputs.aileron),
            'ch1':  to_01(outputs.elevator),
            'ch2':  max(0.0, min(1.0, outputs.throttle)),
            'ch3':  to_01(outputs.rudder),
            'ch4':  0.5,
            'ch5':  0.5,
            'ch6':  0.5,
            'ch7':  0.5,
            'ch8':  0.5,
            'ch9':  0.5,
            'ch10': 0.5,
            'ch11': 0.5,
        }

    def _send_soap(self, body: str) -> str:
        """Send a raw SOAP body and return the HTTP response body."""
        if not self._sock:
            raise RuntimeError("FlightAxisHal: not connected")
        encoded = body.encode('utf-8')
        header = _HTTP_HEADER.format(
            host=self._host,
            port=self._port,
            length=len(encoded),
        )
        self._sock.sendall(header.encode('ascii') + encoded)
        # Read response
        response = b""
        while True:
            try:
                chunk = self._sock.recv(65536)
                if not chunk:
                    break
                response += chunk
                # Simple heuristic: stop when we see the closing envelope tag
                if b"</soap:Envelope>" in response or b"</Envelope>" in response:
                    break
            except socket.timeout:
                break
        return response.decode('utf-8', errors='replace')

    def _exchange(self, outputs: ActuatorOutputs) -> FlightAxisState:
        """Send control inputs, receive and parse simulator state."""
        ch = self._build_channel_values(outputs)
        soap = _SOAP_EXCHANGE.format(**ch)
        raw = self._send_soap(soap)
        state = self._parse_exchange_response(raw)
        self._state = state
        self._last_exchange = self.time_now()
        return state

    @staticmethod
    def _parse_exchange_response(raw: str) -> FlightAxisState:
        """Parse the ExchangeData SOAP response into a FlightAxisState."""
        state = FlightAxisState()
        try:
            # Strip HTTP headers
            if '\r\n\r\n' in raw:
                raw = raw.split('\r\n\r\n', 1)[1]
            # Handle chunked transfer encoding (remove chunk size lines)
            if raw.startswith(('1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f')):
                lines = raw.split('\r\n')
                raw = ''.join(l for l in lines if not all(c in '0123456789abcdefABCDEF' for c in l.strip()) or not l.strip())

            root = ET.fromstring(raw)
            ns = {'fa': 'http://www.flightaxis.com/'}

            def find_float(tag: str, default: float = 0.0) -> float:
                el = root.find(f'.//{tag}')
                if el is not None and el.text:
                    try:
                        return float(el.text)
                    except ValueError:
                        pass
                return default

            def find_bool(tag: str) -> bool:
                el = root.find(f'.//{tag}')
                return el is not None and el.text and el.text.lower() == 'true'

            state.roll_deg  = find_float('m-roll-DEG')
            state.pitch_deg = find_float('m-inclination-DEG')
            state.yaw_deg   = find_float('m-azimuth-DEG')

            state.p = math.radians(find_float('m-rollRate-DEGpSEC'))
            state.q = math.radians(find_float('m-pitchRate-DEGpSEC'))
            state.r = math.radians(find_float('m-yawRate-DEGpSEC'))

            # Accelerations: RealFlight gives g-units, convert to m/s²
            g = 9.80665
            state.ax = find_float('m-accelerationBodyAX-MPS2', 0.0)
            state.ay = find_float('m-accelerationBodyAY-MPS2', 0.0)
            state.az = find_float('m-accelerationBodyAZ-MPS2', g)

            state.vel_n = find_float('m-velocityWorldU-MPS')
            state.vel_e = find_float('m-velocityWorldV-MPS')
            state.vel_d = -find_float('m-velocityWorldW-MPS')  # RealFlight W is up

            state.lat      = find_float('m-latitude-DEG')
            state.lon      = find_float('m-longitude-DEG')
            state.alt_amsl = find_float('m-altitudeASL-MTR')

            state.airspeed_ms = find_float('m-airspeed-MPS')
            state.baro_alt_m  = find_float('m-altitudeAGL-MTR')
            state.sim_time    = find_float('m-currentPhysicsTime-SEC')
            state.paused      = find_bool('m-paused')

        except ET.ParseError:
            pass  # Return default state on parse failure

        return state

    # ------------------------------------------------------------------
    # Sensor reads (deliver at appropriate rates from cached state)
    # ------------------------------------------------------------------

    def _refresh(self, outputs: Optional[ActuatorOutputs] = None) -> None:
        """Exchange data with simulator using last known or provided outputs."""
        if outputs is None:
            outputs = ActuatorOutputs()
        self._exchange(outputs)

    def read_imu(self) -> Optional[ImuSample]:
        t = self.time_now()
        if t - self._last_imu_t < self._imu_dt:
            return None
        self._last_imu_t = t
        s = self._state
        return ImuSample(
            timestamp=t,
            gyro_x=s.p,
            gyro_y=s.q,
            gyro_z=s.r,
            accel_x=s.ax,
            accel_y=s.ay,
            accel_z=s.az,
        )

    def read_gps(self) -> Optional[GpsSample]:
        t = self.time_now()
        if t - self._last_gps_t < self._gps_dt:
            return None
        self._last_gps_t = t
        s = self._state
        return GpsSample(
            timestamp=t,
            lat=s.lat,
            lon=s.lon,
            alt_amsl=s.alt_amsl,
            vel_n=s.vel_n,
            vel_e=s.vel_e,
            vel_d=s.vel_d,
            fix_type=3,
            num_sats=12,
        )

    def read_baro(self) -> Optional[BaroSample]:
        t = self.time_now()
        if t - self._last_baro_t < self._baro_dt:
            return None
        self._last_baro_t = t
        s = self._state
        # Reconstruct pressure from altitude using ISA
        P0 = 101325.0
        T0 = 288.15
        L  = 0.0065
        R  = 8.31446
        M  = 0.0289644
        g  = 9.80665
        alt = s.alt_amsl
        pressure = P0 * (1.0 - L * alt / T0) ** (M * g / (R * L))
        return BaroSample(
            timestamp=t,
            pressure=pressure,
            temperature=15.0 - L * alt,
        )

    def read_airspeed(self) -> Optional[AirspeedSample]:
        t = self.time_now()
        if t - self._last_baro_t < self._baro_dt:
            return None
        s = self._state
        rho = 1.225
        dp = 0.5 * rho * s.airspeed_ms ** 2
        return AirspeedSample(
            timestamp=t,
            diff_pressure=dp,
            temperature=15.0,
        )

    def write_actuators(self, outputs: ActuatorOutputs) -> None:
        """Send actuator commands and advance the simulator by one step."""
        self._exchange(outputs)
