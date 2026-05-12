"""
HAL base – abstract data-classes and the HalBackend ABC.

All physical units are SI:
  angles      – radians
  angular rate – rad/s
  acceleration – m/s²
  velocity    – m/s  (NED frame)
  position    – m    (NED frame, relative to home) or geodetic (lat/lon deg, alt m AMSL)
  pressure    – Pa
  temperature – °C
  time        – seconds (monotonic)
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Sensor sample data-classes
# ---------------------------------------------------------------------------

@dataclass
class ImuSample:
    """One IMU measurement (body frame, FRD convention)."""
    timestamp: float          # seconds, monotonic
    gyro_x: float             # rad/s  roll rate
    gyro_y: float             # rad/s  pitch rate
    gyro_z: float             # rad/s  yaw rate
    accel_x: float            # m/s²   forward
    accel_y: float            # m/s²   right
    accel_z: float            # m/s²   down
    temperature: float = 25.0 # °C

    @property
    def gyro(self) -> tuple[float, float, float]:
        return (self.gyro_x, self.gyro_y, self.gyro_z)

    @property
    def accel(self) -> tuple[float, float, float]:
        return (self.accel_x, self.accel_y, self.accel_z)


@dataclass
class GpsSample:
    """One GPS fix."""
    timestamp: float          # seconds, monotonic
    lat: float                # degrees
    lon: float                # degrees
    alt_amsl: float           # m above mean sea level
    vel_n: float              # m/s  North
    vel_e: float              # m/s  East
    vel_d: float              # m/s  Down
    hacc: float = 1.0         # horizontal accuracy (m, 1-sigma)
    vacc: float = 1.5         # vertical accuracy (m, 1-sigma)
    sacc: float = 0.3         # speed accuracy (m/s, 1-sigma)
    fix_type: int = 3         # 0=no fix, 2=2D, 3=3D
    num_sats: int = 12

    @property
    def vel_ned(self) -> tuple[float, float, float]:
        return (self.vel_n, self.vel_e, self.vel_d)


@dataclass
class BaroSample:
    """One barometer measurement."""
    timestamp: float          # seconds, monotonic
    pressure: float           # Pa
    temperature: float        # °C

    @property
    def altitude_m(self) -> float:
        """ISA pressure-altitude (m), referenced to standard sea-level pressure."""
        P0 = 101325.0
        T0 = 288.15
        L  = 0.0065
        R  = 8.31446
        M  = 0.0289644
        g  = 9.80665
        return (T0 / L) * (1.0 - (self.pressure / P0) ** (R * L / (M * g)))


@dataclass
class AirspeedSample:
    """Differential-pressure airspeed sensor."""
    timestamp: float          # seconds, monotonic
    diff_pressure: float      # Pa  (dynamic pressure = 0.5 * rho * v²)
    temperature: float        # °C  (for density correction)

    @property
    def airspeed_ms(self) -> float:
        """Indicated airspeed (m/s) using ISA sea-level density."""
        rho = 1.225  # kg/m³ at sea level, 15 °C
        dp = max(self.diff_pressure, 0.0)
        return math.sqrt(2.0 * dp / rho)


@dataclass
class ActuatorOutputs:
    """
    Normalised actuator commands sent to the flight controller outputs.
    Values are in [-1, +1] for control surfaces and [0, 1] for throttle.
    """
    throttle: float = 0.0     # [0, 1]
    aileron: float  = 0.0     # [-1, +1]  positive = right wing down
    elevator: float = 0.0     # [-1, +1]  positive = nose up
    rudder: float   = 0.0     # [-1, +1]  positive = nose right
    # Auxiliary channels (flaps, gear, etc.)
    aux: list[float] = field(default_factory=lambda: [0.0] * 8)


# ---------------------------------------------------------------------------
# Abstract HAL backend
# ---------------------------------------------------------------------------

class HalBackend(abc.ABC):
    """
    Abstract base class every HAL backend must implement.

    The flight stack calls these methods; the backend translates them to
    whatever the underlying hardware or simulator requires.
    """

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def connect(self) -> None:
        """Open connection to hardware / simulator."""

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Close connection cleanly."""

    @property
    @abc.abstractmethod
    def is_connected(self) -> bool:
        """Return True if the backend is ready to provide data."""

    # ------------------------------------------------------------------
    # Sensor reads  (return None if no new data is available)
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def read_imu(self) -> Optional[ImuSample]:
        """Return the latest IMU sample or None."""

    @abc.abstractmethod
    def read_gps(self) -> Optional[GpsSample]:
        """Return the latest GPS sample or None."""

    @abc.abstractmethod
    def read_baro(self) -> Optional[BaroSample]:
        """Return the latest barometer sample or None."""

    @abc.abstractmethod
    def read_airspeed(self) -> Optional[AirspeedSample]:
        """Return the latest airspeed sample or None."""

    # ------------------------------------------------------------------
    # Actuator write
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def write_actuators(self, outputs: ActuatorOutputs) -> None:
        """Send actuator commands to hardware / simulator."""

    # ------------------------------------------------------------------
    # Time
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def time_now(self) -> float:
        """Return current monotonic time in seconds."""

    # ------------------------------------------------------------------
    # Home position
    # ------------------------------------------------------------------

    def set_home(self, lat: float, lon: float, alt_amsl: float) -> None:
        """Set the home/origin geodetic position (optional override)."""
        self._home_lat = lat
        self._home_lon = lon
        self._home_alt = alt_amsl

    def get_home(self) -> tuple[float, float, float]:
        """Return (lat_deg, lon_deg, alt_amsl_m)."""
        return (
            getattr(self, '_home_lat', 0.0),
            getattr(self, '_home_lon', 0.0),
            getattr(self, '_home_alt', 0.0),
        )
