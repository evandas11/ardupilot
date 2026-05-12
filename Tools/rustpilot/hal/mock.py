"""
MockHal – deterministic, noise-injected HAL backend for unit testing.

Simulates a fixed-wing aircraft in straight-and-level flight with
configurable sensor noise so the EKF and controllers can be tested
without a real simulator.
"""

from __future__ import annotations

import math
import random
import time
from typing import Optional

from rustpilot.hal.base import (
    HalBackend,
    ImuSample,
    GpsSample,
    BaroSample,
    AirspeedSample,
    ActuatorOutputs,
)


class MockHal(HalBackend):
    """
    Deterministic mock HAL.

    Parameters
    ----------
    imu_rate_hz     : IMU update rate (default 200 Hz)
    gps_rate_hz     : GPS update rate (default 5 Hz)
    baro_rate_hz    : Barometer update rate (default 50 Hz)
    airspeed_ms     : Simulated true airspeed (m/s)
    altitude_m      : Simulated altitude AMSL (m)
    noise_seed      : RNG seed for reproducibility
    """

    # Sensor noise standard deviations (1-sigma)
    GYRO_NOISE_RAD_S   = 0.003   # rad/s
    ACCEL_NOISE_MS2    = 0.05    # m/s²
    GPS_POS_NOISE_M    = 1.0     # m
    GPS_VEL_NOISE_MS   = 0.1     # m/s
    BARO_NOISE_PA      = 5.0     # Pa  (~0.4 m altitude noise)
    AIRSPEED_NOISE_PA  = 2.0     # Pa

    def __init__(
        self,
        imu_rate_hz: float = 200.0,
        gps_rate_hz: float = 5.0,
        baro_rate_hz: float = 50.0,
        airspeed_ms: float = 25.0,
        altitude_m: float = 100.0,
        lat: float = -43.5,
        lon: float = 172.5,
        noise_seed: int = 42,
    ) -> None:
        self._imu_dt   = 1.0 / imu_rate_hz
        self._gps_dt   = 1.0 / gps_rate_hz
        self._baro_dt  = 1.0 / baro_rate_hz
        self._airspeed = airspeed_ms
        self._altitude = altitude_m
        self._lat      = lat
        self._lon      = lon

        self._rng = random.Random(noise_seed)
        self._connected = False
        self._t0: float = 0.0

        self._last_imu_t      = 0.0
        self._last_gps_t      = 0.0
        self._last_baro_t     = 0.0
        self._last_airspeed_t = 0.0

        # Simulated gyro bias (rad/s) – constant drift
        self._gyro_bias = (0.002, -0.001, 0.0015)

        # Actuator state (for simple aerodynamic response)
        self._actuators = ActuatorOutputs()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        self._t0 = time.monotonic()
        self._last_imu_t      = 0.0
        self._last_gps_t      = 0.0
        self._last_baro_t     = 0.0
        self._last_airspeed_t = 0.0
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ------------------------------------------------------------------
    # Time
    # ------------------------------------------------------------------

    def time_now(self) -> float:
        return time.monotonic() - self._t0

    # ------------------------------------------------------------------
    # Sensor reads
    # ------------------------------------------------------------------

    def read_imu(self) -> Optional[ImuSample]:
        t = self.time_now()
        if t - self._last_imu_t < self._imu_dt:
            return None
        self._last_imu_t = t

        n = self._rng.gauss
        # Gravity in body frame (level flight, FRD): accel_z ≈ +g
        g = 9.80665
        return ImuSample(
            timestamp=t,
            gyro_x=self._gyro_bias[0] + n(0, self.GYRO_NOISE_RAD_S),
            gyro_y=self._gyro_bias[1] + n(0, self.GYRO_NOISE_RAD_S),
            gyro_z=self._gyro_bias[2] + n(0, self.GYRO_NOISE_RAD_S),
            accel_x=n(0, self.ACCEL_NOISE_MS2),
            accel_y=n(0, self.ACCEL_NOISE_MS2),
            accel_z=g + n(0, self.ACCEL_NOISE_MS2),
            temperature=25.0 + n(0, 0.1),
        )

    def read_gps(self) -> Optional[GpsSample]:
        t = self.time_now()
        if t - self._last_gps_t < self._gps_dt:
            return None
        self._last_gps_t = t

        n = self._rng.gauss
        # Aircraft flying north at self._airspeed
        return GpsSample(
            timestamp=t,
            lat=self._lat + n(0, self.GPS_POS_NOISE_M / 111320.0),
            lon=self._lon + n(0, self.GPS_POS_NOISE_M / 111320.0),
            alt_amsl=self._altitude + n(0, self.GPS_POS_NOISE_M),
            vel_n=self._airspeed + n(0, self.GPS_VEL_NOISE_MS),
            vel_e=n(0, self.GPS_VEL_NOISE_MS),
            vel_d=n(0, self.GPS_VEL_NOISE_MS),
            fix_type=3,
            num_sats=12,
        )

    def read_baro(self) -> Optional[BaroSample]:
        t = self.time_now()
        if t - self._last_baro_t < self._baro_dt:
            return None
        self._last_baro_t = t

        n = self._rng.gauss
        # ISA pressure at altitude
        P0 = 101325.0
        T0 = 288.15
        L  = 0.0065
        R  = 8.31446
        M  = 0.0289644
        g  = 9.80665
        pressure = P0 * (1.0 - L * self._altitude / T0) ** (M * g / (R * L))
        return BaroSample(
            timestamp=t,
            pressure=pressure + n(0, self.BARO_NOISE_PA),
            temperature=15.0 - L * self._altitude / 1.0 + n(0, 0.5),
        )

    def read_airspeed(self) -> Optional[AirspeedSample]:
        t = self.time_now()
        if t - self._last_airspeed_t < self._baro_dt:
            return None
        self._last_airspeed_t = t
        n = self._rng.gauss
        rho = 1.225
        dp = 0.5 * rho * self._airspeed ** 2
        return AirspeedSample(
            timestamp=t,
            diff_pressure=dp + n(0, self.AIRSPEED_NOISE_PA),
            temperature=15.0,
        )

    # ------------------------------------------------------------------
    # Actuator write
    # ------------------------------------------------------------------

    def write_actuators(self, outputs: ActuatorOutputs) -> None:
        self._actuators = outputs
        # In mock mode we don't actually move anything, but we could
        # update simulated state here for closed-loop testing.
