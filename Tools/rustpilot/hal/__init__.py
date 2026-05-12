"""
HAL – Hardware Abstraction Layer
================================
All sensor/actuator access goes through abstract base classes defined here.
Concrete backends (Mock, SITL-FlightAxis, SITL-XPlane, real hardware) each
implement these interfaces so the flight stack above never needs to change.
"""

from rustpilot.hal.base import (
    ImuSample,
    GpsSample,
    BaroSample,
    AirspeedSample,
    ActuatorOutputs,
    HalBackend,
)
from rustpilot.hal.mock import MockHal
from rustpilot.hal.sitl_flightaxis import FlightAxisHal

__all__ = [
    "ImuSample",
    "GpsSample",
    "BaroSample",
    "AirspeedSample",
    "ActuatorOutputs",
    "HalBackend",
    "MockHal",
    "FlightAxisHal",
]
