"""
RustPilot – Custom UAV Autopilot (Python Reference Implementation)
==================================================================
A clean-room Python implementation of the RustPilot autopilot stack.

Layer overview
--------------
  hal/          Hardware Abstraction Layer – traits + mock/SITL backends
  estimation/   12-state Error-State EKF (IMU + GPS + Baro fusion)
  control/      Cascade PID (attitude outer loop, rate inner loop)
  navigation/   TECS energy controller + L1 lateral guidance
  comms/        MAVLink ardupilotmega dialect interface
  sitl/         FlightAxis SOAP client + generic SITL bridge
  tests/        Unit and integration tests
"""

__version__ = "0.1.0"
__author__ = "RustPilot Project"
