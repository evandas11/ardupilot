#!/usr/bin/env python3
"""
RustPilot – main entry point.

Usage
-----
  # SITL with RealFlight Evolution (default):
  python main.py --mode sitl-rf --rf-host 127.0.0.1

  # SITL with mock HAL (no simulator needed):
  python main.py --mode mock

  # Run unit tests:
  python main.py --test

  # Show help:
  python main.py --help
"""

from __future__ import annotations

import argparse
import sys
import os

# Ensure the Tools directory is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def run_tests() -> int:
    """Run the full RustPilot test suite."""
    import unittest
    loader = unittest.TestLoader()
    suite  = loader.discover(
        start_dir=os.path.join(os.path.dirname(__file__), 'tests'),
        pattern='test_*.py',
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def run_mock_demo() -> None:
    """
    Run a brief closed-loop demo using the MockHal.
    Demonstrates EKF + cascade PID + TECS running together.
    """
    import time
    import math

    from rustpilot.hal.mock import MockHal
    from rustpilot.estimation.eskf import ErrorStateEKF
    from rustpilot.control.cascade import CascadePID, AttitudeSetpoint
    from rustpilot.navigation.tecs import TECS
    from rustpilot.hal.base import ActuatorOutputs

    print("=" * 60)
    print("RustPilot Mock SITL Demo")
    print("=" * 60)

    hal   = MockHal(airspeed_ms=22.0, altitude_m=100.0, noise_seed=42)
    ekf   = ErrorStateEKF()
    ctrl  = CascadePID()
    tecs  = TECS(cruise_speed_ms=22.0, throttle_cruise=0.55)

    hal.connect()
    hal.set_home(-43.5, 172.5, 10.0)
    tecs.set_target(22.0, 100.0)
    ctrl.set_attitude_target(AttitudeSetpoint(roll=0.0, pitch=0.0))

    outputs = ActuatorOutputs()
    t_start = time.monotonic()
    step = 0

    print(f"{'Step':>6} {'Time':>7} {'Roll':>8} {'Pitch':>8} {'Yaw':>8} "
          f"{'Alt':>8} {'Thr':>6} {'Ail':>7} {'Elev':>7}")
    print("-" * 75)

    while time.monotonic() - t_start < 5.0:
        t = hal.time_now()

        imu  = hal.read_imu()
        gps  = hal.read_gps()
        baro = hal.read_baro()

        if imu:
            ekf.predict(imu)
        if gps:
            ekf.update_gps(gps)
        if baro:
            ekf.update_baro(baro)

        roll_d, pitch_d, yaw_d = ekf.attitude_euler_deg
        roll  = math.radians(roll_d)
        pitch = math.radians(pitch_d)
        yaw   = math.radians(yaw_d)

        vel_ned = ekf.velocity_ned
        pos_ned = ekf.position_ned
        alt_amsl = 10.0 - pos_ned[2]  # home_alt - p_D

        airspeed = math.sqrt(vel_ned[0]**2 + vel_ned[1]**2)
        thr, pitch_cmd = tecs.update(airspeed, alt_amsl, t)
        ctrl.set_attitude_target(AttitudeSetpoint(roll=0.0, pitch=pitch_cmd))

        if imu:
            ctrl_out = ctrl.update(roll, pitch, yaw,
                                   imu.gyro_x, imu.gyro_y, imu.gyro_z, t)
            outputs = ActuatorOutputs(
                throttle=thr,
                aileron=ctrl_out.aileron,
                elevator=ctrl_out.elevator,
                rudder=ctrl_out.rudder,
            )

        hal.write_actuators(outputs)

        if step % 200 == 0:
            print(
                f"{step:>6} {t:>7.2f} "
                f"{roll_d:>8.2f} {pitch_d:>8.2f} {yaw_d:>8.2f} "
                f"{alt_amsl:>8.1f} {thr:>6.3f} "
                f"{outputs.aileron:>7.4f} {outputs.elevator:>7.4f}"
            )

        step += 1
        time.sleep(0.005)  # 200 Hz

    hal.disconnect()
    print("\nDemo complete.")
    print(f"EKF position uncertainty: {ekf.position_uncertainty_m}")
    print(f"Gyro bias estimate: {ekf.gyro_bias}")


def run_sitl_rf(args: argparse.Namespace) -> None:
    """Run SITL connected to RealFlight Evolution."""
    from rustpilot.sitl.flightaxis_bridge import FlightAxisBridge
    from rustpilot.navigation.mission import Mission, Waypoint

    bridge = FlightAxisBridge(
        rf_host=args.rf_host,
        rf_port=args.rf_port,
        gcs_host=args.gcs_host,
        gcs_port=args.gcs_port,
        listen_port=args.listen_port,
    )

    # Build a simple square mission
    mission = Mission()
    mission.set_home(args.home_lat, args.home_lon, args.home_alt)
    offsets = [
        (500, 0), (500, 500), (0, 500), (0, 0),
    ]
    import math
    R = 6378137.0
    lat0_r = math.radians(args.home_lat)
    for dn, de in offsets:
        lat = args.home_lat + math.degrees(dn / R)
        lon = args.home_lon + math.degrees(de / (R * math.cos(lat0_r)))
        mission.add_waypoint(Waypoint(
            lat=lat, lon=lon,
            alt_amsl=args.home_alt + 80.0,
            airspeed_ms=22.0,
        ))

    bridge.load_mission(mission)
    bridge.run()


def main() -> int:
    parser = argparse.ArgumentParser(
        description='RustPilot UAV Autopilot',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--mode', choices=['mock', 'sitl-rf', 'test'],
        default='mock',
        help='Operating mode (default: mock)',
    )
    parser.add_argument('--test', action='store_true', help='Run unit tests')
    parser.add_argument('--rf-host',     default='127.0.0.1', help='RealFlight host IP')
    parser.add_argument('--rf-port',     type=int, default=18083, help='FlightAxis port')
    parser.add_argument('--gcs-host',    default='127.0.0.1', help='GCS host IP')
    parser.add_argument('--gcs-port',    type=int, default=14551, help='GCS UDP port')
    parser.add_argument('--listen-port', type=int, default=14550, help='MAVLink listen port')
    parser.add_argument('--home-lat',    type=float, default=-43.5, help='Home latitude')
    parser.add_argument('--home-lon',    type=float, default=172.5, help='Home longitude')
    parser.add_argument('--home-alt',    type=float, default=10.0,  help='Home altitude AMSL (m)')

    args = parser.parse_args()

    if args.test or args.mode == 'test':
        return run_tests()
    elif args.mode == 'mock':
        run_mock_demo()
        return 0
    elif args.mode == 'sitl-rf':
        run_sitl_rf(args)
        return 0
    else:
        parser.print_help()
        return 1


if __name__ == '__main__':
    sys.exit(main())
