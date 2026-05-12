"""
FlightAxisBridge – integrates the full RustPilot flight stack with
RealFlight Evolution via the FlightAxis SOAP API.

This is the top-level SITL runner.  It:
  1. Connects to RealFlight via FlightAxisHal
  2. Runs the EKF predict/update loop
  3. Runs the cascade PID controller
  4. Runs TECS + L1 navigation
  5. Streams MAVLink telemetry to a GCS
  6. Receives MAVLink commands from the GCS

Usage
-----
  bridge = FlightAxisBridge(rf_host="127.0.0.1")
  bridge.load_mission(mission)
  bridge.run()   # blocks until Ctrl-C
"""

from __future__ import annotations

import math
import signal
import time
from typing import Optional

from rustpilot.hal.sitl_flightaxis import FlightAxisHal
from rustpilot.estimation.eskf import ErrorStateEKF
from rustpilot.control.cascade import CascadePID, AttitudeSetpoint
from rustpilot.navigation.tecs import TECS
from rustpilot.navigation.l1 import L1Guidance
from rustpilot.navigation.mission import Mission, MissionRunner
from rustpilot.comms.mavlink_interface import MAVLinkInterface
from rustpilot.comms.heartbeat import HeartbeatManager
from rustpilot.comms.telemetry import TelemetryStreamer
from rustpilot.hal.base import ActuatorOutputs


class FlightAxisBridge:
    """
    Full RustPilot flight stack connected to RealFlight Evolution.

    Parameters
    ----------
    rf_host         : RealFlight host IP
    rf_port         : FlightAxis port (default 18083)
    gcs_host        : GCS IP for MAVLink telemetry
    gcs_port        : GCS UDP port
    listen_port     : Local UDP port for MAVLink receive
    loop_rate_hz    : Main loop rate (Hz)
    """

    def __init__(
        self,
        rf_host:      str   = "127.0.0.1",
        rf_port:      int   = 18083,
        gcs_host:     str   = "127.0.0.1",
        gcs_port:     int   = 14551,
        listen_port:  int   = 14550,
        loop_rate_hz: float = 200.0,
    ) -> None:
        # HAL
        self._hal = FlightAxisHal(host=rf_host, port=rf_port)

        # EKF
        self._ekf = ErrorStateEKF()

        # Control
        self._cascade = CascadePID()
        self._tecs    = TECS()
        self._l1      = L1Guidance()
        self._mission_runner = MissionRunner(l1=self._l1, tecs=self._tecs)

        # Comms
        self._mav = MAVLinkInterface(
            listen_port=listen_port,
            gcs_host=gcs_host,
            gcs_port=gcs_port,
        )
        self._heartbeat  = HeartbeatManager(self._mav)
        self._telemetry  = TelemetryStreamer(self._mav)

        self._loop_dt = 1.0 / loop_rate_hz
        self._running = False

        # Register MAVLink command handler
        self._mav.on_command(self._on_command)

        # Default parameters
        self._mav.load_params({
            'CRUISE_SPEED':   22.0,
            'CRUISE_THROTTLE': 50.0,
            'TECS_TIME_CONST': 5.0,
            'L1_PERIOD':      20.0,
            'ROLL_LIM_DEG':   45.0,
            'PITCH_MAX_DEG':  20.0,
            'PITCH_MIN_DEG': -15.0,
        })

    # ------------------------------------------------------------------
    # Mission
    # ------------------------------------------------------------------

    def load_mission(self, mission: Mission) -> None:
        self._mission_runner.load_mission(mission)

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Connect and run the flight stack. Blocks until stopped."""
        print("[RustPilot] Connecting to RealFlight Evolution...")
        self._hal.connect()
        print(f"[RustPilot] Connected to FlightAxis at {self._hal._host}:{self._hal._port}")

        self._mav.start()
        print("[RustPilot] MAVLink interface started")

        self._running = True
        signal.signal(signal.SIGINT, self._signal_handler)

        att_sp = AttitudeSetpoint()
        throttle = 0.5
        outputs = ActuatorOutputs()

        loop_count = 0
        t_start = time.monotonic()

        print("[RustPilot] Flight stack running. Press Ctrl-C to stop.")

        while self._running:
            t_loop_start = time.monotonic()
            t = self._hal.time_now()

            # ----------------------------------------------------------
            # 1. Read sensors
            # ----------------------------------------------------------
            imu  = self._hal.read_imu()
            gps  = self._hal.read_gps()
            baro = self._hal.read_baro()

            # ----------------------------------------------------------
            # 2. EKF predict (every IMU sample)
            # ----------------------------------------------------------
            if imu is not None:
                self._ekf.predict(imu)

            # ----------------------------------------------------------
            # 3. EKF update (GPS + baro)
            # ----------------------------------------------------------
            if gps is not None:
                self._ekf.update_gps(gps)

            if baro is not None:
                self._ekf.update_baro(baro)

            # ----------------------------------------------------------
            # 4. Extract state estimates
            # ----------------------------------------------------------
            roll_d, pitch_d, yaw_d = self._ekf.attitude_euler_deg
            roll  = math.radians(roll_d)
            pitch = math.radians(pitch_d)
            yaw   = math.radians(yaw_d)

            vel_ned = self._ekf.velocity_ned
            pos_ned = self._ekf.position_ned

            gs = math.sqrt(vel_ned[0] ** 2 + vel_ned[1] ** 2)
            airspeed = gs  # simplified (no wind model)

            home_lat, home_lon, home_alt = self._hal.get_home()
            alt_amsl = home_alt - pos_ned[2]  # NED down → altitude

            # ----------------------------------------------------------
            # 5. Navigation (mission runner → attitude + throttle setpoint)
            # ----------------------------------------------------------
            if self._mission_runner.is_active and self._ekf.is_initialised:
                att_sp, throttle = self._mission_runner.update(
                    tuple(pos_ned),
                    tuple(vel_ned),
                    airspeed,
                    alt_amsl,
                    t,
                )
                self._cascade.set_attitude_target(att_sp)

            # ----------------------------------------------------------
            # 6. TECS (if not in mission mode, hold altitude)
            # ----------------------------------------------------------
            if not self._mission_runner.is_active:
                thr, pitch_cmd = self._tecs.update(airspeed, alt_amsl, t)
                throttle = thr
                att_sp.pitch = pitch_cmd
                self._cascade.set_attitude_target(att_sp)

            # ----------------------------------------------------------
            # 7. Cascade PID → actuator outputs
            # ----------------------------------------------------------
            if imu is not None:
                ctrl_out = self._cascade.update(
                    roll, pitch, yaw,
                    imu.gyro_x, imu.gyro_y, imu.gyro_z,
                    t,
                )
                outputs = ActuatorOutputs(
                    throttle=throttle,
                    aileron=ctrl_out.aileron,
                    elevator=ctrl_out.elevator,
                    rudder=ctrl_out.rudder,
                )

            # ----------------------------------------------------------
            # 8. Write actuators to simulator
            # ----------------------------------------------------------
            self._hal.write_actuators(outputs)

            # ----------------------------------------------------------
            # 9. MAVLink telemetry
            # ----------------------------------------------------------
            self._heartbeat.tick(t)

            lat = home_lat
            lon = home_lon
            if gps is not None:
                lat = gps.lat
                lon = gps.lon

            self._telemetry.update(
                t,
                roll_rad=roll, pitch_rad=pitch, yaw_rad=yaw,
                roll_rate=imu.gyro_x if imu else 0.0,
                pitch_rate=imu.gyro_y if imu else 0.0,
                yaw_rate=imu.gyro_z if imu else 0.0,
                lat=lat, lon=lon,
                alt_amsl=alt_amsl, alt_rel=alt_amsl - home_alt,
                vel_n=vel_ned[0], vel_e=vel_ned[1], vel_d=vel_ned[2],
                airspeed=airspeed,
                throttle=throttle,
                nav_roll=att_sp.roll, nav_pitch=att_sp.pitch,
                xtrack_err=self._l1.cross_track_error,
                alt_error=self._tecs.state.target_altitude - alt_amsl,
                aspd_error=self._tecs.state.target_airspeed - airspeed,
            )

            # ----------------------------------------------------------
            # 10. Rate limiting
            # ----------------------------------------------------------
            elapsed = time.monotonic() - t_loop_start
            sleep_t = self._loop_dt - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)

            loop_count += 1
            if loop_count % 1000 == 0:
                actual_rate = loop_count / (time.monotonic() - t_start)
                print(
                    f"[RustPilot] t={t:.1f}s | "
                    f"Roll={roll_d:.1f}° Pitch={pitch_d:.1f}° Yaw={yaw_d:.1f}° | "
                    f"Alt={alt_amsl:.1f}m | AS={airspeed:.1f}m/s | "
                    f"Rate={actual_rate:.0f}Hz | "
                    f"{self._mission_runner.progress_str()}"
                )

        self._shutdown()

    # ------------------------------------------------------------------
    # Signal / shutdown
    # ------------------------------------------------------------------

    def _signal_handler(self, sig, frame) -> None:
        print("\n[RustPilot] Shutting down...")
        self._running = False

    def _shutdown(self) -> None:
        self._hal.write_actuators(ActuatorOutputs(throttle=0.0))
        self._hal.disconnect()
        self._mav.stop()
        print("[RustPilot] Shutdown complete.")

    # ------------------------------------------------------------------
    # Command handler
    # ------------------------------------------------------------------

    def _on_command(self, cmd: dict) -> None:
        cmd_id = cmd.get('cmd', 0)
        if cmd_id == 400:  # ARM/DISARM
            armed = cmd.get('p1', 0) > 0.5
            self._mav.armed = armed
            if armed:
                self._mission_runner.start()
                self._mav.send_statustext(6, "Mission started")
            else:
                self._mission_runner.abort()
                self._mav.send_statustext(6, "Mission aborted")
