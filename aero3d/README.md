# Aero3D — Autonomous 3D Aerobatics System

Autonomous execution of extreme 3D aerobatic maneuvers using imitation learning (behavior cloning) on top of ArduPlane.

## Architecture

```
RealFlight Evolution (SITL)
        │
        │ FlightAxis SOAP @ 100Hz
        ▼
┌─────────────────────────────────────────────────────────┐
│                    aero3d/ pipeline                     │
│                                                         │
│  flightaxis_client.py  ←── raw state @ 100Hz            │
│         │                                               │
│  data_collector.py     ←── sync stick + state           │
│         │                                               │
│  maneuver_segmenter.py ←── auto-label by attitude sig   │
│         │                                               │
│  dataset.py            ←── PyTorch Dataset              │
│         │                                               │
│  model.py              ←── BC neural network            │
│         │                                               │
│  trainer.py            ←── training loop                │
│         │                                               │
│  inference_engine.py   ←── 100Hz inference              │
└─────────────────────────────────────────────────────────┘
        │
        │ MAVLink RC_CHANNELS_OVERRIDE
        ▼
┌─────────────────────────────────────────────────────────┐
│  companion_controller.py  (Raspberry Pi / Jetson Nano)  │
│  safety_monitor.py        (hardcoded, non-bypassable)   │
└─────────────────────────────────────────────────────────┘
        │
        │ MAVLink telemetry (ATTITUDE, VFR_HUD)
        ▼
   Pixhawk 6C / F405 Wing FC  ←── ArduPlane
        │
        ▼
   120cc 3D Aerobatic Aircraft
```

## Maneuver Classes

| ID | Name            | Key Signature                              |
|----|-----------------|---------------------------------------------|
| 0  | hover           | pitch≈90°, airspeed≈0, throttle high        |
| 1  | inverted_hover  | pitch≈-90°, airspeed≈0, throttle high       |
| 2  | torque_roll     | hover + continuous roll rate                |
| 3  | tic_toc         | alternating ±90° pitch, low airspeed        |
| 4  | waterfall       | continuous pitch rotation through 360°      |
| 5  | harrier         | high AoA, low airspeed, wings level         |
| 6  | knife_edge_spin | 90° bank, yaw-driven, low airspeed          |
| 7  | rolling_harrier | harrier + continuous roll                   |
| 8  | transition      | between-maneuver state                      |
| 9  | unknown         | unclassified                                |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# 1. Collect training data (RealFlight must be running)
python -m aero3d.data_collector --maneuver hover --duration 300

# 2. Segment and label collected data
python -m aero3d.maneuver_segmenter --input data/raw/ --output data/labeled/

# 3. Train behavior cloning model
python -m aero3d.trainer --data data/labeled/ --maneuver hover --epochs 200

# 4. Run inference (companion computer mode)
python -m aero3d.companion_controller --model models/hover_best.pt --connect udp:127.0.0.1:14550
```

## Safety

The safety monitor is **hardcoded and cannot be bypassed**:
- Altitude floor: 5m AGL (configurable floor, not ceiling)
- Airspeed envelope: 5–45 m/s
- Attitude limits trigger recovery mode
- Physical stick movement → immediate pilot override
- Watchdog: model inference must complete within 15ms or safety takes over
