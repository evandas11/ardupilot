"""
aero3d — Autonomous 3D Aerobatics via Behavior Cloning on ArduPlane.

Modules:
    flightaxis_client   : Direct FlightAxis SOAP interface to RealFlight @ 100Hz
    data_collector      : Synchronized stick + state recording
    maneuver_segmenter  : Attitude-signature-based auto-labeling
    dataset             : PyTorch Dataset for behavior cloning
    model               : Neural network architectures
    trainer             : Training loop with augmentation
    inference_engine    : 100Hz non-blocking inference
    companion_controller: MAVLink bridge (companion computer)
    safety_monitor      : Hardcoded safety envelope (non-bypassable)
"""

__version__ = "0.1.0"
__author__ = "Evan / aero3d"
