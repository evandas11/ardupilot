"""
HeartbeatManager – maintains a 1 Hz MAVLink heartbeat.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rustpilot.comms.mavlink_interface import MAVLinkInterface


class HeartbeatManager:
    """
    Sends a MAVLink HEARTBEAT message at 1 Hz.

    Call tick() from the main loop; it will send the heartbeat
    only when the 1-second interval has elapsed.
    """

    def __init__(self, mav: 'MAVLinkInterface', rate_hz: float = 1.0) -> None:
        self._mav = mav
        self._interval = 1.0 / rate_hz
        self._last_t = 0.0

    def tick(self, t: float) -> None:
        if t - self._last_t >= self._interval:
            self._mav.send_heartbeat()
            self._last_t = t
