"""Decide whether the robot must stop, with hysteresis and a fail-safe."""

from typing import Optional, Tuple


class PersonStopLogic:
    """
    Stop while a person conflicts with the driving corridor.

    Driving resumes only after the corridor has been free for
    ``release_delay`` seconds, so a single noisy prediction does not make the
    robot jerk forward. If no detection message arrived for
    ``detection_timeout`` seconds (detector not started yet or crashed), the
    robot stops as well: without detections nobody can be seen. Keep this
    timeout well above the gaps between camera frames: Gazebo delivers them
    unevenly under load, with pauses of more than 1 s. Persons that move
    during such a gap are still covered, because their tracks are predicted.
    """

    def __init__(self, release_delay: float, detection_timeout: float) -> None:
        """Store the thresholds; the robot starts in the stopped state."""
        self.release_delay = release_delay
        self.detection_timeout = detection_timeout
        self._last_message: Optional[float] = None
        self._last_conflict: Optional[float] = None

    def detections_received(self, now: float) -> None:
        """Note that the detector is alive."""
        self._last_message = now

    def state(self, conflict: Optional[str], now: float) -> Tuple[bool, str]:
        """
        Return (stop, human-readable reason) at time ``now``.

        ``conflict`` describes the current corridor conflict, None if free.
        """
        if (self._last_message is None
                or now - self._last_message > self.detection_timeout):
            return True, 'no detector data'
        if conflict is not None:
            self._last_conflict = now
            return True, conflict
        if (self._last_conflict is not None
                and now - self._last_conflict < self.release_delay):
            return True, 'path clearing'
        return False, 'path clear'
