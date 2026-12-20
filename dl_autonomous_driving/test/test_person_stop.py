"""Unit tests for odometry, tracking, corridor check and stop decision."""

import math

from dl_autonomous_driving.camera_model import CameraModel
from dl_autonomous_driving.corridor import (centre_line, check_tracks,
                                            CorridorConfig)
from dl_autonomous_driving.odometry import OdometryBuffer, Pose2D
from dl_autonomous_driving.person_tracker import (approach_positions,
                                                  Measurement, PersonTracker,
                                                  TrackerConfig)
from dl_autonomous_driving.stop_logic import PersonStopLogic
import numpy as np
import pytest

FRAME_DT = 1.0 / 7.0          # detections per second in the simulation
ROBOT = Pose2D(0.0, 0.0, 0.0)
CAMERA = CameraModel()
CORRIDOR = CorridorConfig()
STRAIGHT = centre_line(0.2, 0.0, CORRIDOR.length)


def measurement(x, y, sigma=0.05):
    return Measurement(np.array([x, y]), np.eye(2) * sigma ** 2)


def always_visible(_):
    return True


def never_visible(_):
    return False


def walk(tracker, start, velocity, frames, visible=always_visible, t0=0.0):
    """Feed a person walking at constant velocity; returns the last stamp."""
    stamp = t0
    for i in range(frames):
        stamp = t0 + i * FRAME_DT
        position = np.array(start) + np.array(velocity) * stamp
        tracker.update(stamp, [measurement(*position)], visible)
    return stamp


# --- odometry ------------------------------------------------------------

def test_pose_round_trip():
    pose = Pose2D(1.0, 2.0, 0.7)
    assert pose.to_local(*pose.to_world(0.3, -0.4)) == pytest.approx(
        (0.3, -0.4))


def test_odometry_interpolates_position_and_heading():
    buffer = OdometryBuffer(duration=2.0)
    buffer.add(0.0, Pose2D(0.0, 0.0, math.pi - 0.1))
    buffer.add(1.0, Pose2D(1.0, 0.0, -math.pi + 0.1))
    pose = buffer.at(0.5)
    assert pose.x == pytest.approx(0.5)
    # Shorter way round across +-pi, not through 0.
    assert abs(math.cos(pose.yaw) + 1.0) < 1e-6


# --- tracker -------------------------------------------------------------

def test_tracker_estimates_walking_velocity():
    tracker = PersonTracker(TrackerConfig())
    walk(tracker, (3.0, 2.0), (0.0, -1.35), frames=10)
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].state[2:] == pytest.approx([0.0, -1.35],
                                                        abs=0.1)


def test_two_persons_get_two_tracks():
    tracker = PersonTracker(TrackerConfig())
    for i in range(5):
        tracker.update(i * FRAME_DT, [measurement(2.0, 1.0),
                                      measurement(2.0, -1.0)],
                       always_visible)
    assert len(tracker.tracks) == 2


def test_single_false_detection_is_dropped():
    tracker = PersonTracker(TrackerConfig())
    tracker.update(0.0, [measurement(1.0, 0.0)], always_visible)
    tracker.update(FRAME_DT, [], always_visible)
    assert not tracker.tracks


def test_missing_visible_track_is_deleted():
    config = TrackerConfig()
    tracker = PersonTracker(config)
    stamp = walk(tracker, (2.0, 0.0), (0.0, 0.0), frames=5)
    for i in range(1, config.max_misses + 1):
        tracker.update(stamp + i * FRAME_DT, [], always_visible)
    assert not tracker.tracks


def test_out_of_view_track_coasts_then_expires():
    config = TrackerConfig()
    tracker = PersonTracker(config)
    stamp = walk(tracker, (0.5, 1.5), (0.0, -1.0), frames=5)
    tracker.update(stamp + 1.0, [], never_visible)
    assert len(tracker.tracks) == 1
    assert not tracker.tracks[0].visible
    tracker.update(stamp + config.coast_time + 0.1, [], never_visible)
    assert not tracker.tracks


# --- camera model --------------------------------------------------------

def test_camera_measurement_is_in_robot_frame():
    m = CAMERA.measurement(x_right=0.5, z_forward=2.0, pose=ROBOT)
    assert m.position == pytest.approx([2.0 + CAMERA.camera_x, -0.5])
    # Forward uncertainty grows faster than lateral uncertainty.
    assert m.covariance[0, 0] > m.covariance[1, 1]


def test_camera_visibility():
    assert CAMERA.is_visible(np.array([2.0, 0.0]), ROBOT)
    assert not CAMERA.is_visible(np.array([0.3, 1.0]), ROBOT)   # beside
    assert not CAMERA.is_visible(np.array([-1.0, 0.0]), ROBOT)  # behind


# --- corridor ------------------------------------------------------------

def test_centre_line_curves_left_for_positive_turn_rate():
    path = centre_line(0.2, 0.4, 1.0)
    assert path[-1, 1] > 0.1
    assert np.linalg.norm(np.diff(path, axis=0), axis=1).sum() == \
        pytest.approx(1.0, abs=0.01)


def conflict_times(tracker, now):
    return [v.conflict_time for v in check_tracks(tracker, ROBOT, now,
                                                  STRAIGHT, CORRIDOR)]


def test_person_walking_into_corridor_conflicts_before_entering():
    tracker = PersonTracker(TrackerConfig())
    # Crossing walker 2 m ahead, coming from 2 m to the left.
    stamp = walk(tracker, (2.0 - 0.6, 2.0), (0.0, -1.35), frames=6)
    position = tracker.tracks[0].state[:2]
    assert abs(position[1]) > CORRIDOR.half_width + CORRIDOR.max_margin
    (time,) = conflict_times(tracker, stamp)
    assert time is not None and 0.0 < time <= CORRIDOR.horizon


def test_person_walking_away_does_not_conflict():
    tracker = PersonTracker(TrackerConfig())
    stamp = walk(tracker, (0.8, 1.0), (0.0, 1.0), frames=8)
    assert conflict_times(tracker, stamp) == [None]


def test_person_standing_beside_lane_does_not_conflict():
    tracker = PersonTracker(TrackerConfig())
    stamp = walk(tracker, (0.8, 1.2), (0.0, 0.0), frames=8)
    assert conflict_times(tracker, stamp) == [None]


def test_out_of_view_person_still_blocks():
    tracker = PersonTracker(TrackerConfig())
    # Walks out of the image to the side, towards the robot's path.
    stamp = walk(tracker, (0.6, 2.0), (0.0, -1.0), frames=6)
    tracker.update(stamp + 0.3, [], never_visible)
    (time,) = conflict_times(tracker, stamp + 0.3)
    assert time is not None


def test_out_of_view_person_walking_away_may_return():
    tracker = PersonTracker(TrackerConfig())
    # Crossed the corridor and left the image to the side, walking away.
    stamp = walk(tracker, (0.8, -0.2), (0.0, 1.35), frames=4)
    tracker.update(stamp + 0.3, [], never_visible)
    (time,) = conflict_times(tracker, stamp + 0.3)
    assert time is not None


def test_no_turn_around_when_the_return_is_known():
    tracker = PersonTracker(TrackerConfig())
    # Same walker; the map of dynamics knows when it is back, so the node
    # passes its id in no_turn: only the constant-velocity prediction is left.
    stamp = walk(tracker, (0.8, -0.2), (0.0, 1.35), frames=4)
    tracker.update(stamp + 0.3, [], never_visible)
    (track,) = tracker.tracks
    views = check_tracks(tracker, ROBOT, stamp + 0.3, STRAIGHT, CORRIDOR,
                         no_turn={track.id})
    assert [v.conflict_time for v in views] == [None]


def test_walker_leaving_a_crossing_out_of_view_moves_at_learned_speed():
    tracker = PersonTracker(TrackerConfig())
    # Seen only briefly while crossing: the tracker estimates 0.7 m/s, the
    # walker really walks 1.35 m/s and is out of the corridor 0.35 s later.
    stamp = walk(tracker, (0.6, 0.35 - 3 * FRAME_DT * 0.7), (0.0, 0.7),
                 frames=4)
    tracker.update(stamp + 0.35, [], never_visible)
    (track,) = tracker.tracks
    slow = check_tracks(tracker, ROBOT, stamp + 0.35, STRAIGHT, CORRIDOR,
                        no_turn={track.id})
    assert slow[0].conflict_time == 0.0
    learned = check_tracks(tracker, ROBOT, stamp + 0.35, STRAIGHT, CORRIDOR,
                           no_turn={track.id},
                           walk_away={track.id: np.array([0.0, 1.35])})
    assert learned[0].conflict_time is None


def test_visible_person_walking_away_does_not_block():
    tracker = PersonTracker(TrackerConfig())
    stamp = walk(tracker, (0.8, 0.8), (0.0, 1.35), frames=4)
    assert conflict_times(tracker, stamp) == [None]


def test_approach_positions_walk_to_nearest_path_point():
    path = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    positions = approach_positions(np.array([1.0, 2.0]), path,
                                   np.array([0.0, 1.0, 2.0]), 1.0)
    np.testing.assert_allclose(positions, [[1.0, 2.0], [1.0, 1.0],
                                           [1.0, 0.0]])


def test_new_person_beside_lane_blocks_until_velocity_known():
    tracker = PersonTracker(TrackerConfig())
    # Just stepped out from behind a corner, 1 m beside the path: may be
    # walking towards it, the velocity is not known yet.
    tracker.update(0.0, [measurement(0.6, 1.0)], always_visible)
    assert tracker.velocity_unknown(tracker.tracks[0])
    (time,) = conflict_times(tracker, 0.0)
    assert time is not None and time <= CORRIDOR.horizon
    # Seen standing for a while: velocity known, no conflict any more.
    stamp = walk(tracker, (0.6, 1.0), (0.0, 0.0), frames=8, t0=FRAME_DT)
    assert not tracker.velocity_unknown(tracker.tracks[0])
    assert conflict_times(tracker, stamp) == [None]


def test_far_person_is_assumed_to_approach_only_while_new():
    config = TrackerConfig()
    tracker = PersonTracker(config)
    # Walker pacing its line 5.5 m ahead, across the robot's heading (as in
    # the simulation): the floor position there is ~1 m uncertain forward.
    for i in range(15):
        stamp = i * FRAME_DT
        tracker.update(stamp, [CAMERA.measurement(1.5 - 1.35 * stamp, 5.5,
                                                  ROBOT)], always_visible)
        if i == 0:
            assert tracker.velocity_unknown(tracker.tracks[0])
    (track,) = tracker.tracks
    sigma = math.sqrt(float(np.linalg.eigvalsh(track.covariance[2:, 2:])[-1]))
    # The velocity stays uncertain, but the person is no longer new.
    assert sigma > config.unknown_speed_sigma
    assert stamp - track.born >= config.unknown_time
    assert not tracker.velocity_unknown(track)


def test_approach_hypothesis_can_be_switched_off():
    tracker = PersonTracker(TrackerConfig(approach_speed=0.0))
    tracker.update(0.0, [measurement(0.6, 1.0)], always_visible)
    assert conflict_times(tracker, 0.0) == [None]


# --- stop decision -------------------------------------------------------

@pytest.fixture
def logic():
    return PersonStopLogic(release_delay=0.5, detection_timeout=3.0)


def test_stopped_before_first_detection_message(logic):
    assert logic.state(None, 0.0) == (True, 'no detector data')


def test_drives_when_corridor_free(logic):
    logic.detections_received(0.0)
    assert logic.state(None, 0.0) == (False, 'path clear')


def test_stops_on_conflict_and_waits_before_driving_on(logic):
    logic.detections_received(0.0)
    assert logic.state('person in path', 0.0) == (True, 'person in path')
    assert logic.state(None, 0.3)[0]
    assert not logic.state(None, 0.6)[0]


def test_stops_when_detector_silent(logic):
    logic.detections_received(0.0)
    assert logic.state(None, 3.5)[0]
