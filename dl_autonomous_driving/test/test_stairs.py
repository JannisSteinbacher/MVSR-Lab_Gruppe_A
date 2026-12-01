"""Unit tests for the stairs special case (image logic and state machine)."""

from dl_autonomous_driving.corridor import (centre_line, check_tracks,
                                            CorridorConfig)
from dl_autonomous_driving.odometry import Pose2D
from dl_autonomous_driving.person_at_stairs import (LANE, OTHER,
                                                    PersonAtStairs, STAIRS,
                                                    StairsWatchConfig)
from dl_autonomous_driving.person_tracker import (Measurement, PersonTracker,
                                                  TrackerConfig)
from dl_autonomous_driving.stairs_crossing import (APPROACH, OFF, PASS,
                                                   StairsConfig,
                                                   StairsCrossing, WAIT)
import numpy as np
import pytest

W, H = 640, 480
DT = 1.0 / 7.0
STAIRS_LEFT = (50.0, 50.0, 250.0, 300.0)
HOLD = 'waiting for person at stairs'


def lane_mask():
    """Two yellow lane lines, left at x = 200 and right at x = 440."""
    mask = np.zeros((H, W), np.uint8)
    mask[200:400, 198:203] = 255
    mask[200:400, 438:443] = 255
    return mask


def person_box(foot_x, foot_y=300.0, height=150.0, width=60.0):
    return (foot_x - width / 2, foot_y - height, foot_x + width / 2, foot_y)


def watch_with_stairs_left():
    watch = PersonAtStairs(StairsWatchConfig())
    for _ in range(3):
        watch.observe_stairs(STAIRS_LEFT, W)
    assert watch.stairs_side == 'left'
    return watch


# --- person_at_stairs (image logic) ---------------------------------------

def test_stairs_side_needs_confirmed_detections():
    watch = PersonAtStairs(StairsWatchConfig())
    watch.observe_stairs(STAIRS_LEFT, W)
    watch.observe_stairs(None, W)
    watch.observe_stairs(STAIRS_LEFT, W)
    assert watch.stairs_side is None and not watch.stairs_visible
    watch.observe_stairs(STAIRS_LEFT, W)
    watch.observe_stairs(STAIRS_LEFT, W)
    assert watch.stairs_side == 'left' and watch.stairs_visible


def test_zones():
    watch = watch_with_stairs_left()
    persons, _ = watch.observe_persons(
        0.0, lane_mask(), [person_box(320), person_box(100), person_box(550)],
        None)
    assert [p.zone for p in persons] == [LANE, STAIRS, OTHER]


def test_person_on_stairs_side_sets_state_after_confirm():
    watch = watch_with_stairs_left()
    for i in range(2):
        watch.observe_persons(i * DT, lane_mask(), [person_box(100)], None)
    assert not watch.at_stairs
    _, event = watch.observe_persons(2 * DT, lane_mask(), [person_box(100)],
                                     None)
    assert watch.at_stairs and event.startswith('PERSON AT STAIRS')


def test_person_leaving_image_towards_stairs_sets_state():
    watch = watch_with_stairs_left()
    empty = np.zeros((H, W), np.uint8)     # close to the robot: no lines
    stamp = 0.0
    for foot_x in (200, 140, 80, 35):
        persons, _ = watch.observe_persons(stamp, empty,
                                           [person_box(foot_x, 470, 400)],
                                           None)
        stamp += DT
    assert persons[0].zone == LANE and persons[0].direction == 'towards stairs'
    assert not watch.at_stairs
    watch.observe_persons(stamp, empty, [], None)
    assert watch.at_stairs


def test_stairs_side_change_resets_state():
    watch = watch_with_stairs_left()
    for i in range(3):
        watch.observe_persons(i * DT, lane_mask(), [person_box(100)], None)
    assert watch.at_stairs
    stairs_right = (390.0, 50.0, 590.0, 300.0)
    for _ in range(3):                       # robot comes from the other side
        event = watch.observe_stairs(stairs_right, W)
    assert watch.stairs_side == 'right' and 'reset' in event
    assert not watch.at_stairs


def test_person_on_other_side_resets_state():
    watch = watch_with_stairs_left()
    for i in range(3):
        watch.observe_persons(i * DT, lane_mask(), [person_box(100)], None)
    assert watch.at_stairs
    # Images without persons do not interrupt the confirmation.
    for i in range(3, 8):
        boxes = [person_box(550)] if i % 2 else []
        watch.observe_persons(i * DT, lane_mask(), boxes, None)
    assert not watch.at_stairs


# --- stairs_crossing (state machine in person_stop) -----------------------

ROBOT = Pose2D(0.0, 0.0, 0.0)


def at(x):
    return Pose2D(x, 0.0, 0.0)


def walker_crosses(stairs, x, t0=0.0, pose=ROBOT):
    """Let a tracked person cross the robot's axis at x (m ahead)."""
    for i, y in enumerate(np.linspace(1.0, -1.0, 11)):
        stairs.observe([(7, np.array([x, y]))], pose, t0 + 0.1 * i)


def waiting(x_crossing=2.0, stairs_time=0.0):
    """Stairs seen, crossing at x_crossing, robot holds 0.5 m before it."""
    stairs = StairsCrossing(StairsConfig())
    stairs.stairs_visible(stairs_time)
    assert stairs.step(ROBOT, stairs_time) is None
    assert stairs.state == APPROACH
    walker_crosses(stairs, x_crossing, stairs_time)
    hold_x = x_crossing - 0.5 - StairsConfig().robot_front
    assert stairs.step(at(hold_x - 0.05), stairs_time + 2.0) is None
    assert stairs.step(at(hold_x + 0.01), stairs_time + 3.0) == HOLD
    assert stairs.state == WAIT
    return stairs


def test_crossing_point_is_where_the_person_crosses_the_axis():
    stairs = StairsCrossing(StairsConfig())
    walker_crosses(stairs, 2.0)
    assert stairs.crossing == pytest.approx([2.0, 0.0])


@pytest.mark.parametrize('x', [-0.5, 0.02, 3.5])
def test_crossings_behind_or_far_ahead_are_ignored(x):
    stairs = StairsCrossing(StairsConfig())
    walker_crosses(stairs, x)
    assert stairs.crossing is None


def test_no_hold_without_stairs():
    stairs = StairsCrossing(StairsConfig())
    walker_crosses(stairs, 1.0)
    assert stairs.step(ROBOT, 1.0) is None and stairs.state == OFF


def test_waits_then_passes_when_person_arrives_at_stairs():
    stairs = waiting()
    assert stairs.step(at(1.47), 5.0) == HOLD
    assert stairs.turn_around
    stairs.person_at_stairs(True)
    assert stairs.step(at(1.47), 6.1) is None
    assert stairs.state == PASS and not stairs.turn_around
    assert stairs.step(at(2.3), 9.0) is None and stairs.state == PASS
    assert stairs.step(at(2.45), 10.0) is None and stairs.state == OFF


def test_person_already_at_stairs_means_wait_for_next_arrival():
    # Log 2026-12-01, robot from behind the stairs: person reached the stairs
    # while the robot was still held far before the line.
    stairs = StairsCrossing(StairsConfig())
    stairs.stairs_visible(0.0)
    walker_crosses(stairs, 2.0)
    stairs.person_at_stairs(True)
    assert stairs.step(at(1.47), 3.0) == HOLD and stairs.state == WAIT
    stairs.person_at_stairs(True)
    assert stairs.step(at(1.47), 4.0) == HOLD
    stairs.person_at_stairs(False)           # comes back across the lane
    assert stairs.step(at(1.47), 6.0) == HOLD
    stairs.person_at_stairs(True)            # arrives again, robot sees it
    assert stairs.step(at(1.47), 9.0) is None and stairs.state == PASS


def test_waits_again_if_person_leaves_stairs_before_crossing():
    stairs = waiting()
    stairs.person_at_stairs(True)
    assert stairs.step(at(1.47), 4.1) is None
    stairs.person_at_stairs(False)
    assert stairs.step(at(1.5), 4.6) == HOLD and stairs.state == WAIT


def test_gives_up_waiting_after_max_wait():
    stairs = waiting()
    assert stairs.step(at(1.47), 3.0 + 30.5) is None
    assert stairs.state == OFF


def test_corridor_turn_around_hypothesis_can_be_switched_off():
    tracker = PersonTracker(TrackerConfig())
    stamp = 0.0
    for i in range(4):                       # crossed, walking away
        stamp = i * DT
        position = np.array([0.8, -0.2 + 1.35 * stamp])
        tracker.update(stamp, [Measurement(position, np.eye(2) * 0.0025)],
                       lambda _: True)
    stamp += 0.6
    tracker.update(stamp, [], lambda _: False)
    config = CorridorConfig()
    path = centre_line(0.2, 0.0, config.length)

    def conflict(turn_around):
        (view,) = check_tracks(tracker, ROBOT, stamp, path, config,
                               turn_around)
        return view.conflict_time

    assert conflict(True) is not None
    assert conflict(False) is None
