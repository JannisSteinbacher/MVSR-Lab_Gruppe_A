"""Unit tests for the ST speed planner and the map of dynamics."""

import dataclasses
import math

from dl_autonomous_driving.map_of_dynamics import (Crossing, CrossingMemory,
                                                   leaving_crossing,
                                                   MapOfDynamics, MoDConfig)
from dl_autonomous_driving.person_tracker import (Measurement, PersonTracker,
                                                  TrackerConfig)
from dl_autonomous_driving.st_planner import (blocked_cells, CV,
                                              fill_back_in_time, Occupancy,
                                              PlannerConfig, resample_path,
                                              SpeedPlanner, widen_in_time)
import numpy as np
import pytest

CONFIG = PlannerConfig()
STRAIGHT = resample_path(np.column_stack([np.linspace(0.0, 5.0, 101),
                                          np.zeros(101)]),
                         CONFIG.path_step, CONFIG.length)
# Narrow person/robot size, so passing in front is possible at 0.22 m/s.
NARROW = dataclasses.replace(CONFIG, half_width=0.1, max_margin=0.0)


def crossing(planner, path, track_id, s_cross, t_cross, speed=1.0,
             config=CONFIG):
    """Occupancy of a person crossing the straight path at s at time t."""
    times = planner.times
    y = speed * (t_cross - times)
    positions = np.column_stack([np.full_like(times, s_cross), y])
    return Occupancy(f'track {track_id}', CV, track_id,
                     blocked_cells(positions, np.zeros_like(times), path,
                                   config))


def standing(planner, path, track_id, position):
    times = planner.times
    positions = np.tile(np.asarray(position, float), (len(times), 1))
    return Occupancy(f'track {track_id}', CV, track_id,
                     blocked_cells(positions, np.zeros_like(times), path,
                                   CONFIG))


# --- path and grid helpers ------------------------------------------------

def test_resample_starts_at_robot_and_is_cut_to_length():
    assert STRAIGHT[0] == pytest.approx([0.0, 0.0])
    assert len(STRAIGHT) == 61
    assert np.allclose(np.diff(STRAIGHT[:, 0]), CONFIG.path_step)


def test_resample_too_short_path():
    assert resample_path(np.array([[0.02, 0.0]]), 0.05, 3.0) is None


def test_persons_behind_the_robot_block_nothing():
    times = np.zeros(3)
    positions = np.array([[-0.5, 0.0], [-0.4, 0.1], [-0.3, 0.0]])
    assert not blocked_cells(positions, times, STRAIGHT, CONFIG).any()


def test_widen_and_fill_back():
    grid = np.zeros((10, 3), bool)
    grid[5, 1] = True
    assert np.flatnonzero(widen_in_time(grid, 2)[:, 1]).tolist() == \
        [3, 4, 5, 6, 7]
    assert np.flatnonzero(fill_back_in_time(grid)[:, 1]).tolist() == \
        list(range(6))


# --- planning -----------------------------------------------------------

def test_free_path_accelerates_with_limit():
    planner = SpeedPlanner(CONFIG)
    plan = planner.plan(STRAIGHT, [], v0=0.1, v_cap=0.22)
    assert plan.speed == pytest.approx(0.1 + CONFIG.accel * CONFIG.time_step)
    assert plan.reason == 'free'


def test_stops_in_front_of_standing_person():
    planner = SpeedPlanner(CONFIG)
    plan = planner.plan(STRAIGHT, [standing(planner, STRAIGHT, 1,
                                            (1.0, 0.0))],
                        v0=0.22, v_cap=0.22)
    assert plan.chosen.name.startswith('stop at')
    stop = plan.chosen.s[-1] + CONFIG.robot_front
    assert 0.4 < stop <= 1.0 - CONFIG.half_width


def test_late_far_crossing_does_not_slow_down():
    planner = SpeedPlanner(CONFIG)
    plan = planner.plan(STRAIGHT, [crossing(planner, STRAIGHT, 1, 2.5, 3.0)],
                        v0=0.22, v_cap=0.22)
    assert plan.reason == 'free'
    assert plan.speed == pytest.approx(0.22)


def test_waits_for_close_crossing_and_remembers_it():
    planner = SpeedPlanner(CONFIG)
    plan = planner.plan(STRAIGHT, [crossing(planner, STRAIGHT, 7, 0.8, 1.5)],
                        v0=0.22, v_cap=0.22)
    assert plan.speed < 0.22
    assert plan.yielding == {7}


def test_passes_in_front_when_there_is_time():
    planner = SpeedPlanner(NARROW)
    occupancy = crossing(planner, STRAIGHT, 3, 0.3, 3.0, config=NARROW)
    plan = planner.plan(STRAIGHT, [occupancy], v0=0.22, v_cap=0.22)
    assert plan.reason == 'free'
    assert plan.yielding == set()


def test_yield_decision_is_kept():
    planner = SpeedPlanner(NARROW)
    # Cycle 1: the person arrives before the robot could pass -> yield.
    first = crossing(planner, STRAIGHT, 3, 0.3, 1.0, config=NARROW)
    assert planner.plan(STRAIGHT, [first], 0.22, 0.22).yielding == {3}
    # Cycle 2: the prediction changed (person slower); passing in front
    # would now fit, but the decision to wait stands.
    later = crossing(planner, STRAIGHT, 3, 0.3, 3.0, config=NARROW)
    kept = planner.plan(STRAIGHT, [later], 0.22, 0.22)
    fresh = SpeedPlanner(NARROW).plan(STRAIGHT, [later], 0.22, 0.22)
    assert kept.yielding == {3}
    assert kept.speed < fresh.speed


def test_yield_released_when_person_left_the_route():
    planner = SpeedPlanner(CONFIG)
    planner.plan(STRAIGHT, [crossing(planner, STRAIGHT, 7, 0.8, 1.5)],
                 0.22, 0.22)
    gone = Occupancy('track 7', CV, 7, np.zeros((planner.steps + 1,
                                                 len(STRAIGHT)), bool))
    plan = planner.plan(STRAIGHT, [gone], 0.0, 0.22)
    assert plan.yielding == set()
    assert plan.reason == 'free'


def test_person_walking_towards_robot_brakes():
    planner = SpeedPlanner(CONFIG)
    times = planner.times
    positions = np.column_stack([1.0 - 1.0 * times, np.zeros_like(times)])
    occupancy = Occupancy('track 1', CV, 1, blocked_cells(
        positions, np.zeros_like(times), STRAIGHT, CONFIG))
    plan = planner.plan(STRAIGHT, [occupancy], v0=0.2, v_cap=0.22)
    assert plan.speed < 0.2


def test_braking_names_what_blocks_standing_still():
    planner = SpeedPlanner(CONFIG)
    times = planner.times
    positions = np.column_stack([1.0 - 1.0 * times, np.zeros_like(times)])
    towards = Occupancy('track 1', CV, 1, blocked_cells(
        positions, np.zeros_like(times), STRAIGHT, CONFIG))
    far = standing(planner, STRAIGHT, 2, (2.8, 0.0))
    plan = planner.plan(STRAIGHT, [towards, far], v0=0.2, v_cap=0.22)
    assert plan.reason.startswith('no free profile, braking: track 1 at ')
    # Only the person walking into the robot, not the one it can stop for.
    assert [label for label, _ in plan.blockers] == ['track 1']
    assert 0.0 < plan.blockers[0][1] < 1.0


def test_no_blockers_when_a_profile_is_free():
    planner = SpeedPlanner(CONFIG)
    plan = planner.plan(STRAIGHT, [standing(planner, STRAIGHT, 1, (2.0, 0.0))],
                        v0=0.2, v_cap=0.22)
    assert plan.blockers == []


# --- map of dynamics ----------------------------------------------------

MOD = MoDConfig()


def walk_back_and_forth(mod, x, passes, speed=1.0, dt=1.0 / 7.0,
                        track_id=1, t0=0.0, half=2.0):
    """Walker crossing the line y = 0 at x, between y = -half and +half."""
    t = t0
    direction = 1.0
    y = -half
    for _ in range(passes):
        while -half <= y <= half:
            mod.observe([(track_id, np.array([x, y]),
                          np.array([0.0, direction * speed]))], t)
            y += direction * speed * dt
            t += dt
        direction = -direction
        y = max(min(y, half), -half)
    return t


def test_learns_crossing_on_the_path_with_its_rhythm():
    mod = MapOfDynamics(MOD)
    t = walk_back_and_forth(mod, 2.0, passes=4)
    path = np.column_stack([np.arange(0.0, 3.01, 0.05), np.zeros(61)])
    found = mod.crossings(path, 0.05, t)
    assert len(found) == 1
    assert found[0].s == pytest.approx(2.0, abs=0.3)
    # One pass every 4 m at 1 m/s.
    assert found[0].interval == pytest.approx(4.0, abs=0.5)


def test_walking_along_the_path_is_no_crossing():
    mod = MapOfDynamics(MOD)
    t = 0.0
    for k in range(40):
        t = k / 7.0
        mod.observe([(1, np.array([t, 0.0]), np.array([1.0, 0.0]))], t)
    path = np.column_stack([np.arange(0.0, 3.01, 0.05), np.zeros(61)])
    assert mod.crossings(path, 0.05, t) == []


def test_counts_fade_with_half_life():
    mod = MapOfDynamics(MOD)
    t = walk_back_and_forth(mod, 2.0, passes=2)
    mod.summary(t)  # bring every cell to the same time
    before = sum(c.passes for c in mod.cells.values())
    mod.summary(t + MOD.half_life)
    after = sum(c.passes for c in mod.cells.values())
    assert after == pytest.approx(before / 2.0, rel=1e-6)


def test_expected_pass_only_while_the_walker_is_active():
    mod = MapOfDynamics(MOD)
    t = walk_back_and_forth(mod, 2.0, passes=4)
    path = np.column_stack([np.arange(0.0, 3.01, 0.05), np.zeros(61)])
    found = mod.crossings(path, 0.05, t)[0]
    assert mod.expected_pass(found, found.last_pass) == pytest.approx(
        MOD.interval_factor * found.interval)
    assert mod.expected_pass(found, found.last_pass + 100.0) is None


def test_prior_only_for_one_dominant_direction():
    one_way = MapOfDynamics(MOD)
    for k in range(3):
        t = k * 10.0
        for i in range(30):
            y = -2.0 + i / 7.0
            one_way.observe([(k, np.array([1.0, y]), np.array([0.0, 1.0]))],
                            t + i / 7.0)
    velocity, sigma = one_way.prior(np.array([1.0, 0.0]), 40.0)
    assert velocity == pytest.approx([0.0, 1.0], abs=0.05)
    assert sigma == MOD.prior_sigma
    both = MapOfDynamics(MOD)
    walk_back_and_forth(both, 1.0, passes=4)
    assert both.prior(np.array([1.0, 0.0]), 20.0) is None


def test_tracker_uses_velocity_prior_for_new_tracks():
    tracker = PersonTracker(TrackerConfig())
    tracker.velocity_prior = lambda p: (np.array([0.0, 1.0]), 0.5)
    tracker.update(0.0, [Measurement(np.array([1.0, 0.0]),
                                     np.eye(2) * 0.01)], lambda _: True)
    track = tracker.tracks[0]
    assert track.state[2:] == pytest.approx([0.0, 1.0])
    assert math.sqrt(track.covariance[2, 2]) == pytest.approx(0.5)


def test_save_and_load(tmp_path):
    mod = MapOfDynamics(MOD)
    t = walk_back_and_forth(mod, 2.0, passes=4)
    filename = str(tmp_path / 'mod.json')
    mod.save(filename, t)
    loaded = MapOfDynamics(MOD)
    assert loaded.load(filename, 5.0) == len(mod.cells)
    path = np.column_stack([np.arange(0.0, 3.01, 0.05), np.zeros(61)])
    found = loaded.crossings(path, 0.05, 5.0)
    assert len(found) == 1
    # Passes from an earlier run are never "recent".
    assert loaded.expected_pass(found[0], 5.0) is None


def test_rhythm_with_different_pauses_alternates():
    """Up: 2 s to the far side, 5 s pause, 2 s back, 1 s pause, ..."""
    mod = MapOfDynamics(MOD)
    dt = 1.0 / 7.0
    t = 0.0
    events = []  # (time, crossing interval right after a pass of y = 0)
    path = np.column_stack([np.arange(0.0, 3.01, 0.05), np.zeros(61)])
    for _ in range(4):
        for direction, pause in ((1.0, 5.0), (-1.0, 1.0)):
            y = -2.0 * direction
            while abs(y) <= 2.0:
                previous = y
                mod.observe([(1, np.array([2.0, y]),
                              np.array([0.0, direction]))], t)
                y += direction * dt
                t += dt
                if previous < 0.0 <= y or y <= 0.0 < previous:
                    found = mod.crossings(path, 0.05, t)
                    if found and not math.isnan(found[0].interval):
                        events.append((direction, found[0].interval))
            t += pause
    up = [i for d, i in events[-4:] if d > 0]
    down = [i for d, i in events[-4:] if d < 0]
    # After an upward pass the long interval (2 + 5 + 2 s) comes next.
    assert up and up[-1] == pytest.approx(9.0, abs=0.6)
    assert down and down[-1] == pytest.approx(5.0, abs=0.6)


def test_approach_points_on_both_sides():
    mod = MapOfDynamics(MOD)
    walk_back_and_forth(mod, 2.0, passes=4)
    path = np.column_stack([np.arange(0.0, 3.01, 0.05), np.zeros(61)])
    crossing = mod.crossings(path, 0.05, 20.0)[0]
    points = mod.approach_points(crossing, np.array([0.0, 1.0]), 1.0)
    assert len(points) == 8
    assert points[:, 1].max() == pytest.approx(1.0)
    assert points[:, 1].min() == pytest.approx(-1.0)
    assert np.allclose(points[:, 0], crossing.position[0])


# --- pauses ---------------------------------------------------------------

PATH_X = np.column_stack([np.arange(0.0, 3.01, 0.05), np.zeros(61)])


def walk_with_pauses(mod, cycles, pauses=(5.0, 1.5), x=2.0, half=2.0,
                     speed=1.0, dt=1.0 / 7.0, track_id=1, t0=0.0,
                     on_step=None, see_pauses=True):
    """
    Walker crossing y = 0 at x, seen while walking and (see_pauses) pausing.

    Per cycle: walk up to +half, pause pauses[0] s, walk down to -half,
    pause pauses[1] s. on_step(t, y_before, y, direction) after every
    walking step. Returns the end time and all learned pauses.
    """
    t, learned = t0, []
    for _ in range(cycles):
        for direction, pause in ((1.0, pauses[0]), (-1.0, pauses[1])):
            y = -half * direction
            while True:
                learned += mod.observe(
                    [(track_id, np.array([x, y]),
                      np.array([0.0, direction * speed]))], t)
                t += dt
                if on_step is not None:
                    on_step(t, y, y + direction * speed * dt, direction)
                if abs(y + direction * speed * dt) > half:
                    break
                y += direction * speed * dt
            end = t + pause
            while t < end:
                if see_pauses:
                    learned += mod.observe(
                        [(track_id, np.array([x, half * direction]),
                          np.zeros(2))], t)
                t += dt
    return t, learned


def returns_after_passes(mod, t0, **kwargs):
    """Run one more cycle; expected_return right after each pass of y = 0."""
    results = {}

    def on_step(now, before, after, direction):
        if before < 0.0 <= after or after <= 0.0 < before:
            found = mod.crossings(PATH_X, 0.05, now)[0]
            back = mod.expected_return(found, (1.0, 0.0), now, 0.45)
            results[direction] = (back, now - found.back_from)

    walk_with_pauses(mod, cycles=1, t0=t0, on_step=on_step, **kwargs)
    return results


def test_learns_where_and_how_long_persons_pause():
    mod = MapOfDynamics(MOD)
    t, learned = walk_with_pauses(mod, cycles=2)
    top = [d for p, d in learned if p[1] > 0]
    bottom = [d for p, d in learned if p[1] < 0]
    assert len(top) == 2 and len(bottom) >= 1
    assert top == pytest.approx([5.0, 5.0], abs=0.3)
    assert bottom == pytest.approx([1.5] * len(bottom), abs=0.3)
    spot = mod.pause_at((2.0, 2.0), t)
    assert spot.pause == pytest.approx(MOD.pause_factor * min(top))
    assert mod.pause_at((2.0, 0.0), t) is None
    assert len(mod.pause_spots(t)) == 2


def test_turns_and_pauses_with_unseen_arrival_are_not_learned():
    mod = MapOfDynamics(MOD)
    _, learned = walk_with_pauses(mod, cycles=2, pauses=(0.5, 0.5))
    assert learned == []  # turning, not pausing
    other = MapOfDynamics(MOD)
    t = 0.0
    for _ in range(30):  # first seen standing: since when is unknown
        other.observe([(7, np.array([5.0, 5.0]), np.zeros(2))], t)
        t += 1.0 / 7.0
    ended = []
    for k in range(10):
        ended += other.observe([(7, np.array([5.0, 5.0 + 0.15 * k]),
                                 np.array([0.0, 1.0]))], t)
        t += 1.0 / 7.0
    assert ended == []


def test_learns_how_long_a_walker_stays_away_per_direction():
    """Only the crossing in view: the pauses at the ends are never seen."""
    mod = MapOfDynamics(MOD)
    t, learned = walk_with_pauses(mod, cycles=2, see_pauses=False)
    assert learned == []
    results = returns_after_passes(mod, t, see_pauses=False)
    (up, since_up), (down, since_down) = results[1.0], results[-1.0]
    assert up.reason == 'learned return' and not up.seen
    # Up: 2 s to the end, 5 s pause, 2 s back = 9 s until the next pass
    # (plus a few time steps at the turns).
    assert up.time + since_up == pytest.approx(
        9.0 - 0.45, abs=0.6)
    # Down: 2 + 1.5 + 2 s; the robot must wait.
    assert down.time + since_down == pytest.approx(
        5.5 - 0.45, abs=0.6)


def test_return_time_comes_from_the_cell_at_the_path():
    """Cells beyond the path see the walker later and back sooner."""
    mod = MapOfDynamics(MOD)
    t, _ = walk_with_pauses(mod, cycles=2, see_pauses=False)
    found = {}

    def on_step(now, before, after, direction):
        # Walker 0.4 m past the path, still within the hotspot radius.
        if direction > 0 and before < 0.4 <= after:
            found['crossing'] = mod.crossings(PATH_X, 0.05, now)[0]

    walk_with_pauses(mod, cycles=1, t0=t, on_step=on_step, see_pauses=False)
    crossing = found['crossing']
    # At y = 0: 2 s up, 5 s pause, 2 s back = 9 s, not 9 - 2 * 0.4 s.
    assert crossing.back_after == pytest.approx(9.0, abs=0.6)
    assert crossing.back_from < crossing.last_pass


def test_return_from_a_pause_spot_ahead_of_the_last_pass():
    mod = MapOfDynamics(MOD)
    t, _ = walk_with_pauses(mod, cycles=2)
    for cell in mod.cells.values():
        cell.returns = {}  # no return times: only the pause spots are known
    results = {}

    def on_step(now, before, after, direction):
        if before < 0.0 <= after or after <= 0.0 < before:
            for cell in mod.cells.values():
                cell.returns = {}
            found = mod.crossings(PATH_X, 0.05, now)[0]
            back = mod.expected_return(found, (1.0, 0.0), now, 0.45)
            results[direction] = (back, now - found.back_from)

    walk_with_pauses(mod, cycles=1, t0=t, on_step=on_step)
    (up, since_up), (down, since_down) = results[1.0], results[-1.0]
    assert up.reason == 'pause ahead'
    # Up: 2.1 m to the 5 s spot, 0.9 * 5 s pause, 2.1 - 0.45 m back.
    assert up.time + since_up == pytest.approx(
        2.125 + MOD.pause_factor * 5.0 + 2.125 - 0.45, abs=0.4)
    assert down.time + since_down == pytest.approx(
        1.875 + MOD.pause_factor * 1.5 + 1.875 - 0.45, abs=0.4)


def test_overdue_return_falls_back_to_the_rhythm():
    mod = MapOfDynamics(MOD)
    t, _ = walk_with_pauses(mod, cycles=2, see_pauses=False)
    found = mod.crossings(PATH_X, 0.05, t)[0]
    assert mod.expected_return(found, (1.0, 0.0), t, 0.45) is not None
    late = found.last_pass + found.back_latest + 3.0
    assert mod.expected_return(found, (1.0, 0.0), late, 0.45) is None


def test_slowing_down_and_walking_on_is_no_turning_point():
    mod = MapOfDynamics(MOD)
    dt = 1.0 / 7.0
    t = 0.0
    for k in range(14):  # walk up, stop for 3 s, walk on up
        mod.observe([(1, np.array([0.0, k * dt]), np.array([0.0, 1.0]))], t)
        t += dt
    for _ in range(21):
        mod.observe([(1, np.array([0.0, 2.0]), np.zeros(2))], t)
        t += dt
    learned = []
    for k in range(10):
        learned += mod.observe([(1, np.array([0.0, 2.0 + k * dt]),
                                 np.array([0.0, 1.0]))], t)
        t += dt
    assert len(learned) == 1
    spot = mod.pause_at((0.0, 2.0), t)
    assert spot.turn_share == 0.0
    # Measured slow only briefly (speed noise above pause_speed): a turn or
    # slowing down, not a pause.
    noisy = MapOfDynamics(MOD)
    t = 0.0
    for k in range(14):
        noisy.observe([(1, np.array([0.0, k * dt]), np.array([0.0, 1.0]))],
                      t)
        t += dt
    noisy.observe([(1, np.array([0.0, 2.0]), np.array([0.0, 0.2]))], t)
    for _ in range(21):
        t += dt
        noisy.observe([(1, np.array([0.0, 2.0]), np.array([0.0, 0.45]))], t)
    learned = []
    for k in range(10):
        t += dt
        learned += noisy.observe([(1, np.array([0.0, 2.0 + k * dt]),
                                   np.array([0.0, 1.0]))], t)
    assert learned == []


def test_person_seen_standing_leaves_after_the_learned_pause():
    mod = MapOfDynamics(MOD)
    t, _ = walk_with_pauses(mod, cycles=2)
    dt = 1.0 / 7.0
    for k in range(29):  # a second person walks up the same line ...
        mod.observe([(2, np.array([2.0, -2.0 + k * dt]),
                      np.array([0.0, 1.0]))], t)
        t += dt
    start = t
    while t < start + 2.0:  # ... and stands at the top for 2 s
        mod.observe([(2, np.array([2.0, 2.0]), np.zeros(2))], t)
        t += dt
    found = mod.crossings(PATH_X, 0.05, t)[0]
    back = mod.expected_return(found, (1.0, 0.0), t, 0.45)
    assert back.seen
    pause = mod.pause_at((2.0, 2.0), t).pause
    assert back.remaining == pytest.approx(pause - (t - start), abs=0.2)
    assert back.time == pytest.approx(back.remaining + 2.0 - 0.45, abs=0.2)
    # Somebody seen standing there without seeing them arrive may leave
    # right now.
    nobody_seen_arriving = MapOfDynamics(MOD)
    nobody_seen_arriving.cells = mod.cells
    nobody_seen_arriving.observe([(3, np.array([2.1, 2.0]), np.zeros(2))], t)
    back = nobody_seen_arriving.expected_return(found, (1.0, 0.0), t, 0.45)
    assert back.seen and back.remaining == 0.0


def test_pauses_are_saved_and_loaded(tmp_path):
    mod = MapOfDynamics(MOD)
    t, _ = walk_with_pauses(mod, cycles=2)
    filename = str(tmp_path / 'mod.json')
    mod.save(filename, t)
    loaded = MapOfDynamics(MOD)
    loaded.load(filename, 5.0)
    spot = loaded.pause_at((2.0, 2.0), 5.0)
    assert spot.shortest == pytest.approx(
        mod.pause_at((2.0, 2.0), t).shortest)


def test_time_to_reach_with_acceleration_limit():
    planner = SpeedPlanner(CONFIG)
    # From standstill: 0.44 s to 0.22 m/s (0.048 m), then constant speed.
    assert planner.time_to_reach(1.3, 0.0, 0.22) == pytest.approx(
        0.44 + (1.3 - 0.0484) / 0.22, abs=1e-3)
    assert planner.time_to_reach(1.3, 0.22, 0.22) == pytest.approx(
        1.3 / 0.22)
    assert planner.time_to_reach(0.02, 0.0, 0.22) == pytest.approx(
        math.sqrt(2.0 * 0.5 * 0.02) / 0.5)


def test_crossing_blocked_beyond_the_horizon_is_not_entered():
    """Crossing 0.75 m ahead, next walker in 4.7 s: too late to cross."""
    planner = SpeedPlanner(CONFIG)
    clear = planner.time_to_reach(0.75 + 0.45 + 0.102, 0.0, 0.22)
    assert clear > CONFIG.horizon
    assert planner.block_start_step(2.0, clear) == 20
    # Beyond the horizon, but the robot cannot be across in time.
    assert planner.block_start_step(4.7, clear) == planner.steps
    # Beyond the horizon and enough time: does not concern the robot.
    assert planner.block_start_step(clear + 1.0, clear) is None
    # The planner then stops in front of the crossing.
    path = STRAIGHT
    cells = np.zeros((planner.steps + 1, len(path)), bool)
    s = np.arange(len(path)) * CONFIG.path_step
    cells[planner.steps:, np.abs(s - 0.75) <= 0.45] = True
    plan = planner.plan(path, [Occupancy('learned', 'learned', None, cells)],
                        0.0, 0.22)
    assert plan.chosen.s[-1] < 0.3 - CONFIG.robot_front + 1e-6


def test_leaving_a_crossing_along_the_walkers_line():
    crossing, direction = (2.0, 0.0), (0.0, 1.0)   # last pass towards +y
    # Walked on past the crossing: leaving.
    assert leaving_crossing((2.1, 1.5), (0.0, 1.35), crossing, direction, 0.75)
    # Turned and coming back: not leaving (its own prediction covers it).
    assert not leaving_crossing((2.1, 1.5), (0.0, -1.35), crossing,
                                direction, 0.75)
    # Beside the line or beyond MAX_REACH: somebody else.
    assert not leaving_crossing((3.0, 1.5), (0.0, 1.35), crossing, direction,
                                0.75)
    assert not leaving_crossing((2.0, 4.5), (0.0, 1.35), crossing, direction,
                                0.75)


def test_hold_point_before_the_nearest_walker_line():
    """
    Hold 0.3 m before the body edge of a person on the nearest line.

    Two walker lines 0.5 m apart merge into one crossing, reported at the
    busier far one (like a corner where the walker steps onto the lane,
    merged with a curve of the path behind it).
    """
    mod = MapOfDynamics(MOD)
    t = walk_back_and_forth(mod, 1.1, passes=4, track_id=1)
    t = walk_back_and_forth(mod, 1.6, passes=8, track_id=2, t0=t)
    path = np.column_stack([np.arange(0.0, 3.01, 0.05), np.zeros(61)])
    found = mod.crossings(path, CONFIG.path_step, t)
    assert len(found) == 1
    assert found[0].s > 1.3
    # Centre of the cell of the near line (1.0 ... 1.25 m).
    assert found[0].near_s == pytest.approx(1.1, abs=0.05)
    start = found[0].hold_start(MOD.person_radius, MOD.hold_clearance,
                                CONFIG.stop_gap)
    planner = SpeedPlanner(CONFIG)
    cells = np.zeros((planner.steps + 1, len(STRAIGHT)), bool)
    s = np.arange(len(STRAIGHT)) * CONFIG.path_step
    cells[:, (s >= start - 1e-9) & (s <= found[0].s + 0.45)] = True
    plan = planner.plan(STRAIGHT, [Occupancy('learned', 'learned', None,
                                             cells)], 0.0, 0.22)
    front = plan.chosen.s[-1] + CONFIG.robot_front
    edge = found[0].near_s - MOD.person_radius
    assert edge - front == pytest.approx(MOD.hold_clearance, abs=0.05)


def walk_once(mod, x, track_id, t0, y0=-2.0, y1=4.0, speed=1.0,
              dt=1.0 / 7.0):
    """Walker crossing the line y = 0 at x once, from y0 to y1 (+y)."""
    t, y = t0, y0
    while y <= y1:
        mod.observe([(track_id, np.array([x, y]), np.array([0.0, speed]))],
                    t)
        y += speed * dt
        t += dt
    return t - dt


def test_person_walking_away_keeps_the_crossing_free():
    """A walker passing in one direction only: no rhythm, no return time."""
    mod = MapOfDynamics(MOD)
    # Two passes more than max_interval apart: crossing, but no rhythm.
    t = walk_once(mod, 2.0, track_id=1, t0=0.0)
    t = walk_once(mod, 2.0, track_id=2, t0=t + MOD.max_interval + 5.0)
    found = mod.crossings(PATH_X, 0.05, t)
    assert len(found) == 1
    crossing = found[0]
    assert math.isnan(crossing.interval)
    assert crossing.last_track == 2
    # Last measured 4 m past the crossing: 4 - 0.45 m back at 1 m/s.
    left = mod.leaver_return(crossing, t, 0.45)
    assert left.time == pytest.approx(4.0 - 0.45, abs=0.2)
    assert left.reason.startswith('track 2 left')
    # The default rhythm would expect the next pass already.
    assert mod.expected_pass(crossing, t) < 0.5
    # Out of view: the bound counts down from the last measurement.
    later = mod.leaver_return(crossing, t + 2.0, 0.45)
    assert later.time == pytest.approx(left.time - 2.0, abs=1e-6)
    assert mod.leaver_return(crossing, t + 10.0, 0.45).time == 0.0


def test_leaver_bound_needs_the_track_of_the_last_pass():
    mod = MapOfDynamics(MOD)
    t = walk_once(mod, 2.0, track_id=1, t0=0.0)
    t = walk_once(mod, 2.0, track_id=2, t0=t + 1.0)
    crossing = mod.crossings(PATH_X, 0.05, t)[0]
    # Forgotten after max_recent without a measurement.
    mod.observe([], t + MOD.max_recent + 1.0)
    assert mod.leaver_return(crossing, t + MOD.max_recent + 1.0,
                             0.45) is None
    # Not known after loading a map (track ids are of this run).
    assert mod.leaver_return(dataclasses.replace(crossing, last_track=None),
                             t, 0.45) is None


# --- crossings close ahead keep their place -------------------------------

def straight_from(x0, step=0.05, length=3.0):
    """Path along +x from the robot at x0 (odom frame)."""
    x = np.arange(0.0, length + step / 2.0, step) + x0
    return np.column_stack([x, np.zeros_like(x)])


def reported(path, s, near_s=math.nan, step=0.05):
    """Make a crossing as MapOfDynamics.crossings reports it."""
    index = int(round(s / step))
    return Crossing(s=s, index=index, position=path[index].copy(),
                    passes=4.0, last_pass=0.0, interval=8.0, speed=1.3,
                    near_s=near_s)


def hold(crossing):
    return crossing.hold_start(0.25, 0.3, 0.05)


def test_crossing_close_ahead_keeps_its_place():
    memory = CrossingMemory(latch_distance=1.0)
    path = straight_from(0.0)
    ((first, held),) = memory.stabilize([reported(path, 1.0, 0.95)], path,
                                        0.05, 0.0, hold)
    assert held is not None
    assert first.s == pytest.approx(1.0)
    assert first.near_s == pytest.approx(0.95)
    # The robot moved 0.1 m; the map now reports the crossing 0.15 m farther
    # (cells passed again): the hold point stays where it was.
    path = straight_from(0.1)
    ((again, held_again),) = memory.stabilize(
        [reported(path, 1.05, 1.05)], path, 0.05, 0.5, hold)
    assert held_again is held
    assert again.s == pytest.approx(0.9)
    assert again.near_s == pytest.approx(0.85)
    assert again.position == pytest.approx([1.0, 0.0])
    assert again.interval == 8.0          # timing still from the map


def test_far_crossing_follows_the_map():
    memory = CrossingMemory(latch_distance=1.0)
    path = straight_from(0.0)
    ((found, held),) = memory.stabilize([reported(path, 2.5)], path, 0.05,
                                        0.0, hold)
    assert held is None
    assert found.s == pytest.approx(2.5)
    assert memory.held == []


def test_crossing_not_reported_for_a_while_is_forgotten():
    memory = CrossingMemory(latch_distance=1.0, timeout=2.0)
    path = straight_from(0.0)
    memory.stabilize([reported(path, 1.0)], path, 0.05, 0.0, hold)
    memory.stabilize([], path, 0.05, 1.0, hold)
    assert len(memory.held) == 1
    memory.stabilize([], path, 0.05, 2.5, hold)
    assert memory.held == []


def test_two_crossings_close_ahead_are_held_apart():
    memory = CrossingMemory(latch_distance=1.5)
    path = straight_from(0.0)
    first = memory.stabilize([reported(path, 0.8), reported(path, 1.6)],
                             path, 0.05, 0.0, hold)
    assert [held is not None for _, held in first] == [True, True]
    # Reported in the other order, both shifted: each keeps its own place.
    again = memory.stabilize([reported(path, 1.7), reported(path, 0.9)],
                             path, 0.05, 0.1, hold)
    assert [c.s for c, _ in again] == pytest.approx([1.6, 0.8])
    assert again[0][1] is first[1][1] and again[1][1] is first[0][1]
