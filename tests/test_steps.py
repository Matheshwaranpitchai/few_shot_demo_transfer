import numpy as np

from demo_transfer.steps import find_steps

RATE = 30.0


def recording(segments):
    """Build a 30 Hz recording from (duration s, follower target, leader target, load) segments; the follower moves
    towards its target at 100 units/s, like a real gripper."""
    t, follower, leader, load = [], [], [], []
    now, pos = 0.0, 80.0
    for duration, f_target, l_target, l_load in segments:
        for _ in range(int(duration * RATE)):
            pos += np.clip(f_target - pos, -100 / RATE, 100 / RATE)
            t.append(now)
            follower.append(pos)
            leader.append(l_target)
            load.append(l_load if abs(pos - f_target) < 0.5 else 30.0)
            now += 1 / RATE
    return t, follower, leader, load


def test_one_pick_and_place():
    rec = recording([(1, 80, 80, 0), (4, 17, 0, 500), (1, 80, 80, -60), (1, 80, 80, 0)])
    steps = find_steps(*rec)
    assert len(steps) == 1
    pick, place = steps[0]
    assert 1.5 < pick < 1.9 and 4.9 < place < 5.1  # closing takes ~0.6 s; the hold ends when opening starts


def test_closing_on_nothing_is_not_a_step():
    rec = recording([(1, 80, 80, 0), (3, 0.5, 0, 44), (1, 80, 80, 0)])
    assert find_steps(*rec) == []


def test_a_short_squeeze_is_ignored():
    rec = recording([(1, 80, 80, 0), (1.1, 17, 0, 500), (1, 80, 80, 0)])
    assert find_steps(*rec) == []  # holds only ~0.4 s once closed


def test_a_slip_is_not_a_step():
    rec = recording([(1, 80, 80, 0), (3, 17, 0, 500), (1, 0.5, 0, 44), (1, 80, 80, 0)])
    assert find_steps(*rec) == []


def test_load_alone_marks_a_hold_when_the_jaws_follow_the_leader():
    rec = recording([(1, 80, 80, 0), (3, 17, 17, 300), (1, 80, 80, 0)])
    assert len(find_steps(*rec)) == 1


def test_two_steps_in_order():
    rec = recording([(1, 80, 80, 0), (3, 17, 0, 500), (1.5, 80, 80, 0), (3, 25, 0, 450), (1.5, 80, 80, 0)])
    steps = find_steps(*rec)
    assert len(steps) == 2 and steps[0][1] < steps[1][0]


def test_recording_ending_while_holding_has_no_step():
    rec = recording([(1, 80, 80, 0), (3, 17, 0, 500)])
    assert find_steps(*rec) == []


def test_timestamp_jitter_does_not_break_a_hold():
    t, follower, leader, load = recording([(1, 80, 80, 0), (3, 17, 0, 500), (1.5, 80, 80, 0), (3, 25, 0, 450),
                                           (1.5, 80, 80, 0)])
    t = np.array(t) + np.random.default_rng(0).uniform(-0.005, 0.005, len(t))  # real loops are not exactly 30 Hz
    assert len(find_steps(t, follower, leader, load)) == 2
