"""Split a recorded Demonstration into Steps at gripper holds (DESIGN: Teaching step 7).

find_steps(t, follower, leader, load) -> [(pick_time, place_time)]
  t: sample times (s); follower / leader: gripper positions (0-100, lower = more closed); load: follower gripper load
  (positive while closing; an SO-101 closed on an object reads about 500, closed empty about 44).
"""

import numpy as np

STILL_S = 0.2  # the gripper has stopped moving for this long...
STILL_UNITS = 1.0  # ...within this range
BLOCKED_GAP = 2.0  # and the jaws sit this much wider than the leader commands (an object is in the way)...
HELD_LOAD = 100.0  # ...or the gripper load is above this
MIN_HOLD_S = 1.0  # shorter holds are twitches, not Steps
AFTER_S = 0.2  # after a hold: opening by more than STILL_UNITS is a place, closing further is a slip


def _held(t, follower, leader, load):
    held = np.zeros(len(t), bool)
    start = 0
    for i in range(len(t)):
        while t[i] - t[start + 1] >= STILL_S:  # keep the window at least STILL_S long, whatever the timestamp jitter
            start += 1
        window = follower[start:i + 1]
        still = t[i] - t[start] >= STILL_S * 0.9 and window.max() - window.min() < STILL_UNITS
        held[i] = still and (follower[i] - leader[i] > BLOCKED_GAP or load[i] > HELD_LOAD)
    return held


def find_steps(t, follower, leader, load):
    t, follower, leader, load = (np.asarray(x, float) for x in (t, follower, leader, load))
    held = _held(t, follower, leader, load)
    steps, i = [], 0
    while i < len(t):
        if not held[i]:
            i += 1
            continue
        first = i
        while i < len(t) and held[i]:
            i += 1
        last = i - 1
        pick = t[first] - STILL_S  # the gripper stopped closing when the still window began
        after = (t > t[last]) & (t <= t[last] + AFTER_S)
        if t[last] - pick < MIN_HOLD_S or not after.any():
            continue  # a twitch, or the recording ended while holding
        if follower[after].max() - follower[last] > STILL_UNITS:  # opened: a place
            steps.append((float(pick), float(t[last])))
        # else it closed further: the object slipped out, not a Step
    return steps
