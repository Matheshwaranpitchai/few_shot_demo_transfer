"""Smooth joint moves on top of the robot interface."""

import time

MAX_SPEED_DEG_S = 60.0
RATE_HZ = 50.0
MIN_DURATION_S = 0.5


def move_to(robot, target: dict[str, float], sleep=time.sleep) -> None:
    """Move every joint in `target` from where the robot is now, along a smoothstep, at RATE_HZ.

    Duration = max(MIN_DURATION_S, 1.5 * largest joint change / MAX_SPEED_DEG_S); the gripper (0-100) counts
    as degrees here, which is close enough for its range.
    """
    start = robot.read()
    largest = max(abs(target[j] - start[j]) for j in target)
    steps = max(1, round(max(MIN_DURATION_S, 1.5 * largest / MAX_SPEED_DEG_S) * RATE_HZ))
    for i in range(1, steps + 1):
        u = i / steps
        s = u * u * (3 - 2 * u)  # smoothstep: zero speed at both ends
        robot.command({j: start[j] + s * (target[j] - start[j]) for j in target})
        sleep(1 / RATE_HZ)
