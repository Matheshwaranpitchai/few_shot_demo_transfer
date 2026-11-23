"""Hardware check for the robot interface (#3). Run from the repo root:

    python scripts/check_robot.py --port COM5 --id my_follower [--model so100]
        [--leader-port COM6 --leader-id my_leader]

Moves shoulder_pan +5 deg and back, then opens and closes the gripper while printing its position and load.
Keep the workspace clear and a hand near the power switch.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo_transfer.robot import Follower, Leader  # noqa: E402


def settle(robot, seconds=1.5):
    time.sleep(seconds)
    return robot.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    parser.add_argument("--id", required=True, help="the follower id you used for LeRobot calibration")
    parser.add_argument("--model", default="so101", choices=["so100", "so101"])
    parser.add_argument("--leader-port")
    parser.add_argument("--leader-id")
    args = parser.parse_args()

    robot = Follower(args.port, args.id, args.model)
    try:
        start = robot.read()
        print("start pose:", {k: round(v, 1) for k, v in start.items()})

        robot.command({"shoulder_pan": start["shoulder_pan"] + 5.0})
        moved = settle(robot)
        print(f"pan commanded +5.0 deg, moved {moved['shoulder_pan'] - start['shoulder_pan']:+.1f} deg")
        robot.command({"shoulder_pan": start["shoulder_pan"]})
        settle(robot)

        for target in (100.0, 0.0):
            robot.command({"gripper": target})
            pose = settle(robot)
            load = robot.read_gripper_load()
            print(f"gripper commanded {target:5.1f}: position {pose['gripper']:5.1f}, load {load:.0f}")
        robot.command({"gripper": 100.0})
        settle(robot)
        input("Gripper is open. Put an object between the jaws, then press Enter to close on it...")
        robot.command({"gripper": 0.0})
        pose = settle(robot)
        print(f"closed on object: position {pose['gripper']:5.1f}, load {robot.read_gripper_load():.0f}")
        robot.command({"gripper": start["gripper"]})
        settle(robot)

        if args.leader_port:
            leader = Leader(args.leader_port, args.leader_id, args.model)
            print("leader pose:", {k: round(v, 1) for k, v in leader.read().items()})
            leader.disconnect()
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
