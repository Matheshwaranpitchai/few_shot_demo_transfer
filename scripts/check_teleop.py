"""Hardware check for leader teleop (#14). Run from the repo root:

    python scripts/check_teleop.py --port COM6 --id my_follower --leader-port COM3 --leader-id my_leader
        [--leader-type so101_leader | encoder_leader] [--seconds 20]

Hold the leader in the follower's pose while it connects (its readings are shifted to match the follower's),
then line it up with the follower: once every joint is within 5 deg (gripper 10) the follower follows it live.
Ctrl+C stops early; the follower's torque turns off on exit, so support the arm.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo_transfer.robot import Follower, Leader, LeaderAtFollower, leader_gap  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--leader-port", required=True)
    parser.add_argument("--leader-id", required=True)
    parser.add_argument("--leader-type", default="so101_leader")
    parser.add_argument("--seconds", type=float, default=20.0)
    args = parser.parse_args()

    follower = Follower(args.port, args.id)
    print("Hold the leader in the same pose as the follower until it is connected.")
    leader = LeaderAtFollower(Leader(args.leader_port, args.leader_id, args.leader_type), follower)
    try:
        while gap := leader_gap(leader.read(), follower.read()):
            print("line the leader up (leader - follower):", {j: round(d) for j, d in gap.items()})
            time.sleep(0.5)
        print(f"matched; live teleop for {args.seconds:.0f} s")
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            follower.command(leader.read())
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass
    finally:
        leader.disconnect()
        follower.disconnect()


if __name__ == "__main__":
    main()
