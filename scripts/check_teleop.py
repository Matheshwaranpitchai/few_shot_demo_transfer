"""Hardware check for leader teleop (#14). Run from the repo root:

    python scripts/check_teleop.py --port COM6 --id my_follower --leader-port COM3 --leader-id my_leader
        [--leader-type so101_leader | encoder_leader] [--model so100] [--seconds 20]

The follower glides to the leader's pose (no jump), then follows the leader live. Ctrl+C stops early;
the follower's torque turns off on exit, so support the arm.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo_transfer.motion import move_to  # noqa: E402
from demo_transfer.robot import Follower, Leader  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--model", default="so101", choices=["so100", "so101"])
    parser.add_argument("--leader-port", required=True)
    parser.add_argument("--leader-id", required=True)
    parser.add_argument("--leader-type", default="so101_leader")
    parser.add_argument("--seconds", type=float, default=20.0)
    args = parser.parse_args()

    follower = Follower(args.port, args.id, args.model)
    leader = Leader(args.leader_port, args.leader_id, args.leader_type)
    try:
        before = follower.read()
        target = leader.read()
        print("gap before glide (leader - follower):", {j: round(target[j] - before[j], 1) for j in target})
        move_to(follower, target)
        print(f"glide done; live teleop for {args.seconds:.0f} s")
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
