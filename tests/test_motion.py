from demo_transfer.motion import MAX_SPEED_DEG_S, RATE_HZ, move_to
from demo_transfer.robot import JOINTS, FakeFollower, FakeLeader


class Recorder(FakeFollower):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.commands = []

    def command(self, pose):
        self.commands.append(dict(pose))
        super().command(pose)


def test_glide_to_leader_ends_exactly_on_leader_pose_without_jumps():
    follower = Recorder()
    leader = FakeLeader({**dict.fromkeys(JOINTS, 0.0), "shoulder_pan": 30.0, "elbow_flex": -20.0})
    move_to(follower, leader.read(), sleep=lambda s: None)

    assert follower.read() == leader.read()
    pans = [c["shoulder_pan"] for c in follower.commands]
    steps = [b - a for a, b in zip([0.0] + pans, pans, strict=False)]
    assert all(step >= 0 for step in steps)  # never overshoots or goes back
    assert max(steps) <= MAX_SPEED_DEG_S / RATE_HZ * 1.5  # peak smoothstep speed stays under 1.5x the limit
    assert len(follower.commands) == round(1.5 * 30.0 / MAX_SPEED_DEG_S * RATE_HZ)


def test_tiny_move_still_takes_the_minimum_time():
    follower = Recorder()
    move_to(follower, {"shoulder_pan": 0.1}, sleep=lambda s: None)
    assert len(follower.commands) == round(0.5 * RATE_HZ)
