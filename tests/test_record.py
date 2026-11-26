import numpy as np

from demo_transfer.record import Recording, teleop_step
from demo_transfer.robot import JOINTS, FakeFollower, FakeLeader


def test_teleop_and_recording_round_trip(tmp_path):
    leader = FakeLeader(dict.fromkeys(JOINTS, 10.0))
    follower = FakeFollower(object_width=30.0)
    recording = Recording(tmp_path)
    for i in range(3):
        leader.pose["gripper"] = 50.0 - 20 * i
        pose, commanded, load = teleop_step(follower, leader)
        frame = np.full((48, 64, 3), 40 * i, np.uint8)
        recording.add(5.0 + i / 30, pose, commanded, load, frame, frame)
    recording.close()
    rec = recording.arrays()
    assert rec["t"][0] == 0 and rec["follower"].shape == (3, 6)
    assert rec["follower"][:, 5].tolist() == [50.0, 30.0, 30.0]  # blocked by the object
    assert rec["leader"][:, 5].tolist() == [50.0, 30.0, 10.0]
    assert rec["load"].tolist() == [0.0, 0.0, 500.0]
    assert abs(int(recording.wrist_frame(2)[0, 0, 0]) - 80) <= 2  # JPEG
