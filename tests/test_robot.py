from demo_transfer.robot import JOINTS, FakeFollower, FakeLeader


def test_command_is_reached_and_read_back():
    robot = FakeFollower()
    target = {joint: 10.0 * i for i, joint in enumerate(JOINTS)}
    robot.command(target)
    assert robot.read() == target


def test_partial_command_keeps_other_joints():
    robot = FakeFollower()
    robot.command({"shoulder_pan": 5.0})
    assert robot.read()["shoulder_pan"] == 5.0
    assert robot.read()["elbow_flex"] == 0.0


def test_gripper_stops_at_object_and_reports_load():
    robot = FakeFollower(start={**dict.fromkeys(JOINTS, 0.0), "gripper": 80.0}, object_width=30.0, held_load=250.0)
    assert robot.read_gripper_load() == 0.0
    robot.command({"gripper": 10.0})
    assert robot.read()["gripper"] == 30.0
    assert robot.read_gripper_load() == 250.0
    robot.command({"gripper": 80.0})
    assert robot.read()["gripper"] == 80.0
    assert robot.read_gripper_load() == 0.0


def test_empty_gripper_closes_fully_without_load():
    robot = FakeFollower()
    robot.command({"gripper": 0.0})
    assert robot.read()["gripper"] == 0.0
    assert robot.read_gripper_load() == 0.0


def test_no_motion_with_torque_off():
    robot = FakeFollower()
    robot.torque(False)
    robot.command({"shoulder_pan": 20.0})
    assert robot.read()["shoulder_pan"] == 0.0


def test_leader_is_zeroed_to_the_follower_and_must_be_lined_up():
    from demo_transfer.robot import LeaderAtFollower, leader_gap

    follower = FakeFollower(start={**dict.fromkeys(JOINTS, 0.0), "shoulder_lift": -100.0})
    plain = FakeLeader({**dict.fromkeys(JOINTS, 0.0), "shoulder_lift": -97.0})  # its own zero is 3 deg off
    leader = LeaderAtFollower(plain, follower)
    assert leader.read() == follower.read()  # held in the follower's pose: they read the same
    assert leader_gap(leader.read(), follower.read()) == {}
    plain.pose["elbow_flex"] = 12.0
    plain.pose["gripper"] = 8.0
    assert leader_gap(leader.read(), follower.read()) == {"elbow_flex": 12.0}  # the gripper may be 10 off
