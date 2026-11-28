"""The only module that talks to LeRobot.

Units are LeRobot's: arm joints in degrees, gripper position 0-100 (lower = more closed),
gripper load in raw servo units (positive while closing; an SO-101 closed hard on an object reads ~500).
A pose is a dict {joint name: value} over JOINTS.
"""

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JOINTS = ARM_JOINTS + ("gripper",)
MATCH_DEG, MATCH_GRIPPER = 5.0, 10.0  # the leader must be this close to the follower before it takes over


class Follower:
    """SO-101 follower arm through LeRobot."""

    def __init__(self, port: str, robot_id: str):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self._robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id))
        self._robot.connect()

    def read(self) -> dict[str, float]:
        observation = self._robot.get_observation()
        return {joint: float(observation[f"{joint}.pos"]) for joint in JOINTS}

    def read_gripper_load(self) -> float:
        return float(self._robot.bus.sync_read("Present_Load", "gripper")["gripper"])

    def command(self, pose: dict[str, float]) -> None:
        self._robot.send_action({f"{joint}.pos": value for joint, value in pose.items()})

    def torque(self, on: bool) -> None:
        if on:
            self._robot.bus.enable_torque()
        else:
            self._robot.bus.disable_torque()

    def disconnect(self) -> None:
        self._robot.disconnect()


class Leader:
    """Any LeRobot teleoperator, chosen by its type name: "so101_leader" (the standard leader, default),
    or an installed plugin such as "encoder_leader"."""

    def __init__(self, port: str, robot_id: str, teleop_type: str = "so101_leader"):
        import lerobot.teleoperators.so_leader  # noqa: F401  registers the standard leader types
        from lerobot.teleoperators import TeleoperatorConfig, make_teleoperator_from_config
        from lerobot.utils.import_utils import register_third_party_plugins

        register_third_party_plugins()  # imports every installed lerobot_teleoperator_* package
        config = TeleoperatorConfig.get_choice_class(teleop_type)(port=port, id=robot_id)
        self._leader = make_teleoperator_from_config(config)
        self._leader.connect()

    def read(self) -> dict[str, float]:
        action = self._leader.get_action()
        return {joint: float(action[f"{joint}.pos"]) for joint in JOINTS}

    def disconnect(self) -> None:
        self._leader.disconnect()


class LeaderAtFollower:
    """A leader whose readings are shifted so that, when this is made, it reads exactly what the follower reads.
    Its own zero (e.g. the encoder leader's reference pose) then doesn't matter, only that it was held in the
    follower's pose at that moment."""

    def __init__(self, leader, follower):
        self.leader = leader
        now, start = leader.read(), follower.read()
        self.offset = {joint: start[joint] - now[joint] for joint in JOINTS}

    def read(self) -> dict[str, float]:
        now = self.leader.read()
        return {joint: now[joint] + self.offset[joint] for joint in JOINTS}

    def disconnect(self) -> None:
        self.leader.disconnect()


def leader_gap(leader, follower):
    """{joint: leader - follower} for the joints further apart than MATCH_DEG (MATCH_GRIPPER for the gripper):
    empty once the leader matches the follower and can take over without a jump."""
    gap = {joint: leader[joint] - follower[joint] for joint in JOINTS}
    return {joint: d for joint, d in gap.items() if abs(d) > (MATCH_GRIPPER if joint == "gripper" else MATCH_DEG)}


class FakeLeader:
    """Stands in for Leader in tests: reads back whatever pose it is set to."""

    def __init__(self, pose: dict[str, float]):
        self.pose = dict(pose)

    def read(self) -> dict[str, float]:
        return dict(self.pose)

    def disconnect(self) -> None:
        pass


class FakeFollower:
    """Stands in for Follower in tests: commands are reached instantly.

    The gripper closes no further than `object_width` (None = nothing between the jaws), and reports
    `held_load` while it is blocked by the object, otherwise 0.
    """

    def __init__(self, start: dict[str, float] | None = None, object_width: float | None = None,
                 held_load: float = 500.0):
        self.pose = dict(start or dict.fromkeys(JOINTS, 0.0))
        self.object_width = object_width
        self.held_load = held_load
        self.torque_on = True
        self._gripper_command = self.pose["gripper"]

    def read(self) -> dict[str, float]:
        return dict(self.pose)

    def read_gripper_load(self) -> float:
        blocked = self.object_width is not None and self._gripper_command < self.object_width
        return self.held_load if blocked else 0.0

    def command(self, pose: dict[str, float]) -> None:
        if not self.torque_on:
            return
        for joint, value in pose.items():
            self.pose[joint] = value
        if "gripper" in pose:
            self._gripper_command = pose["gripper"]
            if self.object_width is not None:
                self.pose["gripper"] = max(pose["gripper"], self.object_width)

    def torque(self, on: bool) -> None:
        self.torque_on = on

    def disconnect(self) -> None:
        pass
