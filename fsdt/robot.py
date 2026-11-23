"""The only module that talks to LeRobot.

Units are LeRobot's: arm joints in degrees, gripper position 0-100 (lower = more closed; check on the
real arm in #3), gripper load in raw servo units.
A pose is a dict {joint name: value} over JOINTS.
"""

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JOINTS = ARM_JOINTS + ("gripper",)


class Follower:
    """SO-100 / SO-101 follower arm through LeRobot."""

    def __init__(self, port: str, robot_id: str, model: str = "so101"):
        from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig, SO101Follower, SO101FollowerConfig

        robot_class, config_class = {
            "so100": (SO100Follower, SO100FollowerConfig),
            "so101": (SO101Follower, SO101FollowerConfig),
        }[model]
        self._robot = robot_class(config_class(port=port, id=robot_id))
        self._robot.connect()

    def read(self) -> dict[str, float]:
        observation = self._robot.get_observation()
        return {joint: float(observation[f"{joint}.pos"]) for joint in JOINTS}

    def read_gripper_load(self) -> float:
        # shortcut: register name not confirmed against LeRobot 0.7's table, check on the real arm in #3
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
    """Standard SO-100 / SO-101 leader arm through LeRobot."""

    def __init__(self, port: str, robot_id: str, model: str = "so101"):
        from lerobot.teleoperators.so_leader import SO100Leader, SO100LeaderConfig, SO101Leader, SO101LeaderConfig

        leader_class, config_class = {
            "so100": (SO100Leader, SO100LeaderConfig),
            "so101": (SO101Leader, SO101LeaderConfig),
        }[model]
        self._leader = leader_class(config_class(port=port, id=robot_id))
        self._leader.connect()

    def read(self) -> dict[str, float]:
        action = self._leader.get_action()
        return {joint: float(action[f"{joint}.pos"]) for joint in JOINTS}

    def disconnect(self) -> None:
        self._leader.disconnect()


class FakeFollower:
    """Stands in for Follower in tests: commands are reached instantly.

    The gripper closes no further than `object_width` (None = nothing between the jaws), and reports
    `held_load` while it is blocked by the object, otherwise 0.
    """

    def __init__(self, start: dict[str, float] | None = None, object_width: float | None = None,
                 held_load: float = 300.0):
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
