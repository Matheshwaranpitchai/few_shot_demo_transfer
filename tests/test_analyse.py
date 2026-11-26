import numpy as np
import pytest

from demo_transfer.analyse import Rejected, analyse, object_pose
from demo_transfer.geometry import invert
from demo_transfer.kinematics import Kinematics
from demo_transfer.robot import JOINTS

KIN = Kinematics()
PLANE = [0, 0, 1, 0]
#        pan  lift elbow flex roll gripper(leader)   time (s)
KEYS = [((20, -10, -10, 80, 0, 50), 0.0),   # high above the block
        ((20, 10, 10, 70, 0, 50), 2.0),     # at the block, open
        ((20, 10, 10, 70, 0, 5), 2.5),      # leader closes; the follower's jaws stop on the block at 20
        ((20, 10, 10, 70, 0, 5), 4.0),
        ((20, -10, -10, 80, 0, 5), 5.0),    # lift
        ((-25, -10, -10, 80, 0, 5), 7.0),
        ((-25, 10, 10, 70, 0, 5), 8.0),     # down onto the bowl
        ((-25, 10, 10, 70, 0, 50), 8.5),    # open: place
        ((-25, -10, -10, 80, 0, 50), 10.0)]


def tool_xy(q):
    return KIN.fk(dict(zip(JOINTS, q, strict=True)))[:2, 3]


def square(centre, half):
    return np.asarray(centre) + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])


def recording():
    t = np.arange(0, 10, 1 / 30)
    times = [k[1] for k in KEYS]
    leader = np.column_stack([np.interp(t, times, [k[0][j] for k in KEYS]) for j in range(6)])
    follower = leader.copy()
    follower[:, 5] = np.maximum(leader[:, 5], 20)  # blocked by the block...
    holding = (t >= 2.3) & (t < 8.2)
    follower[~holding, 5] = leader[~holding, 5]  # ...only while it is in the jaws
    return {"t": t, "follower": follower, "leader": leader, "load": np.where(holding, 500.0, 0.0)}


def objects(bowl_shift=0.0):
    return [{"name": "block", "footprint": square(tool_xy(KEYS[1][0]) + [0.005, 0], 0.02)},
            {"name": "bowl", "footprint": square(tool_xy(KEYS[6][0]) + [bowl_shift, 0], 0.05)}]


def test_one_step_block_into_bowl():
    rec = recording()
    (step,) = analyse(rec, objects(), KIN, PLANE)
    assert (step["picked"], step["target"]) == ("block", "bowl")
    pick = int(np.searchsorted(rec["t"], 2.3 - 0.2))
    T_grip = KIN.fk(dict(zip(JOINTS, rec["follower"][pick], strict=True)))
    assert np.allclose(T_grip @ step["T_gripper_object"], step["T_base_object"])
    kp = step["key_poses"]
    assert kp["lift"][2, 3] - kp["pick"][2, 3] >= 0.05
    assert np.linalg.norm(kp["pre_pick"][:3, 3] - kp["pick"][:3, 3]) >= 0.05
    assert step["gripper_closed"] == pytest.approx(20)
    # placed object: inside the bowl, at the table
    assert np.linalg.norm(step["T_target_object"][:2, 3]) < 0.05


def test_rejects_when_nothing_is_under_the_jaws_at_the_place():
    with pytest.raises(Rejected, match="under the jaws"):
        analyse(recording(), objects(bowl_shift=0.2), KIN, PLANE)


def test_object_pose_follows_the_long_axis_and_keeps_the_outline():
    footprint = square([0.2, 0.1], 0.01) * [1, 1]  # start from a square, stretch it along y
    footprint = (footprint - [0.2, 0.1]) * [1, 3] + [0.2, 0.1]
    T, outline = object_pose(footprint, PLANE)
    assert np.allclose(T[:3, 3], [0.2, 0.1, 0])
    assert abs(abs(T[1, 0]) - 1) < 1e-6  # x axis along base y
    assert np.allclose(outline @ T[:2, :2].T + T[:2, 3], footprint)
    assert np.allclose(invert(T) @ T, np.eye(4))
