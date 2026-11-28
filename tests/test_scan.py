import numpy as np

from demo_transfer.detect import project
from demo_transfer.kinematics import Kinematics
from demo_transfer.scan import VIEW_A, aim, decide, in_scan_zone, scan_zone, views_of, wait_still

REST = {"shoulder_pan": 0.0, "shoulder_lift": -100.0, "elbow_flex": 90.0, "wrist_flex": 60.0, "wrist_roll": 0.0,
        "gripper": 0.0}
T_TOOL_WRIST = np.eye(4)  # camera looking along the tool's z axis
LENS = (np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]]), np.zeros(5), (640, 480))


def test_scan_zone_covers_the_rest_pose_and_flags_objects_inside():
    kin = Kinematics()
    zone = (cx, cy), radius = scan_zone(kin, REST)
    assert np.allclose([cx, cy], [0.039, 0], atol=0.002)  # the pan axis, in front of the base origin
    assert np.linalg.norm(kin.fk(REST)[:2, 3] - [cx, cy]) < radius < 0.3
    assert in_scan_zone([[cx + radius - 0.01, cy], [cx + radius + 0.05, cy]], zone)
    assert not in_scan_zone([[cx + radius + 0.01, cy], [cx - radius - 0.01, cy]], zone)


def test_aim_puts_the_point_at_the_pixel_moving_only_pan_and_flex():
    kin = Kinematics()
    point = np.array([0.0, -0.3, 0.0])
    pose = aim(kin, T_TOOL_WRIST, REST, point, VIEW_A, LENS)
    assert pose is not None
    assert {j for j in REST if pose[j] != REST[j]} <= {"shoulder_pan", "wrist_flex"}
    pixel = project(point[None], LENS, kin.fk(pose) @ T_TOOL_WRIST)[0]
    assert np.allclose(pixel, [VIEW_A[0] * 640, VIEW_A[1] * 480], atol=5)
    views = views_of(kin, T_TOOL_WRIST, REST, point, [0, 0, 1], LENS)
    assert 2 <= len(views) <= 4 and views[0] == pose


def test_wait_still_waits_at_least_the_minimum_and_returns_once_still():
    frames = iter([np.full((90, 160, 3), v, np.uint8) for v in (0, 80, 160, 200, 200, 200, 200, 200, 200, 200)])
    times = iter(np.arange(0, 10, 0.1))
    frame, seconds, settled = wait_still(lambda: next(frames), clock=lambda: next(times))
    assert settled and frame[0, 0, 0] == 200 and 0.45 <= seconds < 1.0


def test_decide_uses_the_corrected_pairs_and_flags_disagreement():
    corrected, joints = {"used": "corrected"}, {"used": "joints"}
    assert decide([0.030, 0.034, 0.090], [corrected, corrected, joints]) == (0.032, False)
    assert decide([0.030, 0.045], [corrected, corrected])[1] is True  # 1.5 cm apart: unsure
    assert decide([0.030, None], [joints, {}]) == (0.030, True)  # joint readings only: unsure
    assert decide([None, None], [{}, {}]) == (None, True)
