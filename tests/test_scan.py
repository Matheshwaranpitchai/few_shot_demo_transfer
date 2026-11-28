import cv2
import numpy as np
from test_stereo import DIST, ORIGIN, TOP_M, K, camera, render

from demo_transfer.kinematics import Kinematics
from demo_transfer.scan import in_scan_zone, measure_height, plan_views, scan_zone, wait_still

REST = {"shoulder_pan": 0.0, "shoulder_lift": -100.0, "elbow_flex": 90.0, "wrist_flex": 60.0, "wrist_roll": 0.0,
        "gripper": 0.0}
T_TOOL_WRIST = np.eye(4)  # camera looking along the tool's z axis


def test_scan_zone_covers_the_rest_pose_and_flags_objects_inside():
    kin = Kinematics()
    zone = (cx, cy), radius = scan_zone(kin, REST)
    assert np.allclose([cx, cy], [0.039, 0], atol=0.002)  # the pan axis, in front of the base origin
    assert np.linalg.norm(kin.fk(REST)[:2, 3] - [cx, cy]) < radius < 0.3
    assert in_scan_zone([[cx + radius - 0.01, cy], [cx + radius + 0.05, cy]], zone)
    assert not in_scan_zone([[cx + radius + 0.01, cy], [cx - radius - 0.01, cy]], zone)


def test_views_differ_from_rest_only_in_pan_and_flex_and_aim_at_the_target():
    kin = Kinematics()
    target = np.array([0.0, -0.3, 0.03])
    views = plan_views(kin, T_TOOL_WRIST, REST, target)
    assert len(views) == 5
    for pose, _ in views:
        assert {j for j in REST if pose[j] != REST[j]} <= {"shoulder_pan", "wrist_flex"}
    pans = [pose["shoulder_pan"] for pose, _ in views]
    assert np.allclose(np.diff(pans), 4.0)
    assert views[2][1] < min(views[0][1], views[4][1])  # the centre view looks most directly at the target


def test_wait_still_returns_once_frames_stop_changing():
    frames = iter([np.full((90, 160, 3), v, np.uint8) for v in (0, 80, 160, 200, 200, 200, 200, 200)])
    times = iter(np.arange(0, 10, 0.1))
    frame, seconds, settled = wait_still(lambda: next(frames), clock=lambda: next(times))
    assert settled and frame[0, 0, 0] == 200 and 0.3 <= seconds < 1.0


def test_height_from_three_views_of_a_textured_top():
    blocks = np.random.default_rng(0).integers(0, 255, (25, 25, 3), dtype=np.uint8)
    texture = cv2.resize(blocks, (200, 200), interpolation=cv2.INTER_NEAREST)
    poses = [camera(x) for x in (0.17, 0.20, 0.23)]
    footprint = ORIGIN[:2] + np.array([[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]])
    height, per_pair = measure_height([render(texture, T) for T in poses], poses, footprint, [0, 0, 1, 0], K, DIST)
    assert len(per_pair) == 3 and abs(height - TOP_M) < 0.003

