import cv2
import numpy as np

from demo_transfer.geometry import invert, make_T
from demo_transfer.stereo import object_height, triangulate

K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
DIST = np.zeros(5)
TOP_M = 0.06  # a textured top surface 6 cm above the table (z = 0)
ORIGIN, PIXEL_M = np.array([0.15, -0.05, TOP_M]), 0.0005  # texture pixel (0, 0) and its size on the surface


def camera(x):
    """Camera 30 cm above the table at (x, 0), looking straight down."""
    return make_T(np.diag([1.0, -1.0, -1.0]), [x, 0.0, 0.30])


def render(texture, T_base_cam):
    """What the camera sees of the textured plane: the plane-induced homography texture -> image."""
    T = invert(T_base_cam)
    H = K @ np.column_stack([T[:3, 0] * PIXEL_M, T[:3, 1] * PIXEL_M, T[:3, :3] @ ORIGIN + T[:3, 3]])
    return cv2.warpPerspective(texture, H, (640, 480))


def test_height_of_a_flat_textured_top_from_two_views():
    blocks = np.random.default_rng(0).integers(0, 255, (25, 25, 3), dtype=np.uint8)
    texture = cv2.resize(blocks, (200, 200), interpolation=cv2.INTER_NEAREST)  # 10 x 10 cm
    poses = camera(0.18), camera(0.22)
    points = triangulate(render(texture, poses[0]), render(texture, poses[1]), *poses, K, DIST)
    assert len(points) > 50
    assert abs(np.median(points[:, 2]) - TOP_M) < 0.002  # ORB keypoints are ~1 px: ~2.4 mm of depth here

    footprint = ORIGIN[:2] + np.array([[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]])
    assert abs(object_height(points, footprint, [0, 0, 1, 0]) - TOP_M) < 0.003
    assert object_height(points, footprint + 0.5, [0, 0, 1, 0]) is None  # no points over another footprint
