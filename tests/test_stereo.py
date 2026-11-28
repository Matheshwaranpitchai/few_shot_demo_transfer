import cv2
import numpy as np

from demo_transfer.detect import camera_projector, project
from demo_transfer.geometry import invert, make_T
from demo_transfer.stereo import area, stereo_height

K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
LENS = (K, np.zeros(5), (640, 480))
PLANE = [0, 0, 1, 0]
TOP_M = 0.06
BOX = (0.22, 0.0, 0.03)  # centre x, y and half side of the box's 6 x 6 cm top
T_BASE_EXTERNAL = make_T(np.diag([1.0, -1.0, -1.0]), [0.2, 0.0, 0.6])


def camera(x):
    """Wrist camera 25 cm above the table at (x, 0), looking straight down."""
    return make_T(np.diag([1.0, -1.0, -1.0]), [x, 0.0, 0.25])


def texture(seed, shape):
    blocks = np.random.default_rng(seed).integers(0, 255, (shape[0] // 8, shape[1] // 8, 3), dtype=np.uint8)
    return cv2.resize(blocks, shape[::-1], interpolation=cv2.INTER_NEAREST)


def warp(image, origin, z, T_base_cam):
    """A texture (1 px = 1 mm) lying flat at height z with its pixel (0, 0) at base-frame xy `origin`."""
    T = invert(T_base_cam)
    H = K @ np.column_stack([T[:3, 0] * 0.001, T[:3, 1] * 0.001, T[:3, :3] @ [*origin, z] + T[:3, 3]])
    return cv2.warpPerspective(image, H, (640, 480)), cv2.warpPerspective(np.ones(image.shape[:2], np.uint8), H,
                                                                          (640, 480))


def render(T_base_cam):
    table, _ = warp(texture(1, (300, 400)), (0.02, -0.15), 0.0, T_base_cam)
    top, inside = warp(texture(2, (60, 60)), (BOX[0] - BOX[2], BOX[1] - BOX[2]), TOP_M, T_base_cam)
    table[inside > 0] = top[inside > 0]
    return table


def test_height_of_a_box_from_two_wrist_views():
    corners = np.array([[BOX[0] - BOX[2], BOX[1] - BOX[2]], [BOX[0] + BOX[2], BOX[1] - BOX[2]],
                        [BOX[0] + BOX[2], BOX[1] + BOX[2]], [BOX[0] - BOX[2], BOX[1] + BOX[2]]])
    # The External Camera's outline of the box (straight down: its top and floor coincide in xy)
    outline = project(np.c_[corners, np.full(4, TOP_M)], LENS, T_BASE_EXTERNAL)
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(mask, [np.round(outline).astype(np.int32).reshape(-1, 1, 2)], 255)
    to_table = camera_projector(LENS, T_BASE_EXTERNAL, PLANE)
    obj = {"mask": mask, "floor": to_table(outline)[:, :2], "external": LENS, "T_base_external": T_BASE_EXTERNAL}

    T_a, T_b = camera(0.20), camera(0.24)
    view_a = {"image": render(T_a), "T": T_a, "area": area(outline, to_table, LENS, T_a)}
    # the joints report view b 1 deg off: the still-scene correction must take it out
    T_b_said = T_b @ make_T(cv2.Rodrigues(np.radians([1.0, 0, 0]))[0], [0, 0, 0])
    height, info = stereo_height(view_a, {"image": render(T_b), "T": T_b_said}, LENS, PLANE, obj)
    assert info["used"] == "corrected" and info["table"] == "fitted", info
    assert abs(info["rotation_deg"] - 1.0) < 0.05
    assert abs(height - TOP_M) < 0.003, (height, info)
