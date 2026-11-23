import cv2
import numpy as np

from demo_transfer.board import Board, lens_from_json, lens_to_json
from demo_transfer.config import DEFAULTS

BOARD = Board(DEFAULTS["board"])


def test_detects_every_inner_corner_of_a_rendered_board():
    image = BOARD.board.generateImage((1100, 800), marginSize=40)
    corners, ids = BOARD.detect(image)
    assert ids is not None and len(ids) == BOARD.corner_count


def test_calibration_recovers_a_known_lens_from_synthetic_views():
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    rng = np.random.default_rng(0)
    ids = np.arange(BOARD.corner_count)
    views = []
    for _ in range(12):
        rvec = rng.uniform(-0.5, 0.5, 3)
        tvec = np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), rng.uniform(0.35, 0.5)])
        tvec -= cv2.Rodrigues(rvec)[0] @ BOARD.corner_points.mean(axis=0)  # keep the board centred in view
        pixels, _ = cv2.projectPoints(BOARD.corner_points, rvec, tvec, K, np.zeros(5))
        views.append((pixels.reshape(-1, 2), ids))
    fitted, dist, rms = BOARD.calibrate_lens(views, (1280, 720))
    assert rms < 0.01
    assert np.allclose(fitted, K, atol=1.0)

    back, _, size = lens_from_json(lens_to_json(fitted, dist, rms, (1280, 720), len(views), 0))
    assert np.allclose(back, fitted) and size == (1280, 720)
