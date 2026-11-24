import numpy as np

from demo_transfer.board import Board
from demo_transfer.config import DEFAULTS
from demo_transfer.kinematics import Kinematics
from demo_transfer.viewpoints import plan_views


def test_plans_enough_reachable_viewpoints_from_the_rest_pose():
    kin = Kinematics()
    rest_deg = np.array([5.3, -93.2, 96.3, 73.1, -8.9])  # the real SO-101's rest pose, as read in #3
    start = np.radians(rest_deg + np.array([0.0, 0.0, 0.0, 0.0, -90.0]))  # the user's wrist_roll offset
    views = plan_views(kin, Board(DEFAULTS["board"]), DEFAULTS["board_placement_mm"], (1280, 720), start)
    assert len(views) >= 10
    for q in views:
        assert np.all(q >= kin.lower) and np.all(q <= kin.upper)
