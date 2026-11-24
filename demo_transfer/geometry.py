"""4x4 rigid transforms.

Naming follows DESIGN.md: `T_a_b` maps points expressed in frame b into frame a,
so `T_a_c = T_a_b @ T_b_c`. Units are metres and radians.
"""

# ---------------------------------------------------------------------------------------------
# FUNCTIONS IN THIS FILE
# make_T(R, t) -> T (4, 4)
#   - Packs a rotation R (3, 3) and a translation t (3,) into one 4x4 transform.
#   - Called by: from_rvec, invert (here); calibrate_robot.
# from_rvec(rvec, tvec) -> T (4, 4)
#   - OpenCV's pose (rotation vector + translation) -> our 4x4 transform (cv2.Rodrigues).
#   - Called by: board.Board.pose (every board pose); calibrate_robot.
# invert(T) -> T (4, 4)
#   - The opposite transform (T_a_b -> T_b_a), cheaper and exacter than np.linalg.inv.
#   - Called by: calibrate_robot, viewpoints, stereo, scan, replay.
# transform_points(T, points) -> points (N, 3)
#   - Moves many 3-D points from frame b into frame a in one go.
#   - Called by: calibrate_lens.view_targets (tilt), calibrate_robot, viewpoints.
# rotation_angle(R) -> angle (radians)
#   - How far a rotation turns, as one angle (also for a stack (N, 3, 3)).
#   - Called by: viewpoints (how different two camera views are).
# Imports nothing from this package; everything else builds on it.
# ---------------------------------------------------------------------------------------------

# What a "frame" is: a coordinate system, i.e. an origin plus three axes (x, y, z). The package
# has several: the robot base, the tool between the gripper fingertips, the wrist camera, the
# external camera, the ChArUco board, each object. The same physical point has different
# coordinates in each of them.
#
# What a 4x4 transform is: one matrix that holds where frame b sits inside frame a.
#
#     T_a_b = | R  t |    R (3x3): the rotation. Its columns are b's x, y, z axes written in a's coordinates.
#             | 0  1 |    t (3,):  the translation, i.e. b's origin written in a's coordinates.
#
# A point p_b (coordinates in frame b) becomes p_a = R @ p_b + t (coordinates in frame a).
# The bottom row [0 0 0 1] lets this "rotate, then shift" be one matrix product on [x, y, z, 1],
# so transforms chain by multiplication.
#
# Reading the names: T_a_b reads "b in a". Chaining works when the inner letters match and cancel:
#     T_base_wrist = T_base_tool @ T_tool_wrist     (tool cancels)
# e.g. the forward kinematics gives T_base_tool, calibration gives T_tool_wrist (the camera on the
# gripper), and the product is where the wrist camera is in the robot base frame right now.
# If the inner letters don't match (T_base_tool @ T_wrist_tool), the code is wrong.
#
# Numpy basics used below (numpy = Python's array library; `np` is its usual short name):
# - An array has a shape: (3,) is a flat list of 3 numbers (1-D, neither a row nor a column),
#   (3, 1) is a column of 3, (1, 3) is a row of 3, (4, 4) is a 4x4 matrix, (N, 3) is N rows of 3.
# - Indexing a 2-D array: T[row, column], counting from 0. T[0, 3] is row 0, column 3.
# - Slices pick a range instead of one index: start:stop, where stop is NOT included.
#   :3 means "from the start up to, not including, 3" = indices 0, 1, 2. 2: means "2 to the end".
#   A bare : means "all". So T[:3, :3] = rows 0-2, columns 0-2 = the top-left 3x3 block, and
#   T[:3, 3] = rows 0-2 of column 3 = the right column without its bottom 1.
# - No loops: slicing, +, -, @ act on whole arrays at once ("vectorised"). Numpy runs the loop
#   internally in C, much faster than a Python for-loop. Assigning to a slice (T[:3, :3] = R)
#   overwrites that block in place.
# - A @ B is matrix multiplication (plain A * B multiplies element by element, which is different).
# - A.T is the transpose of A: rows become columns.

import cv2
import numpy as np


def make_T(R, t):
    # np.eye(4): the 4x4 identity matrix, 1s on the diagonal and 0s elsewhere ("eye" sounds like "I",
    # the usual symbol for the identity):
    #     1 0 0 0
    #     0 1 0 0
    #     0 0 1 0
    #     0 0 0 1
    # Starting from it means the bottom row is already [0 0 0 1]. The other entries get overwritten.
    T = np.eye(4)
    # Copy the 3x3 rotation R into rows 0-2, columns 0-2 (the top-left block). R must be shape (3, 3).
    T[:3, :3] = R
    # Copy t into rows 0-2 of column 3 (the right column). That slot has shape (3,), so t must be
    # 3 numbers in a flat array. np.ravel(t) flattens any shape into a 1-D array of all its numbers:
    # (3, 1) -> (3,), (1, 3) -> (3,), (3,) stays (3,). The result is never N x 1 or 1 x N; it is
    # 1-D. Needed because OpenCV returns tvecs as a (3, 1) column, and numpy won't put a (3, 1)
    # into a (3,) slot.
    T[:3, 3] = np.ravel(t)
    return T


def from_rvec(rvec, tvec):
    """OpenCV rotation vector + translation (e.g. from solvePnP) to a 4x4 transform."""
    # OpenCV writes a rotation as a "rotation vector" (rvec, 3 numbers): its direction is the
    # axis to turn about, and its length is the angle in radians. E.g. [0, 0, pi/2] = 90 deg about z.
    # Read this line inside out:
    # 1. np.asarray(rvec, dtype=np.float64): make sure rvec is a numpy array of 64-bit floats
    #    (a Python list like [0.1, 0.2, 0.3] becomes an array; an existing float64 array is used
    #    as is, without copying). cv2.Rodrigues rejects some other number types.
    # 2. cv2.Rodrigues(...): converts the rotation vector to the 3x3 rotation matrix (and the
    #    other way round if given a matrix). It returns two things, (matrix, Jacobian).
    # 3. [0]: keep only the first of those, the matrix.
    # 4. make_T(matrix, tvec): put it together with the translation into the 4x4.
    # solvePnP gives T_camera_board: the board's pose in the camera frame.
    return make_T(cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))[0], tvec)


def invert(T):
    # T_a_b -> T_b_a ("where is a, seen from b"). For a rigid transform there's a shortcut
    # instead of the general np.linalg.inv:
    # - A rotation matrix's inverse is its transpose (R.T), because its columns are perpendicular
    #   unit vectors.
    # - Undo p_a = R @ p_b + t  ->  p_b = R.T @ (p_a - t) = R.T @ p_a - R.T @ t,
    #   so the new translation is -R.T @ t.
    # Why t gets rotated too (not just -t): t is "where b's origin is, measured along a's axes".
    # The inverse needs "where a's origin is, measured along b's axes". -t is the right arrow (from
    # b back to a) but still measured along a's axes; R.T re-expresses that same arrow along b's
    # axes. The arrow itself doesn't turn, only the axes it is measured along.
    # 2-D example: b sits 1 m along a's x axis, turned 90 deg (b's x axis points along a's y):
    #     t = (1, 0),  R = | 0 -1 |,  R.T = |  0 1 |
    #                      | 1  0 |         | -1 0 |
    # a's origin seen from b is (0, 1) (1 m back along a's x = along b's +y).
    #     -t        = (-1, 0)   wrong
    #     -R.T @ t  = -(0, -1) = (0, 1)   right
    # This is exact (no rounding build-up like a general inverse) and it keeps R a pure rotation.
    # Unpack both parts in one line: R = top-left 3x3 block, t = right column (shape (3,)).
    # These are "views": they look into T's memory rather than copying it (fine, we only read them).
    R, t = T[:3, :3], T[:3, 3]
    # R.T @ t: (3, 3) matrix times a (3,) array gives a (3,) array. The leading minus negates
    # every element.
    return make_T(R.T, -R.T @ t)


def transform_points(T, points):
    """Apply T to an (N, 3) array of points."""
    # `points` has shape (N, 3): N rows, each row one point [x, y, z]. For one point p we'd write
    # R @ p + t. For all N at once:
    # - points @ R.T: (N, 3) @ (3, 3) -> (N, 3). Row i of the result is R @ (row i of points),
    #   because (R @ p) written as a row is p @ R.T. One multiplication, no loop.
    #   Why R.T: R @ p needs p as a column (3,), but our points are rows (N, 3), so R @ points
    #   doesn't fit ((3, 3) @ (N, 3)). Turning the points into columns works: R @ points.T is
    #   (3, N), each column R @ p, but then it must be turned back: (R @ points.T).T. The transpose
    #   rule (A @ B).T = B.T @ A.T (reverse the order, transpose each) turns that into
    #   (points.T).T @ R.T = points @ R.T, with no transposing of the data.
    #   Check: p = (1, 0, 0), R = 90 deg about z = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]:
    #   R @ p = R's first column = (0, 1, 0); p @ R.T = R.T's first row = the same (0, 1, 0).
    # - + T[:3, 3]: adds t (shape (3,)) to every one of the N rows. Numpy "broadcasting": when the
    #   shapes are (N, 3) and (3,), the (3,) is reused for each row automatically.
    # The result has shape (N, 3): the same points, now in frame a.
    return points @ T[:3, :3].T + T[:3, 3]


def rotation_angle(R):
    """Angle in radians of rotation matrix R (or a stack of them, shape (..., 3, 3))."""
    # Any 3D rotation is a single turn by some angle about some axis. The matrix's trace (sum of
    # its diagonal, R[0,0] + R[1,1] + R[2,2]) equals 1 + 2*cos(angle), whatever the axis, so
    # cos(angle) = (trace - 1) / 2.
    # Used to measure "how far apart are two orientations": rotation_angle(R1.T @ R2) is the turn
    # from one to the other (0 = same orientation; at most pi = 180 deg).
    # np.trace(R, axis1=-2, axis2=-1): sum the diagonal over the last two axes. Negative axis numbers
    # count from the end: -1 = the last axis, -2 = the one before it. For a single (3, 3) matrix it
    # returns one number; for a stack of shape (N, 3, 3) it returns N numbers (one per matrix),
    # again without a loop. The "..." in the docstring means "any number of leading axes".
    cos = (np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0
    # np.clip(cos, -1.0, 1.0): any value below -1 becomes -1, above 1 becomes 1, the rest stay.
    # Needed because rounding can give 1.0000000002, where arccos returns NaN ("not a number").
    # np.arccos: the inverse cosine, giving the angle in radians, between 0 and pi.
    return np.arccos(np.clip(cos, -1.0, 1.0))
