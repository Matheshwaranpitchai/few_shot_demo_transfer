"""Plan the wrist-camera viewpoints the robot visits during calibrate_robot.

The board sits at a known nominal spot (from the placement guide), so we can search
the joint space with forward kinematics for poses where the wrist camera sees the
whole board, then pick a set of poses that differ as much as possible in camera
position and orientation (hand-eye calibration needs rotation variety). No IK is
needed, and the camera mount and focal length only need to be roughly right, since
they are only used to aim.
"""

# ---------------------------------------------------------------------------------------------
# FUNCTIONS IN THIS FILE
# board_points(kin, board, placement_mm) -> (70, 3) metres, base frame
#   - Where the board's inner corners should be, if the board lies where the placement guide says.
#   - Called by: plan_views. Calls: kin.fk.
# nominal_K(image_size) -> K (3, 3)
#   - A rough wrist camera lens matrix (focal 0.54 x image width, centre in the image middle).
#   - Called by: plan_views (only when no wrist lens calibration exists yet).
# lowest_point(kin, q, T_tool_wrist=NOMINAL_T_TOOL_WRIST) -> float metres
#   - Height of the lowest of wrist, gripper, tool and wrist camera at joint angles q.
#   - Called by: find_candidates, path_is_clear, tools/check_repeatability.visit. Calls: kin.fk.
# sees_board(T_base_camera, points, image_size, K) -> bool
#   - Would a camera at this pose see enough board corners, not hidden by the jaws, at a good distance?
#   - Called by: find_candidates. Calls: geometry.invert, geometry.transform_points.
# find_candidates(kin, points, image_size, start_roll, T_tool_wrist, K) -> (candidates (M, 5), cameras (M, 4, 4))
#   - Tries every pose of a coarse joint grid and keeps the ones that see the board safely.
#   - Called by: plan_views. Calls: kin.fk, kin.tool, sees_board, lowest_point.
# select_diverse(cameras, count) -> list of `count` indices into cameras
#   - Picks camera poses that are as different from each other as possible (position and turn).
#   - Called by: plan_views. Calls: geometry.rotation_angle.
# path_is_clear(kin, qa, qb, step_deg=3.0) -> bool
#   - Does a straight joint-space move from qa to qb stay above the table?
#   - Called by: order_views, tools/check_repeatability.visit. Calls: lowest_point.
# order_views(kin, start, views) -> list of (5,) joint vectors
#   - Puts the chosen views in a visiting order: always go to the nearest one next.
#   - Called by: plan_views. Calls: path_is_clear.
# plan_views(kin, board, placement_mm, image_size, start, T_tool_wrist=None, K=None, count=40) -> list of (5,)
#   - The whole plan: board corners -> candidates -> diverse choice -> visiting order.
#   - Called by: calibrate_robot.capture, tools/check_repeatability.main.
#   - Calls: nominal_K, board_points, find_candidates, select_diverse, order_views.
# Constants: NOMINAL_T_TOOL_WRIST, NOMINAL_FOCAL, CLEARANCE_M, VIEW_DISTANCE_M, MAX_TILT_DEG,
#   IMAGE_MARGIN, MIN_VISIBLE, JAWS, MIN_SHOULDER_LEVER_M, GRID_DEG, ROLL_STEPS_DEG.
# ---------------------------------------------------------------------------------------------

# What this file does, in order:
# - 1. board_points: where the board corners should be in the base frame (no camera needed).
# - 2. find_candidates: try ~18,000 joint-angle combinations x 5 wrist rolls with FK.
#   - For each, compute where the wrist camera would be (FK tool pose @ camera mount).
#   - Keep the poses where the camera would see the board and nothing comes near the table.
# - 3. select_diverse: from the (often thousands of) good poses, pick 40 that differ the most.
#   - Hand-eye calibration (calibrate_robot) is only accurate with many different camera turns.
# - 4. order_views: sort the 40 into a short tour that starts and ends at the rest pose.
# Why no IK (inverse kinematics, "which angles put the camera here?"):
# - We never ask for one exact camera pose; any pose that sees the board is fine.
# - So trying a grid of angles forward (FK only) is simpler and always gives reachable poses.
# Which camera mount and lens are used:
# - First run: the rough nominal values below (good enough for aiming).
# - Later runs: calibrate_robot passes the previous calibration's mount and wrist lens.

# Imports:
# - itertools: standard library helpers for looping; here itertools.product (every combination).
# - The `.` in `.geometry` means "from this same package" (demo_transfer).
import itertools

import numpy as np

from demo_transfer.geometry import invert, rotation_angle, transform_points
from demo_transfer.kinematics import TOOL_LINK

# Approximate wrist camera pose on the official SO-101 wrist mount (T_tool_wrist, measured
# on one arm) and focal length. Only used for aiming until a calibration exists; after that
# the calibrated mount and lens are used.
# NOMINAL_T_TOOL_WRIST:
# - A 4x4 transform, read as "the wrist camera's pose seen from the tool frame".
# - Top-left 3x3: the camera's axes along the tool's axes; right column: camera position (metres).
# - So the camera sits ~6 mm, 57 mm, -58 mm from the tool point, along the tool's x, y, z.
# - T_base_camera = T_base_tool @ T_tool_wrist (the inner "tool" names cancel, see geometry.py).
# - np.array([[...], [...]]) builds a 2-D array from a list of rows: shape (4, 4).
NOMINAL_T_TOOL_WRIST = np.array([
    [-0.9914, -0.0756, -0.1073, 0.0060],
    [0.1169, -0.8799, -0.4605, 0.0571],
    [-0.0596, -0.4691, 0.8812, -0.0580],
    [0.0, 0.0, 0.0, 1.0],
])
NOMINAL_FOCAL = 0.54  # wrist camera focal length as a fraction of image width

# Safety and view limits:
CLEARANCE_M = 0.06  # minimum height of the wrist, tool and camera above the table at a viewpoint
VIEW_DISTANCE_M = (0.12, 0.40)  # allowed camera-to-board depth
MAX_TILT_DEG = 50.0  # maximum angle between the camera axis and straight down
IMAGE_MARGIN = 0.03  # corners closer than this fraction of the image size to the edge don't count
MIN_VISIBLE = 0.6  # fraction of board corners that must be in view (ChArUco handles partial views)
# JAWS:
# - The gripper jaws appear in the lower middle of the wrist image and cover the board there.
# - A corner with 0.3 w < u < 0.8 w and v > 0.4 h counts as hidden.
JAWS = (0.3, 0.8, 0.4)  # image region hidden by the gripper jaws: u from/to, v from (fractions of w, h)
# The gripper must be at least this far (horizontally) in front of the shoulder-lift axis. Closer, the
# arm's weight sits almost over the shoulder, nothing holds the joint against one side of its slack,
# and the arm doesn't match its joint readings (seen on the real arm with the shoulder pulled back).
MIN_SHOULDER_LEVER_M = 0.08

# Search grid in URDF degrees: pan, shoulder lift, elbow, wrist flex.
# - range(a, b, step) counts a, a+step, ... and stops before b: range(-40, 41, 10) = -40, -30, ..., 40.
# - Sizes: 9 pans x 11 lifts x 14 elbows x 13 flexes = 18,018 combinations.
GRID_DEG = (range(-40, 41, 10), range(-60, 41, 10), range(-40, 91, 10), range(-20, 101, 10))
# Wrist roll relative to the starting roll, so the camera cable never twists more than 90 deg.
# - Wrist roll gets its own short list because it is tried only for poses that pass a quick check.
ROLL_STEPS_DEG = (-90, -45, 0, 45, 90)


def board_points(kin, board, placement_mm):
    """Nominal positions (N, 3) of the board's inner corners in the base frame."""
    # Where the pan axis is:
    # - kin.links(q, links=(...)) returns a dict {link name: 4x4 pose in the base frame}.
    # - np.zeros(5) = all 5 joints at 0; the pan axis doesn't move with the angles anyway.
    # - shoulder_link's origin lies on the pan axis (the shoulder_pan joint places it).
    # - [:3, 3] = rows 0-2 of column 3 = its position (x, y, z), shape (3,).
    pan_axis = kin.links(np.zeros(5), links=("shoulder_link",))["shoulder_link"][:3, 3]
    # The board centre in the base frame:
    # - placement_mm (config.json "board_placement_mm") is measured from the pan axis, in mm.
    # - "forward" = along the base x axis; "left" = along the base y axis; / 1000.0 converts mm to m.
    # - Height: the board's top surface, so its thickness above the table (base z = 0 at the table).
    centre = np.array([pan_axis[0] + placement_mm["forward"] / 1000.0,
                       pan_axis[1] + placement_mm["left"] / 1000.0,
                       board.thickness_m])
    # Long side (board x) across the robot, short side (board y) pointing forward.
    # board_to_base, a rotation R_base_board (3, 3):
    # - Its columns are the board's axes written in the base frame.
    # - Column 0 = (0, 1, 0): board x points along base y (left, across the robot).
    # - Column 1 = (1, 0, 0): board y points along base x (forward).
    # - Column 2 = (0, 0, -1): board z points down into the table (OpenCV boards: z points away from the markers).
    board_to_base = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    # Corners relative to the board centre:
    # - board.corner_points (70, 3): inner corners in the board frame, origin at one outer corner, z = 0.
    # - Subtracting [w/2, h/2, 0] moves the origin to the board centre.
    # - (70, 3) - (3,): broadcasting subtracts the same 3 numbers from every row.
    offset = board.corner_points - [board.width_m / 2, board.height_m / 2, 0.0]
    # Turn and shift into the base frame:
    # - offset @ board_to_base.T applies the rotation to every row (same trick as geometry.transform_points).
    # - + centre adds the (3,) centre to every row.
    # - Result: (70, 3) corner positions in the base frame, metres.
    return centre + offset @ board_to_base.T


def nominal_K(image_size):
    # A rough lens matrix K (3, 3), see calibrate_lens.py for what K means:
    # - fx = fy = 0.54 * image width (pixels); square pixels, so both are equal.
    # - cx, cy = image middle (w / 2, h / 2).
    # - w, h = image_size unpacks the (width, height) tuple into two names.
    w, h = image_size
    return np.array([[NOMINAL_FOCAL * w, 0, w / 2], [0, NOMINAL_FOCAL * w, h / 2], [0, 0, 1.0]])


def lowest_point(kin, q, T_tool_wrist=NOMINAL_T_TOOL_WRIST):
    """Lowest height of the wrist, gripper, tool and wrist camera at URDF angles q."""
    # Poses of three links at angles q (each a 4x4 in the base frame).
    frames = kin.links(q, links=("wrist_link", "gripper_link", TOOL_LINK))
    # The camera pose: T_base_tool @ T_tool_wrist = T_base_camera.
    camera = frames[TOOL_LINK] @ T_tool_wrist
    # The lowest height:
    # - (*frames.values(), camera) builds one tuple: the 3 link poses (unpacked by *) plus the camera.
    # - T[2, 3] = row 2 of column 3 = the z (height) of that frame's origin.
    # - min(... for T in ...) takes the smallest of the four heights (a generator expression, no list built).
    # - Only frame origins are checked, not the whole gripper shape; CLEARANCE_M leaves room for that.
    return min(T[2, 3] for T in (*frames.values(), camera))


def sees_board(T_base_camera, points, image_size, K):
    """True if enough board corners project inside the image, clear of the jaws, at a usable distance."""
    w, h = image_size
    # Board corners in the camera frame:
    # - invert(T_base_camera) = T_camera_base ("the base seen from the camera").
    # - transform_points turns the (70, 3) base-frame corners into (70, 3) camera-frame corners.
    # - Camera frame (OpenCV): x right in the image, y down in the image, z straight out of the lens.
    points = transform_points(invert(T_base_camera), points)
    # z = depth of each corner in front of the camera, shape (70,).
    # - points[:, 2] = column 2 of every row.
    z = points[:, 2]
    # Distance check:
    # - z < 0.12 is a boolean array (70,) of True/False; np.any is True if at least one is True.
    # - Any corner too close (or behind the camera) or too far rejects the pose.
    if np.any(z < VIEW_DISTANCE_M[0]) or np.any(z > VIEW_DISTANCE_M[1]):
        return False
    # Pinhole projection (see calibrate_lens.py), without lens distortion:
    # - pixel u = fx * x / z + cx; pixel v = fy * y / z + cy.
    # - K[0, 0] = fx, K[0, 2] = cx, K[1, 1] = fy, K[1, 2] = cy.
    # - Dividing by w (or h) gives a fraction of the image: 0 = left/top edge, 1 = right/bottom edge.
    # - All 70 corners at once: each line works on (70,) arrays.
    u = (K[0, 0] * points[:, 0] / z + K[0, 2]) / w
    v = (K[1, 1] * points[:, 1] / z + K[1, 2]) / h
    # Inside the image, not too close to its edges:
    # - Each comparison gives a (70,) boolean array.
    # - & is element-wise "and" for numpy arrays (Python's `and` doesn't work on arrays).
    # - The brackets are needed: & binds tighter than > and <.
    inside = (u > IMAGE_MARGIN) & (u < 1 - IMAGE_MARGIN) & (v > IMAGE_MARGIN) & (v < 1 - IMAGE_MARGIN)
    # Inside the jaw region (lower middle of the image), so hidden.
    behind_jaws = (u > JAWS[0]) & (u < JAWS[1]) & (v > JAWS[2])
    # Enough corners usable?
    # - ~ flips a boolean array (True <-> False): ~behind_jaws = not hidden.
    # - np.mean of a boolean array = fraction of True (True counts 1, False 0).
    # - At least 60% of the corners must be visible.
    return np.mean(inside & ~behind_jaws) >= MIN_VISIBLE


def find_candidates(kin, points, image_size, start_roll, T_tool_wrist, K):
    """All grid poses (URDF radians) that see the board from above the table."""
    # The board centre: average of the 70 corners.
    # - .mean(axis=0) averages down the rows: (70, 3) -> (3,).
    centre = points.mean(axis=0)
    # Two empty lists filled side by side: candidates[i] are the angles, cameras[i] that camera pose.
    candidates, cameras = [], []
    # Every grid combination:
    # - *GRID_DEG unpacks the tuple of 4 ranges into 4 separate arguments.
    # - itertools.product(a, b, c, d) yields every (pan, lift, elbow, flex) combination, like 4 nested loops.
    for pan, lift, elbow, flex in itertools.product(*GRID_DEG):
        # np.radians converts the 5 degrees to radians, shape (5,); the roll starts at 0 here.
        q = np.radians([pan, lift, elbow, flex, 0.0])
        # FK for the tool and the upper arm:
        # - upper_arm_link's origin lies on the shoulder-lift axis (the shoulder_lift joint places it).
        frames = kin.links(q, links=(TOOL_LINK, "upper_arm_link"))
        tool, shoulder = frames[TOOL_LINK], frames["upper_arm_link"]
        # Cheap rejection before trying the rolls: the tool must be above the table, pointing
        # downwards, roughly over the board and loading the shoulder (roll barely moves the tool).
        # The four tests, any one rejects:
        # - tool[2, 3] < CLEARANCE_M: the tool point is lower than 6 cm.
        # - tool[2, 2] > -0.3: column 2 of the pose is the tool's z axis (out of the gripper) in the base frame.
        #   - Its z part tool[2, 2] is -1 when the gripper points straight down; above -0.3 = not down enough.
        # - The tool is more than 30 cm (horizontally) from the board centre.
        #   - [:2, 3] = x and y of the position only; np.linalg.norm = length of that 2-D vector.
        # - The tool is less than 8 cm (horizontally) in front of the shoulder-lift axis (MIN_SHOULDER_LEVER_M).
        # - The brackets around the whole condition let it continue on the next line.
        # - continue = skip the rest of this loop pass and go to the next combination.
        if (tool[2, 3] < CLEARANCE_M or tool[2, 2] > -0.3 or np.linalg.norm(tool[:2, 3] - centre[:2]) > 0.3
                or np.linalg.norm(tool[:2, 3] - shoulder[:2, 3]) < MIN_SHOULDER_LEVER_M):
            continue
        # Now try the 5 wrist rolls for this pose:
        for roll in ROLL_STEPS_DEG:
            # The roll is relative to the arm's starting roll, so the camera cable twists at most 90 deg.
            # - q[4] = writes the 5th angle in place (q is reused for every roll).
            q[4] = start_roll + np.radians(roll)
            # Joint limits:
            # - kin.lower, kin.upper (5,) come from the URDF; q < kin.lower compares all 5 angles at once.
            if np.any(q < kin.lower) or np.any(q > kin.upper):
                continue
            # The camera pose for this roll: T_base_tool @ T_tool_wrist = T_base_camera (4, 4).
            camera = kin.tool(q) @ T_tool_wrist
            # Camera tilt from straight down:
            # - Column 2 of the camera pose = its optical axis (z) in the base frame; camera[2, 2] is its z part.
            # - The angle between that axis and straight down (0, 0, -1) has cosine = -camera[2, 2].
            # - np.clip keeps the cosine in [-1, 1] (rounding); np.arccos -> radians; np.degrees -> degrees.
            tilt = np.degrees(np.arccos(np.clip(-camera[2, 2], -1, 1)))
            # Keep the pose if all three hold:
            # - tilted at most 50 deg, sees the board, and wrist / gripper / tool / camera all at least 6 cm up.
            # - `and` stops at the first False, so the slower checks only run when needed.
            if (tilt <= MAX_TILT_DEG and sees_board(camera, points, image_size, K)
                    and lowest_point(kin, q, T_tool_wrist) >= CLEARANCE_M):
                # q.copy(): q is changed again in the next roll, so store a separate copy of its values.
                candidates.append(q.copy())
                cameras.append(camera)
    # np.array of the lists: candidates (M, 5) radians, cameras (M, 4, 4).
    # - With no candidates both come out empty (len 0); plan_views checks for that.
    return np.array(candidates), np.array(cameras)


def select_diverse(cameras, count):
    """Greedy farthest-point choice of `count` camera poses, starting from the most top-down.

    Pose distance mixes position and orientation: 5 cm counts the same as 20 degrees.
    """
    # The idea ("farthest-point sampling"):
    # - Start with one pose; then repeatedly add the pose farthest from everything chosen so far.
    # - "Farthest from everything chosen" = the largest distance to its nearest chosen pose.
    # - This spreads the choice out evenly over all candidate poses.
    # Split the (M, 4, 4) poses:
    # - cameras[:, :3, 3] = for every pose, rows 0-2 of column 3 = positions (M, 3).
    # - cameras[:, :3, :3] = for every pose, the top-left 3x3 = rotations (M, 3, 3).
    positions, rotations = cameras[:, :3, 3], cameras[:, :3, :3]
    # The first pick: the camera looking most straight down.
    # - rotations[:, 2, 2] = each camera axis's z part (M,); -1 = straight down.
    # - np.argmax(-...) = the index of the largest value of the negated array = the most negative z.
    # - int(...) turns the numpy integer into a plain Python int.
    chosen = [int(np.argmax(-rotations[:, 2, 2]))]  # camera axis closest to straight down
    # nearest[n] = distance from pose n to its closest chosen pose so far.
    # - np.full(M, np.inf) = an array of M values, all infinity (nothing chosen yet to be close to).
    nearest = np.full(len(cameras), np.inf)
    # Repeat until `count` poses are chosen, or all candidates are used (min of the two).
    while len(chosen) < min(count, len(cameras)):
        # chosen[-1] = the last element = the most recently chosen pose.
        last = chosen[-1]
        # The turn from the last chosen camera to every camera, R_last^T @ R_n, for all n at once:
        # - np.einsum writes a matrix product with index letters.
        # - "ji" = rotations[last] (3, 3) read with its indices swapped, i.e. transposed.
        # - "njk" = rotations (M, 3, 3); the shared letter j is summed over.
        # - "->nik" = the result (M, 3, 3): for every n, sum over j of R_last[j, i] * R_n[j, k].
        relative = np.einsum("ji,njk->nik", rotations[last], rotations)  # R_last^T @ R_n
        # Distance of every pose to the last chosen one, mixing metres and degrees:
        # - Position part: np.linalg.norm(..., axis=1) = length of each row (M, 3) -> (M,), divided by 5 cm.
        # - Turn part: rotation_angle(relative) = turn angle of each relative rotation (M,) -> degrees / 20.
        # - np.hypot(a, b) = sqrt(a^2 + b^2), element-wise: 5 cm and 20 deg both count as 1.
        distance = np.hypot(np.linalg.norm(positions - positions[last], axis=1) / 0.05,
                            np.degrees(rotation_angle(relative)) / 20.0)
        # Update the nearest-chosen distances:
        # - np.minimum compares two arrays element by element and keeps the smaller value of each pair.
        # - Chosen poses get 0 (distance to themselves), so they are never picked again.
        nearest = np.minimum(nearest, distance)
        # Add the pose farthest from all chosen ones.
        chosen.append(int(np.argmax(nearest)))
    return chosen


def path_is_clear(kin, qa, qb, step_deg=3.0):
    """Check a straight joint-space move never goes lower than its endpoints or the clearance.

    The floor uses the endpoints because the rest pose itself sits close to the table.
    """
    # "Straight joint-space move":
    # - All joints move from qa to qb together, each in proportion: q(s) = qa + s * (qb - qa), s from 0 to 1.
    # - This is how Follower.move_to moves (robot.py), so the check matches the real motion.
    # - lowest_point here uses its default NOMINAL_T_TOOL_WRIST for the camera (only a rough check).
    # The allowed floor:
    # - Normally CLEARANCE_M (6 cm); lower if an endpoint is itself lower (the rest pose is close to the table).
    # - - 0.005 allows 5 mm below that, for rounding.
    floor = min(CLEARANCE_M, lowest_point(kin, qa), lowest_point(kin, qb)) - 0.005
    # How many points to check along the move:
    # - np.abs(qb - qa) = how far each joint moves (5,); np.max = the biggest move; np.degrees -> degrees.
    # - Divided by 3 deg and rounded up (np.ceil), + 1: a check every 3 deg or less, ends included.
    # - int(...) because np.ceil returns a float and np.linspace needs a whole number.
    steps = int(np.ceil(np.degrees(np.max(np.abs(qb - qa))) / step_deg)) + 1
    # Check every inner point:
    # - np.linspace(0, 1, steps) = `steps` evenly spaced values from 0 to 1, ends included.
    # - [1:-1] drops the first and last (the endpoints are fine by construction of `floor`).
    # - all(...) is True if every point is at or above the floor; it stops at the first one below.
    return all(lowest_point(kin, qa + s * (qb - qa)) >= floor for s in np.linspace(0, 1, steps)[1:-1])


def order_views(kin, start, views):
    """Visit order: always the nearest remaining view (in joint space) with a clear path."""
    # list(views) copies the list, so popping from it doesn't change the caller's list.
    remaining = list(views)
    # ordered = the tour so far; current = where the arm is (it starts at `start`, the rest pose).
    ordered, current = [], start
    # `while remaining` loops as long as the list is not empty.
    while remaining:
        # Sort the remaining views by how far they are from the current pose:
        # - Distance = the biggest single joint change, np.max(np.abs(q - current)).
        # - That joint takes the longest, so it sets how long the move takes.
        # - lambda q: ... is a small unnamed function; sort calls it on each element to get its sort key.
        # - .sort sorts the list in place (no new list), smallest key first.
        remaining.sort(key=lambda q: np.max(np.abs(q - current)))
        # The first (= nearest) view with a clear path from the current pose:
        # - (i for i, q in enumerate(remaining) if ...) yields the indices that pass, one at a time.
        # - enumerate gives (index, element) pairs.
        # - next(generator, None) takes the first one, or None if there is none.
        index = next((i for i, q in enumerate(remaining) if path_is_clear(kin, current, q)), None)
        # No reachable view left: stop; the unreachable ones are left out of the tour.
        if index is None:
            break
        # .pop(index) removes that view from `remaining` and returns it; it becomes the current pose.
        current = remaining.pop(index)
        ordered.append(current)
    # Make sure the arm can go home at the end:
    # - ordered[-1] = the last view; while its path back to `start` is not clear, drop it.
    # - `ordered and ...` stops the loop if the list becomes empty.
    while ordered and not path_is_clear(kin, ordered[-1], start):
        ordered.pop()  # the last view must have a clear way back to rest
    return ordered


def plan_views(kin, board, placement_mm, image_size, start, T_tool_wrist=None, K=None, count=40):
    """Ordered list of URDF joint vectors (radians) to visit, starting from `start`.

    T_tool_wrist and K are the wrist camera mount and intrinsics used for aiming (nominal if None).
    """
    # Inputs:
    # - kin: robot.Kinematics; board: board.Board; placement_mm: config.json "board_placement_mm".
    # - image_size: (w, h) of the wrist camera, taken from a real frame (a 90/270 deg rotation swaps them).
    # - start: the rest pose in URDF radians (5,); start[4] is its wrist roll.
    # - calibrate_robot.capture passes T_tool_wrist and K as **aim (a dict unpacked into keyword arguments).
    #   - First run: aim = {}, so both stay None here.
    # Fill in the nominal values when none were given:
    # - `A if condition else B` is a one-line if/else that gives a value.
    T_tool_wrist = NOMINAL_T_TOOL_WRIST if T_tool_wrist is None else T_tool_wrist
    K = nominal_K(image_size) if K is None else K
    # 1. Where the board corners should be (70, 3).
    points = board_points(kin, board, placement_mm)
    # 2. All grid poses that see the board safely.
    candidates, cameras = find_candidates(kin, points, image_size, start[4], T_tool_wrist, K)
    # None at all (board placed out of reach, or a wrong placement_mm): an empty plan.
    # - calibrate_robot then stops with "Only 0 reachable viewpoints".
    if len(candidates) == 0:
        return []
    # 3. The `count` most different camera poses (indices into candidates).
    chosen = select_diverse(cameras, count)
    # 4. A tour through them; [candidates[i] for i in chosen] is a list comprehension picking those rows.
    # - The tour may be shorter than `count` if some views can't be reached safely.
    return order_views(kin, start, [candidates[i] for i in chosen])
