"""ChArUco board: detection, board pose and lens calibration (all OpenCV)."""

# ---------------------------------------------------------------------------------------------
# FUNCTIONS IN THIS FILE
# Board(settings)  (class; settings = config "board")
#   - Builds the marker dictionary, the board layout, the detector and corner_points (70, 3) m.
#   - Made by: calibrate_lens.run, calibrate_robot.
# Board.detect(image) -> corners (N, 2) px, ids (N,)   or (None, None) below 15 corners
#   - Finds the chessboard corners and which corner each one is.
#   - Called by: calibrate_lens.run (every frame), calibrate_robot (live + saved views).
# Board.pose(corners, ids, K, dist) -> T_camera_board (4, 4), rms px
#   - Where the board is as seen from the camera: solvePnP IPPE, then LM refine.
#   - Called by: calibrate_lens.view_targets (tilt, with a guessed K), calibrate_robot (every
#     view of the hand-eye calibration). Calls: geometry.from_rvec.
# Board.calibrate_lens(views, image_size) -> K (3, 3), dist (5,), rms px
#   - Fits the lens from many (corners, ids) views (cv2.calibrateCamera).
#   - Called by: calibrate_lens.run (external camera), calibrate_robot (wrist camera).
# lens_to_json(K, dist, rms, image_size, views, rotation) -> dict
#   - Lens result -> JSON-ready dict for calibration/<camera>_lens.json.
#   - Called by: calibrate_lens.run, calibrate_robot. Saved with config.save_json.
# lens_from_json(data) -> K, dist, (width, height)
#   - Reads that dict back into numpy arrays.
#   - Called by: calibrate_robot, record, segment, replay (every command that uses a camera).
# ---------------------------------------------------------------------------------------------

# What this file holds: everything about the printed calibration board.
# - A ChArUco board is a chessboard whose white squares each hold a small ArUco marker (a black/white
#   square pattern that encodes a number, like a tiny QR code). The chessboard gives very precise
#   corner points; the markers tell WHICH corner is which, so the board can be found even when only
#   part of it is visible or it is turned.
# - Our board (config.json "board"): 11 x 8 squares of 22 mm, markers 16 mm, 3 mm thick.
#   "Inner corners" are where four squares meet: (11 - 1) x (8 - 1) = 70 of them, each with an id
#   0..69, counted row by row.
# Used for: lens calibration (calibrate_lens.py, and the wrist lens in calibrate_robot.py) and for
# finding where the cameras and the robot are relative to the board (calibrate_robot.py).
#
# Words used below:
# - K, the "camera matrix" (3x3): the lens model without distortion,
#       K = | fx  0 cx |   fx, fy: focal length in pixels (how much the lens magnifies)
#           |  0 fy cy |   cx, cy: the pixel the lens centre looks through (near the image middle)
#           |  0  0  1 |
# - dist, "distortion coefficients" (5 numbers k1, k2, p1, p2, k3): how the real lens bends straight
#   lines (barrel/pincushion) compared with the ideal K model.
# - "reprojection error": take the known 3-D board corners, draw them into the image with a pose and
#   K/dist, and measure how many pixels they land from where they were really seen. Small = good fit.

import cv2  # OpenCV: the computer-vision library (image conversion, marker detection, calibration)
import numpy as np

from demo_transfer.geometry import from_rvec

MIN_CORNERS = 15  # fewer than this gives unreliable poses and calibration views


class Board:
    # `settings` is the "board" dict from config.json, e.g. settings["square_mm"] = 22.0.
    def __init__(self, settings):
        # The marker "dictionary" is a fixed list of marker patterns that OpenCV ships with.
        # "DICT_5X5_100": take the first 100 patterns (ids 0-99) of OpenCV's 5x5 list; each marker is
        # a 5x5 grid of black/white cells inside a black border. The patterns are chosen to look very
        # different from each other and from their own turned versions, so a read pattern tells the
        # marker's id and which way it is turned, and up to 3 misread cells get corrected.
        # The 100 says how many patterns we take from OpenCV, not anything about the board: the board
        # (CharucoBoard below) uses as many as it has white squares, here 44 (ids 0-43); seen ids
        # that are not on the board are ignored. The smaller lists are the start of the bigger ones,
        # so 5X5_50 would find exactly the same markers here (checked); a different grid size (4X4,
        # 6X6) has other patterns and would find nothing. It must match the printed board.
        # getattr(cv2.aruco, "DICT_5X5_100") looks up the attribute with that name in the cv2.aruco
        # module, the same as writing cv2.aruco.DICT_5X5_100 (an integer code). getattr is needed
        # because the name arrives as a string from the config file.
        # getPredefinedDictionary(code) then returns the dictionary object for that code.
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, settings["dictionary"]))
        # OpenCV works in whatever unit we give it; we use metres everywhere, so mm / 1000.
        # `/ 1000.0` (with .0) always gives a float.
        square = settings["square_mm"] / 1000.0
        # A tuple (11, 8) = (squares across, squares down) = (number of columns, number of rows).
        # OpenCV writes sizes as (x, y) = (width, height), like a point; numpy writes shapes as
        # (rows, columns) the other way round (the same grid as an array would be shape (8, 11),
        # and an image's .shape is (height, width)). Keep the two apart.
        size = (settings["squares_x"], settings["squares_y"])
        # CharucoBoard(size, square length, marker length, dictionary): the board's layout in OpenCV.
        # It puts the dictionary's markers into the white squares in order, row by row (ids 0-43;
        # black squares hold none). So: pattern seen -> id (dictionary) -> which square (board) ->
        # which chessboard corners lie around it.
        self.board = cv2.aruco.CharucoBoard(size, square, settings["marker_mm"] / 1000.0, dictionary)
        # The detector object that finds this particular board in images (used in detect below).
        self.detector = cv2.aruco.CharucoDetector(self.board)
        # size[0] is the first item of the tuple (11), size[1] the second (8): (11-1)*(8-1) = 70.
        self.corner_count = (size[0] - 1) * (size[1] - 1)
        self.width_m = size[0] * square  # along the board's x axis
        self.height_m = size[1] * square  # along the board's y axis
        self.thickness_m = settings["thickness_mm"] / 1000.0
        # Inner corner positions on the board, indexed by corner id; z = 0 is the printed surface.
        # getChessboardCorners() returns a (70, 3) array: row i = (x, y, z) in metres of corner id i,
        # in the board's own frame (origin at the board's outer corner, x along the 11 squares, y along
        # the 8, z = 0 on the paper). x grows first: id 0 = (0.022, 0.022, 0), id 1 = (0.044, 0.022, 0),
        # id 9 = (0.220, 0.022, 0) ends the first row, id 10 = (0.022, 0.044, 0) starts the next, so
        # id = row * 10 + column. This frame is fixed by the board definition; pose() below only
        # finds where it sits as seen from the camera.
        # .astype(np.float64) makes a copy as 64-bit floats (OpenCV gives 32-bit float32).
        self.corner_points = self.board.getChessboardCorners().astype(np.float64)

    def detect(self, image):
        """Return (corners (N, 2), ids (N,)), or (None, None) if too few corners are visible."""
        # A colour image is a (height, width, 3) array (3 = blue, green, red: OpenCV's order);
        # a grey image is (height, width). image.ndim = number of axes (3 or 2).
        # `A if condition else B` is a one-line if: convert colour to grey, or use it as it is.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        # detectBoard returns 4 things: the found inner corners (N, 1, 2) in pixels (sub-pixel
        # precise), their ids (N, 1), and the raw marker corners/ids (not needed: `_` = ignore).
        # N = how many inner corners were found (0..70). If none, ids is None.
        corners, ids, _, _ = self.detector.detectBoard(gray)
        # `or` stops early: if ids is None, len(ids) is never evaluated (it would fail on None).
        if ids is None or len(ids) < MIN_CORNERS:
            return None, None
        # reshape(-1, 2): same numbers, new shape; -1 = "work out this size yourself", so
        # (N, 1, 2) -> (N, 2): one (x, y) pixel row per corner.
        # ids.ravel(): flatten to 1-D, (N, 1) -> (N,): just the list of ids.
        return corners.reshape(-1, 2), ids.ravel()

    def pose(self, corners, ids, K, dist):
        """Board pose in the camera frame (T_camera_board) and reprojection RMS in pixels."""
        # "Fancy indexing": indexing an array with an array of ids picks those rows, in that order.
        # corner_points is (70, 3), ids is (N,) -> object_points is (N, 3): the 3-D board position of
        # each corner we saw, lined up with `corners` (N, 2), its pixel position.
        object_points = self.corner_points[ids]
        # solvePnP ("Perspective-n-Point"): given 3-D points (on the board) and where they appear in
        # the image (pixels), plus the lens (K, dist), find the board's pose in the camera frame.
        # Returns ok (True/False), rvec (3, 1) = the rotation as a rotation vector (see
        # geometry.from_rvec), tvec (3, 1) = the board origin's position in metres from the camera.
        # What it knows: the real board layout in metres (object_points, from the board definition,
        # not a picture of it) and where each of those corners was seen (corners, from detect). The
        # real sizes are what make distance measurable: 22 mm squares that look small are far away.
        # SOLVEPNP_IPPE, a method made for flat targets (all points have z = 0), in plain words:
        #   1. A flat board seen by a camera always looks like a stretched, squashed, tilted copy of
        #      itself. One "stretch recipe" (a homography) describes that; it is chosen as the one
        #      that moves the real corner layout onto all the seen corners as closely as possible,
        #      in a single step with no guess needed. All N corners are used, not just 4.
        #   2. Take the lens (K) out of the recipe; what is left says how the board is turned and
        #      where it is: the board's two directions (along the 11 and the 8 squares) can be read
        #      out directly, how small the squares look gives the distance, and the third direction
        #      (straight out of the board) is the one at right angles to both. Noise makes this
        #      slightly off, so it is tidied into a proper rotation.
        # The catch: "as closely as possible" in step 1 is measured in a convenient made-up unit
        # (the "algebraic error"), not in pixels, and it counts some corners more than others. So
        # the result is good but not the best fit in pixels.
        ok, rvec, tvec = cv2.solvePnP(object_points, corners, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            # np.inf = infinity: an error larger than any threshold, so callers reject this view.
            return None, np.inf
        # Refine with Levenberg-Marquardt (LM): starting from IPPE's pose, it nudges the pose a
        # little at a time; after each nudge it draws the real corners into the image with the new
        # pose and measures how far they land from the seen corners (the reprojection error, in
        # pixels). It keeps nudges that lower the total, takes bolder steps while that works and
        # more careful ones when it doesn't, and stops when it can't get closer. The reference is
        # always the seen corners, never IPPE's pose (which is only the start; LM needs a start
        # near the answer because it only finds the nearest best fit). Individual corners may land
        # slightly worse; the total gets better.
        # Measured on the 28 calibration/external_lens_images views: RMS 0.335 -> 0.292 px on average;
        # the pose moved 1.1 mm / 0.44 deg on average but up to 7 mm / 2.5 deg on one view (a flat
        # board seen far away or at an angle pins down its distance and tilt only weakly, so a small
        # pixel gain can move the pose a lot). Costs about a millisecond, so it is always done.
        rvec, tvec = cv2.solvePnPRefineLM(object_points, corners, K, dist, rvec, tvec)
        # Draw the 3-D corners into the image with the found pose: projected is (N, 1, 2) pixels
        # (the second return value, a Jacobian of derivatives, is not needed).
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, dist)
        # RMS ("root mean square") reprojection error, read inside out:
        #   projected.reshape(-1, 2) - corners   (N, 2): per corner, the (dx, dy) pixel miss
        #   ** 2                                 square each number (element by element)
        #   np.sum(..., axis=1)                  add along axis 1 (across each row): dx^2 + dy^2,
        #                                        (N, 2) -> (N,) = squared distance per corner
        #   np.mean(...)                         average over all corners -> one number
        #   np.sqrt(...)                         square root -> back in pixels
        #   float(...)                           numpy number -> plain Python float
        rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - corners) ** 2, axis=1))))
        # from_rvec turns (rvec, tvec) into our 4x4 transform T_camera_board.
        return from_rvec(rvec, tvec), rms

    def calibrate_lens(self, views, image_size):
        """Fit intrinsics from a list of (corners, ids) views. Returns (K, dist, rms_px)."""
        # `views` is a list of (corners, ids) pairs, one per photo of the board, as detect returns.
        # A "list comprehension" [expr for item in list] builds a new list in one line.
        # `for _, ids in views` unpacks each pair: `_` takes the corners (ignored), ids the ids.
        # Result: per view, the (N, 3) 3-D board points of its corners. N differs between views.
        # .astype(np.float32): calibrateCamera insists on 32-bit floats.
        object_points = [self.corner_points[ids].astype(np.float32) for _, ids in views]
        # Per view, the matching (N, 2) pixel positions.
        image_points = [corners.astype(np.float32) for corners, _ in views]
        # calibrateCamera finds the K and dist that best explain all views at once (it also finds
        # each view's board pose, the last two return values, ignored here). image_size = (width,
        # height) in pixels. The two None = "no starting guess for K and dist, start from scratch".
        # rms = the overall reprojection error in pixels; dist comes back as (1, 5).
        rms, K, dist, _, _ = cv2.calibrateCamera(object_points, image_points, image_size, None, None)
        # dist.ravel(): (1, 5) -> (5,).
        return K, dist.ravel(), float(rms)


# The two functions below are outside the class (no `self`): plain helpers to save/load a lens
# calibration as JSON (calibration/<camera>_lens.json). JSON only knows numbers, strings, lists and dicts,
# not numpy arrays, so the arrays are converted on the way out and back in.
def lens_to_json(K, dist, rms, image_size, views, rotation):
    """`rotation`: degrees the camera image was turned when calibrated (see config.check_rotation)."""
    # A camera can be mounted turned (0/90/180/270 deg), and its images are turned upright before
    # use. The lens fit only fits images turned the same way, so the rotation is saved with it.
    # `views` here is just the number of photos used (an int), kept for information.
    return {  # a dict literal {"key": value, ...}
        "width": image_size[0],
        "height": image_size[1],
        "rotation": rotation,
        "K": K.tolist(),  # numpy (3, 3) array -> nested Python list [[..], [..], [..]]
        # map(float, dist) applies float() to each of the 5 numbers (numpy float64 -> Python float,
        # which JSON accepts); list(...) collects the results into a list.
        "dist": list(map(float, dist)),
        "rms_px": rms,
        "views": views,
    }


def lens_from_json(data):
    """Return (K, dist, (width, height)) from a saved lens calibration."""
    # `data` is the dict read back from the JSON file. np.array(list) turns the lists back into
    # arrays: K (3, 3), dist (5,). The last item is a tuple (width, height).
    return np.array(data["K"]), np.array(data["dist"]), (data["width"], data["height"])
