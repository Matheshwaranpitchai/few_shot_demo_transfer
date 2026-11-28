"""Object height from two Wrist Camera views (DESIGN: Teaching step 5). Ported from ordt2's record.py, whose heights
were measured right on real scans (docs/QA.md there: tub 4.8 / ring 1.0 cm, true 4.8 / 1.0).

stereo_height(view_a, view_b, lens, plane, obj) -> (height m or None, info dict)
  view_a, view_b: {"image", "T" (T_base_wrist)}; view_a also "area": where the object can show in it (uint8 0/255)
  obj: {"mask": its External Camera mask (uint8 0/255), "floor": its outline cast on the table (N, 2),
        "external": (K, dist, size), "T_base_external"}
  1. The camera's move between the views: the joint readings are ~1 deg out, which moves a height by centimetres,
     so it is corrected from still-scene SIFT matches (the jaws left out: they move with the camera).
  2. Plane sweep: for every height in 2 mm steps, view b warped onto view a through that level; each pixel gets the
     level where the two line up best (local normalised cross-correlation).
  3. The table: matched pixels 1.5-6 cm outside the object's column, fitted as a tilted plane (the wrist sees the
     table up to ~2 cm off the calibrated plane).
  4. The object: matched pixels whose point and its foot both fall in the External Camera's mask; their heights above
     the table under them; the top is the highest well-supported histogram peak (walls spread, the top piles up).
area(obj outline, to_table, lens, T_base_wrist) -> uint8 mask   where the object can show, whatever its height
overlay(image, info, lens, top_m) -> image   view 1 with the measured pixels coloured by height
jaw_area((width, height)) -> bool mask                          where the gripper's jaws can show
"""

import cv2
import numpy as np

from demo_transfer.detect import camera_projector, project
from demo_transfer.geometry import invert

SCALE = 0.5  # the sweep runs on half-size pictures
HEIGHT_STEP_M = 0.002
LOWEST_M = -0.03  # the sweep starts this far below the calibrated table: the wrist sees the table up to ~2 cm off
TOP_GAP_M = 0.03  # the sweep stops this far below the camera
NCC_WINDOW = 9  # px at SCALE
MIN_NCC = 0.7  # a pixel counts only if its best match is at least this good
MIN_TEXTURE = 4.0  # grey-level variance below which a patch can't be matched
CROP_AROUND_PX = 80  # the sweep covers the object's area and this much around it (px at SCALE), for the table
MARGIN_M = 0.01  # kept points lie within this of the object's column...
MARGIN_SHARE = 0.2  # ...or this share of its narrowest width, if less
TABLE_BAND_M = (0.015, 0.06)  # table pixels are this far outside the object's column
MIN_TABLE_PIXELS = 200  # fewer: the calibrated plane is the table
TABLE_NEAR_M = 0.025  # the table fit starts from points within this of the calibrated plane
TOP_MIN_M = 0.003  # the top is looked for among points at least this high
PEAK_SMOOTH_M = 0.004
PEAK_SUPPORT = 0.25  # the top is the highest peak with at least this share of the largest peak
MIN_PIXELS, MIN_PIXELS_SHARE, MIN_PIXELS_FLOOR = 200, 0.25, 50  # kept pixels needed, or this share of a small object
SIFT_SETTINGS = dict(nfeatures=8000, contrastThreshold=0.02)
TRANSLATION_PRIOR_M = 0.002  # the joint readings' camera move is trusted to this, its rotation not at all
MAX_CORRECTION_DEG = 3.0  # a larger correction means the matches were bad: joint readings are used
EPIPOLAR_INLIER_PX = 1.5
JAWS = (0.15, 0.85, 0.65)  # where the jaws can show: columns from, to, rows from (shares; jaws at the bottom)
AREA_HEIGHTS_M = np.arange(0.0, 0.11, 0.02)  # the object can show where its outline would be at these heights


def jaw_area(size):
    width, height = size
    area = np.zeros((height, width), bool)
    area[round(JAWS[2] * height):, round(JAWS[0] * width):round(JAWS[1] * width)] = True
    return area


def area(outline, to_table, lens, T_base_wrist):
    """Where in a wrist picture the object can show, whatever its height: its outline cast at several heights and
    on the table, projected into the picture, filled."""
    mask = np.zeros((lens[2][1], lens[2][0]), np.uint8)
    floor = to_table(outline)
    for height in AREA_HEIGHTS_M:
        pixels = project(np.vstack([to_table(outline, height), floor]), lens, T_base_wrist)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pixels).astype(np.int32)), 255)
    return mask


def relative_pose(grey_a, grey_b, T_a, T_b, lens, usable):
    """The camera's move from view a to view b (R, t), corrected from still-scene matches, and how it went."""
    K, dist = lens[:2]
    T = invert(T_b) @ T_a
    R0, t0 = T[:3, :3], T[:3, 3]
    sift = cv2.SIFT_create(**SIFT_SETTINGS)
    keys_a, found_a = sift.detectAndCompute(grey_a, usable)
    keys_b, found_b = sift.detectAndCompute(grey_b, usable)
    info = {"used": "joints", "matches": 0}
    if found_a is None or found_b is None or len(keys_a) < 20 or len(keys_b) < 20:
        return R0, t0, info
    pairs = [p for p in cv2.BFMatcher(cv2.NORM_L2).knnMatch(found_a, found_b, k=2)
             if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    info["matches"] = len(pairs)
    if len(pairs) < 30:
        return R0, t0, info

    def straight(points):
        return cv2.undistortPoints(np.float32(points).reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)

    a = straight([keys_a[p[0].queryIdx].pt for p in pairs])
    b = straight([keys_b[p[0].trainIdx].pt for p in pairs])
    K_inv = np.linalg.inv(K)

    def line_distance(R, t):
        """How far (px) each point in b is from the epipolar line its point in a puts it on."""
        skew = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        F = K_inv.T @ skew @ R @ K_inv
        lines = np.c_[a, np.ones(len(a))] @ F.T
        return np.sum(lines * np.c_[b, np.ones(len(b))], axis=1) / np.hypot(lines[:, 0], lines[:, 1])

    def pose(x):
        return cv2.Rodrigues(x[:3])[0] @ R0, t0 + x[3:]

    x = np.zeros(6)  # rotation (3), translation (3)
    prior = np.c_[np.zeros((3, 3)), np.eye(3) / TRANSLATION_PRIOR_M]  # the translation stays near the joints'
    for _ in range(20):
        r = line_distance(*pose(x))
        sigma = max(1.0, 1.4826 * np.median(np.abs(r)))
        keep = (np.abs(r) < 3 * sigma).astype(float)  # far-off matches don't count
        J = np.stack([(line_distance(*pose(x + step)) - r) / 1e-6 for step in np.eye(6) * 1e-6], axis=1)
        step = np.linalg.lstsq(np.vstack([J * keep[:, None], prior]), np.r_[r * keep, x[3:] / TRANSLATION_PRIOR_M],
                               rcond=None)[0]
        x -= step
        if np.abs(step).max() < 1e-7:
            break
    R, t = pose(x)
    distance = float(np.median(np.abs(line_distance(R, t))))
    info.update(lines_px=round(distance, 2), rotation_deg=round(float(np.degrees(np.linalg.norm(x[:3]))), 2))
    if info["rotation_deg"] > MAX_CORRECTION_DEG or distance > EPIPOLAR_INLIER_PX:
        return R0, t0, info
    info["used"] = "corrected"
    return R, t, info


def sweep(grey_a, grey_b, T_a, R, t, lens, plane, heights, crop):
    """For the pixels of `crop` (x0, y0, x1, y1 in undistorted view a at SCALE): the index of the height at which the
    views line up best there, and how well (NCC)."""
    x0, y0, x1, y1 = crop
    K, dist = lens[:2]
    small = K.copy()
    small[:2] *= SCALE
    a, b = (cv2.resize(cv2.undistort(g, K, dist), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
            .astype(np.float32) for g in (grey_a, grey_b))
    a = a[y0:y1, x0:x1]
    size = (x1 - x0, y1 - y0)
    normal, d = np.asarray(plane[:3]), plane[3]
    normal_in_a = T_a[:3, :3].T @ normal
    small_inv = np.linalg.inv(small)
    corner = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])  # crop pixels -> picture pixels

    def box(v):
        return cv2.boxFilter(v, -1, (NCC_WINDOW, NCC_WINDOW))

    mean_a, variance_a = box(a), box(a * a) - box(a) ** 2
    best = np.zeros(a.shape, np.int32)
    score = np.full(a.shape, -1.0, np.float32)
    for index, height in enumerate(heights):
        # Through the level `height`, a pixel of view a lands on one pixel of view b (a homography).
        H = small @ (R + np.outer(t, normal_in_a) / (height - d - normal @ T_a[:3, 3])) @ small_inv @ corner
        warped = cv2.warpPerspective(b, H, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        valid = cv2.warpPerspective(np.ones_like(b), H, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        mean_b = box(warped)
        variance_b = box(warped * warped) - mean_b ** 2
        match = (box(a * warped) - mean_a * mean_b) / np.sqrt(np.maximum(variance_a * variance_b, 1e-6))
        match[(variance_a < MIN_TEXTURE) | (variance_b < MIN_TEXTURE) | ~valid] = -1.0
        better = match > score
        best[better], score[better] = index, match[better]
    return best, score


def fit_table(xy, h):
    """The table as the sweep sees it: (a, b, c) of h = a x + b y + c fitted to points (x, y, h); or None."""
    A = np.c_[xy, np.ones(len(h))]
    inliers = np.abs(h) < TABLE_NEAR_M  # start near the calibrated table, so a neighbouring object doesn't pull it up
    coefficients = None
    for _ in range(10):
        if inliers.sum() < MIN_TABLE_PIXELS:
            return None
        coefficients = np.linalg.lstsq(A[inliers], h[inliers], rcond=None)[0]
        residual = h - A @ coefficients
        sigma = max(HEIGHT_STEP_M, 1.4826 * np.median(np.abs(residual[inliers])))
        updated = np.abs(residual) < 3 * sigma
        if np.array_equal(updated, inliers):
            break
        inliers = updated
    return coefficients


def highest_peak(values):
    """The highest well-supported peak of a list of heights (m), or None."""
    bins = np.arange(values.min() - 0.01, values.max() + 0.01 + HEIGHT_STEP_M, HEIGHT_STEP_M)
    counts = np.histogram(values, bins)[0].astype(float)
    kernel = cv2.getGaussianKernel(int(6 * PEAK_SMOOTH_M / HEIGHT_STEP_M) | 1, PEAK_SMOOTH_M / HEIGHT_STEP_M).ravel()
    smooth = np.convolve(counts, kernel, mode="same")
    peaks = np.array([i for i in range(1, len(smooth) - 1)
                      if smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]], int)
    if not len(peaks):
        return None
    good = peaks[smooth[peaks] >= PEAK_SUPPORT * smooth[peaks].max()]
    return float((bins[good[-1]] + bins[good[-1] + 1]) / 2)


def stereo_height(view_a, view_b, lens, plane, obj):
    K, dist, size = lens
    grey_a, grey_b = (cv2.cvtColor(v["image"], cv2.COLOR_BGR2GRAY) for v in (view_a, view_b))
    T_a = view_a["T"]
    jaws = jaw_area(size)
    R, t, info = relative_pose(grey_a, grey_b, T_a, view_b["T"], lens, np.where(jaws, 0, 255).astype(np.uint8))
    normal, d = np.asarray(plane[:3]), plane[3]
    heights = np.arange(LOWEST_M, normal @ T_a[:3, 3] + d - TOP_GAP_M, HEIGHT_STEP_M)

    def shrink(m):
        return cv2.resize(cv2.undistort(m.astype(np.uint8), K, dist), None, fx=SCALE, fy=SCALE,
                          interpolation=cv2.INTER_NEAREST) > 0

    mask = shrink(view_a["area"])
    if not mask.any():
        info["problem"] = "the object is not in the picture"
        return None, info
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    rows_all, columns_all = mask.shape
    crop = (max(0, x - CROP_AROUND_PX), max(0, y - CROP_AROUND_PX),
            min(columns_all, x + w + CROP_AROUND_PX), min(rows_all, y + h + CROP_AROUND_PX))
    best, score = sweep(grey_a, grey_b, T_a, R, t, lens, plane, heights, crop)
    x0, y0, x1, y1 = crop
    mask, jaws = mask[y0:y1, x0:x1], shrink(jaws)[y0:y1, x0:x1]
    rows, columns = np.nonzero(score > MIN_NCC)
    if not len(rows):
        info["problem"] = "no matched pixels"
        return None, info

    # Each matched pixel as a point: its ray in view a at the level it matched at (undistorted, at SCALE).
    small_lens = (np.diag([SCALE, SCALE, 1.0]) @ K, np.zeros(5), size)
    level = heights[best[rows, columns]]
    points = camera_projector(small_lens, T_a, plane)(np.c_[columns + x0, rows + y0], level)
    foot = points - level[:, None] * normal

    # How far each point (and its foot on the table) is from the object's column, in the External Camera's mask.
    away_px = cv2.distanceTransform(255 - obj["mask"], cv2.DIST_L2, 3)
    floor = np.asarray(obj["floor"], np.float32)
    px_per_m = np.sqrt(cv2.countNonZero(obj["mask"]) / max(cv2.contourArea(floor.reshape(-1, 1, 2)), 1e-9))
    away = []
    for part in (points, foot):
        pixels = np.round(project(part, obj["external"], obj["T_base_external"])).astype(int)
        inside = ((pixels[:, 0] >= 0) & (pixels[:, 0] < away_px.shape[1]) & (pixels[:, 1] >= 0)
                  & (pixels[:, 1] < away_px.shape[0]))
        distance = np.full(len(part), np.inf)
        distance[inside] = away_px[pixels[inside, 1], pixels[inside, 0]] / px_per_m
        away.append(distance)
    outside = np.maximum(*away)

    # The table: matched pixels in a band around the column, not on the jaws.
    band = (outside >= TABLE_BAND_M[0]) & (outside <= TABLE_BAND_M[1]) & ~jaws[rows, columns]
    table = fit_table(points[band, :2], level[band]) if band.any() else None
    info["table"] = "calibrated" if table is None else "fitted"
    table = np.zeros(3) if table is None else table

    # The object: matched pixels near its area, over its column, measured from the table under them.
    margin = min(MARGIN_M, MARGIN_SHARE * float(np.ptp(floor, axis=0).min()))
    near = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    over = near[rows, columns] & (outside <= margin)
    above = level[over] - np.c_[points[over, :2], np.ones(over.sum())] @ table
    lifted = above[above >= TOP_MIN_M]
    needed = max(MIN_PIXELS_FLOOR, min(MIN_PIXELS, int(MIN_PIXELS_SHARE * over.sum())))
    info.update(kept=int(over.sum()), lifted=int(len(lifted)), needed=needed)
    if len(lifted) < needed:
        info["problem"] = f"too few matched pixels above the table ({len(lifted)}, {needed} needed)"
        return None, info
    # for overlay(): the pixels the height is measured from (undistorted, at SCALE) and their height above the table
    info["map"] = (columns[over] + x0, rows[over] + y0, above)
    top = highest_peak(lifted)
    if top is None:
        info["problem"] = "no clear top"
        return None, info
    return max(0.0, top), info


def overlay(image, info, lens, top_m=None):
    """View 1 (undistorted, half size) with the pixels the height was measured from coloured by their height above
    the measured table: blue = table, red = the top (or above)."""
    K, dist, _ = lens
    shown = cv2.resize(cv2.undistort(image, K, dist), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    if "map" not in info:
        return shown
    x, y, above = info["map"]
    top_m = max(0.01, 1.1 * (top_m or (above.max() if len(above) else 0.01)))
    colours = cv2.applyColorMap(np.clip(above / top_m * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)
    shown[y, x] = colours[:, 0]
    return shown
