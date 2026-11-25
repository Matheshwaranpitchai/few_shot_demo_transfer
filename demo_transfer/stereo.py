"""Object height from Wrist Camera view pairs (DESIGN: Teaching step 5).

triangulate(image_a, image_b, T_base_a, T_base_b, K, dist) -> matched features as 3-D points (N, 3), base frame.
object_height(points, footprint, plane) -> height of the object's top above the table (m), or None.
"""

import cv2
import numpy as np

from demo_transfer.geometry import invert

FEATURES = 3000
RATIO = 0.75  # Lowe's ratio test: keep a match only if clearly better than the second best
MAX_REPROJECTION_PX = 2.0
MIN_HEIGHT_M = 0.005  # points this close to the table are table texture, not the object
TOP_PERCENTILE = 75  # the top surface: above the side points, below most of the match noise
MIN_POINTS = 5


def triangulate(image_a, image_b, T_base_a, T_base_b, K, dist):
    orb = cv2.ORB_create(FEATURES)
    keys_a, desc_a = orb.detectAndCompute(cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY), None)
    keys_b, desc_b = orb.detectAndCompute(cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY), None)
    if desc_a is None or desc_b is None:
        return np.empty((0, 3))
    # knnMatch can return fewer than 2 neighbours for a feature
    good = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2)
            if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
    if not good:
        return np.empty((0, 3))
    rays = [cv2.undistortPoints(np.float64([keys[i].pt for i in idx]).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
            for keys, idx in ((keys_a, [m.queryIdx for m in good]), (keys_b, [m.trainIdx for m in good]))]
    P = [invert(T_base_a)[:3], invert(T_base_b)[:3]]  # base -> camera, normalised image coordinates
    X = cv2.triangulatePoints(P[0], P[1], rays[0].T, rays[1].T)
    X = (X[:3] / X[3]).T
    keep = np.ones(len(X), bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for proj, ray in zip(P, rays, strict=True):
            c = X @ proj[:, :3].T + proj[:, 3]
            error_px = np.linalg.norm(c[:, :2] / c[:, 2:] - ray, axis=1) * K[0, 0]
            keep &= (c[:, 2] > 0) & (error_px < MAX_REPROJECTION_PX)
    return X[keep]


def object_height(points, footprint, plane):
    """footprint: the object's outline on the table as base-frame xy (M, 2); plane: [nx, ny, nz, d], n up."""
    heights = points @ np.asarray(plane[:3]) + plane[3]
    outline = np.asarray(footprint, np.float32).reshape(-1, 1, 2)
    inside = np.array([cv2.pointPolygonTest(outline, (float(x), float(y)), False) >= 0 for x, y in points[:, :2]],
                      bool)
    heights = heights[inside & (heights > MIN_HEIGHT_M)] if len(points) else heights
    return float(np.percentile(heights, TOP_PERCENTILE)) if len(heights) >= MIN_POINTS else None
