"""Find objects by comparing an External Camera image with the Empty Scene (DESIGN: Teaching step 3).

detect_objects(empty, scene, to_table) -> [{"contour", "centroid", "area"}], largest first.
table_projector(lens, extrinsics) / camera_projector(lens, T_base_camera, plane)
  -> to_table(pixels (N, 2), height=0) -> points (N, 3) on the table plane raised
  by `height` m, base frame, metres.
"""

import cv2
import numpy as np

BLUR = 5  # px: removes single-pixel camera noise
DARKENING_WEIGHT = 0.3  # a shadow only darkens the table, so darkening counts less than brightening or colour
THRESHOLD = 14  # weighted LAB difference; camera noise between two still frames is about 5
MORPH = 5  # px: open removes specks, close fills small holes
MIN_AREA_PX = 100
MAX_REACH_M = 0.45  # regions farther than this from the base are out of reach (e.g. a moved cable)


def difference(empty, scene):
    """Per-pixel weighted LAB difference (float32 image)."""
    a, b = (cv2.cvtColor(cv2.GaussianBlur(img, (BLUR, BLUR), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
            for img in (empty, scene))
    d = b - a
    lightness = np.where(d[..., 0] < 0, DARKENING_WEIGHT * d[..., 0], d[..., 0])
    return np.sqrt(lightness ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def detect_objects(empty, scene, to_table=None, max_reach_m=MAX_REACH_M, threshold=THRESHOLD):
    mask = (difference(empty, scene) > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH, MORPH))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objects = []
    for contour in contours:
        m = cv2.moments(contour)
        if m["m00"] < MIN_AREA_PX:
            continue
        centroid = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])  # area centroid, not the corner mean
        if to_table is not None and np.linalg.norm(to_table(centroid[None])[0, :2]) > max_reach_m:
            continue
        objects.append({"contour": contour.reshape(-1, 2), "centroid": centroid, "area": float(m["m00"])})
    return sorted(objects, key=lambda o: -o["area"])


def table_projector(lens, extrinsics):
    """Cast External Camera pixels onto the calibrated table plane. lens = (K, dist, size) from lens_from_json."""
    return camera_projector(lens, np.array(extrinsics["T_base_external"]), extrinsics["table_plane"])


def camera_projector(lens, T_base_camera, plane):
    """Cast a camera's pixels onto the table plane (raised by `height`), for any camera pose."""
    K, dist, _ = lens
    T = np.asarray(T_base_camera)
    n, d = np.array(plane[:3]), plane[3]

    def to_table(pixels, height=0.0):
        rays = cv2.undistortPoints(np.asarray(pixels, np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
        rays = T[:3, :3] @ np.column_stack([rays, np.ones(len(rays))]).T  # (3, N) in the base frame
        origin = T[:3, 3]
        s = -(n @ origin + d - height) / (n @ rays)  # n . (origin + s * ray) + d = height
        return (origin[:, None] + rays * s).T

    return to_table
