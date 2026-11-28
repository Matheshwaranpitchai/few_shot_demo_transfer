"""Find objects by comparing an External Camera image with the Empty Scene (DESIGN: Teaching step 3).

detect_objects(empty, scene, to_table) -> [{"contour", "centroid", "area"}], largest first.
table_projector(lens, extrinsics) / camera_projector(lens, T_base_camera, plane)
  -> to_table(pixels (N, 2), height=0) -> points (N, 3) on the table plane raised
  by `height` m, base frame, metres.
footprint(outline, to_table, height) -> (N, 2)   what an object stands on, base-frame xy
centre_of(footprint) -> (2,)                    its area centre
project(points, lens, T_base_camera) -> pixels (N, 2)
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


def footprint(outline, to_table, height):
    """What an object stands on, from its External Camera outline (N, 2) px and its height. The camera sees the top
    and the near sides: cast onto the table the outline reaches past the object on the far side, cast at the top's
    height it reaches past it on the camera's side. The overlap of the two is under the top."""
    low = to_table(outline)[:, :2]
    if not height:  # unknown or flat: the table cast is all there is
        return low
    high = to_table(outline, height)[:, :2]
    corner = np.vstack([low, high]).min(axis=0) - 0.005
    size = np.ceil((np.vstack([low, high]).max(axis=0) - corner) * 1000).astype(int) + 10

    def drawn(points):  # on a 1 mm grid
        canvas = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillPoly(canvas, [np.round((points - corner) * 1000).astype(np.int32).reshape(-1, 1, 2)], 255)
        return canvas

    contours = cv2.findContours(drawn(low) & drawn(high), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:  # a tall thin object seen from the side: no overlap
        return low
    return max(contours, key=cv2.contourArea).reshape(-1, 2) / 1000.0 + corner


def centre_of(footprint_xy):
    """Area centre: the mean of outline points would bunch where the outline bends."""
    m = cv2.moments(np.asarray(footprint_xy, np.float32).reshape(-1, 1, 2))
    return np.array([m["m10"], m["m01"]]) / m["m00"]


def project(points, lens, T_base_camera):
    """Pixels (N, 2) of base-frame points (N, 3)."""
    K, dist = lens[:2]
    T = np.linalg.inv(T_base_camera)
    return cv2.projectPoints(np.asarray(points, np.float64).reshape(-1, 1, 3), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3],
                             K, dist)[0].reshape(-1, 2)
