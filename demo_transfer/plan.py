"""Plan a Skill's Steps on a new scene (DESIGN: Execution steps 2-4).

fit_yaws(outline, footprint) -> [yaw rad]   the stored outline turned to fit a new footprint; a symmetric object
                                            gives up to MAX_YAWS evenly spread candidates
object_poses(outline, footprint, plane) -> [T_base_object], one per candidate yaw
plan_step(kin, variants, copies, T_base_target, seed, heights) -> plan dict or None
  variants: this Step from every Demonstration (skill.py step dicts)
  copies:   [[T_base_object candidates] per identical copy of the Picked Object]
  heights:  {"tallest": m, "held": m}, for the transit height
"""

import cv2
import numpy as np

from demo_transfer.analyse import _rz, table_z
from demo_transfer.geometry import invert, make_T, rotation_angle
from demo_transfer.kinematics import ROT_WEIGHT_M

YAW_STEP_DEG = 2.0
RASTER_M = 0.002  # outlines are compared as pictures at this resolution
SYMMETRIC = 0.97  # yaws scoring within this fraction of the best fit count as equally good
MAX_YAWS = 12
POSE_ROT_WEIGHT_M = 0.05  # ranking Demonstrations by object pose: 1 rad of yaw counts like 5 cm
CLEARANCE_M = 0.03
PLACED_M = 0.01  # a copy already this close to its place pose is skipped
TRANSIT_ROT_WEIGHT_M = 0.005  # transit poses: orientation gives way to position...
TRANSIT_POS_M = 0.01  # ...and nothing is touched there, so 1 cm is close enough


def _mask(points, size):
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [np.round(points / RASTER_M + size / 2).astype(np.int32)], 1)
    return mask


def fit_yaws(outline, footprint):
    outline, footprint = np.asarray(outline, float), np.asarray(footprint, float)
    m = cv2.moments(footprint.astype(np.float32))
    centred = footprint - [m["m10"] / m["m00"], m["m01"] / m["m00"]]
    size = int(2 * max(np.abs(outline).max(), np.abs(centred).max()) / RASTER_M) + 4
    target = _mask(centred, size)
    yaws = np.radians(np.arange(0, 360, YAW_STEP_DEG))
    scores = []
    for yaw in yaws:
        turned = _mask(outline @ _rz(yaw)[:2, :2].T, size)
        scores.append((turned & target).sum() / max(1, (turned | target).sum()))
    scores = np.array(scores)
    good = scores >= SYMMETRIC * scores.max()
    peaks = [i for i in range(len(yaws)) if good[i] and scores[i] >= scores[i - 1] and
             scores[i] >= scores[(i + 1) % len(yaws)]]
    if len(peaks) > MAX_YAWS:  # a round object: every yaw fits, keep an even spread
        peaks = [peaks[round(k)] for k in np.linspace(0, len(peaks), MAX_YAWS, endpoint=False)]
    return [float(yaws[i]) for i in sorted(peaks, key=lambda i: -scores[i])]


def object_poses(outline, footprint, plane):
    footprint = np.asarray(footprint, float)
    m = cv2.moments(footprint.astype(np.float32))
    centre = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    return [make_T(_rz(yaw), [*centre, table_z(plane, centre)]) for yaw in fit_yaws(outline, footprint)]


def pose_distance(T_a, T_b):
    return float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]) + POSE_ROT_WEIGHT_M * rotation_angle(T_a[:3, :3].T @
                                                                                             T_b[:3, :3]))


def _raised(T, z):
    raised = T.copy()
    raised[2, 3] = max(T[2, 3], z)
    return raised


def _solve(kin, targets, seed, transit=()):
    """IK for each target in order, each seeded by the last; None if any is unreachable. Targets whose index is
    in `transit` only need their position: high above the table the pick orientation may be out of reach."""
    solutions = []
    for i, T in enumerate(targets):
        weight = TRANSIT_ROT_WEIGHT_M if i in transit else ROT_WEIGHT_M
        q, position_error, _, reachable = kin.ik(T, seed, rot_weight=weight)
        if not (reachable or (i in transit and position_error <= TRANSIT_POS_M)):
            return None
        solutions.append(q)
        seed = {**seed, **q}
    return solutions


def plan_step(kin, variants, copies, T_base_target, seed, heights):
    table = T_base_target[2, 3]
    empty_z = table + heights["tallest"] + CLEARANCE_M
    held_z = table + heights["tallest"] + heights["held"] + CLEARANCE_M

    def place_pose(variant):
        return T_base_target @ variant["T_target_object"]

    for copy in sorted(copies, key=lambda poses: np.linalg.norm(poses[0][:2, 3])):  # nearest the base first
        if any(np.linalg.norm(copy[0][:3, 3] - place_pose(v)[:3, 3]) < PLACED_M for v in variants):
            continue  # this copy is already where it goes
        candidates = sorted(((pose_distance(T_object, v["T_base_object"]), i, T_object, v)
                             for i, v in enumerate(variants) for T_object in copy), key=lambda c: c[:2])
        for _, _, T_object, variant in candidates:
            kp = {name: T_object @ T for name, T in variant["key_poses"].items()}
            pick = _solve(kin, [_raised(kp["pre_pick"], empty_z), kp["pre_pick"], kp["pick"], kp["lift"],
                                _raised(kp["lift"], held_z)], seed, transit=(0, 4))
            if pick is None:
                continue
            T_place = place_pose(variant) @ invert(variant["T_gripper_object"])
            place = _solve(kin, [_raised(T_place, held_z), T_place], {**seed, **pick[-1]}, transit=(0,))
            return {"above_pick": pick[0], "pre_pick": pick[1], "pick": pick[2], "lift": pick[3], "up": pick[4],
                    "above_place": place[0] if place else None, "place": place[1] if place else None,
                    "T_base_object": T_object, "T_base_placed": place_pose(variant), "variant": variant,
                    "gripper_closed": variant["gripper_closed"], "gripper_open": variant["gripper_open"]}
    return None
