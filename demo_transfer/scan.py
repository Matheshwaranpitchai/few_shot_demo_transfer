"""Height scan with the Wrist Camera: only pan and wrist flex move (DESIGN: Teaching step 5). The views, the wait and
the height rule are ordt2's (record.py), whose heights were right on real scans.

scan_zone(kin, rest) -> (centre xy, radius m)   the circle around the pan axis the arm sweeps while scanning
in_scan_zone(footprint, zone)          does any of an object's footprint (base-frame xy, (M, 2)) lie inside it
aim(kin, T_tool_wrist, rest, point, pixel, lens) -> pose or None   rest with pan and wrist flex changed so the
                                       base-frame `point` shows at `pixel` (shares of the picture's width, height)
views_of(kin, T_tool_wrist, rest, point, normal, lens) -> [pose]   VIEW_A at the foot, then up to 3 more
wait_still(read, tick) -> (frame, seconds, settled)   until the picture stops moving
decide(heights, infos) -> (height m or None, unsure)   the middle of the pairs whose camera move was corrected
measure(views, lens, plane, obj) -> (height m or None, unsure, infos)   view 1 against each other view, then decide
"""

import time

import cv2
import numpy as np

from demo_transfer.geometry import invert
from demo_transfer.robot import ARM_JOINTS
from demo_transfer.stereo import stereo_height

VIEW_A = (0.5, 0.55)  # view 1 puts the object's foot here (column, row shares): just above the jaws
VIEWS_MORE = ((0.3, 0.45), (0.7, 0.45), (0.2, 0.5), (0.8, 0.5))  # the other views put the object here (reachable ones)
VIEWS_MORE_WANTED = 3
LIFT_AIM_M = 0.02  # the other views aim this far above the table: an unknown height's middle
ZONE_MARGIN_M = 0.02
# The arm sways after a move; measured on the robot (ordt2 settle test): within 1 px after 0.29-0.41 s.
SETTLE_MIN_S, SETTLE_MAX_S = 0.45, 1.0
STILL_GREY = 1.0  # mean grey change (0-255) between frames below this: still
UNSURE_SPREAD_M = 0.01  # the corrected pairs' heights differ by more than this: unsure
PAN, FLEX = ARM_JOINTS.index("shoulder_pan"), ARM_JOINTS.index("wrist_flex")


def limits_deg(kin, joint):
    """A joint's limits in LeRobot degrees (kin.lower/upper are URDF radians with the offsets applied)."""
    return np.degrees([kin.lower[joint], kin.upper[joint]]) - np.degrees(kin.offsets[joint])


def scan_zone(kin, rest):
    """Pan turns the arm about its own axis (4 cm in front of the base origin), so the zone is a circle around it:
    the farthest any link gets from that axis over the whole wrist flex range, other joints at rest, plus a margin."""
    links = [child for *_, child in kin.chain]
    centre = kin.links(np.zeros(len(ARM_JOINTS)), ("shoulder_link",))["shoulder_link"][:2, 3]
    lo, hi = limits_deg(kin, FLEX)
    reach = 0.0
    for flex in np.linspace(lo, hi, 60):
        q = kin._urdf_rad({**rest, "wrist_flex": flex})
        reach = max(reach, max(np.linalg.norm(T[:2, 3] - centre) for T in kin.links(q, links).values()))
    return centre, reach + ZONE_MARGIN_M


def in_scan_zone(footprint, zone):
    centre, radius = zone
    return bool((np.linalg.norm(np.asarray(footprint)[:, :2] - centre, axis=1) < radius).any())


def aim(kin, T_tool_wrist, rest, point, pixel, lens):
    K, _, (width, height) = lens
    target = np.array([pixel[0] * width, pixel[1] * height])
    wanted = np.linalg.solve(K, np.r_[target, 1.0])  # the viewing direction of that pixel, camera frame
    wanted /= np.linalg.norm(wanted)
    q_rest = kin._urdf_rad(rest)

    def joints(x):
        q = q_rest.copy()
        q[PAN], q[FLEX] = x
        return q

    def seen(x):
        T = invert(kin.tool(joints(x)) @ T_tool_wrist)
        return T[:3, :3] @ point + T[:3, 3]

    def off_by(x):  # angle between where the pixel looks and the point: meaningful even out of view
        v = seen(x)
        return np.arccos(np.clip(wanted @ v / np.linalg.norm(v), -1, 1))

    def pixel_error(x):
        v = seen(x)
        return (K @ v)[:2] / v[2] - target

    # A coarse grid first (from the side, pixel errors mislead Gauss-Newton), around the pan that turns the arm
    # towards the point; which way positive pan turns is read off the arm model.
    axis = kin.links(np.zeros(len(ARM_JOINTS)), ("shoulder_link",))["shoulder_link"][:2, 3]

    def bearing(xy):
        return np.arctan2(xy[1] - axis[1], xy[0] - axis[0])

    zero = bearing(kin.tool(joints((0.0, q_rest[FLEX])))[:2, 3])
    sign = np.sign(np.sin(bearing(kin.tool(joints((0.1, q_rest[FLEX])))[:2, 3]) - zero))
    pan = sign * np.angle(np.exp(1j * (bearing(point[:2]) - zero)))
    grid = [(p, f) for p in pan + np.radians(np.arange(-20, 21, 4))
            for f in np.linspace(kin.lower[FLEX], kin.upper[FLEX], 24)]
    x = np.array(min(grid, key=off_by))
    for _ in range(20):  # Gauss-Newton, numeric Jacobian
        r = pixel_error(x)
        if np.max(np.abs(r)) < 1.0:
            break
        J = np.stack([(pixel_error(x + step) - r) / 1e-4 for step in np.eye(2) * 1e-4], axis=1)
        x = x - np.linalg.lstsq(J, r, rcond=None)[0]
    q = joints(x)
    if not all(kin.lower[j] <= q[j] <= kin.upper[j] for j in (PAN, FLEX)) or np.max(np.abs(pixel_error(x))) > 5.0:
        return None
    degrees = np.degrees(q - kin.offsets)
    return {**rest, "shoulder_pan": float(degrees[PAN]), "wrist_flex": float(degrees[FLEX])}


def views_of(kin, T_tool_wrist, rest, point, normal, lens):
    """View 1 at the object's foot `point` (on the table), then up to VIEWS_MORE_WANTED others aimed LIFT_AIM_M up."""
    first = aim(kin, T_tool_wrist, rest, point, VIEW_A, lens)
    if first is None:
        return []
    views = [first]
    for pixel in VIEWS_MORE:
        if len(views) > VIEWS_MORE_WANTED:
            break
        pose = aim(kin, T_tool_wrist, rest, point + LIFT_AIM_M * np.asarray(normal), pixel, lens)
        if pose is not None:
            views.append(pose)
    return views


def wait_still(read, tick=lambda frame, seconds: None, clock=time.monotonic):
    """read() -> the next camera frame. tick(frame, seconds) runs every frame (e.g. redraws the window)."""
    start, previous = clock(), None
    while True:
        frame = read()
        grey = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        elapsed = clock() - start
        tick(frame, elapsed)
        still = previous is not None and np.abs(grey - previous).mean() < STILL_GREY
        if (elapsed >= SETTLE_MIN_S and still) or elapsed >= SETTLE_MAX_S:
            return frame, elapsed, still
        previous = grey


def decide(heights, infos):
    """The height from the pairs (view 1 with each other view): the middle of those whose camera move was corrected
    from the pictures; without any, the middle of the joint-only ones, unsure. Unsure too if the corrected disagree."""
    found = [(h, i) for h, i in zip(heights, infos, strict=True) if h is not None]
    if not found:
        return None, True
    corrected = [h for h, i in found if i.get("used") == "corrected"]
    if not corrected:
        return float(np.median([h for h, _ in found])), True
    return float(np.median(corrected)), float(np.ptp(corrected)) > UNSURE_SPREAD_M


def measure(views, lens, plane, obj):
    """Stereo of view 1 against each other view (stereo.stereo_height), then decide(). Returns (height m or None,
    unsure, [info per pair])."""
    results = [stereo_height(views[0], view, lens, plane, obj) for view in views[1:]]
    height, unsure = decide([h for h, _ in results], [info for _, info in results])
    return height, unsure, [info for _, info in results]
