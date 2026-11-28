"""Height scan with the Wrist Camera: only pan and wrist flex move (DESIGN: Teaching step 5).

scan_zone(kin, rest) -> (centre xy, radius m)   the circle around the pan axis the arm sweeps while scanning
in_scan_zone(footprint, zone)          does any of an object's footprint (base-frame xy, (M, 2)) lie inside it
plan_views(kin, T_tool_wrist, rest, target) -> [(pose, off-axis deg)]   one per PAN_OFFSETS_DEG
wait_still(read, tick) -> (frame, seconds, settled)   until consecutive frames stop changing
measure_height(images, T_base_wrists, footprint, plane, K, dist) -> (height m or None, [height per pair])
"""

import itertools
import time

import cv2
import numpy as np

from demo_transfer.robot import ARM_JOINTS
from demo_transfer.stereo import object_height, triangulate

PAN_OFFSETS_DEG = (-8, -4, 0, 4, 8)  # ~1.4 cm of baseline per 4 deg at 20 cm from the base
AIM_HEIGHT_M = 0.03  # aim at this height above the object's centre
ZONE_MARGIN_M = 0.02
SETTLE_MIN_S, SETTLE_MAX_S = 0.3, 3.0
STILL_GREY, STILL_FRAMES = 1.5, 3  # mean grey change (0-255) between frames below this, this many frames in a row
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


def _off_axis_deg(kin, T_tool_wrist, q, target):
    T = kin.fk(q) @ T_tool_wrist
    ray = target - T[:3, 3]
    return float(np.degrees(np.arccos(np.clip(T[:3, 2] @ ray / np.linalg.norm(ray), -1, 1))))


def plan_views(kin, T_tool_wrist, rest, target):
    """Poses that point the Wrist Camera at `target`, differing from rest only in pan and wrist flex."""
    def cost(pan, flex):
        return _off_axis_deg(kin, T_tool_wrist, {**rest, "shoulder_pan": pan, "wrist_flex": flex}, target)

    (pan_lo, pan_hi), (flex_lo, flex_hi) = limits_deg(kin, PAN), limits_deg(kin, FLEX)
    best = min((cost(p, f), p, f) for p in np.arange(pan_lo, pan_hi, 4.0) for f in np.arange(flex_lo, flex_hi, 4.0))
    _, pan0, flex0 = min((cost(p, f), p, f) for p in np.arange(best[1] - 4, best[1] + 4, 1.0)
                         for f in np.arange(best[2] - 4, best[2] + 4, 1.0))
    views = []
    for offset in PAN_OFFSETS_DEG:
        pan = float(np.clip(pan0 + offset, pan_lo, pan_hi))
        fine = np.clip(np.arange(flex0 - 10, flex0 + 10, 0.25), flex_lo, flex_hi)
        error, flex = min((cost(pan, f), f) for f in fine)
        views.append(({**rest, "shoulder_pan": pan, "wrist_flex": float(flex)}, error))
    return views


def wait_still(read, tick=lambda frame, seconds: None, clock=time.monotonic):
    """read() -> the next camera frame. tick(frame, seconds) runs every frame (e.g. redraws the window)."""
    start, previous, still = clock(), None, 0
    while True:
        frame = read()
        grey = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if previous is not None:
            still = still + 1 if np.abs(grey - previous).mean() < STILL_GREY else 0
        previous, elapsed = grey, clock() - start
        tick(frame, elapsed)
        if (elapsed >= SETTLE_MIN_S and still >= STILL_FRAMES) or elapsed >= SETTLE_MAX_S:
            return frame, elapsed, still >= STILL_FRAMES


def measure_height(images, T_base_wrists, footprint, plane, K, dist):
    """Median over all view pairs, widest baseline first in the per-pair list (None where a pair gave none)."""
    pairs = sorted(itertools.combinations(range(len(images)), 2),
                   key=lambda p: -np.linalg.norm(T_base_wrists[p[0]][:3, 3] - T_base_wrists[p[1]][:3, 3]))
    heights = [object_height(triangulate(images[a], images[b], T_base_wrists[a], T_base_wrists[b], K, dist),
                             np.asarray(footprint), plane) for a, b in pairs]
    found = [h for h in heights if h is not None]
    return (float(np.median(found)) if found else None), heights
