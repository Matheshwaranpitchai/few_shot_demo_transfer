"""Turn a recorded Demonstration into stored Steps (DESIGN: Teaching steps 8 and 9).

object_pose(footprint, plane) -> (T_base_object, outline)
  The object frame sits at the footprint's area centroid on the table, z along the base z axis, x along the
  footprint's long axis. `outline` is the footprint in that frame (xy, (M, 2)), kept for yaw fitting later.
analyse(recording, objects, kin, plane) -> steps (skill.py's step dicts, without the wrist_view image)
  recording: {"t": (N,), "follower": (N, 6), "leader": (N, 6), "load": (N,)}, joints in robot.JOINTS order
  objects:   [{"name", "footprint"}], as found before the Demonstration
Raises Rejected when a Step has no Picked Object or no Place Target.
"""

import cv2
import numpy as np

from demo_transfer.geometry import invert, make_T
from demo_transfer.robot import JOINTS
from demo_transfer.steps import find_steps

PICK_RADIUS_M = 0.03  # the Picked Object is within this of the jaw-tip midpoint when the jaws close
UNDER_M = 0.01  # the Place Target's footprint must be within this of the point under the jaws when they open
PRE_PICK_M = 0.05  # pre-pick: the last pose this far from the pick pose before the pick
LIFT_M = 0.05  # lift: the first pose this far above the pick pose after the pick
GRIPPER = JOINTS.index("gripper")


class Rejected(Exception):
    pass


def _rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def table_z(plane, xy):
    n, d = np.asarray(plane[:3]), plane[3]
    return float(-(n[0] * xy[0] + n[1] * xy[1] + d) / n[2])


def object_pose(footprint, plane):
    footprint = np.asarray(footprint, float)
    m = cv2.moments(footprint.astype(np.float32))
    centre = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    # long axis from the second moments (the same for any outline of the same shape)
    yaw = 0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"])
    T = make_T(_rz(yaw), [*centre, table_z(plane, centre)])
    outline = (footprint - centre) @ _rz(yaw)[:2, :2]  # rows: R^T @ (p - centre)
    return T, outline


def _distance(footprint, xy):
    """0 inside the footprint, else the distance to its edge (m)."""
    contour = np.asarray(footprint, np.float32).reshape(-1, 1, 2)
    return max(0.0, -cv2.pointPolygonTest(contour, (float(xy[0]), float(xy[1])), True))


def _pose(kin, row):
    return kin.fk(dict(zip(JOINTS, row, strict=True)))


def analyse(recording, objects, kin, plane):
    t = np.asarray(recording["t"], float)
    follower, leader = np.asarray(recording["follower"], float), np.asarray(recording["leader"], float)
    poses = {o["name"]: object_pose(o["footprint"], plane)[0] for o in objects}
    footprints = {o["name"]: np.asarray(o["footprint"], float) for o in objects}
    found = find_steps(t, follower[:, GRIPPER], leader[:, GRIPPER], recording["load"])
    if not found:
        raise Rejected("No Steps found: the gripper never held an object and opened again.")
    steps = []
    for number, (pick_t, place_t) in enumerate(found, 1):
        pick, place = int(np.searchsorted(t, pick_t)), int(np.searchsorted(t, place_t))
        T_base_grip = _pose(kin, follower[pick])
        near = sorted((_distance(footprints[n], T_base_grip[:2, 3]), n) for n in poses)
        if not near or near[0][0] > PICK_RADIUS_M:
            raise Rejected(f"Step {number}: no object within {PICK_RADIUS_M * 100:.0f} cm of the jaws at the pick.")
        picked = near[0][1]
        T_base_release = _pose(kin, follower[place])
        under = sorted((_distance(footprints[n], T_base_release[:2, 3]), n) for n in poses if n != picked)
        if not under or under[0][0] > UNDER_M:
            raise Rejected(f"Step {number}: no object under the jaws when they opened.")
        target = under[0][1]

        T_base_object = poses[picked]
        T_gripper_object = invert(T_base_grip) @ T_base_object
        leader_tool = [_pose(kin, row) for row in leader[:place + 1]]
        p_pick = leader_tool[pick][:3, 3]
        pre = next((i for i in range(pick, -1, -1) if np.linalg.norm(leader_tool[i][:3, 3] - p_pick) >= PRE_PICK_M),
                   0)
        lift = next((i for i in range(pick, place + 1) if leader_tool[i][2, 3] - p_pick[2] >= LIFT_M),
                    max(range(pick, place + 1), key=lambda i: leader_tool[i][2, 3]))
        T_object_base = invert(T_base_object)
        T_base_placed = T_base_release @ T_gripper_object
        steps.append({
            "picked": picked, "target": target,
            "T_base_object": T_base_object,
            "key_poses": {name: T_object_base @ leader_tool[i] for name, i in
                          (("pre_pick", pre), ("pick", pick), ("lift", lift))},
            "T_target_object": invert(poses[target]) @ T_base_placed,
            "T_gripper_object": T_gripper_object,
            "gripper_closed": float(follower[pick, GRIPPER]),
            "gripper_open": float(follower[pre, GRIPPER]),  # the opening on the way in, at pre-pick
            "pre_pick_index": pre,  # the caller stores the Wrist Camera frame at this sample as the wrist_view
        })
        # the placed object stays where it was released (no new detection between Steps)
        poses[picked] = T_base_placed
        footprints[picked] = (footprints[picked] - T_base_object[:2, 3]) @ T_base_object[:2, :2] \
            @ T_base_placed[:2, :2].T + T_base_placed[:2, 3]
    return steps
