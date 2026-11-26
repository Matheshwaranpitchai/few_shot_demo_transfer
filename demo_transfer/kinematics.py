"""SO-101 forward and inverse kinematics from the vendored URDF (so101/so101_new_calib.urdf).

Joint angles are LeRobot degrees; the "new_calib" URDF is meant to share LeRobot's zeros. `offsets` (degrees,
from the hand-eye calibration) are added before the maths: urdf angle = LeRobot angle + offset.
Poses are 4x4 numpy arrays in the robot base frame, metres.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from demo_transfer.robot import ARM_JOINTS

URDF = Path(__file__).parent / "so101" / "so101_new_calib.urdf"
TOOL_LINK = "gripper_frame_link"
REACH_POS_M = 0.003
REACH_ROT_DEG = 15.0
ROT_WEIGHT_M = 0.05  # 1 rad of orientation error counts like 5 cm of position error


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, angle):
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _rotvec(r):
    """Rotation matrix -> rotation vector (axis * angle)."""
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:  # 180 deg: axis from the diagonal
        axis = np.sqrt(np.maximum((np.diag(r) + 1) / 2, 0))
        axis *= np.sign([r[2, 1] - r[1, 2] or 1, r[0, 2] - r[2, 0] or 1, r[1, 0] - r[0, 1] or 1])
        return axis * angle
    return angle / (2 * np.sin(angle)) * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])


def _load_chain(urdf, tool_link):
    """Joints from the root down to tool_link:
    [(name or None if fixed, 4x4 origin, axis, (lower, upper) rad, child link name)]."""
    # findall, not iter: <transmission> blocks also contain <joint> tags
    joints = {j.find("child").get("link"): j for j in ET.parse(urdf).getroot().findall("joint")}
    chain, link = [], tool_link
    while link in joints:
        j = joints[link]
        o = j.find("origin")
        t = np.eye(4)
        t[:3, :3] = _rpy(*map(float, o.get("rpy", "0 0 0").split()))
        t[:3, 3] = list(map(float, o.get("xyz", "0 0 0").split()))
        moving = j.get("type") in ("revolute", "continuous")
        axis = np.array(list(map(float, j.find("axis").get("xyz").split()))) if moving else None
        limit = j.find("limit")
        limits = (float(limit.get("lower")), float(limit.get("upper"))) if moving and limit is not None else None
        chain.append((j.get("name") if moving else None, t, axis, limits, link))
        link = j.find("parent").get("link")
    return chain[::-1]


class Kinematics:
    def __init__(self, offsets: dict[str, float] | None = None, urdf: Path = URDF, tool_link: str = TOOL_LINK):
        self.chain = _load_chain(urdf, tool_link)
        names = [name for name, *_ in self.chain if name]
        assert names == list(ARM_JOINTS), names
        self.offsets = np.radians([(offsets or {}).get(j, 0.0) for j in ARM_JOINTS])
        self.limits = np.array([limits for name, _, _, limits, _ in self.chain if name])
        self.lower, self.upper = self.limits[:, 0], self.limits[:, 1]  # URDF radians

    def _frames(self, q_rad, poses=None):
        """Tool pose, plus each moving joint's (axis, position) in the base frame. Fills `poses` with every
        link's pose along the chain when given a dict."""
        t, axes, i = np.eye(4), [], 0
        for name, origin, axis, _, child in self.chain:
            t = t @ origin
            if name:
                axes.append((t[:3, :3] @ axis, t[:3, 3].copy()))
                rot = np.eye(4)
                rot[:3, :3] = _axis_angle(axis, q_rad[i])
                t = t @ rot
                i += 1
            if poses is not None:
                poses[child] = t
        return t, axes

    # URDF-radian versions (offsets already applied), used by the calibration and viewpoint planning.
    def links(self, q_rad, links=(TOOL_LINK,)) -> dict[str, np.ndarray]:
        poses = {}
        self._frames(np.asarray(q_rad, dtype=float), poses)
        return {name: poses[name] for name in links}

    def tool(self, q_rad) -> np.ndarray:
        return self._frames(np.asarray(q_rad, dtype=float))[0]

    def _urdf_rad(self, q: dict[str, float]):
        return np.radians([q[j] for j in ARM_JOINTS]) + self.offsets

    def fk(self, q: dict[str, float]) -> np.ndarray:
        """Tool pose for LeRobot joint angles (degrees; extra keys such as gripper are ignored)."""
        return self._frames(self._urdf_rad(q))[0]

    def ik(self, target: np.ndarray, seed: dict[str, float], iterations: int = 50, rot_weight: float = ROT_WEIGHT_M):
        """Damped least squares from `seed`. Position must be met; orientation is best effort, weighted by
        `rot_weight` (m per rad; smaller lets orientation give way sooner).

        Returns (joint angles in LeRobot degrees, position error m, orientation error deg, reachable).
        """
        q = self._urdf_rad(seed)
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        for _ in range(iterations):
            t, axes = self._frames(q)
            e = np.concatenate([target[:3, 3] - t[:3, 3], rot_weight * _rotvec(target[:3, :3] @ t[:3, :3].T)])
            if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-5:
                break
            jac = np.array([np.concatenate([np.cross(a, t[:3, 3] - p), rot_weight * a]) for a, p in axes]).T
            # Damping and a 0.2 rad step cap keep it from flying into the joint limits near singular (stretched) poses
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + dq * min(1.0, 0.2 / np.abs(dq).max()), lo, hi)
        t = self._frames(q)[0]
        pos_err = float(np.linalg.norm(target[:3, 3] - t[:3, 3]))
        rot_err = float(np.degrees(np.linalg.norm(_rotvec(target[:3, :3] @ t[:3, :3].T))))
        angles = dict(zip(ARM_JOINTS, np.degrees(q - self.offsets).tolist(), strict=True))
        return angles, pos_err, rot_err, pos_err <= REACH_POS_M and rot_err <= REACH_ROT_DEG
