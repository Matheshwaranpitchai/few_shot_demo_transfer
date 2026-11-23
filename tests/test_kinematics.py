import numpy as np

from demo_transfer.kinematics import Kinematics, _axis_angle, _rotvec
from demo_transfer.robot import ARM_JOINTS

KIN = Kinematics()
RNG = np.random.default_rng(0)


def random_pose_deg(margin=0.2):
    lo, hi = KIN.limits[:, 0] + margin, KIN.limits[:, 1] - margin
    return dict(zip(ARM_JOINTS, np.degrees(RNG.uniform(lo, hi)), strict=True))


def test_rotvec_inverts_axis_angle():
    for angle in (0.0, 0.3, 2.0, np.pi - 1e-3):
        axis = RNG.normal(size=3)
        axis /= np.linalg.norm(axis)
        assert np.allclose(_rotvec(_axis_angle(axis, angle)), axis * angle, atol=1e-6)


def test_fk_is_a_rigid_pose_within_arm_reach():
    t = KIN.fk(dict.fromkeys(ARM_JOINTS, 0.0))
    assert np.allclose(t[:3, :3] @ t[:3, :3].T, np.eye(3), atol=1e-9)
    assert 0.1 < np.linalg.norm(t[:3, 3]) < 0.6


def test_offsets_shift_the_joint_angles():
    q = random_pose_deg()
    offsets = {"shoulder_lift": 3.0, "elbow_flex": -2.0}
    shifted = {j: q[j] + offsets.get(j, 0.0) for j in ARM_JOINTS}
    assert np.allclose(Kinematics(offsets).fk(q), KIN.fk(shifted))


def test_ik_recovers_reachable_poses_from_a_nearby_seed():
    for _ in range(50):
        q = random_pose_deg()
        target = KIN.fk(q)
        seed = {j: q[j] + RNG.uniform(-20, 20) for j in ARM_JOINTS}
        angles, pos_err, rot_err, reachable = KIN.ik(target, seed)
        assert reachable, (pos_err, rot_err)
        assert pos_err < 0.001 and rot_err < 1.0
        assert np.allclose(KIN.fk(angles), target, atol=2e-3)


def test_ik_rejects_a_point_out_of_reach():
    target = np.eye(4)
    target[:3, 3] = [1.0, 0.0, 0.2]
    *_, reachable = KIN.ik(target, dict.fromkeys(ARM_JOINTS, 0.0))
    assert not reachable


def test_ik_rejects_an_orientation_a_5_dof_arm_cannot_make():
    # Lift, elbow and wrist flex turn about parallel axes, so the roll axis (where the gripper points) always lies
    # in the arm's vertical plane. Tilting it 45 deg out of that plane at the same position is impossible, unless
    # the tool sits near the pan axis, where swinging the base absorbs the tilt; so use tools >= 15 cm out.
    checked = 0
    while checked < 10:
        q = random_pose_deg()
        target = KIN.fk(q)
        if np.linalg.norm(target[:2, 3]) < 0.15:
            continue
        checked += 1
        _, axes = KIN._frames(KIN._urdf_rad(q))
        plane_normal, pointing = axes[1][0], axes[4][0]
        tilt = _axis_angle(np.cross(pointing, plane_normal) / np.linalg.norm(np.cross(pointing, plane_normal)),
                           np.pi / 4)
        target[:3, :3] = tilt @ target[:3, :3]
        *_, pos_err, rot_err, reachable = KIN.ik(target, q)
        assert not reachable and rot_err > 15, (pos_err, rot_err)
