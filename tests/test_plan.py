import numpy as np
from test_analyse import KIN, PLANE, objects, recording

from demo_transfer.analyse import _rz, analyse, object_pose
from demo_transfer.geometry import make_T
from demo_transfer.plan import fit_yaws, object_poses, plan_step
from demo_transfer.robot import ARM_JOINTS


def rectangle(w, h):
    return np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2


def test_yaw_of_a_box_has_two_fits_and_a_disc_has_twelve():
    outline = rectangle(0.04, 0.02)
    footprint = outline @ _rz(np.radians(30))[:2, :2].T + [0.25, 0.1]
    yaws = np.degrees(fit_yaws(outline, footprint))
    assert len(yaws) == 2 and sorted(np.round(yaws) % 360) == [30, 210]
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    disc = 0.02 * np.column_stack([np.cos(a), np.sin(a)])
    assert len(fit_yaws(disc, disc + [0.2, 0])) == 12
    (T,) = object_poses(np.vstack([outline, [[0.03, 0]]]), footprint, PLANE)[:1]  # first candidate
    assert np.allclose(T[:2, 3], [0.25, 0.1], atol=1e-3)


def demo_step():
    (step,) = analyse(recording(), objects(), KIN, PLANE)
    return step


def fk_xyz(q):
    return KIN.fk(q)[:3, 3]


def test_plan_follows_a_moved_object_and_places_it_in_the_target():
    step = demo_step()
    shift = make_T(np.eye(3), [0.0, -0.02, 0.0])  # the block is 2 cm further right
    T_object = shift @ step["T_base_object"]
    T_target = object_pose(objects()[1]["footprint"], PLANE)[0]  # the bowl, where it was in the Demonstration
    seed = dict(zip(ARM_JOINTS, (0.0, -100.0, 90.0, 60.0, 0.0), strict=True))
    plan = plan_step(KIN, [step], [[T_object]], T_target, seed, {"tallest": 0.04, "held": 0.04})
    assert plan is not None and plan["place"] is not None
    pick_demo = step["T_base_object"] @ step["key_poses"]["pick"]
    assert np.allclose(fk_xyz(plan["pick"]), pick_demo[:3, 3] + [0, -0.02, 0], atol=0.003)
    assert fk_xyz(plan["up"])[2] >= T_target[2, 3] + 0.04 + 0.04 + 0.03 - 0.003
    placed = KIN.fk(plan["place"]) @ step["T_gripper_object"]
    assert np.allclose(placed[:3, 3], (T_target @ step["T_target_object"])[:3, 3], atol=0.003)


def test_a_copy_already_in_place_is_skipped():
    step = demo_step()
    T_target = np.eye(4)
    seed = dict(zip(ARM_JOINTS, (0.0, -100.0, 90.0, 60.0, 0.0), strict=True))
    placed = T_target @ step["T_target_object"]
    assert plan_step(KIN, [step], [[placed]], T_target, seed, {"tallest": 0.04, "held": 0.04}) is None
