"""Execute a taught Skill on a new scene (DESIGN: Execution).

    python scripts/run.py SKILL [--external N] [--wrist N] [--external-rotate DEG] [--wrist-rotate DEG]

1. Empty Scene with the arm at Rest Pose, then place the objects. Enter: detect them (once, arm still).
2. Each Step: pick, carry, place. The next Step's IK runs in the background meanwhile.
3. Pick Miss: lift 10 cm, open, find the object with the Wrist Camera (else the External Camera from the Rest
   Pose), retry. After 2 retries the user is asked.
Esc stops the arm where it is; Enter then returns it to the Rest Pose.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo_transfer import skill as skills  # noqa: E402
from demo_transfer import ui  # noqa: E402
from demo_transfer.analyse import _rz, table_z  # noqa: E402
from demo_transfer.app import App, Cancelled  # noqa: E402
from demo_transfer.config import add_camera_args, apply_camera_args, load_config  # noqa: E402
from demo_transfer.detect import camera_projector, detect_objects  # noqa: E402
from demo_transfer.geometry import make_T  # noqa: E402
from demo_transfer.match import Embedder, crop, name_objects  # noqa: E402
from demo_transfer.plan import TRANSIT_ROT_WEIGHT_M, fit_yaws, object_poses, plan_step  # noqa: E402
from demo_transfer.relocate import locate, reference_patches  # noqa: E402
from demo_transfer.scan import wait_still  # noqa: E402

SQUEEZE_UNITS = 4.0  # close this much past the Demonstration's closed position
MISS_UNITS = 2.0  # the jaws closed this much further than in the Demonstration: nothing is in them
LOAD_LIMIT, LOAD_CLAMP_UNITS = 150.0, 2.5  # above LOAD_LIMIT the command stays within 2.5 units of the measured
CLOSE_S, HOLD_S, RATE_HZ = 0.5, 0.3, 50.0
RETRY_LIFT_M = 0.10
MAX_RETRIES = 2
KEY_Q = ord("q")


class PickMiss(Exception):
    pass


class Stop(Exception):
    """End the run and tell the user why."""


# ----------------------------------------------------------------------------- scene
def detect(app, empty, skill, embedder, references):
    """{name: [[T_base_object candidates] per copy]} for the Skill's objects; other objects are ignored."""
    scene = app.external.async_read()
    found = detect_objects(empty, scene, app.to_table)
    embeddings = app.wait(app.pool.submit(embedder.embed, [crop(scene, o["contour"]) for o in found]),
                          [("Recognising objects", ui.WHITE)])
    state = {}
    for o, name in zip(found, name_objects(embeddings, references), strict=True):
        if name is None:
            continue
        stored = skill["objects"][name]
        footprint = app.to_table(o["contour"], (stored["height_m"] or 0.0) / 2)[:, :2]  # cast at half height
        state.setdefault(name, []).append(object_poses(stored["outline"], footprint, app.plane))
    return state


def place_objects(app, empty):
    while True:
        scene = app.external.read_latest()
        shown = scene.copy()
        for o in detect_objects(empty, scene, app.to_table):
            cv2.drawContours(shown, [o["contour"]], -1, ui.GREEN, 2)
        if app.show(shown, [("Place the objects. Enter: start (the arm stays still while they are found)",
                             ui.YELLOW), ("Esc: quit", ui.WHITE)]) == ui.KEY_ENTER:
            return


def plan(app, skill, k, state, seed):
    picked, target = skills.step_sequence(skill["demonstrations"][0])[k]
    for name in (picked, target):
        if not state.get(name):
            raise Stop(f"Step {k + 1}: no {name} found on the table.")
    T_target = min(state[target], key=lambda poses: np.linalg.norm(poses[0][:2, 3]))[0]
    heights = {"tallest": max(skill["objects"][n]["height_m"] or 0.0 for n in state),
               "held": skill["objects"][picked]["height_m"] or 0.0}
    variants = [d["steps"][k] for d in skill["demonstrations"]]
    result = plan_step(app.kin, variants, state[picked], T_target, seed, heights)
    if result is None:
        raise Stop(f"Step {k + 1}: no reachable way to pick the {picked}.")
    return {**result, "name": picked}


def after(state, p):
    """The scene once Step plan `p` is done: the picked copy sits where it was placed."""
    name = p["name"]
    copies = [c for c in state[name] if not any(T is p["T_base_object"] for T in c)]
    return {**state, name: copies + [[p["T_base_placed"]]]}


# ----------------------------------------------------------------------------- motion
def close_gripper(app, target, label):
    """Close to `target` over CLOSE_S, then hold HOLD_S, never pushing more than LOAD_CLAMP_UNITS past the measured
    position while the load is high. Returns the measured position."""
    start = app.follower.read()["gripper"]
    ticks = round((CLOSE_S + HOLD_S) * RATE_HZ)
    for i in range(1, ticks + 1):
        command = start + (target - start) * min(1.0, i / (CLOSE_S * RATE_HZ))
        measured = app.follower.read()["gripper"]
        if app.follower.read_gripper_load() > LOAD_LIMIT:
            command = max(command, measured - LOAD_CLAMP_UNITS)  # lower = more closed
        app.follower.command({"gripper": command})
        app.live([(f"{label}: closing", ui.WHITE)], wrist=True)
        app.sleep(1 / RATE_HZ)
    return app.follower.read()["gripper"]


def execute(app, p, label):
    app.move({**p["above_pick"], "gripper": p["gripper_open"]}, [(f"{label}: to the {p['name']}", ui.WHITE)])
    app.move(p["pre_pick"], [(f"{label}: pre-pick", ui.WHITE)])
    app.move(p["pick"], [(f"{label}: pick", ui.WHITE)])
    closed = close_gripper(app, p["gripper_closed"] - SQUEEZE_UNITS, label)
    if closed < p["gripper_closed"] - MISS_UNITS:
        raise PickMiss
    if p["place"] is None:  # put it back where it was picked
        app.move({"gripper": p["gripper_open"]}, [(f"{label}: putting the {p['name']} back", ui.WHITE)])
        app.move(p["above_pick"], [(f"{label}: putting the {p['name']} back", ui.WHITE)])
        raise Stop(f"{label}: no reachable place pose for the {p['name']}; it was put back.")

    def holding():
        if app.follower.read()["gripper"] < closed - MISS_UNITS:
            raise PickMiss  # dropped while carrying

    for pose, what in (("lift", "lift"), ("up", "lift"), ("above_place", "carry"), ("place", "place")):
        app.move(p[pose], [(f"{label}: {what}", ui.WHITE)], check=holding)
    app.move({"gripper": p["gripper_open"]}, [(f"{label}: release", ui.WHITE)])
    app.move(p["above_place"], [(f"{label}: retreat", ui.WHITE)])


def relocate(app, p, skill, embedder, wrist_refs):
    """After a Pick Miss: lift, open, look with the Wrist Camera. Returns [T_base_object candidates] or None."""
    q = app.follower.read()
    T = app.kin.fk(q)
    T[2, 3] += RETRY_LIFT_M
    lifted, _, _, _ = app.kin.ik(T, q, rot_weight=TRANSIT_ROT_WEIGHT_M)
    app.move({**lifted, "gripper": p["gripper_open"]}, [("Pick Miss: lifting and opening", ui.RED)])
    frame, _, _ = wait_still(app.wrist.async_read, lambda f, s: app.live([("Pick Miss: looking", ui.RED)],
                                                                         wrist=True))
    name = p["name"]
    if name not in wrist_refs:
        views = [cv2.imread(str(skill["folder"] / v)) for v in skill["objects"][name]["wrist_views"]]
        wrist_refs[name] = app.wait(app.pool.submit(reference_patches, embedder, views),
                                    [("Pick Miss: preparing", ui.RED)]) if views else None
    if wrist_refs[name] is None:
        return None
    found = app.wait(app.pool.submit(locate, embedder, frame, wrist_refs[name]), [("Pick Miss: looking", ui.RED)])
    if found is None:
        return None
    height = skill["objects"][name]["height_m"] or 0.0
    to_plane = camera_projector(app.wrist_lens, app.kin.fk(app.follower.read()) @ app.T_tool_wrist, app.plane)
    centre = to_plane(found[0][None], height)[0, :2]
    yaws = fit_yaws(skill["objects"][name]["outline"], to_plane(found[1], height)[:, :2]) or [0.0]
    return [make_T(_rz(yaw), [*centre, table_z(app.plane, centre)]) for yaw in yaws]


# ----------------------------------------------------------------------------- main
def run(app, skill, empty, embedder, references):
    sequence = skills.step_sequence(skill["demonstrations"][0])
    state = detect(app, empty, skill, embedder, references)
    wrist_refs = {}
    p = app.wait(app.pool.submit(plan, app, skill, 0, state, app.rest), [("Planning Step 1", ui.WHITE)])
    for k in range(len(sequence)):
        label = f"Step {k + 1}/{len(sequence)}: {sequence[k][0]} -> {sequence[k][1]}"
        upcoming = app.pool.submit(plan, app, skill, k + 1, after(state, p), p["above_place"]) \
            if k + 1 < len(sequence) and p["place"] is not None else None
        retries, replanned = 0, False
        while True:
            try:
                execute(app, p, label)
                break
            except PickMiss:
                replanned = True
                tried = [c for c in state[p["name"]] if any(T is p["T_base_object"] for T in c)]
                poses = relocate(app, p, skill, embedder, wrist_refs) if retries < MAX_RETRIES else None
                if poses is not None:
                    others = [c for c in state[p["name"]] if not any(c is t for t in tried)]
                    state = {**state, p["name"]: others + [poses]}
                else:
                    app.to_rest()
                    if retries >= MAX_RETRIES:
                        while True:
                            key = app.show(app.external.read_latest(), [
                                (f"{label}: the pick missed {retries + 1} times", ui.RED),
                                ("Check the scene. Enter: find the objects again and retry | Q: stop", ui.YELLOW)])
                            if key in (ui.KEY_ENTER, KEY_Q):
                                break
                        if key == KEY_Q:
                            raise Stop(f"{label}: stopped after repeated Pick Misses.") from None
                        retries = -1
                    state = detect(app, empty, skill, embedder, references)  # External Camera, from Rest Pose
                retries += 1
                p = app.wait(app.pool.submit(plan, app, skill, k, state, app.follower.read()),
                             [(f"{label}: planning again", ui.WHITE)])
        state = after(state, p)
        if upcoming is not None:
            p = app.wait(app.pool.submit(plan, app, skill, k + 1, state, p["above_place"]),
                         [("Planning", ui.WHITE)]) if replanned else app.wait(upcoming, [("Planning", ui.WHITE)])
    app.to_rest()
    return f"Done: {len(sequence)} Step(s)."


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("skill", help="Skill name (a folder in skills/)")
    add_camera_args(parser)
    args = parser.parse_args()
    settings = apply_camera_args(load_config(), args)
    folder = skills.SKILLS_DIR / args.skill
    if not (folder / "skill.json").exists():
        raise SystemExit(f"No Skill {args.skill!r} in {skills.SKILLS_DIR}; teach it with scripts/teach.py first.")
    skill = {**skills.load(folder), "folder": folder}
    if not skill["demonstrations"]:
        raise SystemExit(f"Skill {args.skill!r} has no Demonstrations yet.")

    app = App(settings)
    embedder_future = app.pool.submit(Embedder)
    try:
        empty = app.take_empty_scene()
        embedder = app.wait(embedder_future, [("Loading DINOv2", ui.WHITE)])
        references = {name: app.wait(app.pool.submit(embedder.embed, [cv2.imread(str(folder / v))
                                                                       for v in o["views"]]),
                                     [("Loading the Skill", ui.WHITE)]) for name, o in skill["objects"].items()}
        while True:
            place_objects(app, empty)
            try:
                message, colour = run(app, skill, empty, embedder, references), ui.GREEN
            except Stop as reason:
                app.to_rest()
                message, colour = str(reason), ui.RED
            print(message)
            key = None
            while key not in (ui.KEY_ENTER, KEY_Q):
                key = app.live([(message, colour), ("Enter: run again (same Empty Scene) | Q: quit", ui.YELLOW)])
            if key == KEY_Q:
                break
    except Cancelled:
        app.stop_and_hold()
    finally:
        app.close()


if __name__ == "__main__":
    main()
