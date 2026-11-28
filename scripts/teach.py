"""Teach a Skill from Demonstrations (DESIGN: Teaching).

    python scripts/teach.py SKILL [--external N] [--wrist N] [--external-rotate DEG] [--wrist-rotate DEG]

A new SKILL name starts a Skill in skills/SKILL/; an existing one gets more Demonstrations.
1. Empty Scene with the arm at Rest Pose.                2. Place the objects outside the Scan Zone (drawn).
3. Objects are found by difference; A + drag a box adds a missed one.
4. Names: typed for a new Skill (Delete drops an object). Later Demonstrations: DINOv2 names the Skill's
   objects and ignores every other object.
5. Height scan for objects without a height (pan and wrist flex only). E types a height.
6. Enter, then line the leader up with the follower (the screen says which joints are off): once it matches, the
   follower follows it and recording starts; Enter again stops recording.
7-10. Steps, roles and review: Enter keeps the Demonstration, Backspace discards it.
Esc stops the arm where it is; Enter then returns it to the Rest Pose.
Needs: calibration/ (calibrate_lens.py, calibrate_robot.py), config.json's follower and leader.
"""

import argparse
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo_transfer import skill as skills  # noqa: E402
from demo_transfer import ui  # noqa: E402
from demo_transfer.analyse import Rejected, analyse, object_pose  # noqa: E402
from demo_transfer.app import WINDOW, App, Cancelled  # noqa: E402
from demo_transfer.config import add_camera_args, apply_camera_args, load_config, save_json  # noqa: E402
from demo_transfer.detect import detect_objects, footprint  # noqa: E402
from demo_transfer.geometry import invert  # noqa: E402
from demo_transfer.match import Embedder, crop, name_objects  # noqa: E402
from demo_transfer.record import RATE_HZ, Recording, teleop_step  # noqa: E402
from demo_transfer.robot import leader_gap  # noqa: E402
from demo_transfer.scan import in_scan_zone, measure, scan_zone, views_of, wait_still  # noqa: E402
from demo_transfer.stereo import area, overlay  # noqa: E402

SCANS_DIR = Path("scans")  # every height scan, for checking it offline (not in git)
BOX_THRESHOLD = 7  # inside a box drawn around a missed object the difference threshold is halved
MAX_HEIGHT_CM = 30
NAME_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"  # names become file names
KEY_A, KEY_E, KEY_Q = ord("a"), ord("e"), ord("q")
GUIDANCE = ("Record another Demonstration only to show a new way of picking (top-down, sideways),",
            "or the object at a new place or turned so it looks different to the cameras.",
            "Repeating the same one doesn't help.")


# ----------------------------------------------------------------------------- drawing
def zone_pixels(app, zone):
    """The Scan Zone circle on the table, as External Camera pixels."""
    (cx, cy), radius = zone
    a = np.linspace(0, 2 * np.pi, 72)
    points = np.column_stack([cx + radius * np.cos(a), cy + radius * np.sin(a), np.zeros_like(a)])
    points[:, 2] = [-(app.plane[0] * x + app.plane[1] * y + app.plane[3]) / app.plane[2] for x, y, _ in points]
    T = invert(app.T_base_external)
    K, dist, _ = app.external_lens
    pixels, _ = cv2.projectPoints(points, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, dist)
    return pixels.reshape(-1, 1, 2).astype(np.int32)


def draw(image, objects, zone=None, highlight=None):
    shown = image.copy()
    if zone is not None:
        cv2.polylines(shown, [zone], True, ui.YELLOW, 2)
    for i, o in enumerate(objects):
        colour = ui.BLUE if i == highlight else ui.RED if o.get("in_zone") else ui.GREEN
        cv2.drawContours(shown, [o["contour"]], -1, colour, 4 if i == highlight else 2)
        if o.get("name"):
            x, y = o["centroid"].astype(int)
            ui.draw_text(shown[max(0, y - 40):, max(0, x - 15):], [(o["name"], colour)], scale=0.7)
    return shown


# ----------------------------------------------------------------------------- screens
def find_objects(app, empty, zone, outline):
    """Live detection while the user places objects. A + drag adds a missed object. Returns (scene, objects)."""
    added, box = [], {"armed": False, "start": None, "end": None}

    def on_mouse(event, x, y, *_):
        if not box["armed"]:
            return
        x, y = app.to_image(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            box["start"] = box["end"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and box["start"]:
            box["end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and box["start"]:
            box["end"], box["armed"] = (x, y), False
            (x0, x1), (y0, y1) = sorted((box["start"][0], x)), sorted((box["start"][1], y))
            box["start"] = None
            if x1 - x0 > 5 and y1 - y0 > 5:
                scene = app.external.async_read()
                found = detect_objects(empty[y0:y1, x0:x1], scene[y0:y1, x0:x1], threshold=BOX_THRESHOLD)
                if found:
                    o = found[0]
                    added.append({**o, "contour": o["contour"] + [x0, y0], "centroid": o["centroid"] + [x0, y0]})

    app.show(empty, [("", ui.WHITE)])  # the window must exist before it gets a mouse callback
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        scene = app.external.read_latest()
        objects = detect_objects(empty, scene, app.to_table) + added
        for o in objects:
            o["in_zone"] = in_scan_zone(app.to_table(o["contour"])[:, :2], zone)
        shown = draw(scene, objects, outline)
        if box["start"]:
            cv2.rectangle(shown, box["start"], box["end"], ui.BLUE, 2)
        lines = [(f"Place the objects outside the Scan Zone (yellow): {len(objects)} found", ui.YELLOW),
                 ("Enter: continue | A then drag: box a missed object | Esc: quit", ui.WHITE)]
        if any(o["in_zone"] for o in objects):
            lines.insert(1, ("Red objects are inside the Scan Zone: move them out, or type their height later",
                             ui.RED))
        if box["armed"]:
            lines.append(("Drag a box around the missed object", ui.BLUE))
        key = app.show(shown, lines)
        if key == KEY_A:
            box["armed"] = True
        elif key == ui.KEY_ENTER and objects:
            cv2.setMouseCallback(WINDOW, lambda *_: None)
            return app.external.async_read(), objects


def type_text(app, image, prompt, text="", allowed=None, side=None):
    """Returns the typed text on Enter, or None on Delete."""
    while True:
        key = app.show(image, [(f"{prompt}: {text}_", ui.YELLOW),
                               ("Enter: confirm | Delete: drop this object | Esc: quit", ui.WHITE)], side)
        if key == ui.KEY_ENTER and text.strip():
            return text.strip()
        if key == ui.KEY_DELETE:
            return None
        if allowed is None or key == ui.KEY_BACKSPACE or (32 <= key < 127 and chr(key) in allowed):
            text = ui.edit_text(text, key)


def type_height(app, image, prompt, side=None):
    while True:
        text = type_text(app, image, f"{prompt} (cm, 0-{MAX_HEIGHT_CM})", allowed="0123456789.", side=side)
        try:
            if text is not None and 0 <= float(text) <= MAX_HEIGHT_CM:
                return float(text) / 100
        except ValueError:
            pass


def name_all(app, scene, objects, folder, skill, embedder):
    """A new Skill: every object's name is typed (Delete drops it). Later Demonstrations: names from DINOv2 against
    the Skill's Reference Views, and objects it doesn't recognise are ignored."""
    references = {name: embedder.embed([cv2.imread(str(folder / v)) for v in o["views"]])
                  for name, o in skill["objects"].items() if o["views"]}
    if references:
        crops = [crop(scene, o["contour"]) for o in objects]
        embeddings = app.wait(app.pool.submit(embedder.embed, crops), [("Recognising objects", ui.WHITE)])
        named = [{**o, "name": name} for o, name in zip(objects, name_objects(embeddings, references), strict=True)]
        return [o for o in named if o["name"]]
    kept = []
    for i, o in enumerate(objects):
        o["name"] = type_text(app, draw(scene, objects, highlight=i), "Name of the highlighted object",
                              allowed=NAME_CHARS)
        if o["name"]:
            kept.append(o)
    return kept


def index_of(objects, o):
    return next(i for i, x in enumerate(objects) if x is o)  # list.index would compare the numpy arrays


def scan_heights(app, scene, objects, skill, heights, wrist_views):
    """Fill `heights` and `wrist_views` (by name) for objects that have no height yet."""
    todo = [o for o in objects if o["name"] not in heights and skill["objects"].get(o["name"], {}).get("height_m")
            is None]
    for o in todo:
        if o["in_zone"] and o["name"] not in heights:
            heights[o["name"]] = type_height(app, draw(scene, objects, highlight=index_of(objects, o)),
                                             f"{o['name']} is inside the Scan Zone: its height")
    todo = sorted((o for o in todo if o["name"] not in heights),
                  key=lambda o: np.linalg.norm(o["centre"][:2]))  # nearest first
    measured = {}
    for n, o in enumerate(todo):
        if o["name"] in measured:
            continue  # an identical copy: scanned once
        label = f"Height scan {n + 1}/{len(todo)}: {o['name']}"
        poses = app.wait(app.pool.submit(views_of, app.kin, app.T_tool_wrist, app.rest, o["centre"], app.plane[:3],
                                         app.wrist_lens), [(f"{label}: planning", ui.WHITE)])
        views = []
        for pose in poses:
            # wrist flex first, then pan: the gripper is lifted before it swings
            app.move({"wrist_flex": pose["wrist_flex"]}, [(f"{label}: moving", ui.WHITE)])
            app.move({"shoulder_pan": pose["shoulder_pan"]}, [(f"{label}: moving", ui.WHITE)])
            frame, _, _ = wait_still(app.wrist.async_read, lambda f, s, label=label: app.live(
                [(f"{label}: settling", ui.WHITE)]))
            views.append({"image": frame, "T": app.kin.fk(app.follower.read()) @ app.T_tool_wrist})
        wrist_views[o["name"]] = [v["image"] for v in views]
        if len(views) < 2:
            measured[o["name"]] = None  # couldn't be looked at from here: typed below
            continue
        views[0]["area"] = area(o["contour"], app.to_table, app.wrist_lens, views[0]["T"])
        obj = {"mask": mask_of(o["contour"], scene.shape), "floor": o["footprint_table"],
               "external": app.external_lens, "T_base_external": app.T_base_external}
        measured[o["name"]] = (views, app.pool.submit(measure, views, app.wrist_lens, app.plane, obj))
    if todo:
        app.to_rest()
    for name, job in measured.items():
        views, future = job or ([], None)
        height, unsure, infos = app.wait(future, [(f"Measuring {name}", ui.WHITE)]) if future else (None, True, [])
        save_scan(name, views, height, unsure, infos)
        image = draw(scene, objects, highlight=next(i for i, o in enumerate(objects) if o["name"] == name))  # noqa: B023
        # beside it: view 1 with the pixels the height came from, coloured by height (blue table, red top)
        measured_from = next((i for i in infos if "map" in i), {})
        side = overlay(views[0]["image"], measured_from, app.wrist_lens, height) if views else None
        if height is None:
            problem = next((i["problem"] for i in infos if i.get("problem")), "not enough views")
            heights[name] = type_height(app, image, f"No height for {name} ({problem}): type it", side)
            continue
        while True:
            key = app.show(image, [(f"{name}: {height * 100:.1f} cm" + (" (unsure)" if unsure else ""),
                                    ui.YELLOW if unsure else ui.GREEN),
                                   ("Enter: accept | E: type the height | Esc: quit", ui.WHITE)], side)
            if key == ui.KEY_ENTER:
                heights[name] = height
                break
            if key == KEY_E:
                heights[name] = type_height(app, image, f"Height of {name}", side)
                break


def save_scan(name, views, height, unsure, infos):
    """Every height scan to scans/<time>_<name>/ (views, camera poses, each pair's details), to re-check it offline."""
    folder = SCANS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    for k, view in enumerate(views):
        cv2.imwrite(str(folder / f"view_{k}.png"), view["image"])
    save_json(folder / "scan.json", {"height_m": height, "unsure": unsure,
                                     "T_base_wrist": [v["T"].tolist() for v in views],
                                     "pairs": [{k: v for k, v in i.items() if k != "map"} for i in infos]})
    print(f"{name}: height {height}, unsure {unsure}, saved {folder}")


def mask_of(contour, shape):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.asarray(contour, np.int32).reshape(-1, 1, 2)], 255)
    return mask


def record(app, folder):
    while app.live([("Enter: link the leader arm and start the Demonstration | Esc: quit", ui.YELLOW)]) != ui.KEY_ENTER:
        pass
    while gap := leader_gap(app.leader.read(), app.follower.read()):  # no jump when the leader takes over
        app.live([("Move the leader to match the follower: " + "  ".join(f"{j} {d:+.0f}" for j, d in gap.items()),
                   ui.YELLOW)])
    app.moved = True
    recording, start = Recording(folder), time.monotonic()
    try:
        while True:
            tick = time.monotonic()
            follower, leader, load = teleop_step(app.follower, app.leader)
            wrist, external = app.wrist.read_latest(), app.external.read_latest()
            recording.add(tick, follower, leader, load, wrist, external)
            key = app.show(external, [(f"Recording {tick - start:.1f} s | Enter: stop | Esc: stop the arm", ui.RED)],
                           side=wrist)
            if key == ui.KEY_ENTER:
                break
            time.sleep(max(0.0, 1 / RATE_HZ - (time.monotonic() - tick)))
    finally:
        recording.close()
    app.to_rest()  # the leader is unlinked: Review happens at Rest Pose
    return recording


def review(app, scene, objects, steps):
    lines = [(f"Step {i + 1}: {s['picked']} -> {s['target']}", ui.GREEN) for i, s in enumerate(steps)]
    while True:
        key = app.show(draw(scene, objects), lines + [("Enter: keep this Demonstration | Backspace: discard it",
                                                       ui.WHITE)])
        if key in (ui.KEY_ENTER, ui.KEY_BACKSPACE):
            return key == ui.KEY_ENTER


def save(name, folder, skill, plane, scene, objects, heights, wrist_views, steps, recording):
    """Store the kept Demonstration; creates the Skill on its first one. Returns (folder, Demonstration number)."""
    if folder is None:
        folder, created = skills.create(name)
        skill.update(created)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    scene_path = skills.save_image(folder, f"images/scene_{stamp}.png", scene)
    for i, o in enumerate(objects):
        entry = skill["objects"].setdefault(o["name"], {"height_m": None, "views": [], "wrist_views": [],
                                                        "outline": object_pose(o["footprint"], plane)[1]})
        if entry["height_m"] is None:
            entry["height_m"] = heights.get(o["name"])
        entry["views"].append(skills.save_image(folder, f"images/{o['name']}_external_{stamp}_{i}.png",
                                                crop(scene, o["contour"])))
        # for run.py's DINO look: the whole picture, the object's mask in it, and its footprint area
        mask = skills.save_image(folder, f"images/{o['name']}_mask_{stamp}_{i}.png", mask_of(o["contour"], scene.shape))
        entry.setdefault("looks", []).append({"scene": scene_path, "mask": mask})
        entry.setdefault("floor_mm2", []).append(float(cv2.contourArea(
            (np.asarray(o["footprint"]) * 1000).astype(np.float32).reshape(-1, 1, 2))))
        for k, image in enumerate(wrist_views.pop(o["name"], [])):
            entry["wrist_views"].append(skills.save_image(folder, f"images/{o['name']}_wrist_{k}.png", image))
    for i, step in enumerate(steps):
        step["wrist_view"] = skills.save_image(folder, f"images/demo_{stamp}_step_{i + 1}.png",
                                               recording.wrist_frame(step.pop("pre_pick_index")))
    return folder, skills.add_demonstration(folder, skill, {"steps": steps})


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("skill", help="Skill name (a folder in skills/)")
    add_camera_args(parser)
    args = parser.parse_args()
    settings = apply_camera_args(load_config(), args)
    folder = skills.SKILLS_DIR / args.skill
    skill = skills.load(folder) if folder.exists() else {"name": args.skill, "objects": {}, "demonstrations": []}
    folder = folder if folder.exists() else None  # created with the first kept Demonstration
    print(f"{'Adding to' if folder else 'New'} Skill {args.skill!r}: {len(skill['demonstrations'])} Demonstrations.")

    app = App(settings, leader=True)
    embedder = app.pool.submit(Embedder)  # ~8 s, while the user sets up the scene
    try:
        empty = app.take_empty_scene()
        zone = scan_zone(app.kin, app.rest)
        outline = zone_pixels(app, zone)
        heights, wrist_views = {}, {}
        while True:
            scene, objects = find_objects(app, empty, zone, outline)
            objects = name_all(app, scene, objects, folder, skill, app.wait(embedder, [("Loading DINOv2", ui.WHITE)]))
            if not objects:
                continue
            for o in objects:
                o["footprint_table"] = app.to_table(o["contour"])[:, :2]
                o["centre"] = app.to_table(o["centroid"][None])[0]
            scan_heights(app, scene, objects, skill, heights, wrist_views)
            for o in objects:  # what it stands on: the outline cast at the table and at its top, overlapped
                height = heights.get(o["name"], skill["objects"].get(o["name"], {}).get("height_m")) or 0.0
                o["footprint"] = footprint(o["contour"], app.to_table, height)
            tmp = Path("skills") / f".recording_{args.skill}"
            shutil.rmtree(tmp, ignore_errors=True)
            recording = record(app, tmp)
            try:
                steps = analyse(recording.arrays(), objects, app.kin, app.plane)
                if skill["demonstrations"]:
                    first = skills.step_sequence(skill["demonstrations"][0])
                    if [(s["picked"], s["target"]) for s in steps] != first:
                        raise Rejected("Its Steps differ from the Skill's: " +
                                       " then ".join(f"{p} -> {t}" for p, t in first))
            except Rejected as reason:
                while app.show(draw(scene, objects), [(f"Rejected: {reason}", ui.RED),
                                                      ("Enter: set up and record again", ui.WHITE)]) != ui.KEY_ENTER:
                    pass
                shutil.rmtree(tmp, ignore_errors=True)
                continue
            if review(app, scene, objects, steps):
                folder, number = save(args.skill, folder, skill, app.plane, scene, objects, heights, wrist_views,
                                      steps, recording)
                print(f"Saved Demonstration {number} in {folder}")
            shutil.rmtree(tmp, ignore_errors=True)
            lines = [(line, ui.WHITE) for line in GUIDANCE] + [
                ("Enter: set up another Demonstration (same Empty Scene) | Q: finish", ui.YELLOW)]
            key = None
            while key not in (ui.KEY_ENTER, KEY_Q):
                key = app.live(lines)
            if key == KEY_Q:
                break
    except Cancelled:
        app.stop_and_hold()
    finally:
        app.close()


if __name__ == "__main__":
    main()
