"""Spike #9: how accurately does wrist stereo measure object heights, and how many view pairs does it need?

    python scripts/spikes/height_scan.py [--external N] [--wrist N] [--external-rotate DEG] [--wrist-rotate DEG]
    python scripts/spikes/height_scan.py --analyse spike_runs/height/run_NN    re-solve a saved run (no robot)

1. Arm at Rest Pose, table empty: Space takes the Empty Scene.
2. Place ~5 objects of known height outside the Scan Zone: they are outlined live; Enter starts the scan.
3. Per object, nearest first, only pan and wrist flex move: one view per PAN_OFFSETS_DEG around the object, the
   wrist camera aimed at it. Each view waits until wrist frames stop changing (SETTLE_MIN_S to SETTLE_MAX_S).
4. Back at Rest Pose the terminal asks each object's true height (mm).
5. Prints per object the height (median over all view pairs), its error, the error using only the first 1, 2, ...
   pairs (widest baseline first), and the settle times. Esc returns to rest and stops.
Needs: calibration/external_lens.json, wrist_lens.json, extrinsics.json. Runs go to spike_runs/height/ (not in git).
"""

import argparse
import itertools
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from demo_transfer import ui  # noqa: E402
from demo_transfer.board import lens_from_json  # noqa: E402
from demo_transfer.config import (  # noqa: E402
    CALIB_DIR,
    add_camera_args,
    apply_camera_args,
    check_rotation,
    load_config,
    load_json,
    save_json,
)
from demo_transfer.detect import detect_objects, table_projector  # noqa: E402
from demo_transfer.kinematics import Kinematics  # noqa: E402
from demo_transfer.motion import move_to  # noqa: E402
from demo_transfer.robot import ARM_JOINTS, Follower  # noqa: E402
from demo_transfer.stereo import object_height, triangulate  # noqa: E402

OUT = Path("spike_runs/height")
PAN_OFFSETS_DEG = (-8, -4, 0, 4, 8)  # ~1.4 cm of baseline per 4 deg at 20 cm from the base
AIM_HEIGHT_M = 0.03  # aim at this height above the object's centre
SETTLE_MIN_S, SETTLE_MAX_S = 0.3, 3.0
STILL_GREY, STILL_FRAMES = 1.5, 3  # mean grey change (0-255) between frames below this, this many frames in a row
WINDOW = "Height scan spike"
KEY_SPACE = 32
PAN, FLEX = ARM_JOINTS.index("shoulder_pan"), ARM_JOINTS.index("wrist_flex")


class Cancelled(Exception):
    pass


def next_run_dir():
    taken = [int(p.name.split("_")[1]) for p in OUT.glob("run_*") if p.name.split("_")[1].isdigit()]
    return OUT / f"run_{max(taken, default=-1) + 1:02d}"


def limits_deg(kin, joint):
    """A joint's limits in LeRobot degrees (kin.lower/upper are URDF radians with the offsets applied)."""
    return np.degrees([kin.lower[joint], kin.upper[joint]]) - np.degrees(kin.offsets[joint])


def off_axis_deg(kin, T_tool_wrist, q, target):
    T = kin.fk(q) @ T_tool_wrist
    ray = target - T[:3, 3]
    return float(np.degrees(np.arccos(np.clip(T[:3, 2] @ ray / np.linalg.norm(ray), -1, 1))))


def aim(kin, T_tool_wrist, rest, target):
    """Views of `target`: [(pose, off-axis deg)], one per PAN_OFFSETS_DEG. Only pan and wrist flex differ from rest."""
    def cost(pan, flex):
        return off_axis_deg(kin, T_tool_wrist, {**rest, "shoulder_pan": pan, "wrist_flex": flex}, target)

    (pan_lo, pan_hi), (flex_lo, flex_hi) = limits_deg(kin, PAN), limits_deg(kin, FLEX)
    flexes = np.arange(flex_lo, flex_hi, 2.0)
    _, pan0, flex0 = min((cost(p, f), p, f) for p in np.arange(pan_lo, pan_hi, 2.0) for f in flexes)
    views = []
    for offset in PAN_OFFSETS_DEG:
        pan = float(np.clip(pan0 + offset, pan_lo, pan_hi))
        fine = np.clip(np.arange(flex0 - 10, flex0 + 10, 0.25), flex_lo, flex_hi)
        error, flex = min((cost(pan, f), f) for f in fine)
        views.append(({**rest, "shoulder_pan": pan, "wrist_flex": float(flex)}, error))
    return views


def capture(settings, folder):
    lenses = {}
    for name in ("external", "wrist"):
        lenses[name] = load_json(CALIB_DIR / f"{name}_lens.json")
        check_rotation(lenses[name], settings["cameras"][name], name)
    extrinsics = load_json(CALIB_DIR / "extrinsics.json")
    to_table = table_projector(lens_from_json(lenses["external"]), extrinsics)
    kin = Kinematics(extrinsics["joint_offsets_deg"])
    T_tool_wrist = np.array(extrinsics["T_tool_wrist"])

    follower = Follower(settings["follower"]["port"], settings["follower"]["id"])
    external = ui.open_camera(settings["cameras"]["external"], "external")
    wrist = ui.open_camera(settings["cameras"]["wrist"], "wrist")
    labels = (external.label, wrist.label)
    rest, moved = follower.read(), False

    def screen(lines, external_frame=None, wrist_frame=None):
        panels = [external.read_latest() if external_frame is None else external_frame,
                  wrist.read_latest() if wrist_frame is None else wrist_frame]
        key = ui.show(WINDOW, ui.compose(panels, lines, labels))
        if key == ui.KEY_ESC:
            raise Cancelled
        return key

    def go(target, label):
        nonlocal moved
        moved = True
        move_to(follower, target, sleep=lambda s: (screen([(label, ui.WHITE)]), time.sleep(s)))

    try:
        while screen([("Rest Pose, EMPTY table. Space: take the Empty Scene | Esc: quit", ui.YELLOW)]) != KEY_SPACE:
            pass
        empty = external.async_read()
        while True:
            scene = external.async_read()
            objects = detect_objects(empty, scene, to_table)
            shown = scene.copy()
            for o in objects:
                cv2.drawContours(shown, [o["contour"]], -1, ui.GREEN, 2)
            key = screen([(f"Place objects outside the Scan Zone: {len(objects)} found | Enter: scan | Esc: quit",
                           ui.YELLOW)], external_frame=shown)
            if key == ui.KEY_ENTER and objects:
                break
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / "empty.png"), empty)
        cv2.imwrite(str(folder / "objects.png"), scene)
        for o in objects:
            o["centre"] = to_table(o["centroid"][None])[0]
            o["footprint"] = to_table(o["contour"])[:, :2]
        objects.sort(key=lambda o: np.linalg.norm(o["centre"][:2]))  # nearest first

        records = []
        for i, o in enumerate(objects):
            views = []
            for j, (pose, error) in enumerate(aim(kin, T_tool_wrist, rest, o["centre"] + [0, 0, AIM_HEIGHT_M])):
                label = f"Object {i + 1}/{len(objects)}, view {j + 1}/{len(PAN_OFFSETS_DEG)}"
                go({"shoulder_pan": pose["shoulder_pan"], "wrist_flex": pose["wrist_flex"]}, f"{label}: moving")
                start, previous, still = time.monotonic(), None, 0
                while True:
                    frame = wrist.async_read()
                    grey = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                    if previous is not None:
                        still = still + 1 if np.abs(grey - previous).mean() < STILL_GREY else 0
                    previous, elapsed = grey, time.monotonic() - start
                    screen([(f"{label}: settling {elapsed:.1f} s", ui.WHITE)], wrist_frame=frame)
                    if (elapsed >= SETTLE_MIN_S and still >= STILL_FRAMES) or elapsed >= SETTLE_MAX_S:
                        break
                name = f"object_{i}_view_{j}.png"
                cv2.imwrite(str(folder / name), frame)
                views.append({"image": name, "q_deg": follower.read(), "aim_off_axis_deg": error,
                              "settle_s": elapsed, "settled": still >= STILL_FRAMES})
            records.append({"centre": o["centre"].tolist(), "footprint": o["footprint"].tolist(), "views": views})
        go(rest, "Returning to rest")
        moved = False
    except Cancelled:
        print("Cancelled; nothing saved.")
        return False
    finally:
        if moved:
            print("Returning to rest...")
            move_to(follower, rest)
        follower.disconnect()
        external.disconnect()
        wrist.disconnect()
        cv2.destroyAllWindows()

    for i, record in enumerate(records):
        answer = input(f"Object {i + 1} (see {folder / 'objects.png'}, nearest first): true height in mm "
                       "(Enter to skip): ").strip()
        record["true_mm"] = float(answer) if answer else None
    save_json(folder / "scan.json", {"wrist_lens": lenses["wrist"], "extrinsics": extrinsics, "objects": records})
    print(f"Saved {folder}")
    return True


def analyse(folder):
    scan = load_json(folder / "scan.json")
    K, dist, _ = lens_from_json(scan["wrist_lens"])
    kin = Kinematics(scan["extrinsics"]["joint_offsets_deg"])
    T_tool_wrist, plane = np.array(scan["extrinsics"]["T_tool_wrist"]), scan["extrinsics"]["table_plane"]
    errors_by_pairs = {}
    for i, o in enumerate(scan["objects"]):
        images = [cv2.imread(str(folder / v["image"])) for v in o["views"]]
        poses = [kin.fk(v["q_deg"]) @ T_tool_wrist for v in o["views"]]
        pairs = sorted(itertools.combinations(range(len(poses)), 2),
                       key=lambda p: -np.linalg.norm(poses[p[0]][:3, 3] - poses[p[1]][:3, 3]))
        heights = [object_height(triangulate(images[a], images[b], poses[a], poses[b], K, dist),
                                 np.array(o["footprint"]), plane) for a, b in pairs]
        found = [h * 1000 for h in heights if h is not None]
        settle = [v["settle_s"] for v in o["views"]]
        print(f"\nObject {i + 1}: true {o['true_mm']} mm, {len(found)}/{len(pairs)} pairs gave a height, "
              f"aim off-axis max {max(v['aim_off_axis_deg'] for v in o['views']):.1f} deg")
        print(f"  settle s: {', '.join(f'{s:.2f}' for s in settle)}"
              f"{'' if all(v['settled'] for v in o['views']) else ' (some hit SETTLE_MAX_S)'}")
        if not found:
            continue
        print(f"  per pair mm: {', '.join(f'{h:.1f}' for h in found)}")
        print(f"  median: {np.median(found):.1f} mm" + (
            f", error {np.median(found) - o['true_mm']:+.1f} mm" if o["true_mm"] is not None else ""))
        if o["true_mm"] is not None:
            for k in range(1, len(found) + 1):
                errors_by_pairs.setdefault(k, []).append(abs(np.median(found[:k]) - o["true_mm"]))
    if errors_by_pairs:
        print("\nMean |error| over objects by pairs used (widest baseline first):")
        for k, errors in errors_by_pairs.items():
            print(f"  {k:2d} pairs: {np.mean(errors):.1f} mm (max {np.max(errors):.1f}, {len(errors)} objects)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_camera_args(parser)
    parser.add_argument("--analyse", type=Path, metavar="RUN_DIR", help="re-solve a saved run, no robot")
    args = parser.parse_args()
    if args.analyse:
        analyse(args.analyse)
        return
    folder = next_run_dir()
    if capture(apply_camera_args(load_config(), args), folder):
        analyse(folder)


if __name__ == "__main__":
    main()
