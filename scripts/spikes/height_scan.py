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
from demo_transfer.robot import Follower  # noqa: E402
from demo_transfer.scan import AIM_HEIGHT_M, PAN_OFFSETS_DEG, measure_height, plan_views, wait_still  # noqa: E402

OUT = Path("spike_runs/height")
WINDOW = "Height scan spike"
KEY_SPACE = 32


class Cancelled(Exception):
    pass


def next_run_dir():
    taken = [int(p.name.split("_")[1]) for p in OUT.glob("run_*") if p.name.split("_")[1].isdigit()]
    return OUT / f"run_{max(taken, default=-1) + 1:02d}"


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
            for j, (pose, error) in enumerate(plan_views(kin, T_tool_wrist, rest, o["centre"] + [0, 0, AIM_HEIGHT_M])):
                label = f"Object {i + 1}/{len(objects)}, view {j + 1}/{len(PAN_OFFSETS_DEG)}"
                go({"shoulder_pan": pose["shoulder_pan"], "wrist_flex": pose["wrist_flex"]}, f"{label}: moving")
                frame, elapsed, settled = wait_still(wrist.async_read, lambda f, s, label=label: screen(
                    [(f"{label}: settling {s:.1f} s", ui.WHITE)], wrist_frame=f))
                name = f"object_{i}_view_{j}.png"
                cv2.imwrite(str(folder / name), frame)
                views.append({"image": name, "q_deg": follower.read(), "aim_off_axis_deg": error,
                              "settle_s": elapsed, "settled": settled})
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
        _, heights = measure_height(images, poses, o["footprint"], plane, K, dist)
        found = [h * 1000 for h in heights if h is not None]
        settle = [v["settle_s"] for v in o["views"]]
        print(f"\nObject {i + 1}: true {o['true_mm']} mm, {len(found)}/{len(heights)} pairs gave a height, "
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
