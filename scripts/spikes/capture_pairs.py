"""Spike #10: capture External Camera photo pairs (empty table, then objects) as test data.

    python scripts/spikes/capture_pairs.py [--external N] [--external-rotate DEG]

Space: take the empty-table photo, then (after placing objects) the objects photo; that saves one pair.
Repeat with different objects and lighting. Esc quits. Pairs go to tests/data/background/pair_NN/.
Keep the arm out of view and the camera still between the two photos of a pair.
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from demo_transfer import ui  # noqa: E402
from demo_transfer.config import add_camera_args, apply_camera_args, load_config  # noqa: E402

OUT = Path("tests/data/background")
KEY_SPACE = 32


def next_pair_dir():
    taken = [int(p.name.split("_")[1]) for p in OUT.glob("pair_*") if p.name.split("_")[1].isdigit()]
    return OUT / f"pair_{max(taken, default=-1) + 1:02d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_camera_args(parser)
    settings = apply_camera_args(load_config(), parser.parse_args())
    camera = ui.open_camera(settings["cameras"]["external"], "external")
    empty, saved = None, 0
    try:
        while True:
            frame = camera.read_latest()
            step = "objects on the table" if empty is not None else "the EMPTY table"
            shown = frame.copy()
            ui.draw_text(shown, [(f"Space: photo of {step} | Esc: quit", ui.YELLOW),
                                 (f"{camera.label} | pairs saved this run: {saved}", ui.WHITE)])
            key = ui.show("Capture background pairs", shown)
            if key == ui.KEY_ESC:
                break
            if key != KEY_SPACE:
                continue
            if empty is None:
                empty = frame.copy()
                continue
            folder = next_pair_dir()
            folder.mkdir(parents=True)
            cv2.imwrite(str(folder / "empty.png"), empty)
            cv2.imwrite(str(folder / "objects.png"), frame)
            print(f"Saved {folder}")
            empty, saved = None, saved + 1
    finally:
        camera.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
