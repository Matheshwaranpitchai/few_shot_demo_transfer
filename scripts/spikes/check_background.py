"""Spike #10: run the background difference on every captured photo pair and save an annotated picture.

    python scripts/spikes/check_background.py

Reads tests/data/background/pair_NN/{empty,objects}.png and writes pair_NN/found.png with each object's outline
and centre. Uses the reach filter when calibration/external_lens.json and extrinsics.json exist.
"""

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from demo_transfer.board import lens_from_json  # noqa: E402
from demo_transfer.config import CALIB_DIR, load_json  # noqa: E402
from demo_transfer.detect import detect_objects, table_projector  # noqa: E402

PAIRS = Path("tests/data/background")


def main():
    to_table = None
    if (CALIB_DIR / "external_lens.json").exists() and (CALIB_DIR / "extrinsics.json").exists():
        to_table = table_projector(lens_from_json(load_json(CALIB_DIR / "external_lens.json")),
                                   load_json(CALIB_DIR / "extrinsics.json"))
    print("Reach filter:", "on" if to_table else "off (no calibration found)")
    pairs = sorted(PAIRS.glob("pair_*"))
    if not pairs:
        raise SystemExit(f"No pairs in {PAIRS}; capture some with scripts/spikes/capture_pairs.py")
    for pair in pairs:
        empty, scene = cv2.imread(str(pair / "empty.png")), cv2.imread(str(pair / "objects.png"))
        objects = detect_objects(empty, scene, to_table)
        shown = scene.copy()
        for i, o in enumerate(objects):
            cv2.drawContours(shown, [o["contour"]], -1, (0, 220, 0), 2)
            x, y = o["centroid"].astype(int)
            cv2.circle(shown, (x, y), 4, (0, 0, 255), -1)
            cv2.putText(shown, str(i + 1), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite(str(pair / "found.png"), shown)
        print(f"{pair.name}: {len(objects)} object(s), areas {[int(o['area']) for o in objects]} px")


if __name__ == "__main__":
    main()
