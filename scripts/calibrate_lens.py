"""Lens calibration with a hand-held ChArUco board (used for the external camera).

The user moves the board while the live view guides them through a checklist: the
board in each cell of a 3x3 grid over the image, and tilted in four directions.
A view is captured automatically once the board has been held still for 0.2 s in a
pose that differs from the views already captured. The wrist camera's lens is
calibrated during `calibrate_robot` instead, where the robot moves the camera.

Usage:  python scripts/calibrate_lens.py [--camera external|wrist]
Output: calibration/<camera>_lens.json and the captured images in calibration/<camera>_lens_images/
"""

# ---------------------------------------------------------------------------------------------
# FUNCTIONS IN THIS FILE
# view_targets(board, corners, ids, image_size) -> set of target names
#   - Which checklist targets a captured view ticks.
#   - Its 3x3 grid cell (from the mean corner) and any tilt over 25 deg.
#   - Called by: run (after each capture). Calls: board.pose, geometry.transform_points.
# instruction(target) -> text
#   - The yellow instruction line for the next target.
#   - Called by: run (every frame).
# draw_grid(image, target)
#   - Grey 3x3 grid, the target cell in yellow.
#   - Called by: run (every frame).
# run(camera_name, settings)
#   - The live loop: read frame, detect, auto-capture, draw, read keys.
#   - Afterwards: calibrate and save calibration/<camera>_lens.json.
#   - Called by: main.
#   - Calls: board.Board / detect / calibrate_lens, board.lens_to_json, config.save_json.
#   - Calls: ui.open_camera / HoldDetector / corner_motion / draw_* / show.
# main()
#   - Command line (--camera, --external N, ...), loads config, starts run.
#   - Called by: `python scripts/calibrate_lens.py`.
# The saved lens is used later by: calibrate_robot, record, segment, replay.
# ---------------------------------------------------------------------------------------------

# WHAT THIS FILE DOES
# - Lens calibration finds K and dist for one camera.
#   - K: the camera's focal length and image centre, in pixels (see run, "What K is").
#   - dist: how the lens bends straight lines near the image edges.
# - The maths is board.calibrate_lens (cv2.calibrateCamera).
# - This file is the live screen that collects the board photos ("views") it needs.
# - Good views must differ from each other:
#   - The board all over the image: the edges are where the lens bends most.
#   - The board tilted: a board always facing the camera can't tell a longer focal length
#     from a board that is just farther away. Tilting makes the two look different.
#   - 20 photos of one pose would add nothing. Hence the checklist: 9 places + 4 tilts.
# - Capture is automatic. A frame is saved when the board is:
#   - found,
#   - not too close to a view already captured,
#   - held still for 0.2 s (still = sharp, no motion blur).
# - It finishes at 20 views with the checklist done, or on Enter with at least 10 views.
# - Then: calibrate, save calibration/<camera>_lens.json, print the RMS (< 1 px is good).
# - The text in triple quotes above is the "docstring". main() shows it as the --help text.

import argparse  # command-line options (--camera wrist)
import shutil  # shutil.rmtree: delete a folder with everything in it
import sys
import time  # time.monotonic: the clock for the capture flash
from pathlib import Path

import cv2
import numpy as np

# - Run as a plain script, so put the repo root on the import path first.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo_transfer import ui  # noqa: E402
from demo_transfer.board import Board, lens_to_json  # noqa: E402
from demo_transfer.config import CALIB_DIR, add_camera_args, apply_camera_args, load_config, save_json  # noqa: E402
from demo_transfer.geometry import transform_points  # noqa: E402

TARGET_VIEWS = 20  # captures before calibrating automatically
MIN_VIEWS = 10  # minimum for finishing early with Enter
NEW_VIEW_FRACTION = 0.03  # a new view must move corners by 3% of the image diagonal
TILT_DEG = 25.0  # tilt needed to tick off a tilt target

# The 9 cells of the 3x3 grid:
# - In reading order, row by row: index 0 = top-left, 4 = centre, 8 = bottom-right.
# - A cell's index = 3 * row + column (row and column are 0, 1 or 2).
CELL_NAMES = ["top-left", "top", "top-right", "left", "centre", "right",
              "bottom-left", "bottom", "bottom-right"]
# A dict {key: value}: each tilt target -> the word shown in its instruction.
TILT_EDGES = {"tilt-left": "LEFT", "tilt-right": "RIGHT", "tilt-top": "TOP", "tilt-bottom": "BOTTOM"}


def view_targets(board, corners, ids, image_size):
    """Checklist targets this view satisfies: its grid cell, and any strong tilt."""
    # Inputs:
    # - corners (N, 2) pixels and ids (N,) of one captured view.
    # - image_size = (width, height) = (1280, 720).
    # - Unpacking: the 2-item tuple goes into two names, w = 1280, h = 720.
    w, h = image_size
    # Where the board is in the image = the average of its corner pixels:
    # - corners.mean(axis=0) averages down the rows, i.e. over the N corners.
    # - (N, 2) -> (2,) = one (x, y) pixel, unpacked into cx, cy.
    # - Example: cx = 1000, cy = 100 -> near the top right.
    cx, cy = corners.mean(axis=0)
    # Which grid cell that pixel is in (example cx = 1000, cy = 100):
    # - Column: the image width split into 3 equal parts.
    #   - 3 * cx / w = how many thirds of the width cx is from the left edge: 3 * 1000 / 1280 = 2.34.
    #   - int() drops the fraction: 2.34 -> 2 = right column (0 = left, 1 = middle, 2 = right).
    #   - min(2, ...): only cx = w exactly would give 3; this keeps it at 2.
    # - Row: the same with the height: 3 * 100 / 720 = 0.42 -> 0 = top row.
    # - Cell index = 3 * row + column = 3 * 0 + 2 = 2 -> CELL_NAMES[2] = "top-right".
    #   - 3 * row skips the 3 cells of each row above; + column moves along the row.
    # - {item} (curly brackets, no colon) makes a set: a collection without duplicates.
    targets = {CELL_NAMES[3 * min(2, int(3 * cy / h)) + min(2, int(3 * cx / w))]}

    # Rough board pose with a guessed focal length; good enough to judge tilt direction.
    # Why a guess:
    # - board.pose needs K, but K is what we are calibrating, so it isn't known yet.
    # How the guess is made:
    # - Focal length = 0.6 * width. That matches a lens seeing 80 deg across:
    #   - Half the width (640 px) spans half the view (40 deg): f = 640 / tan(40 deg) = 763 = 0.6 * 1280.
    #   - Ours turned out 683 (86 deg across); most webcams see 60-90 deg.
    # - Image centre = the image middle (w / 2, h / 2). Ours: (659, 348) vs the guess (640, 360).
    # - dist = np.zeros(5): pretend the lens bends nothing.
    # Why that is enough:
    # - We only need "tilted more than 25 deg, and which way".
    # - Checked on the 28 saved views: guessed vs real K differ by at most 8 deg in tilt.
    K_guess = np.array([[0.6 * w, 0, w / 2], [0, 0.6 * w, h / 2], [0, 0, 1]])
    # pose returns (T_camera_board, rms); `_` ignores the rms.
    T_camera_board, _ = board.pose(corners, ids, K_guess, np.zeros(5))
    if T_camera_board is not None:
        # The seen corners in the camera's frame, in metres:
        # - Camera x = right in the image, y = down, z = straight ahead (distance).
        # - (N, 3) board points -> (N, 3) camera points.
        points = transform_points(T_camera_board, board.corner_points[ids])
        # Fit depth as a plane z = a + b*x + c*y; the slopes give the tilt about each image axis.
        # - Goal: a, b, c such that a + b * x + c * y is as close as possible to each corner's z.
        #   - a = the depth at x = y = 0.
        #   - b = how much farther the board gets per metre to the right.
        #   - c = how much farther it gets per metre downwards.
        #   - b = c = 0: the board faces the camera.
        # - As a matrix: A @ (a, b, c) ~ z, where row k of A is (1, x_k, y_k).
        #   - np.ones(len(points)): N ones (they multiply a).
        #   - points[:, 0]: every row, column 0 = all x. points[:, 1] = all y.
        #   - np.column_stack puts the three (N,) lists side by side -> A (N, 3).
        A = np.column_stack([np.ones(len(points)), points[:, 0], points[:, 1]])
        # - np.linalg.lstsq(A, z) = "least squares": the (a, b, c) with the smallest total squared miss.
        #   - It returns 4 things; [0] is the solution (3,).
        #   - Unpacked into _ (a, not needed), slope_x (b), slope_y (c).
        #   - rcond=None: use the current default (silences a warning).
        _, slope_x, slope_y = np.linalg.lstsq(A, points[:, 2], rcond=None)[0]
        # - A slope is "farther per across"; np.arctan turns it into an angle (radians).
        # - np.degrees turns radians into degrees. Both work on the two slopes at once.
        # - Example: slope 0.5 -> 26.6 deg.
        tilt_x, tilt_y = np.degrees(np.arctan([slope_x, slope_y]))
        # - Negative slope_x: depth shrinks to the right, so the left side is farther.
        if tilt_x < -TILT_DEG:
            targets.add("tilt-left")  # left side farther from the camera
        if tilt_x > TILT_DEG:
            targets.add("tilt-right")
        # - Image y points down, so negative slope_y: the top side is farther.
        if tilt_y < -TILT_DEG:
            targets.add("tilt-top")
        if tilt_y > TILT_DEG:
            targets.add("tilt-bottom")
    return targets


def instruction(target):
    # - The yellow instruction line for the next unticked target.
    # - target None = everything ticked.
    if target is None:
        return "Checklist done: keep showing new positions and angles"
    # - `in` on a dict checks its keys: "tilt-left" in TILT_EDGES -> True.
    if target in TILT_EDGES:
        # - f-string: {TILT_EDGES[target]} puts the dict's value ("LEFT") into the text.
        return f"Tilt the board so its {TILT_EDGES[target]} side is farther from the camera"
    # - .upper(): "top-left" -> "TOP-LEFT".
    return f"Move the board to the {target.upper()} of the image (facing the camera)"


def draw_grid(image, target):
    # - Draws the 3x3 grid in grey, and the target cell (if the target is a cell) in yellow.
    # - Draws into `image` itself: OpenCV drawing functions change the array they get.
    # - image.shape is (height, width, 3); [:2] takes the first two -> h, w.
    h, w = image.shape[:2]
    # - The two inner lines in each direction, at 1/3 and 2/3 (i = 1, 2).
    for i in (1, 2):
        # - // = whole-number division. Pixel positions must be whole: 1280 * 1 // 3 = 426.
        # - cv2.line(image, start (x, y), end (x, y), colour, thickness in px).
        # - Colours are (blue, green, red); (90, 90, 90) = grey.
        # - This one is vertical: from the top (y = 0) to the bottom (y = h).
        cv2.line(image, (w * i // 3, 0), (w * i // 3, h), (90, 90, 90), 1)
        # - Horizontal, across the whole width.
        cv2.line(image, (0, h * i // 3), (w, h * i // 3), (90, 90, 90), 1)
    if target in CELL_NAMES:
        # - CELL_NAMES.index("top-right") = 2, its position in the list.
        # - divmod(2, 3) gives (whole-number division, remainder) = (0, 2) -> row 0, column 2.
        row, col = divmod(CELL_NAMES.index(target), 3)
        # - cv2.rectangle(image, top-left corner, bottom-right corner, colour, thickness 3 px).
        cv2.rectangle(image, (w * col // 3, h * row // 3), (w * (col + 1) // 3, h * (row + 1) // 3),
                      ui.YELLOW, 3)


def run(camera_name, settings):
    # Inputs:
    # - camera_name: "external" or "wrist".
    # - settings: the whole config (a dict of dicts).
    # What K is (the result of all this):
    # - A 3x3 matrix with 4 numbers that describe the camera as an ideal pinhole camera.
    # - fx, fy = focal length in pixels: how big things appear.
    #   - Something 1 m to the side at 1 m distance lands fx pixels from the centre.
    #   - Ours: fx = 683, fy = 684 (almost equal: the pixels are square).
    # - cx, cy = the image centre: the pixel straight in front of the lens.
    #   - Ours: (659, 348), close to the middle (640, 360) but not exactly.
    # - dist (5 numbers) then adds the lens's bending on top of the pinhole model.
    board = Board(settings["board"])
    # - Opens the USB camera (settings["cameras"]["external"]: index, size, fps, rotation).
    camera = ui.open_camera(settings["cameras"][camera_name], camera_name)
    # - Tracks "has the board been still for 0.2 s?" across frames (see ui.HoldDetector).
    hold = ui.HoldDetector()
    # Three names set at once:
    # - views = []: the (corners, ids) of every capture.
    # - captured_points = []: all their corner pixels, drawn as blue dots (shows covered areas).
    # - done = set(): ticked targets. An empty {} would make a dict, so an empty set needs set().
    views, captured_points, done = [], [], set()
    # - list + list joins them: 9 cell names, then the 4 tilt names (list(dict) = its keys).
    # - 13 targets, in the order they are asked for.
    checklist = CELL_NAMES + list(TILT_EDGES)
    # - Path / "text" joins paths: calibration/external_lens_images.
    image_dir = CALIB_DIR / f"{camera_name}_lens_images"
    # - Delete the images of an earlier calibration. ignore_errors=True: fine if it doesn't exist.
    # - Make the folder fresh. parents=True: also make calibration/ if it is missing.
    shutil.rmtree(image_dir, ignore_errors=True)
    image_dir.mkdir(parents=True)
    # - Time until which a green border "flashes" after a capture (0.0 = no flash).
    flash_until = 0.0
    # try ... finally:
    # - The finally block runs however the try block ends: break, return, an error or Ctrl+C.
    # - So the camera is always released and the window closed.
    try:
        # - One pass = one camera frame.
        # - Leaves by `break` (finished) or `return` (Esc).
        while True:
            frame = camera.async_read()  # waits for a new frame, so each check sees fresh data
            # - frame.shape = (720, 1280, 3) = (height, width, colours).
            # - OpenCV wants sizes as (width, height).
            image_size = (frame.shape[1], frame.shape[0])
            corners, ids = board.detect(frame)  # (None, None) if fewer than 15 corners
            # The next target to ask for = the first checklist item not yet done:
            # - (t for t in checklist if t not in done) is a "generator".
            #   - Like a list comprehension, but it makes its items one at a time, on request.
            # - next(generator, None) takes the first item, or None if there is none (all done).
            target = next((t for t in checklist if t not in done), None)

            # How far the corners must be from every captured view to count as new:
            # - np.hypot(w, h) = sqrt(w*w + h*h) = the image diagonal: 1468 px for 1280 x 720.
            # - *image_size unpacks the tuple into two arguments.
            # - 3% of 1468 = 44 px.
            min_motion = NEW_VIEW_FRACTION * np.hypot(*image_size)
            # Three cases. Each sets `status` = (text, colour) for the third text line.
            if ids is None:
                # - Case 1: board not found. Restart the hold timer.
                hold.reset()
                status = ("Show the board to the camera", ui.RED)
            # - Case 2: this pose is (almost) already captured.
            #   - ui.corner_motion: RMS pixel distance over the corners both views saw.
            #   - Checked against every captured view; `for ... in views` unpacks each pair.
            #   - any(...) is True if at least one is closer than min_motion.
            elif any(ui.corner_motion(ids, corners, saved_ids, saved_corners) < min_motion
                     for saved_corners, saved_ids in views):
                hold.reset()
                status = ("Already captured here: move or tilt the board", ui.YELLOW)
            else:
                # - Case 3: a new pose. Count how long it has been still.
                #   - progress goes 0 -> 1 over 0.2 s.
                #   - It restarts at 0 whenever the corners move more than 2 px.
                progress = hold.update(corners, ids)
                # - {progress:.0%} formats 0.5 as "50%".
                status = (f"Hold still... {progress:.0%}", ui.GREEN)
                if progress >= 1.0:
                    # Capture:
                    # - cv2.imwrite(path, image) saves it. .png = lossless, no blur on the corners.
                    # - {len(views):03d}: 3 digits with leading zeros (7 -> "007"), so files sort in order.
                    # - str(...): imwrite wants text, not a Path.
                    cv2.imwrite(str(image_dir / f"view_{len(views):03d}.png"), frame)
                    views.append((corners, ids))  # one (corners, ids) tuple per view
                    # - .extend adds each corner row (2,) to the list as its own item.
                    # - .append would add the whole array as one item.
                    captured_points.extend(corners)
                    # - done |= ...: add every target this view ticks (set union, like += for numbers).
                    done |= view_targets(board, corners, ids, image_size)
                    hold.reset()  # the next capture needs a new hold
                    # - time.monotonic(): seconds on a clock that only goes forward.
                    # - Unlike the wall clock, it never jumps (time zones, clock changes).
                    # - Flash for 0.3 s.
                    flash_until = time.monotonic() + 0.3
                    # - Recompute: this capture may have ticked the current target.
                    target = next((t for t in checklist if t not in done), None)
                    status = ("Captured!", ui.GREEN)

            # - Finished automatically: enough views and the whole checklist ticked.
            if len(views) >= TARGET_VIEWS and target is None:
                break

            # Drawing:
            # - On a copy, so the drawings never end up in a saved image.
            shown = frame.copy()
            draw_grid(shown, target)
            ui.draw_captured(shown, captured_points)  # blue dots: corners already captured
            ui.draw_live_corners(shown, corners)  # green circles: the corners seen now
            if time.monotonic() < flash_until:
                # - A green border round the whole image, 12 px thick, for 0.3 s after a capture.
                # - The last pixel is at width - 1 (pixels count from 0).
                cv2.rectangle(shown, (0, 0), (image_size[0] - 1, image_size[1] - 1), ui.GREEN, 12)
            # Four text lines at the top-left, each (text, colour):
            # - Line 1: two f-strings side by side are joined into one text by Python.
            #   - done & set(checklist): set intersection = ticked targets that are on the checklist.
            # - Line 2: the instruction. Line 3: the status. Line 4: the keys.
            ui.draw_text(shown, [
                (f"{camera_name} lens (camera {camera.index_or_path}) | views {len(views)}/{TARGET_VIEWS} | "
                 f"checklist {len(done & set(checklist))}/{len(checklist)}", ui.WHITE),
                (instruction(target), ui.YELLOW),
                status,
                ("Enter: finish now | Esc: quit without saving", ui.WHITE),
            ])
            # - Show the picture and read a key (-1 if none was pressed this frame).
            key = ui.show(f"Lens calibration ({camera_name})", shown)
            if key == ui.KEY_ESC:
                # - return leaves run() at once; `finally` still releases the camera first.
                # - Images already captured stay in image_dir (deleted on the next run).
                print("Cancelled; nothing saved.")
                return
            if key == ui.KEY_ENTER:
                if len(views) >= MIN_VIEWS:
                    break
                print(f"Need at least {MIN_VIEWS} views to finish (have {len(views)}).")
    finally:
        camera.disconnect()
        cv2.destroyAllWindows()  # close the OpenCV window

    # After the loop:
    # - Only reached after `break` (Esc returned above).
    # - image_size is the last frame's size.
    K, dist, rms = board.calibrate_lens(views, image_size)
    path = CALIB_DIR / f"{camera_name}_lens.json"
    # - The camera's rotation is saved with the lens: the fit only fits images turned the same way.
    # - Checked later by config.check_rotation.
    save_json(path, lens_to_json(K, dist, rms, image_size, len(views), settings["cameras"][camera_name]["rotation"]))
    # - {rms:.3f}: 3 decimals. Ours: 0.308 px.
    print(f"Saved {path} | {len(views)} views | reprojection RMS {rms:.3f} px")
    if rms > 1.0:
        print("RMS above 1 px: check focus, lighting and that the board is flat, then recalibrate.")


def main():
    # - The entry point: `python scripts/calibrate_lens.py` runs this.
    # - ArgumentParser reads the command line.
    #   - description=__doc__: --help prints the docstring.
    #   - RawDescriptionHelpFormatter keeps the docstring's line breaks as written.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # - --camera external|wrist. choices: any other value is refused. default if not given.
    parser.add_argument("--camera", choices=["external", "wrist"], default="external")
    # - Adds --external N, --wrist N (camera index) and --external-rotate / --wrist-rotate DEG.
    add_camera_args(parser)
    # - Reads the actual command line -> args.camera, args.external, ... (None if not given).
    args = parser.parse_args()
    # - load_config(): config.json merged over the defaults in config.py.
    # - apply_camera_args puts any command-line index/rotation into it.
    run(args.camera, apply_camera_args(load_config(), args))


# - __name__ is "__main__" only when this file is run directly (python scripts/calibrate_lens.py).
# - When another file imports it, it isn't, so importing never starts a calibration.
if __name__ == "__main__":
    main()
