"""Camera-to-robot calibration, hands-free once started.

1. The user places the ChArUco board where the guide shows (flat, in front of the
   robot, visible to the external camera) and presses Enter.
2. The robot visits ~40 viewpoints above the board (see viewpoints.py). At each one it
   waits 2 s for the arm to stop swinging, then until the arm and the wrist image are
   still for 0.5 s, then captures the wrist image and the measured joint angles.
3. The robot returns to the pose it started in (its rest pose).
4. Solve (OpenCV, plus a small least-squares refinement):
   - wrist lens intrinsics from the captured wrist images
   - robot-world/hand-eye calibration: T_base_board and T_tool_wrist, then refined together
     with small zero-offset corrections for shoulder lift, elbow and wrist flex (the arm
     model's zeros differ from LeRobot's by a few degrees); inconsistent views are dropped
   - the external camera's view of the same board: T_base_external = T_base_board @ T_external_board^-1
   - the table plane, from the board plane

Usage:  python scripts/calibrate_robot.py               capture, then solve
        python scripts/calibrate_robot.py --solve-only  re-solve the last capture (no robot needed)
Needs:  calibration/external_lens.json (run scripts/calibrate_lens.py first); the arm resting.
Output: calibration/wrist_lens.json, calibration/extrinsics.json (previous ones kept in calibration/backups/);
        raw capture in calibration/robot_views/
"""

import argparse
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a plain script

from demo_transfer import ui  # noqa: E402
from demo_transfer.board import Board, lens_from_json, lens_to_json  # noqa: E402
from demo_transfer.config import (  # noqa: E402
    CALIB_DIR,
    add_camera_args,
    apply_camera_args,
    check_rotation,
    load_config,
    load_json,
    save_json,
)
from demo_transfer.geometry import from_rvec, invert, make_T, transform_points  # noqa: E402
from demo_transfer.kinematics import TOOL_LINK, Kinematics  # noqa: E402
from demo_transfer.motion import move_to  # noqa: E402
from demo_transfer.robot import ARM_JOINTS, Follower  # noqa: E402
from demo_transfer.viewpoints import plan_views  # noqa: E402

VIEWS_DIR = CALIB_DIR / "robot_views"
MIN_GOOD_VIEWS = 10  # fewer usable views than this and the solve is not trusted
SETTLE_S = 2.0  # the arm keeps swinging after a move (the encoders barely see it); wait this long first
SETTLE_DEG = 0.3  # joints count as still when they move less than this between frames
HOLD_S, HOLD_PX = 0.5, 1.0  # then the wrist view must stay within HOLD_PX (RMS) for HOLD_S
VIEW_TIMEOUT_S = 6.0  # skip a viewpoint if no still board view arrives within this time (after settling)
FIT_JOINTS = (1, 2, 3)  # zero offsets fitted: shoulder lift, elbow, wrist flex (pan and roll are
# not observable: a pan offset only turns the board around the base, a roll offset only turns the mount)
OUTLIER_FACTOR, OUTLIER_FLOOR_PX = 2.0, 3.0  # views worse than this x median (and the floor) are dropped
MAX_FITTED_DEG = 10.0  # warn if a fitted offset correction is larger than this
BOARD_MOVED_MM = 2.0  # the board must not move between the start and the end of the run
BASE_BOTTOM_Z_M = -0.0024  # underside of the SO-101 base in the URDF base frame (from the base mesh)
WINDOW = "Robot calibration"


class Cancelled(Exception):
    pass


class Arm:
    """Our Follower with the calls this script was written against: 5 arm joints as an array in follower
    degrees, conversion to URDF radians with the joint offsets, and smooth moves that keep the window updating."""

    def __init__(self, settings):
        self.follower = Follower(settings["port"], settings["id"])
        self.offsets = np.array([settings["joint_offsets_deg"][joint] for joint in ARM_JOINTS])

    def connect(self):
        pass  # Follower connects when created

    def read(self):
        q = self.follower.read()
        return np.array([q[joint] for joint in ARM_JOINTS])

    def to_urdf(self, q_deg):
        return np.radians(np.asarray(q_deg) + self.offsets)

    def from_urdf(self, q_rad):
        return np.degrees(np.asarray(q_rad)) - self.offsets

    def move_to(self, target_deg, tick=None):
        def wait(seconds):
            if tick:
                tick()  # may raise Cancelled (Esc)
            time.sleep(seconds)

        move_to(self.follower, dict(zip(ARM_JOINTS, map(float, target_deg), strict=True)), sleep=wait)

    def disconnect(self):
        """Disconnecting turns torque off, so only call this with the arm resting."""
        try:
            self.follower.disconnect()
        except RuntimeError as error:  # e.g. a servo in overload protection refuses commands
            print(f"Could not turn the follower's torque off cleanly ({error}). "
                  "Switch the follower's power off and on before the next run.")


# ----------------------------------------------------------------------------- display

def placement_guide(board, placement_mm, size=(640, 480)):
    """Top-view sketch (1 px = 1 mm) of where the board goes relative to the robot."""
    w, h = size
    image = np.full((h, w, 3), 40, np.uint8)
    base = (w // 2, h - 20)  # the pan axis
    centre = (base[0] - int(placement_mm["left"]), base[1] - int(placement_mm["forward"]))
    half_across, half_forward = int(board.width_m * 500), int(board.height_m * 500)
    square = int(board.width_m * 1000 / board.board.getChessboardSize()[0])
    for row in range(-half_forward, half_forward, square):
        for col in range(-half_across, half_across, square):
            if ((row + half_forward) // square + (col + half_across) // square) % 2 == 0:
                cv2.rectangle(image, (centre[0] + col, centre[1] + row),
                              (centre[0] + col + square, centre[1] + row + square), (230, 230, 230), -1)
    cv2.rectangle(image, (centre[0] - half_across, centre[1] - half_forward),
                  (centre[0] + half_across, centre[1] + half_forward), ui.GREEN, 2)
    cv2.circle(image, base, 45, (120, 120, 120), -1)
    cv2.putText(image, "ROBOT", (base[0] - 33, base[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ui.WHITE, 2)
    cv2.arrowedLine(image, (base[0] + 70, base[1] - 10), (base[0] + 70, base[1] - 80), ui.YELLOW, 2)
    cv2.putText(image, "forward", (base[0] + 80, base[1] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ui.YELLOW, 1)
    ui.draw_text(image, [
        ("Where to put the board (top view)", ui.WHITE),
        (f"Centre {placement_mm['forward'] / 10:.0f} cm in front of the base, long side across", ui.YELLOW),
        ("Flat on the table, printed side up", ui.YELLOW),
    ], scale=0.65)
    return image


def annotate(frame, board):
    """Copy of a camera frame with live board corners drawn; also returns the detection."""
    corners, ids = board.detect(frame)
    shown = frame.copy()
    ui.draw_live_corners(shown, corners)
    return shown, corners, ids


def show_screen(panels, lines, labels):
    """Camera panels side by side under a header with the status lines; `labels` name the cameras."""
    key = ui.show(WINDOW, ui.compose(panels, lines, labels))
    if key == ui.KEY_ESC:
        raise Cancelled()
    return key


# ----------------------------------------------------------------------------- capture

def place_board(board, external, wrist, external_lens, guide):
    """Wait until the external camera sees the board still and the user presses Enter.

    Returns the external image used, so the board pose can be recomputed when solving.
    """
    K, dist, lens_size = external_lens
    hold = ui.HoldDetector()
    while True:
        frame = external.async_read()
        if (frame.shape[1], frame.shape[0]) != tuple(lens_size):
            raise RuntimeError(f"External camera gives {frame.shape[1]}x{frame.shape[0]} but its lens was "
                               f"calibrated at {lens_size[0]}x{lens_size[1]}; recalibrate the lens.")
        shown, corners, ids = annotate(frame, board)
        still = hold.update(corners, ids) >= 1.0
        if still:
            _, rms = board.pose(corners, ids, K, dist)
            status = (f"Board found ({len(ids)}/{board.corner_count} corners, {rms:.2f} px). "
                      "Enter: start - THE ROBOT WILL MOVE", ui.GREEN)
        elif ids is None:
            status = ("External camera: board not visible", ui.RED)
        else:
            status = ("External camera: hold the board still", ui.YELLOW)
        key = show_screen([guide, shown, wrist.read_latest()], [
            ("Place the board as shown | Esc: cancel", ui.WHITE), status], (None, external.label, wrist.label))
        if key == ui.KEY_ENTER and still:
            return frame


def capture_view(follower, board, external, wrist, view_label):
    """Wait for a still wrist view of the board with settled joints; None on timeout."""
    settle_end = time.monotonic() + SETTLE_S
    while time.monotonic() < settle_end:
        show_screen([external.read_latest(), wrist.read_latest()], [
            (f"{view_label} | Esc: stop and return to rest", ui.WHITE), ("Letting the arm settle", ui.YELLOW)],
            (external.label, wrist.label))
    hold = ui.HoldDetector(hold_s=HOLD_S, still_px=HOLD_PX)
    previous = follower.read()
    deadline = time.monotonic() + VIEW_TIMEOUT_S
    while time.monotonic() < deadline:
        frame = wrist.async_read()
        q = follower.read()
        settled = np.max(np.abs(q - previous)) < SETTLE_DEG
        previous = q
        shown, corners, ids = annotate(frame, board)
        progress = hold.update(corners, ids, extra_still=settled)
        show_screen([external.read_latest(), shown], [
            (f"{view_label} | Esc: stop and return to rest", ui.WHITE),
            (f"Holding still {progress:.0%}" if ids is not None else "Wrist camera: looking for the board",
             ui.GREEN if ids is not None else ui.YELLOW)], (external.label, wrist.label))
        if progress >= 1.0:
            return frame, q
    return None


def capture(settings, board, kin):
    external_lens_data = load_json(CALIB_DIR / "external_lens.json")
    check_rotation(external_lens_data, settings["cameras"]["external"], "external")
    external_lens = lens_from_json(external_lens_data)
    # Aim with the previous calibration if there is one (its joint offsets, camera mount and
    # lens); the solve then only refines it. Without one, nominal values are used.
    follower_settings, aim = dict(settings["follower"]), {}
    # Not if the wrist camera is now turned differently: the old camera mount would aim wrongly.
    if ((CALIB_DIR / "extrinsics.json").exists() and (CALIB_DIR / "wrist_lens.json").exists()
            and load_json(CALIB_DIR / "wrist_lens.json").get("rotation", 0)
            == settings["cameras"]["wrist"]["rotation"]):
        previous = load_json(CALIB_DIR / "extrinsics.json")
        follower_settings["joint_offsets_deg"] = previous["joint_offsets_deg"]
        aim = {"T_tool_wrist": np.array(previous["T_tool_wrist"]),
               "K": lens_from_json(load_json(CALIB_DIR / "wrist_lens.json"))[0]}
        print(f"Aiming with the previous calibration (delete {CALIB_DIR / 'extrinsics.json'} to start fresh).")
    follower = Arm(follower_settings)
    follower.connect()
    external = ui.open_camera(settings["cameras"]["external"], "external")
    wrist = ui.open_camera(settings["cameras"]["wrist"], "wrist")
    rest = follower.read()
    moved = False
    try:
        frame = wrist.read_latest()  # its size, not config.json's: a 90/270 deg turn swaps width and height
        wrist_size = (frame.shape[1], frame.shape[0])
        views = plan_views(kin, board, settings["board_placement_mm"], wrist_size, follower.to_urdf(rest), **aim)
        if len(views) < MIN_GOOD_VIEWS:
            raise RuntimeError(f"Only {len(views)} reachable viewpoints; check board_placement_mm in config.json.")
        print(f"Planned {len(views)} viewpoints.")

        guide = placement_guide(board, settings["board_placement_mm"])
        external_start = place_board(board, external, wrist, external_lens, guide)

        shutil.rmtree(VIEWS_DIR, ignore_errors=True)
        VIEWS_DIR.mkdir(parents=True)
        cv2.imwrite(str(VIEWS_DIR / "external_start.png"), external_start)
        records = []
        for index, q_view in enumerate(views):
            label = f"Viewpoint {index + 1}/{len(views)}"
            moved = True
            follower.move_to(follower.from_urdf(q_view), tick=lambda label=label: show_screen(
                [external.read_latest(), wrist.read_latest()], [(f"{label}: moving", ui.WHITE)],
                (external.label, wrist.label)))
            result = capture_view(follower, board, external, wrist, label)
            if result is None:
                print(f"{label}: no still board view, skipped (last frame: skipped_{index + 1:02d}.png).")
                cv2.imwrite(str(VIEWS_DIR / f"skipped_{index + 1:02d}.png"), wrist.async_read())
                continue
            image, q = result
            name = f"view_{len(records):03d}.png"
            cv2.imwrite(str(VIEWS_DIR / name), image)
            records.append({"image": name, "q_deg": q.tolist()})

        follower.move_to(rest, tick=lambda: show_screen(
            [external.read_latest(), wrist.read_latest()], [("Returning to rest", ui.WHITE)],
            (external.label, wrist.label)))
        moved = False
        # The board must not have been bumped during the run; check it from the rest pose.
        cv2.imwrite(str(VIEWS_DIR / "external_end.png"), external.async_read())
        save_json(VIEWS_DIR / "views.json", {
            "created": datetime.now().isoformat(timespec="seconds"),
            "joint_offsets_deg": follower_settings["joint_offsets_deg"],
            "wrist_rotation": settings["cameras"]["wrist"]["rotation"],
            "views": records,
        })
        print(f"Captured {len(records)} views in {VIEWS_DIR}.")
        return True
    except Cancelled:
        print("Cancelled; nothing saved.")
        return False
    finally:
        if moved:  # cancelled or failed mid-run: go back to rest before torque goes off
            print("Returning to rest...")
            follower.move_to(rest)
        follower.disconnect()
        external.disconnect()
        wrist.disconnect()
        cv2.destroyAllWindows()


# ----------------------------------------------------------------------------- solve

def hand_eye(T_base_tool, T_wrist_board):
    """OpenCV robot-world/hand-eye: returns (T_base_board, T_tool_wrist).

    OpenCV names: world = board, cam = wrist camera, gripper = tool.
    Inputs are world->cam (T_wrist_board) and base->gripper (T_tool_base).
    """
    T_tool_base = [invert(T) for T in T_base_tool]
    R_base2world, t_base2world, R_gripper2cam, t_gripper2cam = cv2.calibrateRobotWorldHandEye(
        [T[:3, :3] for T in T_wrist_board], [T[:3, 3] for T in T_wrist_board],
        [T[:3, :3] for T in T_tool_base], [T[:3, 3] for T in T_tool_base])
    T_board_base = make_T(R_base2world, t_base2world)
    T_wrist_tool = make_T(R_gripper2cam, t_gripper2cam)
    return invert(T_board_base), invert(T_wrist_tool)


def hand_eye_errors(T_base_tool, T_wrist_board, T_base_board, T_tool_wrist, points):
    """Per view: mean distance (m) between the board corners seen through that view's
    kinematic chain and the fitted fixed board."""
    expected = transform_points(T_base_board, points)
    return np.array([
        np.mean(np.linalg.norm(transform_points(T_bt @ T_tool_wrist @ T_wb, points) - expected, axis=1))
        for T_bt, T_wb in zip(T_base_tool, T_wrist_board, strict=True)])


def pose_to_vector(T):
    return np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]]


def vector_to_pose(v):
    return from_rvec(v[:3], v[3:6])


def levenberg_marquardt(residuals, p, iterations=100, step=1e-6):
    """Minimise |residuals(p)|^2 from p (numerical Jacobian); returns the best p."""
    r = residuals(p)
    cost, damping = r @ r, 1e-3
    for _ in range(iterations):
        J = np.stack([(residuals(p + dp) - r) / step for dp in np.eye(len(p)) * step], axis=1)
        A, g = J.T @ J, J.T @ r
        while True:
            delta = np.linalg.solve(A + damping * np.diag(np.diag(A)), -g)
            r_new = residuals(p + delta)
            if r_new @ r_new < cost:
                break
            damping *= 5
            if damping > 1e8:
                return p  # no step improves: converged
        p, r, cost, damping = p + delta, r_new, r_new @ r_new, damping / 3
        if np.abs(delta).max() < 1e-9:
            break
    return p


def refine(kin, board, joints, detections, K, dist, offsets, T_tool_wrist, T_base_board):
    """Fit the joint zero offsets (FIT_JOINTS), the camera mount and the board together, so the
    board corners projected through each view's kinematic chain land on the detected corners.

    The offsets correct the arm model, whose zeros differ from LeRobot's by a few degrees.
    Returns (offsets in radians (5,), T_tool_wrist, T_base_board, per-view RMS in px).
    """
    fit = list(FIT_JOINTS)

    def unpack(p):
        fitted = np.zeros(5)
        fitted[fit] = p[:len(fit)]
        return fitted, vector_to_pose(p[len(fit):len(fit) + 6]), vector_to_pose(p[len(fit) + 6:])

    def view_residuals(p):
        fitted, T_tw, T_bb = unpack(p)
        out = []
        for q, (corners, ids) in zip(joints, detections, strict=True):
            T_wb = invert(kin.tool(q + fitted) @ T_tw) @ T_bb
            projected, _ = cv2.projectPoints(board.corner_points[ids], cv2.Rodrigues(T_wb[:3, :3])[0],
                                             T_wb[:3, 3], K, dist)
            out.append((projected.reshape(-1, 2) - corners).ravel())
        return out

    p = np.concatenate([offsets[fit], pose_to_vector(T_tool_wrist), pose_to_vector(T_base_board)])
    p = levenberg_marquardt(lambda p: np.concatenate(view_residuals(p)), p)
    view_rms = np.array([np.sqrt(2 * np.mean(r ** 2)) for r in view_residuals(p)])
    return (*unpack(p), view_rms)


def solve(board, kin):
    capture_data = load_json(VIEWS_DIR / "views.json")
    offsets = np.array([capture_data["joint_offsets_deg"][joint] for joint in ARM_JOINTS])

    # Wrist lens from all views where the board was found.
    detections, joints = [], []
    for record in capture_data["views"]:
        image = cv2.imread(str(VIEWS_DIR / record["image"]))
        corners, ids = board.detect(image)
        if ids is not None:
            detections.append((corners, ids))
            joints.append(np.radians(np.array(record["q_deg"]) + offsets))
    if len(detections) < MIN_GOOD_VIEWS:
        raise RuntimeError(f"Only {len(detections)} usable wrist views; rerun the capture.")
    wrist_size = (image.shape[1], image.shape[0])
    K, dist, lens_rms = board.calibrate_lens(detections, wrist_size)

    # Board pose in each wrist view, and the tool pose from forward kinematics.
    T_wrist_board = [board.pose(corners, ids, K, dist)[0] for corners, ids in detections]
    # Hand-eye as the starting guess, then refine it together with the joint zero offsets,
    # dropping views that disagree with the rest (e.g. slack in a joint) until all agree.
    T_base_board, T_tool_wrist = hand_eye([kin.tool(q) for q in joints], T_wrist_board)
    fitted = np.zeros(5)
    keep = np.arange(len(joints))
    while True:
        fitted, T_tool_wrist, T_base_board, view_rms = refine(
            kin, board, [joints[i] for i in keep], [detections[i] for i in keep], K, dist,
            fitted, T_tool_wrist, T_base_board)
        bad = view_rms > max(OUTLIER_FACTOR * np.median(view_rms), OUTLIER_FLOOR_PX)
        if not bad.any():
            break
        print(f"Dropping {np.sum(bad)} inconsistent view(s) and refitting.")
        keep = keep[~bad]
        if len(keep) < MIN_GOOD_VIEWS:
            raise RuntimeError(f"Only {len(keep)} consistent wrist views; rerun the capture.")
    offsets = offsets + np.degrees(fitted)
    T_base_tool = [kin.tool(joints[i] + fitted) for i in keep]
    T_wrist_board = [T_wrist_board[i] for i in keep]
    errors = hand_eye_errors(T_base_tool, T_wrist_board, T_base_board, T_tool_wrist, board.corner_points)

    # External camera: board pose at the start, and check it hadn't moved by the end.
    K_ext, dist_ext, _ = lens_from_json(load_json(CALIB_DIR / "external_lens.json"))
    poses = []
    for name in ("external_start.png", "external_end.png"):
        corners, ids = board.detect(cv2.imread(str(VIEWS_DIR / name)))
        if ids is None:
            raise RuntimeError(f"Board not visible in {name}.")
        poses.append(board.pose(corners, ids, K_ext, dist_ext))
    (T_external_board, external_rms), (T_external_board_end, _) = poses
    board_shift = np.linalg.norm(
        transform_points(T_external_board_end, board.corner_points)
        - transform_points(T_external_board, board.corner_points), axis=1).max()
    if board_shift * 1000 > BOARD_MOVED_MM:
        raise RuntimeError(f"The board moved {board_shift * 1000:.1f} mm during the run; rerun the capture.")
    T_base_external = T_base_board @ invert(T_external_board)

    # The board lies on the table: the table is the board plane moved down by its thickness. It
    # is kept as a plane (n . p + d = 0, n up) because the base frame can be tilted to the table.
    normal = T_base_board[:3, 2] * np.sign(T_base_board[2, 2])
    d = -normal @ T_base_board[:3, 3] + board.thickness_m
    table_z_at_base = -d / normal[2]  # table height under the base origin
    table_tilt = np.degrees(np.arccos(normal[2]))

    # Keep the previous results: a new run is not always better.
    if (CALIB_DIR / "extrinsics.json").exists():
        backup = CALIB_DIR / "backups" / load_json(CALIB_DIR / "extrinsics.json")["created"].replace(":", "-")
        backup.mkdir(parents=True, exist_ok=True)
        for name in ("wrist_lens.json", "extrinsics.json"):
            shutil.copy2(CALIB_DIR / name, backup / name)
    save_json(CALIB_DIR / "wrist_lens.json", lens_to_json(K, dist, lens_rms, wrist_size, len(detections),
                                                          capture_data.get("wrist_rotation", 0)))
    save_json(CALIB_DIR / "extrinsics.json", {
        "created": datetime.now().isoformat(timespec="seconds"),
        "tool_link": TOOL_LINK,
        # Calibrated offsets (config.json's plus the fitted corrections); later steps use these.
        "joint_offsets_deg": {joint: float(value) for joint, value in zip(ARM_JOINTS, offsets, strict=True)},
        "T_base_external": T_base_external.tolist(),
        "T_tool_wrist": T_tool_wrist.tolist(),
        "T_base_board": T_base_board.tolist(),
        "table_plane": [*normal.tolist(), float(d)],  # [nx, ny, nz, d]: n . p + d = 0 on the table
        "views_used": len(T_base_tool),
        "wrist_reprojection_px": {"mean": float(view_rms.mean()), "max": float(view_rms.max())},
        "hand_eye_error_mm": {"mean": float(errors.mean() * 1000), "max": float(errors.max() * 1000)},
        "external_reprojection_px": external_rms,
    })

    print(f"Wrist lens: {len(detections)} views, RMS {lens_rms:.3f} px")
    print(f"Hand-eye:   {len(T_base_tool)} views, wrist reprojection mean {view_rms.mean():.1f} px, "
          f"board consistency mean {errors.mean() * 1000:.1f} mm, max {errors.max() * 1000:.1f} mm")
    print("Joints:     fitted offset corrections (deg) "
          + ", ".join(f"{ARM_JOINTS[j]} {np.degrees(fitted[j]):+.1f}" for j in FIT_JOINTS))
    print(f"External:   reprojection {external_rms:.2f} px; camera at "
          f"{np.round(T_base_external[:3, 3] * 100, 1)} cm in the base frame")
    print(f"Table:      z = {table_z_at_base * 1000:+.1f} mm under the base origin, tilted {table_tilt:.1f} deg to the "
          f"base (the base's underside is at {BASE_BOTTOM_Z_M * 1000:.1f} mm: about equal if it stands on this table)")
    print(f"Saved {CALIB_DIR / 'wrist_lens.json'} and {CALIB_DIR / 'extrinsics.json'}")
    if errors.mean() > 0.005 or table_tilt > 3.0 or np.degrees(np.abs(fitted)).max() > MAX_FITTED_DEG:
        print("Warning: large error, tilted table or large offset corrections. Check that the board lay "
              "flat and still, that the robot stands level, and joint_offsets_deg in config.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solve-only", action="store_true", help="re-solve the last capture")
    add_camera_args(parser)
    args = parser.parse_args()
    settings = apply_camera_args(load_config(), args)
    board = Board(settings["board"])
    kin = Kinematics()
    if args.solve_only or capture(settings, board, kin):
        solve(board, kin)


if __name__ == "__main__":
    main()
