"""What scripts/teach.py and scripts/run.py share: the hardware, the calibration and the one OpenCV window.

App(settings, leader=False)
  .kin, .T_tool_wrist, .plane, .to_table, .wrist_lens (K, dist, size)   from calibration/
  .follower, .leader (LeaderAtFollower), .external, .wrist, .rest (the pose the arm started in: the Rest Pose)
  .take_empty_scene() -> image         Enter takes it, with the arm at Rest Pose
  .sleep(seconds)
  .show(image, lines, side=None) -> key   `image` (External Camera size) beside the live Wrist Camera (or `side`),
                                       plus status lines; Esc raises Cancelled. Both cameras always show.
  .live(lines) -> key                  both cameras live
  .to_image(x, y) -> (x, y)            a mouse position on the left panel, in that picture's pixels
  .wait(future, lines)                 keep the window alive until slow work (DINOv2, IK) is done
  .move(target, lines, check=None)     smooth joint move that keeps the window alive; check() runs every tick
  .stop_and_hold()                     after Esc: hold the arm where it is until Enter, then go to rest
  .close()                             back to rest if needed, then everything off
"""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from demo_transfer import ui
from demo_transfer.board import lens_from_json
from demo_transfer.config import CALIB_DIR, check_rotation, load_json
from demo_transfer.detect import table_projector
from demo_transfer.kinematics import Kinematics
from demo_transfer.motion import move_to
from demo_transfer.robot import ARM_JOINTS, Follower, Leader, LeaderAtFollower

WINDOW = "Few-shot demo transfer"
PANEL_HEIGHT = 450  # two 16:9 camera panels side by side: 1600 px wide


class Cancelled(Exception):
    pass


class App:
    def __init__(self, settings, leader=False):
        lenses = {}
        for name in ("external", "wrist"):
            lenses[name] = load_json(CALIB_DIR / f"{name}_lens.json")
            check_rotation(lenses[name], settings["cameras"][name], name)
        self.extrinsics = load_json(CALIB_DIR / "extrinsics.json")
        self.external_lens, self.wrist_lens = lens_from_json(lenses["external"]), lens_from_json(lenses["wrist"])
        self.kin = Kinematics(self.extrinsics["joint_offsets_deg"])
        self.T_tool_wrist = np.array(self.extrinsics["T_tool_wrist"])
        self.T_base_external = np.array(self.extrinsics["T_base_external"])
        self.plane = self.extrinsics["table_plane"]
        self.to_table = table_projector(self.external_lens, self.extrinsics)
        self.pool = ThreadPoolExecutor(1)

        self.follower = Follower(settings["follower"]["port"], settings["follower"]["id"])
        self.leader = None
        if leader:
            print("Hold the leader arm in the same pose as the follower (if asked for a reference pose: this one), "
                  "and keep it there until it is connected.")
            plain = Leader(settings["leader"]["port"], settings["leader"]["id"], settings["leader"]["type"])
            self.leader = LeaderAtFollower(plain, self.follower)
        self.external = ui.open_camera(settings["cameras"]["external"], "external")
        self.wrist = ui.open_camera(settings["cameras"]["wrist"], "wrist")
        self.rest = self.follower.read()
        self.moved = False

    def take_empty_scene(self):
        lines = [("Arm at Rest Pose, table EMPTY. Enter: take the Empty Scene | Esc: quit", ui.YELLOW)]
        while self.live(lines) != ui.KEY_ENTER:
            pass
        return self.external.async_read()

    def sleep(self, seconds):
        time.sleep(seconds)

    def show(self, image, lines, side=None):
        side = self.wrist.read_latest() if side is None else side
        key = ui.show(WINDOW, ui.compose([image, side], lines, (self.external.label, self.wrist.label), PANEL_HEIGHT))
        if key == ui.KEY_ESC:
            raise Cancelled
        return key

    def live(self, lines):
        return self.show(self.external.read_latest(), lines)

    def to_image(self, x, y):
        scale = self.external_lens[2][1] / PANEL_HEIGHT  # the left panel is the External Camera's picture, scaled
        return round(x * scale), round(y * scale)

    def wait(self, future, lines):
        while not future.done():
            self.live(lines)
        return future.result()

    def move(self, target, lines, check=None):
        self.moved = True

        def tick(seconds):
            self.live(lines)
            if check:
                check()  # may raise, e.g. a drop while carrying
            time.sleep(seconds)

        move_to(self.follower, {j: target[j] for j in target if j in ARM_JOINTS or j == "gripper"}, sleep=tick)

    def to_rest(self):
        self.move(self.rest, [("Returning to Rest Pose", ui.WHITE)])
        self.moved = False

    def stop_and_hold(self):
        self.follower.command(self.follower.read())
        while True:
            key = ui.show(WINDOW, ui.compose([self.external.read_latest(), self.wrist.read_latest()],
                                             [("Stopped (Esc): the arm holds its position", ui.RED),
                                              ("Enter: return to Rest Pose and quit", ui.YELLOW)]))
            if key == ui.KEY_ENTER:
                break
        try:
            self.to_rest()
        except Cancelled:
            self.stop_and_hold()

    def close(self):
        try:
            if self.moved:
                move_to(self.follower, self.rest)
        finally:
            if self.leader:
                self.leader.disconnect()
            self.follower.disconnect()
            self.external.disconnect()
            self.wrist.disconnect()
            self.pool.shutdown(wait=False, cancel_futures=True)
            cv2.destroyAllWindows()
