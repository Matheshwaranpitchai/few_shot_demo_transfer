"""Live camera display and the shared capture UI (OpenCV windows only).

Conventions for every calibration screen:
- live board corners: transparent circles with a green border
- corners of views already captured: blue dots
- instructions as text at the top-left
"""

# ---------------------------------------------------------------------------------------------
# FUNCTIONS IN THIS FILE
# open_camera(settings, name) -> camera (LeRobot OpenCVCamera)
#   - Opens a USB camera with the size / fps / rotation from config "cameras".
#   - Read frames with camera.async_read(); close with camera.disconnect().
#   - Called by: calibrate_lens.run, calibrate_robot, record, replay.
# draw_live_corners(image, corners)
#   - Green see-through circles on the corners seen in this frame.
#   - Called by: calibrate_lens.run, calibrate_robot.
# draw_captured(image, points)
#   - Blue dots on the corners of views already captured (shows the covered areas).
#   - Called by: calibrate_lens.run.
# draw_text(image, lines, scale)
#   - (text, colour) lines at the top-left, black-edged so they read on any background.
#   - Called by: calibrate_lens.run, calibrate_robot, compose (here).
# side_by_side(images, height, labels) -> image
#   - Several camera images scaled to one height and joined left to right.
#   - Called by: compose (here).
# compose(panels, lines, labels) -> image
#   - side_by_side + a black strip with status lines below.
#   - Called by: calibrate_robot, record (external + wrist panels).
# show(window, image) -> key code or -1
#   - Shows the image in a window and reads a key (waitKeyEx). Must run every frame.
#   - Called by: calibrate_lens.run, calibrate_robot, record.
# edit_text(text, key) -> text
#   - Typing on screen (letters, Backspace).
#   - Called by: record (typing a name).
# corner_motion(ids_a, corners_a, ids_b, corners_b) -> RMS px (inf if < 8 shared)
#   - How far the board moved between two detections, over the corners both saw.
#   - Called by: calibrate_lens.run (is this view new?), HoldDetector.update (here).
# HoldDetector(hold_s, still_px)  (class)
#   - .update(corners, ids) -> 0..1: how long the board has been still (1 = capture now).
#   - .reset() starts over.
#   - Made by: calibrate_lens.run (0.2 s, 2 px), calibrate_robot (its own HOLD_S, HOLD_PX).
# Constants:
#   - Colours: GREEN, BLUE, WHITE, YELLOW, RED (in OpenCV's blue-green-red order).
#   - Key codes: KEY_ENTER, KEY_ESC, KEY_BACKSPACE, KEY_DELETE.
# ---------------------------------------------------------------------------------------------

# WHAT THIS FILE HOLDS
# - Small screen helpers shared by every command (calibrate_lens, calibrate_robot, record, replay).
# - Opening a camera.
# - Drawing corners and text, showing a window and reading a key.
# - Two board helpers: how far did the corners move, has the board been still.

import os  # os.name: "nt" on Windows
import time  # time.monotonic for HoldDetector

import cv2
import numpy as np

# Colours for OpenCV drawing:
# - OpenCV's order is (blue, green, red), each 0-255, not (red, green, blue).
# - RED = (0, 0, 255) = no blue, no green, full red.
GREEN = (0, 200, 0)
BLUE = (255, 120, 0)
WHITE = (255, 255, 255)
YELLOW = (0, 220, 255)
RED = (0, 0, 255)

# Key codes returned by cv2.waitKeyEx:
# - Ordinary keys give their ASCII number: Enter = 13, Esc = 27, Backspace = 8, "a" = 97.
# - Special keys like Delete give bigger codes.
KEY_ENTER = 13
KEY_ESC = 27
KEY_BACKSPACE = 8
KEY_DELETE = 0x2E0000  # cv2.waitKeyEx code on Windows


def open_camera(settings, name):
    """Open a camera through LeRobot; frames are read from a background thread, as BGR.
    Sets `camera.label` ("external, camera 1"), shown on its panel so a swapped index is easy to spot."""
    # Imports inside the function:
    # - LeRobot is slow to import, so only commands that open a camera pay for it.
    # What LeRobot's OpenCVCamera adds to plain cv2.VideoCapture:
    # - Sets the size and fps.
    # - Reads frames in a background thread.
    #   - async_read() waits for the next new frame, never returns an old buffered one.
    # - Turns the image if asked.
    from lerobot.cameras import ColorMode, Cv2Rotation
    from lerobot.cameras.configs import Cv2Backends
    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

    camera = OpenCVCamera(OpenCVCameraConfig(
        index_or_path=settings["index"],  # the OS's camera number (0, 1, ...)
        fps=settings["fps"],
        width=settings["width"],
        height=settings["height"],
        color_mode=ColorMode.BGR,  # OpenCV's colour order
        fourcc="MJPG",  # needed by most USB webcams for 720p at 30 fps
        # - Windows (os.name == "nt"): DirectShow, which opens USB webcams reliably at the asked size/fps.
        # - Elsewhere: any backend.
        backend=Cv2Backends.DSHOW if os.name == "nt" else Cv2Backends.ANY,
        # - Turn the image clockwise by 0 / 90 / 180 / 270.
        # - LeRobot names 270 deg clockwise as -90.
        rotation=Cv2Rotation(-90 if settings["rotation"] == 270 else settings["rotation"]),
    ))
    camera.connect()
    # - A text label like "external, camera 0".
    # - ", turned 180" is added only if rotation isn't 0.
    camera.label = f"{name}, camera {settings['index']}" + (
        f", turned {settings['rotation']}" if settings["rotation"] else "")
    return camera


def draw_live_corners(image, corners):
    # - Green see-through circles on the corners found in this frame.
    # - corners: (N, 2) pixels, or None if the board wasn't found.
    if corners is None:
        return
    # See-through filling:
    # - Draw filled circles on a copy, then blend the copy back over the image.
    fill = image.copy()
    # - .astype(int): drawing needs whole pixel numbers.
    # - `for x, y in` unpacks each (2,) row.
    for x, y in corners.astype(int):
        # - cv2.circle(image, centre, radius 7 px, colour, thickness, line type).
        # - Thickness -1 = filled. LINE_AA = smooth edge.
        cv2.circle(fill, (x, y), 7, GREEN, -1, cv2.LINE_AA)
    # - addWeighted: every pixel = 0.25 * fill + 0.75 * image + 0.
    # - dst=image: the result is written back into image.
    # - Where fill has a circle, the image turns a quarter green.
    cv2.addWeighted(fill, 0.25, image, 0.75, 0, dst=image)
    for x, y in corners.astype(int):
        # - A solid 2 px green ring on top.
        cv2.circle(image, (x, y), 7, GREEN, 2, cv2.LINE_AA)


def draw_captured(image, points):
    # - Small filled blue dots (radius 3) at every corner of the views already captured.
    # - points: a list of (2,) pixel rows. int() because pixels must be whole numbers.
    for x, y in points:
        cv2.circle(image, (int(x), int(y)), 3, BLUE, -1, cv2.LINE_AA)


def draw_text(image, lines, scale=0.8):
    """Draw (text, colour) lines with a dark outline so they read on any background."""
    # - Line spacing in pixels; grows with the text size (34 px at scale 1).
    step = int(34 * scale)
    # - enumerate gives (0, item), (1, item), ...: row = the line number.
    # - Each item is unpacked into (text, colour).
    for row, (text, colour) in enumerate(lines):
        # - Where the text starts (its bottom-left): 15 px from the left, one step lower per line.
        position = (15, step * (row + 1))
        # Drawn twice:
        # - First thick (5 px) in black, then thin (2 px) in its colour on top.
        # - The leftover black edge makes it readable on light and dark backgrounds.
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)


def side_by_side(images, height=360, labels=()):
    """Scale images to a common height and join them horizontally (for display only). `labels`:
    small text in each image's bottom-left corner (None for none)."""
    # Each image resized to `height` rows, keeping its shape:
    # - New width = old width * height / old height; round() makes it a whole number.
    # - cv2.resize takes the size as (width, height).
    # - INTER_AREA: the resizing method that looks best when shrinking.
    scaled = [cv2.resize(img, (round(img.shape[1] * height / img.shape[0]), height),
                         interpolation=cv2.INTER_AREA) for img in images]
    # - zip pairs them up: (image 1, label 1), (image 2, label 2), ...
    # - It stops at the shorter list, so no labels -> nothing drawn.
    for img, label in zip(scaled, labels, strict=False):
        if label:
            # - Same black-edge trick as draw_text, smaller (0.45), near the bottom-left.
            cv2.putText(img, label, (8, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, label, (8, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    # - np.hstack joins arrays side by side (along the width). They all have the same height now.
    return np.hstack(scaled)


def compose(panels, lines, labels=(), height=360):
    """Camera panels side by side above a strip with status lines [(text, colour)]."""
    screen = side_by_side(panels, height=height, labels=labels)
    # A black strip under the panels:
    # - As wide as the screen; 26 px per text line + 12.
    # - np.zeros((rows, columns, 3), np.uint8): all 0 = black.
    # - uint8 = whole numbers 0-255, the type images use.
    footer = np.zeros((26 * len(lines) + 12, screen.shape[1], 3), np.uint8)
    draw_text(footer, lines, scale=0.6)
    # - np.vstack stacks arrays on top of each other (along the height).
    return np.vstack([screen, footer])


def show(window, image, max_width=1600):
    """Display an image (shrunk if wider than max_width) and return the pressed key, or -1."""
    if image.shape[1] > max_width:
        # - cv2.resize with size None and factors fx, fy: scale both directions by the same factor.
        image = cv2.resize(image, None, fx=max_width / image.shape[1], fy=max_width / image.shape[1],
                           interpolation=cv2.INTER_AREA)
    # - Puts the image into the window named `window` (made on first use).
    # - It only appears once waitKey runs: waitKey is where OpenCV redraws windows and reads keys.
    cv2.imshow(window, image)
    # - Waits up to 1 ms for a key. Returns its code, or -1 if none. Called once per frame.
    return cv2.waitKeyEx(1)  # ASCII keys give their code, others (e.g. Delete) larger codes


def edit_text(text, key):
    """Apply a key press to a line of text being typed: printable characters and Backspace."""
    # - Used where a name is typed on screen (record).
    # - Backspace: text[:-1] = everything but the last letter.
    if key == KEY_BACKSPACE:
        return text[:-1]
    # - 32-126 are the printable ASCII characters (space to ~). chr(97) = "a".
    if 32 <= key < 127:
        return text + chr(key)
    return text


def corner_motion(ids_a, corners_a, ids_b, corners_b):
    """RMS pixel distance between the corners two detections share (inf if too few shared)."""
    # Only the corners both detections saw are compared:
    # - Two detections usually see different corners (some hidden).
    # - np.intersect1d(ids_a, ids_b, return_indices=True) returns 3 things:
    #   - the shared ids,
    #   - where each sits in ids_a,
    #   - where each sits in ids_b.
    # - Example: ids_a = [3, 5, 9], ids_b = [5, 9, 12] -> shared [5, 9], index_a [1, 2], index_b [0, 1].
    _, index_a, index_b = np.intersect1d(ids_a, ids_b, return_indices=True)
    # - Fewer than 8 shared: not enough to compare. inf counts as "moved a lot".
    if len(index_a) < 8:
        return np.inf
    # - corners_a[index_a] and corners_b[index_b]: the shared corners, in the same order.
    # - Then the RMS as in board.pose: squared distance per corner, average, square root.
    return float(np.sqrt(np.mean(np.sum((corners_a[index_a] - corners_b[index_b]) ** 2, axis=1))))


class HoldDetector:
    """Signals when the board has stayed still for `hold_s` seconds.

    The board counts as still while every corner stays within `still_px` (RMS) of where
    it was when the hold started. `extra_still` lets the caller add its own condition,
    e.g. that the robot's joints have settled.
    """

    # Why a class:
    # - It must remember things between frames: where the hold started (anchor) and when (start).
    # - Default: still for 0.2 s, within 2 px.
    def __init__(self, hold_s=0.2, still_px=2.0):
        self.hold_s = hold_s
        self.still_px = still_px
        self.reset()

    def reset(self):
        # - No hold in progress.
        self.anchor = None
        self.start = 0.0

    def update(self, corners, ids, extra_still=True, now=None):
        """Feed one detection; returns hold progress in [0, 1], 1 meaning capture now."""
        # - `now` can be passed in (tests use fake times); otherwise read the clock.
        now = time.monotonic() if now is None else now
        # - No board, or the caller says "not still" (robot moving): no hold.
        if ids is None or not extra_still:
            self.reset()
            return 0.0
        # Start a new hold if:
        # - none is running, or
        # - the corners moved more than still_px from where the hold started.
        # - *self.anchor unpacks the stored (ids, corners) into corner_motion's last two arguments.
        # - `or` stops early, so corner_motion never gets anchor = None.
        if self.anchor is None or corner_motion(ids, corners, *self.anchor) > self.still_px:
            self.anchor = (ids, corners)
            self.start = now
        # - Time held / time needed: 0.1 s of 0.2 s -> 0.5.
        # - min(1.0, ...) caps it at 1.
        return min(1.0, (now - self.start) / self.hold_s)
