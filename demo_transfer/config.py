"""Settings shared by all commands, plus small JSON helpers.

Everything lives in one `config.json` in the working directory. It is created with
defaults on first use so the user only has to edit ports and camera indices.
"""

# ---------------------------------------------------------------------------------------------
# FUNCTIONS IN THIS FILE
# _merge(defaults, values) -> dict
#   - Fills settings missing from config.json with their defaults (nested dicts too).
#   - Called by: load_config (here only).
# load_config(path) -> settings dict
#   - Reads config.json (writes it with DEFAULTS first if missing) and merges in the defaults.
#   - Called by: every script's main (calibrate_lens, calibrate_robot, ...).
# add_camera_args(parser)
#   - Adds --external N, --wrist N, --external-rotate DEG, --wrist-rotate DEG.
#   - Called by: every command's main.
# apply_camera_args(settings, args) -> settings
#   - Puts those options into the settings and prints the cameras in use.
#   - Called by: every command's main.
# check_rotation(lens, camera_settings, name)
#   - Stops if a camera is turned differently from when its lens was calibrated.
#   - Called by: calibrate_robot.
# load_json(path) -> data / save_json(path, data)
#   - Read / write a JSON file (save writes a temporary file first, then renames).
#   - Called by: the calibration scripts.
# Constants: CONFIG_PATH, CALIB_DIR (calibrate_lens, calibrate_robot), DEFAULTS, ROTATIONS (allowed camera turns).
# ---------------------------------------------------------------------------------------------

# What this file holds:
# - Where things are saved: folder and file names (CONFIG_PATH, CALIB_DIR).
# - DEFAULTS: every setting with its default value, written to config.json on first run.
# - load_config: reads config.json and fills in any setting missing from it with its default.
# - Camera command-line options (--external, --wrist, ...) that override config.json for one run.
# - load_json / save_json: read and write JSON files (JSON = a text format for nested
#   dictionaries and lists, readable in any editor).
#
# Python basics used below:
# - A dict (dictionary) maps keys to values: {"port": "COM6", "id": "my_follower"}. d["port"] reads
#   one value (an error if the key is missing); d.get("port") returns None instead of an error.
#   Values can be dicts again, so settings nest: settings["cameras"]["wrist"]["index"].
# - A tuple ("a", "b", "c") is a fixed list that can't be changed.
# - An f-string f"text {x}" puts the value of x into the text.
# - A name starting with _ (like _merge) means "only used inside this file", by convention.
# - Names in CAPITALS (CONFIG_PATH) are constants: set once here, never changed.

import copy  # copy.deepcopy: copy a dict including all the dicts inside it
import json  # convert between JSON text and Python dicts/lists
import os  # os.replace: rename a file, overwriting the target
from pathlib import Path  # Path: a file or folder path with handy methods (.exists(), .open(), /)

# Path("config.json") is relative: it means "config.json in the folder the command is run from"
# (the working directory). So every command must be run from the project folder.
CONFIG_PATH = Path("config.json")
CALIB_DIR = Path("calibration")


# Every setting with its default. The nesting here is the nesting in config.json.
DEFAULTS = {
    "follower": {
        # The serial port the follower arm's USB adapter appears on (Windows: COMn; Linux /dev/ttyACM0).
        "port": "COM6",
        # LeRobot's name for this arm: it stores the arm's motor calibration under this id.
        "id": "my_follower",
        # Added to LeRobot's joint degrees to get URDF angles. Leave at 0 unless the arm
        # was calibrated with a joint away from the URDF zero pose.
        # Only the starting guess: calibrate_robot measures the real offsets and saves them in
        # calibration/extrinsics.json, and record/replay use those (calibrate_robot also starts from the
        # previous ones if there are any).
        "joint_offsets_deg": {
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0,
            "wrist_flex": 0.0,
            "wrist_roll": 0.0,
        },
    },
    # Leader arm: any LeRobot teleoperator type, e.g. "so101_leader" (standard) or "encoder_leader" (a plugin).
    "leader": {"type": "so101_leader", "port": "COM3", "id": "my_leader"},
    "cameras": {
        # rotation: degrees the image is turned clockwise (0, 90, 180, 270), e.g. 180 for a camera
        # mounted upside down. Lenses are calibrated on the turned image, so changing it needs a recalibration.
        # index: the camera's number in the OS (0 = the first USB camera found, 1 = the next, ...).
        # width/height/fps: the picture size and frame rate asked of the camera.
        "external": {"index": 0, "width": 1280, "height": 720, "fps": 30, "rotation": 0},
        "wrist": {"index": 1, "width": 1280, "height": 720, "fps": 30, "rotation": 0},
    },
    # Print docs/charuco_board_A4.pdf at 100% scale (no "fit to page") and measure one square: these defaults
    # match it. square_mm sets the scale of every distance the hand-eye calibration measures.
    # The printed ChArUco board: a chessboard whose white squares hold ArUco markers (small
    # black-and-white codes), so every corner can be identified even when part of the board is hidden.
    "board": {
        "squares_x": 11,  # squares across
        "squares_y": 8,  # squares down
        "square_mm": 22.0,  # side of one chessboard square, as measured on the print
        "marker_mm": 16.0,  # side of one ArUco marker inside a square
        "dictionary": "DICT_5X5_50",  # the marker set: 5x5-bit codes, 100 different ones
        "thickness_mm": 3.0,  # board thickness: its top surface is this much above the table
    },
    # Where the placement guide asks for the board centre: distance in front of the
    # robot's pan axis, and sideways offset (positive = robot's left).
    "board_placement_mm": {"forward": 210.0, "left": 0.0},
}


def _merge(defaults, values):
    """Overlay user values on defaults, recursively, so new settings get defaults."""
    # Why: an old config.json written before a setting existed has no entry for it. Merging
    # starts from all defaults and replaces those the user's file does set, so every key exists.
    # Example: defaults {"a": 1, "b": {"x": 1, "y": 2}} + values {"b": {"y": 5}}
    #          -> {"a": 1, "b": {"x": 1, "y": 5}}  (only b.y was overridden).
    # deepcopy, not a plain copy: the nested dicts are copied too, so changing `merged` can never
    # change DEFAULTS itself (a plain dict(defaults) would share the inner dicts).
    merged = copy.deepcopy(defaults)
    # .items() gives the (key, value) pairs one at a time; this IS a Python loop.
    for key, value in values.items():
        # isinstance(x, dict): is x a dictionary? If both sides are dicts, merge them the same way,
        # one level down (the function calls itself: "recursive").
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            # Otherwise the user's value wins (also for keys that have no default).
            merged[key] = value
    return merged


def load_config(path=CONFIG_PATH):
    """Return the settings, writing a default file first if none exists."""
    # `path=CONFIG_PATH` is a default argument: load_config() uses config.json, load_config("x.json")
    # another file. Path(path) accepts either a text path or a Path.
    path = Path(path)
    if not path.exists():
        save_json(path, DEFAULTS)
        # path.resolve(): the full absolute path, so the user can find the file.
        print(f"Wrote default settings to {path.resolve()}. Edit ports and camera indices if needed.")
    return _merge(DEFAULTS, load_json(path))


# The image turns allowed (degrees clockwise).
ROTATIONS = (0, 90, 180, 270)


def add_camera_args(parser):
    """--external N / --wrist N: camera indices for this run, overriding config.json (Windows
    numbers USB cameras in the order it finds them, so replugging or rebooting can swap them).
    --external-rotate / --wrist-rotate DEG: turn that camera's image clockwise."""
    # `parser` is an argparse.ArgumentParser: Python's standard tool for command-line options.
    # Each script (calibrate_lens, calibrate_robot, ...) makes one and passes it here to add these 4 options.
    for name in ("external", "wrist"):
        # f"--{name}" becomes "--external", then "--wrist". type=int: the text after it is turned
        # into a whole number (and rejected if it isn't one). metavar="N": shown as "--wrist N" in --help.
        parser.add_argument(f"--{name}", type=int, metavar="N",
                            help=f"{name} camera index (default: config.json's)")
        # choices=ROTATIONS: argparse refuses any other value with an error message.
        # Two string pieces written side by side ("..." "...") are joined into one string by Python.
        parser.add_argument(f"--{name}-rotate", type=int, choices=ROTATIONS, metavar="DEG",
                            help=f"turn the {name} image clockwise by 0, 90, 180 or 270 deg "
                                 "(default: config.json's; its lens must be calibrated turned the same)")


def apply_camera_args(settings, args):
    """Put the indices and rotations given with add_camera_args into `settings`, and print the ones in use."""
    # `args` is what parser.parse_args() returned: an object with one attribute per option.
    # argparse turns "--wrist-rotate" into the attribute name wrist_rotate (- becomes _).
    # Options not given on the command line are None.
    for name in ("external", "wrist"):
        # getattr(args, "wrist") is the same as args.wrist, but with the name in a variable.
        if getattr(args, name) is not None:
            settings["cameras"][name]["index"] = getattr(args, name)
        if getattr(args, f"{name}_rotate") is not None:
            settings["cameras"][name]["rotation"] = getattr(args, f"{name}_rotate")
    # Prints e.g. "Cameras: external 0, wrist 1 (turned 180 deg)".
    # ", ".join(list of texts) joins them with ", " between. Inside, one text is made per camera;
    # the (... if camera['rotation'] else "") part adds the "turned" note only when rotation isn't 0
    # (0 counts as False in Python).
    print("Cameras: " + ", ".join(
        f"{name} {camera['index']}" + (f" (turned {camera['rotation']} deg)" if camera["rotation"] else "")
        for name, camera in settings["cameras"].items()))
    return settings


def check_rotation(lens, camera_settings, name):
    """Stop if a camera is turned differently from when its lens was calibrated: the calibration
    would then describe a different image. Lens files from before rotations count as 0."""
    # `lens` is a lens file's contents (a dict). .get("rotation", 0): its rotation, or 0 if the
    # file has no such key (files written before rotation existed).
    calibrated = lens.get("rotation", 0)
    if calibrated != camera_settings["rotation"]:
        # raise SystemExit(message): stop the program, printing the message (no error trace).
        raise SystemExit(f"The {name} camera is turned {camera_settings['rotation']} deg, but it was calibrated "
                         f"turned {calibrated} deg. Use --{name}-rotate {calibrated}, or recalibrate with the "
                         "new rotation.")


def load_json(path):
    # `with ... as file:` opens the file and closes it automatically at the end of the block, even
    # if an error happens inside. encoding="utf-8" so it reads the same on every OS.
    # json.load turns the JSON text into dicts, lists, numbers and strings.
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    """Write JSON atomically, so an interrupted run never leaves a half-written file."""
    path = Path(path)
    # Create the folder the file goes in (path.parent), and any missing folders above it
    # (parents=True). exist_ok=True: no error if it already exists.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file next to it first, e.g. extrinsics.json.tmp.
    # path.with_name(...): the same folder, a different file name.
    temporary = path.with_name(path.name + ".tmp")
    # json.dumps: data -> JSON text; indent=2 spreads it over lines, indented 2 spaces, readable.
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    # Then rename it over the real file in one step. A rename either fully happens or not at all,
    # so if the program is stopped (Esc, crash, power loss) mid-write, only the .tmp file is
    # broken and the old real file is still intact.
    os.replace(temporary, path)
