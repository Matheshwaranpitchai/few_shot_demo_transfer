"""How a taught Skill is stored: one folder per Skill (DESIGN: Teaching step 9).

skills/<name>/
  skill.json                 name, created, objects, demonstrations (4x4 poses as nested lists)
  calibration/               the calibration it was taught with, copied in so a later recalibration can't break it
  images/                    Reference Views and wrist frames, referenced from skill.json by relative path

objects:        {name: {"height_m": float | None, "views": [image paths], "wrist_views": [image paths],
                        "outline": [[x, y], ...], "looks": [{"scene": image path, "mask": image path}],
                        "floor_mm2": [float]}}
                (views: External Camera crops; outline: the footprint in the object frame, metres, from
                analyse.object_pose; looks: the whole External Camera picture and the object's mask in it, one per
                Demonstration, and floor_mm2 its footprint area then: run.py's DINO look needs both)
demonstrations: [{"number": int, "steps": [step, ...]}], where a step is
  {"picked": name, "target": name,
   "T_base_object": 4x4,             Picked Object's pose on the table when picked
   "key_poses": {"pre_pick": 4x4, "pick": 4x4, "lift": 4x4},   gripper poses relative to the Picked Object
   "T_target_object": 4x4,           where the Picked Object ended up, relative to the Place Target
   "T_gripper_object": 4x4,          object-in-gripper offset at the close
   "gripper_closed": float, "gripper_open": float (at pre-pick), "wrist_view": image path}
Keys starting with "T_" (and every key_poses entry) load as numpy arrays.
"""

import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from demo_transfer.config import CALIB_DIR, load_json, save_json

SKILLS_DIR = Path("skills")
CALIB_FILES = ("external_lens.json", "wrist_lens.json", "extrinsics.json")


def _to_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _to_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_json(v) for v in value]
    return value


def _from_json(value, key=""):
    if isinstance(value, dict):
        return {k: _from_json(v, k if key != "key_poses" else "T_") for k, v in value.items()}
    if isinstance(value, list):
        return np.array(value) if key.startswith("T_") else [_from_json(v) for v in value]
    return value


def create(name, calib_dir=CALIB_DIR, skills_dir=SKILLS_DIR):
    folder = Path(skills_dir) / name
    if folder.exists():
        raise FileExistsError(f"Skill {name!r} already exists in {folder}; append Demonstrations to it instead.")
    (folder / "calibration").mkdir(parents=True)
    for file in CALIB_FILES:
        shutil.copy2(Path(calib_dir) / file, folder / "calibration" / file)
    skill = {"name": name, "created": datetime.now().isoformat(timespec="seconds"), "objects": {},
             "demonstrations": []}
    save(folder, skill)
    return folder, skill


def load(folder):
    return _from_json(load_json(Path(folder) / "skill.json"))


def save(folder, skill):
    save_json(Path(folder) / "skill.json", _to_json(skill))


def save_image(folder, relative, image):
    path = Path(folder) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
    return str(relative)


def step_sequence(demonstration):
    return [(step["picked"], step["target"]) for step in demonstration["steps"]]


def add_demonstration(folder, skill, demonstration):
    """Append a Demonstration (numbered highest + 1). Its Steps must match the Skill's first Demonstration."""
    if skill["demonstrations"] and step_sequence(demonstration) != step_sequence(skill["demonstrations"][0]):
        first = " then ".join(f"{p} -> {t}" for p, t in step_sequence(skill["demonstrations"][0]))
        raise ValueError(f"This Demonstration's Steps differ from the Skill's ({first}); record it again.")
    number = max((d["number"] for d in skill["demonstrations"]), default=0) + 1
    skill["demonstrations"].append({**demonstration, "number": number})
    save(folder, skill)
    return number
