import json

import numpy as np
import pytest

from demo_transfer import skill as skills


def calibration(tmp_path):
    calib = tmp_path / "calibration"
    calib.mkdir(parents=True)
    for name in skills.CALIB_FILES:
        (calib / name).write_text(json.dumps({"file": name}))
    return calib


def step(picked="block", target="bowl", x=0.2):
    T = np.eye(4)
    T[0, 3] = x
    return {"picked": picked, "target": target, "T_base_object": T,
            "key_poses": {"pre_pick": T, "pick": T, "lift": T},
            "T_target_object": np.eye(4), "T_gripper_object": np.eye(4), "gripper_closed": 17.2,
            "wrist_view": "images/demo_1_step_1.png"}


def test_create_copies_the_calibration_and_refuses_a_duplicate(tmp_path):
    folder, skill = skills.create("pick_block", calibration(tmp_path), tmp_path / "skills")
    assert json.loads((folder / "calibration" / "extrinsics.json").read_text()) == {"file": "extrinsics.json"}
    assert skill["demonstrations"] == []
    with pytest.raises(FileExistsError):
        skills.create("pick_block", calibration(tmp_path / "again"), tmp_path / "skills")


def test_demonstrations_round_trip_with_numpy_poses(tmp_path):
    folder, skill = skills.create("pick_block", calibration(tmp_path), tmp_path / "skills")
    skill["objects"]["block"] = {"height_m": 0.04, "views": ["images/block_0.png"]}
    assert skills.add_demonstration(folder, skill, {"steps": [step(x=0.2)]}) == 1
    assert skills.add_demonstration(folder, skill, {"steps": [step(x=0.3)]}) == 2

    loaded = skills.load(folder)
    assert loaded["objects"]["block"]["height_m"] == 0.04
    second = loaded["demonstrations"][1]
    assert second["number"] == 2
    assert isinstance(second["steps"][0]["T_base_object"], np.ndarray)
    assert second["steps"][0]["T_base_object"][0, 3] == 0.3
    assert isinstance(second["steps"][0]["key_poses"]["pick"], np.ndarray)
    assert second["steps"][0]["gripper_closed"] == 17.2


def test_a_demonstration_with_different_steps_is_refused(tmp_path):
    folder, skill = skills.create("two_steps", calibration(tmp_path), tmp_path / "skills")
    skills.add_demonstration(folder, skill, {"steps": [step("block", "bowl"), step("cup", "tray")]})
    with pytest.raises(ValueError, match="block -> bowl then cup -> tray"):
        skills.add_demonstration(folder, skill, {"steps": [step("cup", "tray")]})
    assert len(skills.load(folder)["demonstrations"]) == 1


def test_images_are_saved_under_the_skill(tmp_path):
    folder, _ = skills.create("pick_block", calibration(tmp_path), tmp_path / "skills")
    relative = skills.save_image(folder, "images/block_0.png", np.zeros((8, 8, 3), np.uint8))
    assert (folder / relative).exists()
