"""scripts/teach.py end to end on a fake arm, fake cameras and scripted keys: one Demonstration, block into bowl."""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_analyse import KEYS

from demo_transfer import app as app_module
from demo_transfer import skill as skills
from demo_transfer import ui
from demo_transfer.config import save_json
from demo_transfer.geometry import make_T
from demo_transfer.robot import JOINTS, FakeFollower

W, H, F = 640, 480, 500.0
T_BASE_EXTERNAL = make_T(np.diag([1.0, -1.0, -1.0]), [0.2, 0.0, 0.6])  # 60 cm above the table, looking down
REST = dict(zip(JOINTS, KEYS[0][0], strict=True))  # where the scripted leader starts: the line-up passes at once


def pixel(x, y):
    return int(F * (x - 0.2) / 0.6 + W / 2), int(F * -y / 0.6 + H / 2)


def table_image():
    return np.full((H, W, 3), (170, 185, 200), np.uint8)


class World:
    def __init__(self):
        from demo_transfer.kinematics import Kinematics

        kin = Kinematics()
        t = np.arange(0, 10, 1 / 30)
        times = [k[1] for k in KEYS]
        self.trajectory = np.column_stack([np.interp(t, times, [k[0][j] for k in KEYS]) for j in range(6)])
        self.read_count = 0
        self.objects_on = False
        self.scene = table_image()
        for q, half, colour in ((KEYS[1][0], 0.02, (40, 60, 160)), (KEYS[6][0], 0.05, (200, 120, 40))):
            x, y = kin.fk(dict(zip(JOINTS, q, strict=True)))[:2, 3]
            (u0, v0), (u1, v1) = pixel(x - half, y + half), pixel(x + half, y - half)
            cv2.rectangle(self.scene, (u0, v0), (u1, v1), colour, -1)


class Camera:
    def __init__(self, world, name):
        self.world, self.name, self.label = world, name, name

    def read_latest(self):
        if self.name == "wrist":
            return np.full((H, W, 3), 128, np.uint8)
        return self.world.scene.copy() if self.world.objects_on else table_image()

    async_read = read_latest

    def disconnect(self):
        pass


class Leader:
    def __init__(self, world):
        self.world = world

    def read(self):
        i = min(self.world.read_count, len(self.world.trajectory) - 1)
        self.world.read_count += 1
        return dict(zip(JOINTS, self.world.trajectory[i].tolist(), strict=True))

    def disconnect(self):
        pass


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(seconds, 1 / 30)


class FakeEmbedder:
    def embed(self, images):
        return np.zeros((len(images), 384))


def write_calibration(folder):
    K = [[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]]
    for name in ("external", "wrist"):
        save_json(folder / f"{name}_lens.json", {"width": W, "height": H, "rotation": 0, "K": K, "dist": [0] * 5,
                                                 "rms_px": 0.1, "views": 10})
    save_json(folder / "extrinsics.json", {"joint_offsets_deg": dict.fromkeys(JOINTS[:5], 0.0),
                                           "T_tool_wrist": np.eye(4).tolist(),
                                           "T_base_external": T_BASE_EXTERNAL.tolist(), "table_plane": [0, 0, 1, 0]})


def test_teach_one_demonstration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_calibration(Path("calibration"))
    world = World()
    follower = FakeFollower(start=REST, object_width=20.0)
    lines, pending = {"text": ""}, []
    names = iter(["bowl", "block"])  # largest first

    def draw_text(image, text_lines, scale=0.8):
        if scale == 0.6:  # the status footer, not an object label
            lines["text"] = " | ".join(text for text, _ in text_lines)
        real_draw_text(image, text_lines, scale)

    def show(window, image, max_width=1600):
        text = lines["text"]
        assert "Rejected" not in text and "Stopped" not in text, text
        if pending:
            return pending.pop(0)
        if "set up another" in text:
            return ord("q")
        if "Empty Scene" in text:
            return ui.KEY_ENTER
        if "Place the objects" in text:
            world.objects_on = True
            return ui.KEY_ENTER if ": 2 found" in text else -1
        if "Name of the highlighted object" in text:
            pending.extend([*map(ord, next(names)), ui.KEY_ENTER])
            return pending.pop(0)
        if "(cm, 0-30)" in text:
            pending.extend([ord("4"), ui.KEY_ENTER])
            return pending.pop(0)
        if "Enter: accept" in text or "link the leader" in text or "Step 1:" in text:
            return ui.KEY_ENTER
        if "Recording" in text:
            return ui.KEY_ENTER if world.read_count >= len(world.trajectory) else -1
        return -1

    real_draw_text = ui.draw_text
    clock = Clock()
    spec = importlib.util.spec_from_file_location("teach", Path(__file__).parents[1] / "scripts" / "teach.py")
    teach = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(teach)
    monkeypatch.setattr(ui, "draw_text", draw_text)
    monkeypatch.setattr(ui, "show", show)
    monkeypatch.setattr(ui, "open_camera", lambda settings, name: Camera(world, name))
    monkeypatch.setattr(cv2, "setMouseCallback", lambda *a: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(app_module, "Follower", lambda *a: follower)
    monkeypatch.setattr(app_module, "Leader", lambda *a: Leader(world))
    monkeypatch.setattr(app_module, "time", clock)
    monkeypatch.setattr(teach, "time", clock)
    monkeypatch.setattr(teach, "Embedder", FakeEmbedder)
    monkeypatch.setattr(teach, "scan_zone", lambda kin, rest: (np.zeros(2), 0.05))
    # two fixed scan views (aiming has its own test; this fake camera mount can't aim at a picture position)
    monkeypatch.setattr(teach, "views_of", lambda *a: [REST, {**REST, "shoulder_pan": REST["shoulder_pan"] + 4}])
    monkeypatch.setattr(sys, "argv", ["teach.py", "demo"])

    teach.main()

    skill = skills.load(Path("skills/demo"))
    assert [skills.step_sequence(d) for d in skill["demonstrations"]] == [[("block", "bowl")]]
    assert {n: o["height_m"] for n, o in skill["objects"].items()} == {"block": 0.04, "bowl": 0.04}
    assert [len(o["wrist_views"]) for o in skill["objects"].values()] == [2, 2]  # the height scan views
    for o in skill["objects"].values():  # what run.py's DINO look needs
        assert len(o["looks"]) == 1 and (Path("skills/demo") / o["looks"][0]["mask"]).exists()
        assert o["floor_mm2"][0] > 0
    step = skill["demonstrations"][0]["steps"][0]
    assert (Path("skills/demo") / step["wrist_view"]).exists()
    assert not Path("skills/.recording_demo").exists()
    assert follower.read()["shoulder_pan"] == pytest.approx(REST["shoulder_pan"])  # back at rest


def test_later_demonstrations_ignore_objects_the_skill_does_not_know(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("teach", Path(__file__).parents[1] / "scripts" / "teach.py")
    teach = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(teach)
    cv2.imwrite(str(tmp_path / "box.png"), np.zeros((8, 8, 3), np.uint8))

    class Embedder:
        def embed(self, images):  # the reference, then the scene's objects: a box and a stranger
            return np.array([[1.0, 0]] if len(images) == 1 and images[0].shape == (8, 8, 3) else [[1.0, 0], [0, 1.0]])

    app = SimpleNamespace(pool=ThreadPoolExecutor(1), wait=lambda future, lines: future.result())
    square = np.array([[10, 10], [30, 10], [30, 30], [10, 30]])
    objects = [{"contour": square, "centroid": np.array([20.0, 20])},
               {"contour": square + 50, "centroid": np.array([70.0, 70])}]
    skill = {"objects": {"box": {"views": ["box.png"]}}}
    kept = teach.name_all(app, table_image(), objects, tmp_path, skill, Embedder())
    assert [o["name"] for o in kept] == ["box"]  # no typing asked for the stranger
