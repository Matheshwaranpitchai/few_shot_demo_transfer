"""scripts/run.py end to end on the fake arm and cameras of test_teach_flow, after teaching a Skill there."""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_teach_flow import REST
from test_teach_flow import test_teach_one_demonstration as teach_skill  # not collected again here

from demo_transfer import app as app_module
from demo_transfer import ui


class ColourEmbedder:
    """Mean colour as the embedding: the red block and the blue bowl stay apart."""

    def embed(self, images):
        out = np.zeros((len(images), 384))
        for i, img in enumerate(images):
            out[i, :3] = img.reshape(-1, 3).mean(axis=0) - 150
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def grid(self, image, size=(644, 364)):
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(float)
        rows, columns = size[1] // 14, size[0] // 14
        means = small[:rows * 14, :columns * 14].reshape(rows, 14, columns, 14, 3).mean(axis=(1, 3)) - 150
        out = np.zeros((rows, columns, 384))
        out[..., :3] = means
        return out / np.linalg.norm(out, axis=-1, keepdims=True)

    def tokens(self, images, size):
        return np.ones((len(images), 1 + (size // 14) ** 2, 384)) / np.sqrt(384)  # nothing stands out


def run_skill(tmp_path, monkeypatch, object_width):
    teach_skill(tmp_path, monkeypatch)  # leaves skills/demo and the fakes patched in
    world = app_module.ui.open_camera(None, "external").world
    world.objects_on = False
    follower = app_module.Follower()
    follower.object_width = object_width
    lines = {"text": ""}
    messages = []

    def show(window, image, max_width=1600):
        text = lines["text"]
        assert "Stopped (Esc)" not in text, text
        if "Enter: run again" in text:
            messages.append(text)
            return ord("q")
        if "missed" in text:
            return ord("q")
        if "Empty Scene" in text:
            return ui.KEY_ENTER
        if "Place the objects" in text:
            world.objects_on = True
            return ui.KEY_ENTER
        return -1

    def draw_text(image, text_lines, scale=0.8):
        if scale == 0.6:
            lines["text"] = " | ".join(text for text, _ in text_lines)

    spec = importlib.util.spec_from_file_location("run", Path(__file__).parents[1] / "scripts" / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    monkeypatch.setattr(ui, "show", show)
    monkeypatch.setattr(ui, "draw_text", draw_text)
    monkeypatch.setattr(run, "Embedder", ColourEmbedder)
    calls = {"detect": 0, "relocate": 0}
    for name in calls:
        real = getattr(run, name)
        monkeypatch.setattr(run, name, lambda *a, real=real, name=name: (calls.__setitem__(name, calls[name] + 1),
                                                                         real(*a))[1])
    monkeypatch.setattr(sys, "argv", ["run.py", "demo"])
    run.main()
    return messages, follower, calls


def test_run_picks_the_block_into_the_bowl(tmp_path, monkeypatch):
    messages, follower, calls = run_skill(tmp_path, monkeypatch, object_width=20.0)
    assert messages and "Done: 1 Step(s)." in messages[0], messages
    assert calls == {"detect": 1, "relocate": 0}
    assert follower.read()["shoulder_pan"] == pytest.approx(REST["shoulder_pan"])


def test_repeated_pick_misses_ask_the_user_then_stop(tmp_path, monkeypatch):
    messages, follower, calls = run_skill(tmp_path, monkeypatch, object_width=None)  # the jaws close on nothing
    assert messages and "stopped after repeated Pick Misses" in messages[0], messages
    # 2 retries: each looks with the Wrist Camera, finds nothing, falls back to the External Camera
    assert calls == {"detect": 3, "relocate": 2}
    assert follower.read()["shoulder_pan"] == pytest.approx(REST["shoulder_pan"])
