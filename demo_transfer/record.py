"""Record a Demonstration: leader-arm teleop, logged at about 30 Hz (DESIGN: Teaching step 6).

teleop_step(follower, leader) -> (follower pose, leader pose, gripper load)   one control cycle
Recording(folder): add() samples, frames are written as JPEG from a thread so the loop keeps its rate;
  arrays() -> the recording dict analyse.analyse() takes; wrist_frame(i) reads one frame back.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from demo_transfer.robot import JOINTS

RATE_HZ = 30.0


def teleop_step(follower, leader):
    target = leader.read()
    follower.command(target)
    return follower.read(), target, follower.read_gripper_load()


class Recording:
    def __init__(self, folder):
        self.folder = Path(folder)
        for camera in ("wrist", "external"):
            (self.folder / camera).mkdir(parents=True, exist_ok=True)
        self.t, self.follower, self.leader, self.load = [], [], [], []
        self._writer = ThreadPoolExecutor(2)
        self._pending = []

    def add(self, t, follower, leader, load, wrist, external):
        i = len(self.t)
        self.t.append(t)
        self.follower.append([follower[j] for j in JOINTS])
        self.leader.append([leader[j] for j in JOINTS])
        self.load.append(load)
        for camera, image in (("wrist", wrist), ("external", external)):
            self._pending.append(self._writer.submit(cv2.imwrite, str(self._frame(camera, i)), image))

    def _frame(self, camera, i):
        return self.folder / camera / f"{i:05d}.jpg"

    def close(self):
        """Wait for every frame to be on disk; raises if one could not be written."""
        self._writer.shutdown(wait=True)
        failed = [f for f in self._pending if not f.result()]
        if failed:
            raise OSError(f"{len(failed)} frames could not be written to {self.folder}")

    def arrays(self):
        return {"t": np.array(self.t) - self.t[0], "follower": np.array(self.follower),
                "leader": np.array(self.leader), "load": np.array(self.load)}

    def wrist_frame(self, i):
        return cv2.imread(str(self._frame("wrist", i)))
