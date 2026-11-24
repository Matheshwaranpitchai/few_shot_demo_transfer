"""Spike #7: how fast is DINOv2 ViT-S/14 on this machine's CPU?

    python scripts/spikes/dino_speed.py

Times one image at 224 and 448 px (wrist relocation after a Pick Miss), and a batch of 6 object crops at
224 px (matching every object found in one detection pass). Downloads the model (~90 MB) on first run.
"""

import platform
import time

import numpy as np
import torch
from transformers import AutoModel

MODEL = "facebook/dinov2-small"  # ViT-S/14
RUNS = 10


def time_forward(model, batch, size):
    x = torch.rand(batch, 3, size, size)
    with torch.inference_mode():
        model(pixel_values=x)  # warm-up
        times = []
        for _ in range(RUNS):
            start = time.perf_counter()
            model(pixel_values=x)
            times.append(time.perf_counter() - start)
    return np.median(times), max(times)


def main():
    cpu = platform.processor() or platform.machine()
    print(f"{cpu} | torch {torch.__version__} | {torch.get_num_threads()} threads")
    start = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL).eval()
    print(f"model load: {time.perf_counter() - start:.1f} s")
    for batch, size, use in ((1, 224, "one crop"), (1, 448, "one wrist frame, finer patches"), (6, 224, "6 crops")):
        median, worst = time_forward(model, batch, size)
        print(f"batch {batch} @ {size} px ({use}): median {median * 1000:.0f} ms, max {worst * 1000:.0f} ms")


if __name__ == "__main__":
    main()
