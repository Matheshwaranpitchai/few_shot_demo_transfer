"""Find an object again with the Wrist Camera after a Pick Miss (DESIGN: Execution step 7).

reference_patches(embedder, views) -> (object (M, 384), background (B, 384))   from its wrist Reference Views:
  the central third (the object, plus some table) and the border ring (table)
locate(embedder, frame, references) -> (centre pixel (2,), outline pixels (K, 2)) or None
  A frame patch is the object when its best similarity to the object patches reaches MIN_SIMILARITY and beats
  its best similarity to the background by MARGIN. The largest such region gives the centre and the outline
  (for a rough yaw fit).
"""

import cv2
import numpy as np

SIZE, PATCH = 448, 14
GRID = SIZE // PATCH  # 32 x 32 patches
CENTRE = 1 / 3  # the height scan aimed the Wrist Camera at the object: it fills the central third of those views
BORDER = 4  # patches: the ring of each Reference View taken as background
MIN_SIMILARITY = 0.6
MARGIN = 0.05
MIN_PATCHES = 3


def _patches(embedder, images):
    return embedder.tokens(images, SIZE)[:, 1:].reshape(len(images), GRID, GRID, -1)


def reference_patches(embedder, views):
    lo, hi = round(GRID * (1 - CENTRE) / 2), round(GRID * (1 + CENTRE) / 2)
    patches = _patches(embedder, views)
    ring = np.ones((GRID, GRID), bool)
    ring[BORDER:-BORDER, BORDER:-BORDER] = False
    return patches[:, lo:hi, lo:hi].reshape(-1, patches.shape[-1]), patches[:, ring]


def locate(embedder, frame, references):
    patches = _patches(embedder, [frame])[0]
    obj, background = ((patches @ r.reshape(-1, r.shape[-1]).T).max(axis=-1) for r in references)  # (GRID, GRID)
    found = (obj >= MIN_SIMILARITY) & (obj > background + MARGIN)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(found.astype(np.uint8))
    if count < 2:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < MIN_PATCHES:
        return None
    mask = (labels == best).astype(np.uint8)
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    scale = np.array([frame.shape[1], frame.shape[0]]) / GRID
    ys, xs = np.nonzero(mask)
    centre = (np.array([xs.mean(), ys.mean()]) + 0.5) * scale
    return centre, (contour.reshape(-1, 2) + 0.5) * scale
