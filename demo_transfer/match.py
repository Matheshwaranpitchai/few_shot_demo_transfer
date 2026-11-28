"""Recognise objects by DINOv2 against a Skill's Reference Views (DESIGN: Teaching step 4, Execution step 2).

Embedder()                          loads DINOv2 ViT-S/14 once (~8 s, weights download on first use)
  .embed(images) -> (N, 384)        one unit-length vector per image (the CLS token)
  .grid(image) -> (rows, columns, 384)   unit-length patch vectors of one picture (for look.py)
crop(image, contour) -> image       an object's crop from an External Camera image, for embed()
name_objects(embeddings, references) -> [name or None]
  references: {name: (M, 384) embeddings of that object's Reference Views}
"""

import cv2
import numpy as np

MODEL = "facebook/dinov2-small"
SIZE = 224
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])  # ImageNet, RGB
CROP_MARGIN = 0.15  # of the object's box size, on each side: DINOv2 needs a little context
GRID_SIZE = (644, 364)  # Embedder.grid: the External Camera's 16:9 picture as 46 x 26 patches
MIN_SIMILARITY = 0.5  # cosine; below this an object is not one of the Skill's (Execution ignores it)


class Embedder:
    def __init__(self, model=MODEL):
        import torch  # slow to import: only when DINOv2 is used
        from transformers import AutoModel

        self._torch = torch
        self._model = AutoModel.from_pretrained(model).eval()

    def _pixels(self, images, size):
        rgb = [cv2.cvtColor(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
               for img in images]
        x = (np.stack(rgb).astype(np.float32) / 255 - MEAN) / STD
        return self._torch.from_numpy(x.transpose(0, 3, 1, 2).astype(np.float32))

    def tokens(self, images, size=SIZE):
        """Unit-length tokens (N, 1 + (size / 14) ** 2, 384): CLS first, then the patches row by row."""
        with self._torch.inference_mode():
            out = self._model(pixel_values=self._pixels(images, size)).last_hidden_state.numpy()
        return out / np.linalg.norm(out, axis=-1, keepdims=True)

    def grid(self, image, size=GRID_SIZE):
        """Unit-length patch vectors (rows, columns, 384) of one picture shrunk to `size` (width, height; multiples
        of 14): 46 x 26 patches at the default, one patch ~28 px of a 1280 x 720 picture."""
        rgb = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = self._torch.from_numpy(((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
                                   .astype(np.float32))
        with self._torch.inference_mode():
            out = self._model(pixel_values=x).last_hidden_state.numpy()[0, 1:]
        out /= np.linalg.norm(out, axis=-1, keepdims=True)
        return out.reshape(size[1] // 14, size[0] // 14, -1)

    def embed(self, images):
        return self.tokens(images)[:, 0] if len(images) else np.empty((0, 384))


def crop(image, contour):
    x, y, w, h = cv2.boundingRect(np.asarray(contour, np.int32))
    mx, my = round(w * CROP_MARGIN), round(h * CROP_MARGIN)
    return image[max(0, y - my):y + h + my, max(0, x - mx):x + w + mx]


def name_objects(embeddings, references, min_similarity=MIN_SIMILARITY):
    """Each object gets the name whose best Reference View is most similar, or None if none reaches
    min_similarity. Several objects may get the same name (identical copies)."""
    names = list(references)
    if not names:
        return [None] * len(embeddings)
    best = np.array([[(references[n] @ e).max() for n in names] for e in embeddings]).reshape(len(embeddings), -1)
    return [names[i] if s[i] >= min_similarity else None for s, i in zip(best, best.argmax(axis=1), strict=True)]
