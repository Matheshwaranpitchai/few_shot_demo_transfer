import numpy as np

from demo_transfer.relocate import GRID, locate, reference_patches


class GridEmbedder:
    """Patch tokens straight from the image: a patch is "red" or "grey" by the colour at its centre."""

    def tokens(self, images, size):
        out = []
        for img in images:
            ys, xs = ((np.arange(GRID) + 0.5) * img.shape[0] / GRID).astype(int), \
                ((np.arange(GRID) + 0.5) * img.shape[1] / GRID).astype(int)
            red = img[ys][:, xs, 2] > 150
            patches = np.where(red[..., None], [1.0, 0, 0], [0, 1.0, 0])
            out.append(np.vstack([[[0, 0, 1.0]], patches.reshape(-1, 3)]))
        return np.array(out)


def test_finds_the_object_where_its_patches_match():
    view = np.full((720, 1280, 3), 100, np.uint8)
    view[300:420, 560:720] = (0, 0, 255)  # the object, centred as the height scan left it
    references = reference_patches(GridEmbedder(), [view])
    frame = np.full((720, 1280, 3), 100, np.uint8)
    frame[100:220, 900:1060] = (0, 0, 255)  # moved up and right
    centre, outline = locate(GridEmbedder(), frame, references)
    assert np.allclose(centre, [980, 160], atol=25)
    assert outline[:, 0].min() > 850 and outline[:, 1].max() < 260
    assert locate(GridEmbedder(), np.full((720, 1280, 3), 100, np.uint8)[..., ::-1] * 0, references) is None
