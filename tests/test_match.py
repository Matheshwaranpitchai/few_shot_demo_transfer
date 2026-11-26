import numpy as np

from demo_transfer.match import crop, name_objects


def unit(*v):
    v = np.array(v, float)
    return v / np.linalg.norm(v)


def test_each_object_takes_its_best_reference_and_strangers_get_none():
    references = {"block": np.array([unit(1, 0, 0), unit(1, 0.2, 0)]), "bowl": np.array([unit(0, 1, 0)])}
    found = np.array([unit(0.1, 1, 0), unit(1, 0.1, 0), unit(1, 0.15, 0), unit(0, 0, 1)])
    assert name_objects(found, references) == ["bowl", "block", "block", None]  # two identical blocks
    assert name_objects(found, {}) == [None] * 4


def test_crop_keeps_a_margin_and_stays_inside_the_image():
    image = np.zeros((100, 200, 3), np.uint8)
    assert crop(image, [[50, 40], [70, 40], [70, 60], [50, 60]]).shape == (27, 27, 3)  # 21 px box + 3 px each side
    assert crop(image, [[0, 0], [20, 0], [20, 20], [0, 20]]).shape == (24, 24, 3)
