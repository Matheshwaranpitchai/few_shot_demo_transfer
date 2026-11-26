import cv2
import numpy as np

from demo_transfer.detect import detect_objects, table_projector

H, W = 360, 640


def table():
    rng = np.random.default_rng(0)
    img = np.full((H, W, 3), (170, 185, 200), np.uint8)  # beige table, BGR
    return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)  # camera noise


def test_finds_objects_with_their_centres_and_ignores_noise():
    empty = table()
    scene = table()  # different noise, same table
    cv2.rectangle(scene, (100, 100), (160, 140), (40, 60, 160), -1)  # red box
    cv2.circle(scene, (400, 200), 30, (200, 120, 40), -1)  # blue disc
    objects = detect_objects(empty, scene)
    assert len(objects) == 2
    centres = sorted(o["centroid"].round().tolist() for o in objects)
    assert np.allclose(centres, [[130, 120], [400, 200]], atol=2)


def test_a_shadow_alone_is_not_an_object_but_a_bright_object_is():
    empty = table()
    scene = empty.copy()
    shadow = scene[50:150, 300:450].astype(int) - 30  # darker, same colour
    scene[50:150, 300:450] = np.clip(shadow, 0, 255)
    cv2.rectangle(scene, (500, 250), (560, 300), (235, 240, 245), -1)  # white object on beige: brightening
    objects = detect_objects(empty, scene)
    assert len(objects) == 1
    assert np.allclose(objects[0]["centroid"], [530, 275], atol=2)


def test_specks_are_dropped():
    empty = table()
    scene = empty.copy()
    scene[10:13, 10:13] = (0, 0, 0)
    assert detect_objects(empty, scene) == []


def test_out_of_reach_objects_are_dropped_with_a_table_projection():
    # Camera 0.6 m straight above the base origin looking down; table at z = 0.
    K = np.array([[500.0, 0, W / 2], [0, 500.0, H / 2], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])  # optical z points down
    T[:3, 3] = [0, 0, 0.6]
    to_table = table_projector((K, np.zeros(5), (W, H)), {"T_base_external": T.tolist(), "table_plane": [0, 0, 1, 0]})
    assert np.allclose(to_table(np.array([[W / 2, H / 2]])), [[0, 0, 0]], atol=1e-9)
    assert np.allclose(to_table(np.array([[W / 2 + 50, H / 2]]))[0, :2], [0.06, 0], atol=1e-9)  # 50 px = 6 cm
    assert np.allclose(to_table(np.array([[W / 2 + 50, H / 2]]), height=0.3), [[0.03, 0, 0.3]], atol=1e-9)

    empty = table()
    scene = table()
    cv2.circle(scene, (W // 2 + 50, H // 2), 12, (40, 60, 160), -1)  # 6 cm out: kept
    cv2.circle(scene, (W - 30, H // 2), 12, (40, 60, 160), -1)  # 35 cm out: dropped at 0.3 m reach
    objects = detect_objects(empty, scene, to_table, max_reach_m=0.3)
    assert len(objects) == 1 and np.allclose(objects[0]["centroid"], [W / 2 + 50, H / 2], atol=2)
