def test_core_dependencies_import():
    import cv2
    import numpy as np

    assert np.zeros(3).shape == (3,)
    # The UI needs a GUI build of OpenCV; the headless build reports "GUI: NONE".
    gui = next(line for line in cv2.getBuildInformation().splitlines() if line.strip().startswith("GUI:"))
    assert "NONE" not in gui, gui
