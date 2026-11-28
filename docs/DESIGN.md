# Design (v1)

Terms in **bold** are defined in [`GLOSSARY.md`](../GLOSSARY.md). Why there is no learning: [ADR 0001](adr/0001-classical-pipeline-no-learning.md).
Every number below is a starting default kept in a config file.

## Scope

- **Robot:** SO-101 follower (SO-100 not supported in v1), single arm, driven through LeRobot. Leader arm: any LeRobot teleoperator, chosen by its type name: the standard `so101_leader` (default) or an installed plugin such as `encoder_leader`. No leader-specific code.
- **Install:** `uv pip install -r requirements.txt --override overrides.txt`. The override keeps LeRobot's headless OpenCV out, so the GUI build (`opencv-python<5`) is the only `cv2`.
- **Cameras:** one fixed RGB **External Camera** and one RGB **Wrist Camera**.
- **Computer:** CPU-only laptop. Plain `python script.py`, dependencies in `requirements.txt` (on Linux, point torch at the CPU wheel index).
- **UI:** one OpenCV window showing the live camera frames with text instructions on top, driven from the keyboard and mouse. Slow work (DINOv2, IK) runs in a thread so the window keeps redrawing.
- **Tasks:** rigid tabletop objects. A task is an ordered list of **Steps**, each one pick-and-place: **Picked Object** → **Place Target**.
- **Out of scope for v1:**
  - Steps with no Place Target
  - picking an object that has something on or in it
  - contact-rich and deformable tasks
  - wrist alignment before the pick
  - coverage maps
  - Wrist Camera jaw masking

## Calibration

- Two existing scripts are reused (External Camera lens calibration, and robot-to-camera hand-eye calibration). They are ported onto this project's own robot and kinematics code.
- They output:
  - the lens intrinsics of both cameras
  - the External Camera → base transform
  - the Wrist Camera → gripper transform
  - the table plane
  - fitted joint zero offsets (shoulder lift, elbow, wrist flex), which the kinematics must apply
- Each Skill keeps a copy of the calibration it was taught with.

## Teaching

1. **Empty Scene**, taken once per session, with the arm at **Rest Pose**.
2. **Place objects** outside the **Scan Zone**, which is drawn on the External Camera view. A task object inside the zone gets a warning: move it out, or type its height.
3. **Find objects** by the background difference:
   - 5×5 blur, then LAB difference against the Empty Scene, with darkening weighted 0.3 so shadows count less.
   - Threshold 14, then 5×5 open and close.
   - Drop regions under 100 px and regions more than 0.45 m from the base.
   - Each region left is one object, its outline the silhouette. What it stands on (its footprint) is the outline cast onto the table and cast at the object's top height, overlapped (the camera also sees the near sides); its centre is the footprint's area centre.
4. **Name objects:**
   - First Demonstration of a Skill: each object is highlighted in turn and the user types its name, or presses Delete to drop it.
   - Later Demonstrations: objects get their names by DINOv2 matching against the Skill's **Reference Views**; objects it doesn't recognise are ignored.
   - A missed object: press A and drag a box. The difference is redone inside the box with a lower threshold.
5. **Height scan**, once per object per Skill. An object that already has a height is skipped.
   - Only pan and wrist flex move (wrist flex first, then pan), nearest object first, with no per-move collision checks (objects are outside the Scan Zone, a circle around the pan axis). Objects inside the zone get a typed height.
   - Up to 4 views: the first puts the object's foot just above the jaws in the wrist picture, the others put it left and right of centre.
   - Wait for each wrist picture until it stops moving: at least 0.45 s, at most 1 s (measured on the robot: the arm sways for 0.3–0.4 s).
   - Stereo of view 1 against each other view (ported from ordt2): the camera move is corrected from still-scene matches (the joint readings are ~1° out), a plane sweep gives each pixel its height, the table is fitted around the object, and the top is the highest well-supported peak. The height is the middle of the corrected pairs ("unsure" if none was corrected or they differ by more than 1 cm). It is shown on screen, and E lets the user type it in cm (0–30).
   - The wrist views are kept as Reference Views.
6. **Record the Demonstration** with leader-arm teleop.
   - When the leader connects, it is held in the follower's pose and its readings are shifted to equal the follower's (its own zero, e.g. the encoder leader's reference pose, doesn't matter).
   - The leader is linked only for the Demonstration. Before it starts, the user lines the leader up with the follower (within 5°, gripper within 10); then the follower follows it live, with no jump and without moving on its own.
   - Enter starts and stops recording. Joints and both cameras are logged at about 30 Hz.
7. **Split into Steps** at gripper events.
   - A hold starts when the gripper has been still for 0.2 s and is either blocked more than 2 units wider than the leader commands, or loaded above 100.
   - A hold counts only if it lasts at least 1.0 s.
   - When a hold ends, the gripper opening is a place. The gripper closing further is a slip, and not a Step.
8. **Assign roles.**
   - The Picked Object is the object within 3 cm of the midpoint between the jaw tips when the jaws close.
   - The Place Target is the object under that point when they open.
   - Reject the Demonstration if either is missing, or if its Step sequence differs from the Skill's.
9. **Store for each Step:**
   - **Key Poses** relative to the Picked Object (pre-pick, pick, lift), taken from the leader joints
   - the Picked Object's place pose relative to the Place Target
   - the object-in-gripper offset at the close, taken from the follower joints (no slip assumed)
   - the gripper's closed position
   - the Wrist Camera frame at pre-pick, kept as a Reference View
   - and per object: the whole External Camera picture with the object's mask in it, and its footprint area (for Execution's DINOv2 look)
10. **Review.** The arm returns to Rest Pose and the UI shows the Steps found ("Step 1: block → bowl"). Enter keeps the Demonstration and Backspace discards it.
11. **Guidance**, after each kept Demonstration: "Record another Demonstration only to show a new way of picking (top-down, sideways), or the object at a new place or turned so it looks different to the cameras. Repeating the same one doesn't help."

- There is no limit on the number of Demonstrations. They can be appended to an existing Skill in any later session (a new session takes a new Empty Scene).
- Demonstrations are numbered highest existing + 1.

## Execution

1. **Place the objects.** No Empty Scene is needed.
2. **Detect** once, while the arm is still, with DINOv2 alone (ported from ordt2's tested look).
   - Each object's reference patches (inside its masks from Teaching) against every patch of the picture within reach. A connected region of alike patches is a copy if its best patch is at least 0.7 alike and it is at least the object's size. Objects that aren't part of the task are ignored.
   - A fine pass (DINOv2 again on a crop 3× the region) gives the outline: the similarity map cut where the footprint's area comes closest to the object's area in the Demonstrations.
   - Yaw comes from fitting the stored silhouette. Symmetric objects give up to 12 evenly spread candidate yaws, and each one is tried in IK.
   - With identical copies, take the copy closest to the base whose pick IK succeeds. A copy already within 1 cm of its place pose is skipped.
3. **Choose a Pick Variant per Step.** Take the nearest Demonstration (by object pose) whose IK succeeds.
   - IK must reach the position (within 3 mm) and gets as close as it can on orientation. A Pick Variant more than 15° off is rejected.
   - The place pose = Place Target pose × place pose relative to the Place Target × (object-in-gripper offset of the pick actually used)⁻¹.
4. **Move as soon as the first pre-pick IK is solved.** The remaining IK runs in the background.
   - Moves go through Key Poses only, as smoothstep joint moves at 50 Hz, lasting max(0.5 s, 1.5 × largest joint change ÷ 60°/s).
   - IK is damped least squares, 50 iterations.
   - Moves between objects go through a height of the tallest object + the held object's height + 3 cm.
   - The gripper closes to the Demonstration's closed position minus a small squeeze. When the gripper load is above 150, the command is clamped to at most 2.5 units past the measured position, to protect the servo.
5. **Between Steps there's no new detection.** Objects the robot doesn't handle are assumed not to move, and a placed object is taken to be at the pose where the arm released it.
6. **No place IK found:** put the object back where it was picked, go to Rest Pose, and tell the user.
7. **Pick Miss**, detected from the gripper position after the pick, or a drop while carrying:
   - Lift 10 cm, then open the gripper to the width it had at that point in the Demonstration.
   - Find the object by DINOv2 patch similarity against its wrist Reference Views, and cast the centre ray onto the plane at the object's known height.
   - Yaw from a rough similarity mask fitted to the silhouette.
   - If not found, fall back to the External Camera from Rest Pose.
   - After 2 retries, stop and ask the user.
8. **Esc** stops the arm at any time and holds its position.
