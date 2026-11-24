# Few-Shot Demo Transfer

Teaching an SO-ARM to repeat a tabletop task on new object placements from a handful of human demonstrations, using classical vision and kinematics instead of learned policies.

## Language

### Teaching

**Teaching**:
Turning a few Demonstrations into a Skill. Nothing is learned; the Demonstrations are analysed and stored.
_Avoid_: Training, learning, fitting

**Demonstration**:
One recorded run of the task, performed by a person through leader-arm teleoperation or by moving the follower arm by hand.
_Avoid_: Demo episode, trajectory, recording

**Skill**:
The stored result of Teaching for one task: everything needed to Execute it on a new scene.
_Avoid_: Policy, model

**Pick Variant**:
One distinct way of picking an object inside a Skill, such as top-down versus sideways, chosen according to where the object is.
_Avoid_: Variant, mode, strategy

**Step**:
One pick-and-place cycle in a task. A task is an ordered sequence of Steps.
_Avoid_: Stage, phase, subtask

**Picked Object**:
The object the gripper picks up in a Step.
_Avoid_: Grasped object, target, item

**Place Target**:
The object the Picked Object is put on or into in a Step. A Step without one is out of scope for v1.
_Avoid_: Goal, destination, container

**Empty Scene**:
An External Camera image of the workspace with no objects on it, used to find the objects by difference.
_Avoid_: Background, empty frame, clean plate

**Scan Zone**:
The circle around the robot base that the arm sweeps during the height scan; objects must be placed outside it.
_Avoid_: Keep-out zone, danger zone

**Reference View**:
A stored picture of an object, from the External Camera or the Wrist Camera, taken during Teaching and used to recognise that object later.
_Avoid_: Template, snapshot, exemplar

### Execution

**Execution**:
The robot carrying out a Skill on a scene it has not seen before.
_Avoid_: Inference, rollout, deployment

**Object-Relative Waypoint**:
A gripper pose stored relative to an object rather than the robot base, so it moves with the object.
_Avoid_: Keypoint, target pose

**Key Pose**:
One of the few Object-Relative Waypoints kept from each Step of a Demonstration: pre-pick, pick, lift, pre-place, place, retreat.
_Avoid_: Keyframe, milestone

**Rest Pose**:
The arm pose clear of the External Camera's view that the arm starts from and returns to.
_Avoid_: Home, idle pose

**Pick Miss**:
A pick after which the gripper holds nothing, including an object dropped while carried.
_Avoid_: Grasp miss, failed grasp

### Hardware

**External Camera**:
The fixed RGB camera viewing the workspace from outside the arm.
_Avoid_: Scene camera, third-person camera, top camera, overhead camera

**Wrist Camera**:
The RGB camera mounted on the arm near the gripper.
_Avoid_: Hand camera, eye-in-hand camera
