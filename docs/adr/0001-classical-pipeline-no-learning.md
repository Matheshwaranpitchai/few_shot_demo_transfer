# Classical vision and IK, no learned policy

Tasks are taught from a few Demonstrations by storing Object-Relative Waypoints and replaying them through IK on newly detected object poses, instead of training a policy (ACT, Diffusion Policy, SmolVLA and the like). The target user is a hobbyist with an SO-ARM and a CPU-only laptop who wants a task working from 1–5 Demonstrations; learned policies need tens of demos and a GPU. Vision foundation models (DINOv2) are used with frozen weights for recognition only, and nothing is ever trained.

## Consequences

- v1 covers only rigid tabletop pick-and-place made of pick-and-place Steps; contact-rich and deformable tasks are out of reach of this approach.
- Generalisation comes from geometry (object poses, IK feasibility, choosing the nearest Demonstration), not from data, so more Demonstrations add coverage of object positions rather than smoothing a policy.
