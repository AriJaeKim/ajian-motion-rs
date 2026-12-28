# ajian-motion-rs

Rust port of Ajian Motion's MIT procedural humanoid motion engine from [Ajian-Motion/ajian-motion](https://github.com/Ajian-Motion/ajian-motion).

## Scope & License Boundary

- **MIT engine code only:** `rig`, `gait`, `balance`, `gestures`, `compose` (single-time pose evaluator), `retarget` (VRM 1.0 with optional finger bones), and right-handed `bvh` export.
- **Strictly excluded:** No third-party character assets, binary `.ajian` files, `Start.html`, or non-MIT viewers.
- Zero per-frame heap allocations on real-time evaluation paths; no Python/NumPy/SciPy runtime required.

## Hands and finished clips

`digits::Pose51::from_row` reads a 207-value row (hip XYZ in metres, then 51 local XYZW quaternions). Use `digits::index` to translate sparse skeleton IDs to packed indices. The two palm IDs are 9 and 35.

For a 22-joint `Pose`, use `Pose51::from(&pose)` for straight fingers or `set_body(&pose)` to keep existing curls. The adapter combines chest and upper-chest rotations at the chest pivot. This preserves downstream orientations but can shift the shoulders and neck when the upper chest bends. The original pose, serialization and BVH layout stay unchanged.

`Pose51::forward_kinematics` returns a `World51`. Use `digits::carry_digits` to set a palm's absolute world rotation and move all five chains with it, then `World51::to_local` to recover local rotations. These operations use fixed-size storage.

`check::measure(&poses, seconds)` analyses at least nine evenly spaced 51-joint frames, including both endpoints. Use `check::measure_clip(&clip)` for a composed clip. The offline checker allocates scratch space and returns serializable metrics and timestamped findings for slide, dip, pop, fingers, follow, fall, load, grip and balance. It counts only the feet as support.

## Attribution

Ported from the MIT-licensed Python engine in `Ajian-Motion/ajian-motion` (`v6.3.1` / `2a2ae27`). See `LICENSE` and `NOTICE`.

The digit adapter and checker follow the [public MIT changes through 094e335ac1](https://github.com/Ajian-Motion/ajian-motion/compare/26c7e24d6d...094e335ac1).
