# Ajian Motion RS Realtime Engine

Zero-allocation realtime procedural humanoid motion engine in Rust (`ajian-motion` crate), ported from the MIT procedural motion engine in [Ajian-Motion/ajian-motion](https://github.com/Ajian-Motion/ajian-motion). Designed for deterministic, fixed-storage per-frame pose evaluation, fitted stride inference, analytical full-body skills, and conversational hand gestures with no Python/NumPy/SciPy runtime dependency.

## Scope & License Boundary

- **MIT engine and fitted stride parameters:** `stride`, `skills::{kin, stairs, jump, vault, recovery}`, `conversational_hands`, `gesture_pose`, `check`, `rig`, `gait`, `balance`, `gestures`, `compose` (single-time pose evaluator), `retarget` (VRM 1.0 with optional finger bones), and right-handed `bvh` export.
- **Strictly excluded:** No third-party character assets, binary `.ajian` files, `Start.html`, or non-MIT viewers.
- Zero per-frame heap allocations on real-time evaluation paths; no Python/NumPy/SciPy runtime required.

## Hands and finished clips

`digits::Pose51::from_row` reads a 207-value row (hip XYZ in metres, then 51 local XYZW quaternions). Use `digits::index` to translate sparse skeleton IDs to packed indices. The two palm IDs are 9 and 35.

For a 22-joint `Pose`, use `Pose51::from(&pose)` for straight fingers or `set_body(&pose)` to keep existing curls. The adapter combines chest and upper-chest rotations at the chest pivot. This preserves downstream orientations but can shift the shoulders and neck when the upper chest bends. The original pose, serialization and BVH layout stay unchanged.

`Pose51::forward_kinematics` returns a `World51`. Use `digits::carry_digits` to set a palm's absolute world rotation and move all five chains with it, then `World51::to_local` to recover local rotations. These operations use fixed-size storage.

`check::measure(&poses, seconds)` analyses at least nine evenly spaced 51-joint frames, including both endpoints. Use `check::measure_clip(&clip)` for a composed clip. The offline checker allocates scratch space and returns serializable metrics and timestamped findings for slide, dip, pop, fingers, follow, fall, load, grip and balance. It counts only the feet as support.

## Fitted strides and timed gestures

```rust
use ajian_motion::{check, conversational_hands::Cue, gesture_pose, stride};
use ajian_motion::stride::course::Gait;

let mut poses = stride::generate(Gait::Walk, 1.18, 2.0, 0.0, 244).unwrap();
let cues: Vec<Cue> = serde_json::from_str(
    r#"[{"at":0.17,"duration":0.86,"form":"beat"}]"#
).unwrap();
let plan = gesture_pose::plan_scene(&cues, &[]).unwrap();
gesture_pose::overlay(&mut poses, 2.0, &plan).unwrap();
let measurements = check::measure(&poses, 2.0).unwrap();
println!("{}", check::report("walk", &measurements));
```

`generate` takes gait, speed in metres per second, seconds, turn in degrees and a seed. It returns 60 Hz frames including both endpoints. For speed changes and stops, use `stride::route` with (speed, hold seconds) pairs, (fraction, heading degrees) pairs, sharpness, seed and a left-lead flag. Empty headings give a straight path.

Pass the scene's motion events to `plan_scene` to reserve occupied arms. Apply the overlay after reconstructing the body on the final frame grid so short beats survive resampling. An excessive joint turn rejects the whole overlay before any frames change. Reference matching normalizes whitespace and lowercase text, including sharp S. Some Unicode case folds differ from Python.

Planning, full-clip stride generation and checking allocate offline buffers. Per-frame `Decision::sample`, `gesture_pose::apply` and `stride::inference::forward` use fixed storage. The pure Rust build script uses `miniz_oxide` to unpack 81 arrays from the bundled MIT model and embed them in the crate. No FFI or runtime model files are required. Model SHA-256 is `9dcba397ec7ea9433f0ca688e41fa72538ff2b0297d4e587259d85a298f55760`.

## Reference checks

With NumPy and SciPy installed and the public Python checkout pinned to the revision below, run

```sh
cargo build --example parity64
python -I -B tools/parity64.py ../ajian-motion
cargo test --example quick_bench -- --test-threads=2
```

The comparison covers inference, seeded gaits and turns, routed transitions, gesture choices and samples, overlays, metrics and diagnostic text. It aligns equivalent quaternion signs before comparing full-precision Rust frames with six-decimal reference rows. The maximum allowed component difference is `1e-6`.

## Attribution

Ported from the MIT-licensed Python engine in `Ajian-Motion/ajian-motion` ([v6.4.0 / 73f579e](https://github.com/Ajian-Motion/ajian-motion/tree/73f579e6e436990937cc557ed9128f97de1f97cf) and [v6.5.0 / bbd381aa](https://github.com/Ajian-Motion/ajian-motion/tree/bbd381aa89e019cecd084bd8466a87fe00a6977e)). See `LICENSE` and `NOTICE`.

The digit adapter and checker follow the [public MIT changes through 094e335ac1](https://github.com/Ajian-Motion/ajian-motion/compare/26c7e24d6d...094e335ac1).
