# ajian-motion-rs

Clean-room Rust port of the MIT-licensed procedural humanoid motion engine from [Ajian-Motion/ajian-motion](https://github.com/Ajian-Motion/ajian-motion).

## Scope & License Boundary

- **MIT engine code only:** `rig`, `gait`, `balance`, `gestures`, `compose` (single-time pose evaluator), `retarget` (VRM 1.0 with optional finger bones), and right-handed `bvh` export.
- **Strictly excluded:** No third-party character assets, binary `.ajian` files, `Start.html`, or non-MIT viewers.
- Zero per-frame heap allocations on real-time evaluation paths; no Python/NumPy/SciPy runtime required.

## Attribution

Ported from the MIT-licensed Python engine in `Ajian-Motion/ajian-motion` (`v6.3.1` / `2a2ae27`). See `LICENSE` and `NOTICE`.
