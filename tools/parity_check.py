#!/usr/bin/env python3
"""Python-to-Rust parity fixture generator for AriJaeKim/ajian-motion-rs-realtime-engine (MIT).

Reads public MIT scene recipes (`{"label", "seconds", "events"}`) and/or public
MIT example pose clips (`{"duration", "poses"}`) from an `ajian-motion` checkout
(via `--ajian-python-dir`) or explicit `--scene` / `--scenes-dir` paths.

Behavior:
- For MIT scene JSON recipes:
  * Always validates the exact `movement/compose.py` & `ajian-motion-rs` scene
    JSON contract using pure Python stdlib.
  * When NumPy + SciPy are installed and `--ajian-python-dir` provides
    `movement/compose.py` (unless `--mode validate` is set), runs MIT
    `compile_motion` to export reference timestamps, root positions, and key
    joint world positions + local XYZW rotations.
  * When SciPy is unavailable (or `--mode validate`), exports validated
    deterministic timestamps and exact analytical motor envelopes without
    fabricating pose kinematics.
- For MIT example clip JSONs (`examples/*.json`):
  * Validates the 207-channel clip contract (duration, finite values, unit
    quaternions) and runs exact pure-Python forward kinematics on the public
    51-joint MIT rest skeleton (`movement/neutral.py` / `rig.json`) to export
    compact deterministic reference vectors (timestamps, root positions, key
    joint world positions and local XYZW rotations) without requiring SciPy.

Strictly enforces public MIT boundaries: never reads character archives
(`.ajian`), viewers (`Start.html`), or private/non-MIT assets.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

SCHEMA_VERSION = 1
GENERATOR_ID = "ajian-motion-rs/tools/parity_check.py"

DEFAULT_SAMPLES = 9
MIN_SAMPLES = 2
MAX_SAMPLES = 1201
DEFAULT_PRECISION = 6
MIN_PRECISION = 1
MAX_PRECISION = 9

POSE_CHANNELS = 207
RIG_JOINT_COUNT = 51
QUAT_NORM_TOL = 0.005
MAX_SCENE_EVENTS = 256
COMPOSE_SAMPLE_HZ = 60

# Public MIT boundary guard: reject filenames/segments associated with
# non-MIT character files, embedded viewers, or private beta content.
FORBIDDEN_PATH_TOKENS = (
    ".ajian",
    "start.html",
    "ac02",
    "private",
    "beta",
    "adult",
    "nsfw",
)

# Public MIT 51-joint rest skeleton constants from `ajian-motion/movement/neutral.py`
# and `rig.json`. Coordinate frame: metres, +X actor right, +Y up, +Z forward.
RIG_IDS: tuple[int, ...] = (
    1, 2, 3, 4, 5,
    6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    32, 33, 34, 35,
    36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    69, 70, 71, 72,
    83, 84, 85, 86,
)

RIG_ID_TO_SLOT: dict[int, int] = {jid: slot for slot, jid in enumerate(RIG_IDS)}

# Parent sparse ID for each sparse ID in RIG_IDS (0 = world root).
RIG_PARENTS: dict[int, int] = {
    1: 0, 2: 1, 3: 2, 4: 3, 5: 4,
    6: 3, 7: 6, 8: 7, 9: 8,
    10: 9, 11: 10, 12: 11,
    13: 9, 14: 13, 15: 14,
    16: 9, 17: 16, 18: 17,
    19: 9, 20: 19, 21: 20,
    22: 9, 23: 22, 24: 23,
    32: 3, 33: 32, 34: 33, 35: 34,
    36: 35, 37: 36, 38: 37,
    39: 35, 40: 39, 41: 40,
    42: 35, 43: 42, 44: 43,
    45: 35, 46: 45, 47: 46,
    48: 35, 49: 48, 50: 49,
    69: 1, 70: 69, 71: 70, 72: 71,
    83: 1, 84: 83, 85: 84, 86: 85,
}


def _build_mit_rest_offsets() -> dict[int, tuple[float, float, float]]:
    """Build exact parent-relative offsets in metres matching `movement/neutral.py`."""
    offsets: dict[int, tuple[float, float, float]] = {
        1: (0.0, 0.91, 0.0),
        2: (0.0, 0.155, 0.008),
        3: (0.0, 0.13, 0.009),
        4: (0.0, 0.148, 0.0),
        5: (0.0, 0.105, 0.0),
    }
    for s, j in ((-1.0, 6), (1.0, 32)):
        offsets[j] = (s * 0.024, 0.115, 0.0)
        offsets[j + 1] = (s * 0.092, -0.029, 0.0)
        offsets[j + 2] = (s * 0.108, -0.207, 0.0)
        offsets[j + 3] = (s * 0.13, -0.155, 0.002)
        for f in range(5):
            k = j + 4 + 3 * f
            if f < 4:
                offsets[k] = (s * 0.044, -0.051, 0.029 - 0.017 * f)
                offsets[k + 1] = (s * 0.025, -0.032, 0.002)
                offsets[k + 2] = (s * 0.015, -0.018, 0.002)
            else:
                offsets[k] = (s * 0.002, -0.032, 0.03)
                offsets[k + 1] = (s * 0.017, -0.026, 0.019)
                offsets[k + 2] = (s * 0.012, -0.018, 0.011)
    for s, j in ((-1.0, 69), (1.0, 83)):
        offsets[j] = (s * 0.078, 0.0, 0.01)
        offsets[j + 1] = (s * 0.007, -0.415, 0.028)
        offsets[j + 2] = (s * 0.005, -0.42, -0.038)
        offsets[j + 3] = (s * 0.006, -0.05, 0.104)
    return offsets


RIG_OFFSETS: dict[int, tuple[float, float, float]] = _build_mit_rest_offsets()

# Canonical 21 body joints shared 1:1 between MIT Python `neutral.py` and
# Rust `ajian-motion-rs::types::JointId` (ordered canonically).
CANONICAL_KEY_JOINTS: tuple[tuple[str, int], ...] = (
    ("hips", 1),
    ("spine", 2),
    ("chest", 3),
    ("neck", 4),
    ("head", 5),
    ("left_shoulder", 6),
    ("left_upper_arm", 7),
    ("left_lower_arm", 8),
    ("left_hand", 9),
    ("right_shoulder", 32),
    ("right_upper_arm", 33),
    ("right_lower_arm", 34),
    ("right_hand", 35),
    ("left_upper_leg", 69),
    ("left_lower_leg", 70),
    ("left_foot", 71),
    ("left_toe", 72),
    ("right_upper_leg", 83),
    ("right_lower_leg", 84),
    ("right_foot", 85),
    ("right_toe", 86),
)

KEY_JOINT_BY_NAME: dict[str, int] = dict(CANONICAL_KEY_JOINTS)

# Scene event schema matching `movement/compose.py::PARAMS` and `src/compose.rs`.
SCENE_TOP_LEVEL_KEYS: frozenset[str] = frozenset({"label", "events", "seconds"})
EVENT_COMMON_KEYS: frozenset[str] = frozenset({"kind", "at", "duration"})
EVENT_PARAMS: dict[str, frozenset[str]] = {
    "look": frozenset({"yaw", "pitch", "roll"}),
    "nod": frozenset({"amount", "cycles"}),
    "shake": frozenset({"amount", "cycles"}),
    "bow": frozenset({"amount"}),
    "shift": frozenset({"side", "amount"}),
    "wave": frozenset({"side", "cycles", "size", "yaw"}),
    "arm": frozenset({"side", "lift", "spread", "bend", "twist", "wrist", "roll"}),
    "squat": frozenset({"depth"}),
    "walk": frozenset({"count", "stride", "side"}),
    "rotate": frozenset({"joint", "xyz"}),
}
ALLOWED_ROTATE_JOINTS: frozenset[int] = frozenset({2, 3, 4, 5, 6, 7, 8, 9, 32, 33, 34, 35})

# Canonical MIT scenes (derived from public MIT `docs/FORMAT.md` & `tests/integration.rs`).
BUILTIN_MIT_SCENES: dict[str, dict[str, Any]] = {
    "hello": {
        "label": "Hello",
        "seconds": 4.0,
        "events": [
            {"kind": "shift", "at": 0.2, "duration": 3.45, "side": "right", "amount": 0.025},
            {"kind": "wave", "side": "right", "at": 0.55, "duration": 2.9, "cycles": 2, "size": 0.64},
            {"kind": "nod", "at": 1.1, "duration": 0.86, "cycles": 1, "amount": 8},
        ],
    },
    "wave_and_walk": {
        "label": "WaveAndWalk",
        "seconds": 4.5,
        "events": [
            {"kind": "walk", "at": 0.4, "duration": 2.2, "count": 4, "stride": 0.36, "side": "right"},
            {"kind": "wave", "at": 0.6, "duration": 2.4, "side": "right", "cycles": 2.0, "size": 0.75, "yaw": 10.0},
            {
                "kind": "arm",
                "at": 2.8,
                "duration": 1.4,
                "side": "left",
                "lift": 60.0,
                "spread": 20.0,
                "bend": 35.0,
                "twist": 8.0,
                "wrist": 5.0,
                "roll": 0.0,
            },
        ],
    },
    "squat_and_bow": {
        "label": "SquatAndBow",
        "seconds": 3.6,
        "events": [
            {"kind": "look", "at": 0.2, "duration": 1.4, "yaw": 24.0, "pitch": 6.0, "roll": -4.0},
            {"kind": "squat", "at": 0.5, "duration": 2.2, "depth": 0.25},
            {"kind": "bow", "at": 1.6, "duration": 1.6, "amount": 18.0},
        ],
    },
}


class ParityError(ValueError):
    """Raised when an input scene, clip, path, or backend violates the parity contract."""


def clean_float(value: float, precision: int = DEFAULT_PRECISION) -> float:
    """Round a finite float deterministically and normalize `-0.0` to `0.0`."""
    num = float(value)
    if not math.isfinite(num):
        raise ParityError(f"non-finite float encountered: {value!r}")
    rounded = round(num, precision)
    return 0.0 if rounded == 0.0 else rounded


def clean_vec(values: Sequence[float], precision: int = DEFAULT_PRECISION) -> list[float]:
    return [clean_float(v, precision) for v in values]


def canonical_json(obj: Any) -> str:
    """Serialize an object to deterministic compact JSON (UTF-8, sorted keys, no NaN)."""
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))


def sha256_canonical(obj: Any) -> str:
    """Return lowercase hex SHA-256 of an object's canonical JSON representation."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def assert_public_mit_path(path: Path, *, relative_to: Path | None = None) -> None:
    """Reject filenames or relative subpaths matching non-MIT character/viewer/private tokens."""
    name = path.name.lower()
    if relative_to is not None:
        try:
            rel_parts = [part.lower() for part in path.relative_to(relative_to).parts]
        except ValueError:
            rel_parts = [name]
    else:
        rel_parts = [name]
    for token in FORBIDDEN_PATH_TOKENS:
        if token in name or any(token in part for part in rel_parts):
            raise ParityError(f"refusing non-MIT or forbidden path: {path}")


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _bounded(value: Any, lo: float, hi: float, field: str) -> float:
    if not _is_finite_number(value):
        raise ParityError(f"{field} must be a finite number")
    num = float(value)
    if not (lo <= num <= hi):
        raise ParityError(f"{field} must be within {lo}..{hi}, got {num}")
    return num


def _require_side(value: Any, field: str = "side") -> str:
    if value not in ("left", "right"):
        raise ParityError(f"{field} must be 'left' or 'right', got {value!r}")
    return value


def _smootherstep(t: float, a: float, b: float) -> float:
    u = max(0.0, min(1.0, (t - a) / (b - a)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _gate(t: float, at: float, end: float, lag: float = 0.0, f: float = 0.31) -> float:
    span = end - at
    return _smootherstep(t, at + lag * span, at + (f + lag) * span) - _smootherstep(
        t, end - (f - lag) * span, end + lag * span
    )


def evaluate_scene_envelopes(scene: dict[str, Any], t: float) -> dict[str, float]:
    """Compute exact `movement/compose.py` scalar motor envelopes at timestamp `t` (stdlib-only)."""
    duration = float(scene["seconds"])
    breath = math.sin(2.0 * math.pi * t / duration)
    sway = math.sin(4.0 * math.pi * t / duration)
    yaw = 0.0
    pitch = 0.0
    roll = 0.0
    nod = 0.0
    bow = 0.0
    shift = 0.0
    depth = 0.0
    tilt = 0.0

    for ev in scene["events"]:
        k = ev["kind"]
        at = float(ev["at"])
        span = float(ev["duration"])
        end = at + span
        u = max(0.0, min(1.0, (t - at) / span))
        w = _gate(t, at, end)

        if k == "look":
            y = float(ev.get("yaw", 25.0))
            p = float(ev.get("pitch", 0.0))
            r = float(ev.get("roll", 0.0))
            yaw += y * _gate(t, at, end, 0.0, 0.36)
            pitch += p * w
            roll += r * w
            tilt += 0.34 * y * _gate(t, at, end, min(0.072, (duration - end) / span * 0.91), 0.38)
        elif k == "nod":
            cycles = float(ev.get("cycles", 1))
            amount = float(ev.get("amount", 10.0))
            nod += amount * (math.sin(math.pi * cycles * u) ** 2)
        elif k == "shake":
            cycles = float(ev.get("cycles", 1))
            amount = float(ev.get("amount", 14.0))
            yaw += amount * math.sin(2.0 * math.pi * cycles * u) * _gate(t, at, end, 0.0, 0.23)
        elif k == "bow":
            bow += float(ev.get("amount", 19.0)) * _gate(t, at, end, 0.0, 0.42)
        elif k == "shift":
            s = 1.0 if ev["side"] == "right" else -1.0
            shift += s * float(ev.get("amount", 0.035)) * w
        elif k == "squat":
            depth += float(ev.get("depth", 0.29)) * _gate(t, at, end, 0.0, 0.415)

    return {
        "breath": breath,
        "sway": sway,
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "roll_deg": roll,
        "nod_deg": nod,
        "bow_deg": bow,
        "shift_m": shift,
        "depth_m": depth,
        "tilt_deg": tilt,
    }


def validate_scene_contract(scene: Any) -> dict[str, Any]:
    """Validate a portable MIT scene JSON against `movement/compose.py` & `src/compose.rs`.

    Returns a normalized deep-copied scene dict or raises `ParityError`.
    """
    if not isinstance(scene, dict):
        raise ParityError("scene must be a JSON object")
    keys = set(scene.keys())
    unknown = keys - SCENE_TOP_LEVEL_KEYS
    if unknown:
        raise ParityError(f"unknown scene fields: {sorted(unknown)}")
    missing = SCENE_TOP_LEVEL_KEYS - keys
    if missing:
        raise ParityError(f"missing required scene fields: {sorted(missing)}")

    label = scene["label"]
    if not isinstance(label, str) or not (0 < len(label) <= 32) or any(ch in label for ch in '<>&"'):
        raise ParityError("plain text label needed (1..32 chars, no <, >, &, or \")")

    duration = _bounded(scene["seconds"], 1.2, 18.0, "seconds")
    events = scene["events"]
    if not isinstance(events, list) or not events:
        raise ParityError("events must be a non-empty list")
    if len(events) > MAX_SCENE_EVENTS:
        raise ParityError(f"too many events ({len(events)} > {MAX_SCENE_EVENTS})")

    has_walk = False
    sum_peak_depth = 0.0
    sum_peak_yaw = 0.0
    normalized_events: list[dict[str, Any]] = []

    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            raise ParityError(f"event[{idx}] must be an object")
        kind = ev.get("kind")
        if not isinstance(kind, str) or kind not in EVENT_PARAMS:
            raise ParityError(f"event[{idx}] unsupported event kind: {kind!r}")
        allowed = EVENT_COMMON_KEYS | EVENT_PARAMS[kind]
        ev_unknown = set(ev.keys()) - allowed
        if ev_unknown:
            raise ParityError(f"event[{idx}] unknown fields: {sorted(ev_unknown)}")
        if "at" not in ev or "duration" not in ev:
            raise ParityError(f"event[{idx}] requires 'at' and 'duration'")

        at = _bounded(ev["at"], 0.01, duration - 0.1, f"event[{idx}].at")
        span = _bounded(ev["duration"], 0.42, duration, f"event[{idx}].duration")
        end = at + span
        if end > duration - 0.009:
            raise ParityError(f"event[{idx}] must leave at least 0.009 s before the last frame")

        norm_ev: dict[str, Any] = {"kind": kind, "at": at, "duration": span}

        if kind == "look":
            y = _bounded(ev.get("yaw", 25.0), -68.0, 68.0, f"event[{idx}].yaw")
            p = _bounded(ev.get("pitch", 0.0), -20.0, 40.0, f"event[{idx}].pitch")
            r = _bounded(ev.get("roll", 0.0), -15.0, 15.0, f"event[{idx}].roll")
            sum_peak_yaw += abs(y)
            norm_ev.update({"yaw": y, "pitch": p, "roll": r})
        elif kind in ("nod", "shake"):
            cycles = _bounded(ev.get("cycles", 1), 1.0, 3.0, f"event[{idx}].cycles")
            if int(cycles) != cycles:
                raise ParityError(f"event[{idx}] {kind} needs a whole cycle count")
            if cycles / span > 2.4:
                raise ParityError(f"event[{idx}] head gesture too fast (cycles/duration > 2.4)")
            if kind == "nod":
                amt = _bounded(ev.get("amount", 10.0), 2.0, 22.0, f"event[{idx}].amount")
            else:
                amt = _bounded(ev.get("amount", 14.0), 3.0, 30.0, f"event[{idx}].amount")
                sum_peak_yaw += abs(amt)
            norm_ev.update({"amount": amt, "cycles": int(cycles)})
        elif kind == "bow":
            norm_ev["amount"] = _bounded(ev.get("amount", 19.0), 3.0, 36.0, f"event[{idx}].amount")
        elif kind == "shift":
            if "side" not in ev:
                raise ParityError(f"event[{idx}] shift requires 'side'")
            norm_ev["side"] = _require_side(ev["side"], f"event[{idx}].side")
            norm_ev["amount"] = _bounded(ev.get("amount", 0.035), 0.0, 0.064, f"event[{idx}].amount")
        elif kind == "squat":
            d = _bounded(ev.get("depth", 0.29), 0.05, 0.40, f"event[{idx}].depth")
            sum_peak_depth += d
            norm_ev["depth"] = d
        elif kind == "walk":
            if has_walk:
                raise ParityError("only one walking passage is allowed per scene")
            has_walk = True
            count = _bounded(ev.get("count", 2), 2.0, 14.0, f"event[{idx}].count")
            if int(count) != count:
                raise ParityError(f"event[{idx}] walk count must be an integer")
            step_dt = span / count
            if not (0.42 <= step_dt <= 0.92):
                raise ParityError(f"event[{idx}] walk step must last 0.42..0.92 seconds, got {step_dt:.4f}")
            if at < 0.24 or (duration - end) < 0.28:
                raise ParityError(f"event[{idx}] leave 0.24 s before and 0.28 s after walking")
            stride = _bounded(ev.get("stride", 0.39), 0.15, 0.54, f"event[{idx}].stride")
            s = _require_side(ev.get("side", "right"), f"event[{idx}].side")
            norm_ev.update({"count": int(count), "stride": stride, "side": s})
        elif kind == "wave":
            if "side" not in ev:
                raise ParityError(f"event[{idx}] wave requires 'side'")
            if span < 0.86:
                raise ParityError(f"event[{idx}] allow at least 0.86 seconds for an arm gesture")
            s = _require_side(ev["side"], f"event[{idx}].side")
            size = _bounded(ev.get("size", 0.64), 0.1, 1.0, f"event[{idx}].size")
            cycles = _bounded(ev.get("cycles", 1.45), 0.25, 5.0, f"event[{idx}].cycles")
            if cycles / span > 1.8:
                raise ParityError(f"event[{idx}] wave too fast (cycles/duration > 1.8)")
            yaw = _bounded(ev.get("yaw", 0.0), -60.0, 60.0, f"event[{idx}].yaw")
            norm_ev.update({"side": s, "size": size, "cycles": cycles, "yaw": yaw})
        elif kind == "arm":
            if "side" not in ev:
                raise ParityError(f"event[{idx}] arm requires 'side'")
            if span < 0.86:
                raise ParityError(f"event[{idx}] allow at least 0.86 seconds for an arm gesture")
            s = _require_side(ev["side"], f"event[{idx}].side")
            norm_ev.update(
                {
                    "side": s,
                    "lift": _bounded(ev.get("lift", 25.0), -30.0, 115.0, f"event[{idx}].lift"),
                    "spread": _bounded(ev.get("spread", 10.0), -10.0, 70.0, f"event[{idx}].spread"),
                    "bend": _bounded(ev.get("bend", 18.0), -5.0, 95.0, f"event[{idx}].bend"),
                    "twist": _bounded(ev.get("twist", 0.0), -52.0, 52.0, f"event[{idx}].twist"),
                    "wrist": _bounded(ev.get("wrist", 0.0), -30.0, 30.0, f"event[{idx}].wrist"),
                    "roll": _bounded(ev.get("roll", 0.0), -30.0, 30.0, f"event[{idx}].roll"),
                }
            )
        elif kind == "rotate":
            if "joint" not in ev or "xyz" not in ev:
                raise ParityError(f"event[{idx}] rotate requires 'joint' and 'xyz'")
            joint = ev["joint"]
            if type(joint) is not int or joint not in ALLOWED_ROTATE_JOINTS:
                raise ParityError(f"event[{idx}] unsupported rotate joint: {joint!r}")
            xyz = ev["xyz"]
            if not isinstance(xyz, list) or len(xyz) != 3:
                raise ParityError(f"event[{idx}] rotate xyz must be a 3-element list")
            vec = [_bounded(v, -65.0, 65.0, f"event[{idx}].xyz[{i}]") for i, v in enumerate(xyz)]
            norm_ev.update({"joint": joint, "xyz": vec})

        normalized_events.append(norm_ev)

    normalized = {"label": label, "seconds": duration, "events": normalized_events}

    # Check overlapping motions at 60 Hz when peaks could exceed safe limits.
    if sum_peak_depth > 0.405 or sum_peak_yaw > 78.0:
        n = round(COMPOSE_SAMPLE_HZ * duration) + 1
        for i in range(n):
            t = duration * i / (n - 1)
            env = evaluate_scene_envelopes(normalized, t)
            if env["depth_m"] > 0.405 or abs(env["yaw_deg"]) > 78.0:
                raise ParityError("overlapping motions exceed range")

    return normalized


def validate_clip_contract(clip: Any) -> tuple[float, list[list[float]]]:
    """Validate a public MIT 207-channel pose clip JSON (`duration`, `poses`)."""
    if not isinstance(clip, dict):
        raise ParityError("clip must be a JSON object")
    if "duration" not in clip or "poses" not in clip:
        raise ParityError("clip requires 'duration' and 'poses'")
    duration = _bounded(clip["duration"], 0.1, 30.0, "duration")
    poses = clip["poses"]
    if not isinstance(poses, list) or len(poses) < 2:
        raise ParityError("clip 'poses' must contain at least 2 frames")

    for frame_idx, row in enumerate(poses):
        if not isinstance(row, list) or len(row) != POSE_CHANNELS:
            raise ParityError(f"clip poses[{frame_idx}] must have {POSE_CHANNELS} channels")
        for col_idx, val in enumerate(row):
            if not _is_finite_number(val):
                raise ParityError(f"clip poses[{frame_idx}][{col_idx}] is non-finite")
        for j in range(RIG_JOINT_COUNT):
            base = 3 + 4 * j
            qx, qy, qz, qw = row[base], row[base + 1], row[base + 2], row[base + 3]
            norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            if abs(norm - 1.0) > QUAT_NORM_TOL:
                raise ParityError(
                    f"clip poses[{frame_idx}] joint[{j}] quaternion norm {norm:.6f} out of tolerance"
                )
    return duration, poses


def quat_normalize(q: Sequence[float]) -> tuple[float, float, float, float]:
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n <= 1e-12 or not math.isfinite(n):
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / n
    return (qx * inv, qy * inv, qz * inv, qw * inv)


def quat_mul(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_rotate_vec(
    q: tuple[float, float, float, float],
    v: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Rotate 3D vector `v` by unit XYZW quaternion `q`."""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def forward_kinematics_pose_row(
    row: Sequence[float],
) -> tuple[tuple[float, float, float], dict[int, tuple[float, float, float]], dict[int, tuple[float, float, float, float]]]:
    """Run exact pure-Python FK on a 207-channel MIT pose row.

    Returns `(root_pos, world_positions_by_sparse_id, local_quats_by_sparse_id)`
    matching `ajian-motion/movement/rig.py::unpack` with identity bind frames.
    """
    root = (float(row[0]), float(row[1]), float(row[2]))
    world_pos: dict[int, tuple[float, float, float]] = {0: (0.0, 0.0, 0.0), 1: root}
    world_rot: dict[int, tuple[float, float, float, float]] = {0: (0.0, 0.0, 0.0, 1.0)}
    local_rot: dict[int, tuple[float, float, float, float]] = {}

    for slot, jid in enumerate(RIG_IDS):
        base = 3 + 4 * slot
        q_local = quat_normalize(row[base : base + 4])
        local_rot[jid] = q_local
        parent = RIG_PARENTS[jid]
        p_rot = world_rot[parent]
        world_rot[jid] = quat_normalize(quat_mul(p_rot, q_local))
        if jid != 1:
            dx, dy, dz = quat_rotate_vec(p_rot, RIG_OFFSETS[jid])
            px, py, pz = world_pos[parent]
            world_pos[jid] = (px + dx, py + dy, pz + dz)

    return root, world_pos, local_rot


def select_sample_indices(frame_count: int, max_samples: int) -> list[int]:
    """Deterministically pick evenly spaced frame indices including endpoints."""
    if frame_count < 2:
        raise ParityError(f"frame_count must be >= 2, got {frame_count}")
    if max_samples < MIN_SAMPLES:
        raise ParityError(f"max_samples must be >= {MIN_SAMPLES}, got {max_samples}")
    if frame_count <= max_samples:
        return list(range(frame_count))
    indices: list[int] = []
    denom = max_samples - 1
    last = frame_count - 1
    for i in range(max_samples):
        idx = round(i * last / denom)
        if not indices or idx != indices[-1]:
            indices.append(idx)
    if indices[-1] != last:
        indices[-1] = last
    return indices


def check_python_compile_backend(ajian_python_dir: Path | None) -> tuple[bool, str | None]:
    """Check whether NumPy, SciPy, and MIT `movement/compose.py` are available."""
    if ajian_python_dir is None:
        return False, "no --ajian-python-dir provided"
    compose_path = ajian_python_dir / "movement" / "compose.py"
    if not compose_path.is_file():
        return False, f"movement/compose.py not found under {ajian_python_dir}"
    missing = [pkg for pkg in ("numpy", "scipy") if importlib.util.find_spec(pkg) is None]
    if missing:
        return False, f"missing optional Python packages: {', '.join(missing)}"
    return True, None


def run_mit_compile_motion(scene: dict[str, Any], ajian_python_dir: Path) -> dict[str, Any]:
    """Execute MIT `movement.compose.compile_motion` from `--ajian-python-dir`."""
    available, reason = check_python_compile_backend(ajian_python_dir)
    if not available:
        raise ParityError(f"MIT Python compile_motion unavailable: {reason}")

    import numpy as np
    from scipy.spatial.transform import Rotation

    repo_str = str(ajian_python_dir.resolve())
    inserted = False
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        inserted = True
    try:
        compose_mod = importlib.import_module("movement.compose")
        rig_mod = importlib.import_module("movement.rig")
        actor_mod = importlib.import_module("movement.actor")

        actor = actor_mod.universal(1, 7)
        actor.spine(0.0, 0.9, 0.0, *[(0.0, 0.0, 0.0) for _ in range(4)])
        actor.planted()
        for s in (-1, 1):
            actor.free(s)
        _, rot = actor.finish()
        rig = {
            "rest": rig_mod.T,
            "ids": rig_mod.ids,
            "parent": rig_mod.par,
            "r": Rotation.from_matrix(rig_mod.B).as_quat(),
            "neutral": np.r_[0.0, 0.9, 0.0, rot[0].ravel(), np.zeros(14)],
            "sole": np.full((2, 31), 0.075),
        }
        return compose_mod.compile_motion(scene, rig)
    finally:
        if inserted and repo_str in sys.path:
            sys.path.remove(repo_str)


def build_clip_fixture(
    fixture_id: str,
    source_label: str,
    clip_data: dict[str, Any],
    *,
    max_samples: int = DEFAULT_SAMPLES,
    key_joints: Sequence[str] | None = None,
    precision: int = DEFAULT_PRECISION,
) -> dict[str, Any]:
    """Validate an MIT clip JSON and build a compact deterministic parity fixture."""
    duration, poses = validate_clip_contract(clip_data)
    joint_names = _resolve_key_joints(key_joints)
    frame_count = len(poses)
    indices = select_sample_indices(frame_count, max_samples)

    samples: list[dict[str, Any]] = []
    for frame_idx in indices:
        t_s = duration * frame_idx / (frame_count - 1)
        root, world_pos, local_rot = forward_kinematics_pose_row(poses[frame_idx])
        joints_payload: dict[str, dict[str, list[float]]] = {}
        for name in joint_names:
            sparse_id = KEY_JOINT_BY_NAME[name]
            joints_payload[name] = {
                "pos": clean_vec(world_pos[sparse_id], precision),
                "rot_xyzw": clean_vec(local_rot[sparse_id], precision),
            }
        samples.append(
            {
                "frame_index": frame_idx,
                "t_s": clean_float(t_s, precision),
                "root_pos": clean_vec(root, precision),
                "joints": joints_payload,
            }
        )

    payload: dict[str, Any] = {
        "id": fixture_id,
        "kind": "clip",
        "source": source_label,
        "label": fixture_id,
        "duration_s": clean_float(duration, precision),
        "frame_count": frame_count,
        "contract_valid": True,
        "backend": "stdlib_clip_fk",
        "samples": samples,
    }
    payload["sha256"] = sha256_canonical(payload)
    return payload


def build_scene_fixture(
    fixture_id: str,
    source_label: str,
    scene_data: dict[str, Any],
    *,
    ajian_python_dir: Path | None = None,
    mode: str = "auto",
    max_samples: int = DEFAULT_SAMPLES,
    key_joints: Sequence[str] | None = None,
    precision: int = DEFAULT_PRECISION,
    compiler: Callable[[dict[str, Any], Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate an MIT scene JSON and compile or export deterministic reference vectors."""
    if mode not in ("auto", "compile", "validate"):
        raise ParityError(f"invalid mode: {mode!r}")

    normalized = validate_scene_contract(scene_data)
    joint_names = _resolve_key_joints(key_joints)
    duration = float(normalized["seconds"])
    frame_count = round(COMPOSE_SAMPLE_HZ * duration) + 1
    indices = select_sample_indices(frame_count, max_samples)

    can_compile = False
    compile_reason: str | None = None
    if mode != "validate":
        if compiler is not None:
            can_compile = True
        else:
            can_compile, compile_reason = check_python_compile_backend(ajian_python_dir)
        if mode == "compile" and not can_compile:
            raise ParityError(f"--mode compile requested but unavailable: {compile_reason}")

    samples: list[dict[str, Any]] = []
    if can_compile:
        compile_fn = compiler or run_mit_compile_motion
        assert ajian_python_dir is not None or compiler is not None
        out = compile_fn(normalized, ajian_python_dir or Path("."))
        q_arr = out["q"]
        p_arr = out["p"]
        out_frames = len(q_arr)
        if out_frames < 2:
            raise ParityError(f"compile_motion returned fewer than 2 frames ({out_frames})")
        frame_count = out_frames
        indices = select_sample_indices(frame_count, max_samples)

        for frame_idx in indices:
            t_s = duration * frame_idx / (frame_count - 1)
            q_row = q_arr[frame_idx]
            p_frame = p_arr[frame_idx]
            joints_payload: dict[str, dict[str, list[float]]] = {}
            for name in joint_names:
                sparse_id = KEY_JOINT_BY_NAME[name]
                slot = RIG_ID_TO_SLOT[sparse_id]
                base = 3 + 4 * slot
                q_local = quat_normalize(q_row[base : base + 4])
                joints_payload[name] = {
                    "pos": clean_vec(p_frame[sparse_id], precision),
                    "rot_xyzw": clean_vec(q_local, precision),
                }
            samples.append(
                {
                    "frame_index": frame_idx,
                    "t_s": clean_float(t_s, precision),
                    "root_pos": clean_vec(q_row[:3], precision),
                    "joints": joints_payload,
                }
            )
        backend = "python_compile_motion"
    else:
        for frame_idx in indices:
            t_s = duration * frame_idx / (frame_count - 1)
            env = evaluate_scene_envelopes(normalized, t_s)
            samples.append(
                {
                    "frame_index": frame_idx,
                    "t_s": clean_float(t_s, precision),
                    "root_pos": None,
                    "joints": None,
                    "envelopes": {k: clean_float(v, precision) for k, v in env.items()},
                }
            )
        backend = "stdlib_scene_contract"

    payload: dict[str, Any] = {
        "id": fixture_id,
        "kind": "scene",
        "source": source_label,
        "label": normalized["label"],
        "duration_s": clean_float(duration, precision),
        "frame_count": frame_count,
        "contract_valid": True,
        "backend": backend,
        "scene": normalized,
        "samples": samples,
    }
    payload["sha256"] = sha256_canonical(payload)
    return payload


def _resolve_key_joints(key_joints: Sequence[str] | None) -> list[str]:
    if not key_joints:
        return [name for name, _ in CANONICAL_KEY_JOINTS]
    seen: set[str] = set()
    resolved: list[str] = []
    for name in key_joints:
        if name not in KEY_JOINT_BY_NAME:
            raise ParityError(
                f"unknown joint {name!r}; expected one of: {', '.join(KEY_JOINT_BY_NAME)}"
            )
        if name not in seen:
            seen.add(name)
            resolved.append(name)
    return resolved


def classify_json_document(data: Any) -> str:
    """Classify an MIT JSON payload as 'scene' or 'clip'."""
    if isinstance(data, dict):
        if "events" in data and "seconds" in data and "label" in data:
            return "scene"
        if "poses" in data and "duration" in data:
            return "clip"
    raise ParityError("JSON document is neither an MIT scene recipe nor a 207-channel pose clip")


def discover_mit_inputs(
    ajian_python_dir: Path | None,
    scene_files: Sequence[Path],
    scenes_dir: Path | None,
    *,
    include_builtin_scenes: bool = False,
    filters: Sequence[str] | None = None,
) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Collect public MIT scene/clip inputs deterministically.

    Returns a sorted list of `(kind, fixture_id, source_label, parsed_json)`.
    """
    filter_set = set(filters) if filters else None
    discovered: dict[tuple[str, str], tuple[str, str, str, dict[str, Any]]] = {}

    def _add_file(
        path: Path,
        source_label: str,
        expected_kind: str | None = None,
        relative_root: Path | None = None,
    ) -> None:
        assert_public_mit_path(path, relative_to=relative_root)
        if not path.is_file():
            raise ParityError(f"input file does not exist: {path}")
        if path.suffix.lower() != ".json":
            raise ParityError(f"input file must have .json extension: {path}")
        fixture_id = path.stem
        if filter_set is not None and fixture_id not in filter_set:
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ParityError(f"invalid JSON in {source_label}: {exc}") from exc
        kind = classify_json_document(raw)
        if expected_kind is not None and kind != expected_kind:
            raise ParityError(f"expected {expected_kind} JSON in {source_label}, got {kind}")
        key = (kind, fixture_id)
        if key in discovered:
            raise ParityError(f"duplicate {kind} fixture id {fixture_id!r}")
        discovered[key] = (kind, fixture_id, source_label, raw)

    if ajian_python_dir is not None:
        assert_public_mit_path(ajian_python_dir)
        if not ajian_python_dir.is_dir():
            raise ParityError(f"--ajian-python-dir is not a directory: {ajian_python_dir}")

        examples_dir = ajian_python_dir / "examples"
        if examples_dir.is_dir():
            index_path = examples_dir / "index.json"
            if index_path.is_file():
                try:
                    catalog = json.loads(index_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise ParityError(f"invalid examples/index.json: {exc}") from exc
                if not isinstance(catalog, list):
                    raise ParityError("examples/index.json must be a JSON array")
                for entry in catalog:
                    if not isinstance(entry, dict) or "path" not in entry:
                        raise ParityError("invalid entry in examples/index.json")
                    rel = Path(str(entry["path"]))
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ParityError(f"unsafe path in examples/index.json: {rel}")
                    full = ajian_python_dir / rel
                    _add_file(full, rel.as_posix(), relative_root=ajian_python_dir)
            else:
                for path in sorted(examples_dir.glob("*.json")):
                    if path.name.lower() in ("index.json", "rig.json"):
                        continue
                    _add_file(path, f"examples/{path.name}", relative_root=ajian_python_dir)

        repo_scenes_dir = ajian_python_dir / "scenes"
        if repo_scenes_dir.is_dir():
            for path in sorted(repo_scenes_dir.glob("*.json")):
                _add_file(
                    path,
                    f"scenes/{path.name}",
                    expected_kind="scene",
                    relative_root=ajian_python_dir,
                )

    if scenes_dir is not None:
        assert_public_mit_path(scenes_dir)
        if not scenes_dir.is_dir():
            raise ParityError(f"--scenes-dir is not a directory: {scenes_dir}")
        for path in sorted(scenes_dir.glob("*.json")):
            _add_file(path, f"scenes/{path.name}", expected_kind="scene", relative_root=scenes_dir)

    for path in scene_files:
        _add_file(path, f"scene/{path.name}", expected_kind="scene")

    if include_builtin_scenes:
        for scene_id, recipe in sorted(BUILTIN_MIT_SCENES.items()):
            if filter_set is not None and scene_id not in filter_set:
                continue
            key = ("scene", scene_id)
            if key not in discovered:
                discovered[key] = ("scene", scene_id, f"builtin:{scene_id}", recipe)

    return [discovered[k] for k in sorted(discovered.keys())]


def generate_parity_bundle(
    *,
    ajian_python_dir: Path | None = None,
    scene_files: Sequence[Path] = (),
    scenes_dir: Path | None = None,
    include_builtin_scenes: bool = False,
    filters: Sequence[str] | None = None,
    mode: str = "auto",
    max_samples: int = DEFAULT_SAMPLES,
    key_joints: Sequence[str] | None = None,
    precision: int = DEFAULT_PRECISION,
    compiler: Callable[[dict[str, Any], Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate the complete deterministic parity fixture bundle."""
    if not (MIN_SAMPLES <= max_samples <= MAX_SAMPLES):
        raise ParityError(f"--samples must be in {MIN_SAMPLES}..{MAX_SAMPLES}, got {max_samples}")
    if not (MIN_PRECISION <= precision <= MAX_PRECISION):
        raise ParityError(f"--precision must be in {MIN_PRECISION}..{MAX_PRECISION}, got {precision}")
    if mode not in ("auto", "compile", "validate"):
        raise ParityError(f"--mode must be auto, compile, or validate, got {mode!r}")

    joint_names = _resolve_key_joints(key_joints)
    inputs = discover_mit_inputs(
        ajian_python_dir,
        scene_files,
        scenes_dir,
        include_builtin_scenes=include_builtin_scenes,
        filters=filters,
    )
    if not inputs:
        raise ParityError("no MIT scene or clip JSON inputs found")

    if compiler is not None and mode != "validate":
        backend_available, backend_reason = True, None
    else:
        backend_available, backend_reason = check_python_compile_backend(ajian_python_dir)
        if mode == "validate":
            backend_available = False
            backend_reason = "disabled by --mode validate"
        elif mode == "compile" and not backend_available:
            raise ParityError(f"--mode compile requested but unavailable: {backend_reason}")

    fixtures: list[dict[str, Any]] = []
    scene_count = 0
    clip_count = 0
    compiled_count = 0
    validated_only_count = 0

    for kind, fixture_id, source_label, raw in inputs:
        if kind == "scene":
            fixture = build_scene_fixture(
                fixture_id,
                source_label,
                raw,
                ajian_python_dir=ajian_python_dir,
                mode=mode,
                max_samples=max_samples,
                key_joints=joint_names,
                precision=precision,
                compiler=compiler,
            )
            scene_count += 1
            if fixture["backend"] == "python_compile_motion":
                compiled_count += 1
            else:
                validated_only_count += 1
        else:
            fixture = build_clip_fixture(
                fixture_id,
                source_label,
                raw,
                max_samples=max_samples,
                key_joints=joint_names,
                precision=precision,
            )
            clip_count += 1
        fixtures.append(fixture)

    bundle: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generator": GENERATOR_ID,
        "coordinate_frame": {
            "units": "metres",
            "right": "+X",
            "up": "+Y",
            "forward": "+Z",
            "quaternion_order": "xyzw",
        },
        "python_backend": {
            "compile_motion_available": backend_available,
            "mode": mode,
            "reason": backend_reason,
        },
        "key_joints": joint_names,
        "fixtures": fixtures,
        "summary": {
            "total": len(fixtures),
            "scenes": scene_count,
            "clips": clip_count,
            "compiled_with_python": compiled_count,
            "validated_only": validated_only_count,
        },
    }
    bundle["bundle_sha256"] = sha256_canonical(bundle)
    return bundle


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="parity_check.py",
        description="Generate deterministic MIT Python-to-Rust parity JSON vectors for ajian-motion-rs.",
    )
    parser.add_argument(
        "--ajian-python-dir",
        type=Path,
        default=None,
        help="Path to the public MIT ajian-motion Python repository checkout.",
    )
    parser.add_argument(
        "--scene",
        dest="scenes",
        type=Path,
        action="append",
        default=[],
        help="Path to a public MIT scene JSON recipe (repeatable).",
    )
    parser.add_argument(
        "--scenes-dir",
        type=Path,
        default=None,
        help="Directory of public MIT scene JSON recipes.",
    )
    parser.add_argument(
        "--builtin-scenes",
        action="store_true",
        help="Include canonical built-in MIT compose scenes (hello, wave_and_walk, squat_and_bow).",
    )
    parser.add_argument(
        "--filter",
        dest="filters",
        action="append",
        default=[],
        help="Only export fixtures matching this stem/id (repeatable).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "compile", "validate"),
        default="auto",
        help="Scene execution mode: auto (compile_motion if SciPy installed, else validate), compile, or validate.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLES,
        help=f"Maximum deterministic samples per fixture ({MIN_SAMPLES}..{MAX_SAMPLES}, default {DEFAULT_SAMPLES}).",
    )
    parser.add_argument(
        "--joints",
        nargs="+",
        default=None,
        help="Optional subset of canonical Rust joint names to export.",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=DEFAULT_PRECISION,
        help=f"Decimal rounding precision ({MIN_PRECISION}..{MAX_PRECISION}, default {DEFAULT_PRECISION}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON file path (prints to stdout if omitted).",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output (default is compact deterministic JSON).",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if (
        args.ajian_python_dir is None
        and not args.scenes
        and args.scenes_dir is None
        and not args.builtin_scenes
    ):
        parser.error(
            "provide at least one source: --ajian-python-dir, --scene, --scenes-dir, or --builtin-scenes"
        )
    if not (MIN_SAMPLES <= args.samples <= MAX_SAMPLES):
        parser.error(f"--samples must be between {MIN_SAMPLES} and {MAX_SAMPLES}")
    if not (MIN_PRECISION <= args.precision <= MAX_PRECISION):
        parser.error(f"--precision must be between {MIN_PRECISION} and {MAX_PRECISION}")
    if args.joints is not None:
        unknown = [j for j in args.joints if j not in KEY_JOINT_BY_NAME]
        if unknown:
            parser.error(f"unknown --joints: {', '.join(unknown)}")
    if args.mode == "compile" and args.ajian_python_dir is None:
        parser.error("--mode compile requires --ajian-python-dir")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        bundle = generate_parity_bundle(
            ajian_python_dir=args.ajian_python_dir,
            scene_files=args.scenes,
            scenes_dir=args.scenes_dir,
            include_builtin_scenes=args.builtin_scenes,
            filters=args.filters or None,
            mode=args.mode,
            max_samples=args.samples,
            key_joints=args.joints,
            precision=args.precision,
        )
    except ParityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.pretty:
        rendered = json.dumps(bundle, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2) + "\n"
    else:
        rendered = canonical_json(bundle) + "\n"

    if args.out is not None:
        assert_public_mit_path(args.out)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
