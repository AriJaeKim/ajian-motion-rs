#!/usr/bin/env python3
"""Stdlib-only unit tests for `tools/parity_check.py` (no NumPy/SciPy required)."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import parity_check as pc


def _make_rest_pose_row(
    root: tuple[float, float, float] = (0.0, 0.91, 0.0),
    joint_quats: dict[int, tuple[float, float, float, float]] | None = None,
) -> list[float]:
    """Build a valid 207-channel MIT pose row with identity quaternions by default."""
    row = [root[0], root[1], root[2]]
    overrides = joint_quats or {}
    for jid in pc.RIG_IDS:
        qx, qy, qz, qw = overrides.get(jid, (0.0, 0.0, 0.0, 1.0))
        row.extend([qx, qy, qz, qw])
    assert len(row) == pc.POSE_CHANNELS
    return row


def _make_synthetic_clip(frames: int = 11, duration: float = 2.0) -> dict[str, object]:
    """Build a deterministic valid 207-channel MIT clip JSON."""
    poses: list[list[float]] = []
    for i in range(frames):
        u = i / (frames - 1)
        angle = 0.25 * math.sin(math.pi * u)
        q_head = (0.0, math.sin(angle / 2.0), 0.0, math.cos(angle / 2.0))
        poses.append(_make_rest_pose_row((0.0, 0.91, 0.5 * u), {5: q_head}))
    return {"duration": duration, "poses": poses}


def _mock_compile_motion(scene: dict[str, object], _repo_dir: Path) -> dict[str, object]:
    """Pure-stdlib mock of `movement.compose.compile_motion` for unit testing."""
    duration = float(scene["seconds"])
    n = round(pc.COMPOSE_SAMPLE_HZ * duration) + 1
    q_rows: list[list[float]] = []
    p_frames: list[list[list[float]]] = []
    for i in range(n):
        u = i / (n - 1)
        row = _make_rest_pose_row((0.0, 0.904, 0.2 * u))
        _, world_pos, _ = pc.forward_kinematics_pose_row(row)
        p_table = [[0.0, 0.0, 0.0] for _ in range(87)]
        for jid, pos in world_pos.items():
            p_table[jid] = [pos[0], pos[1], pos[2]]
        q_rows.append(row + [0.0] * 14)
        p_frames.append(p_table)
    return {"q": q_rows, "p": p_frames, "duration": duration, "label": scene["label"]}


class TestRigForwardKinematics(unittest.TestCase):
    def test_rest_pose_matches_ajian_neutral_proportions_and_symmetry(self) -> None:
        root, pos, local = pc.forward_kinematics_pose_row(_make_rest_pose_row())
        self.assertEqual(root, (0.0, 0.91, 0.0))
        self.assertAlmostEqual(pos[1][1], 0.910, places=6)
        self.assertAlmostEqual(pos[2][1], 1.065, places=6)
        self.assertAlmostEqual(pos[3][1], 1.195, places=6)
        self.assertAlmostEqual(pos[4][1], 1.343, places=6)
        self.assertAlmostEqual(pos[5][1], 1.448, places=6)
        self.assertAlmostEqual(pos[71][1], 0.075, places=6)
        self.assertAlmostEqual(pos[85][1], 0.075, places=6)
        self.assertAlmostEqual(pos[72][1], 0.025, places=6)
        self.assertAlmostEqual(pos[86][1], 0.025, places=6)

        for left_id, right_id in ((6, 32), (7, 33), (8, 34), (9, 35), (69, 83), (70, 84), (71, 85), (72, 86)):
            self.assertAlmostEqual(pos[left_id][0], -pos[right_id][0], places=6)
            self.assertAlmostEqual(pos[left_id][1], pos[right_id][1], places=6)
            self.assertAlmostEqual(pos[left_id][2], pos[right_id][2], places=6)
            self.assertEqual(local[left_id], (0.0, 0.0, 0.0, 1.0))

    def test_chest_yaw_propagates_to_shoulders_preserving_bone_length(self) -> None:
        half = math.pi / 4.0
        yaw90 = (0.0, math.sin(half), 0.0, math.cos(half))
        row = _make_rest_pose_row(joint_quats={3: yaw90})
        _, pos, _ = pc.forward_kinematics_pose_row(row)
        # Left shoulder offset from chest is (-0.024, 0.115, 0.0).
        # Rotating by +90 deg around +Y maps (-0.024, 0.115, 0) -> (0, 0.115, +0.024).
        chest = pos[3]
        l_sh = pos[6]
        self.assertAlmostEqual(l_sh[0] - chest[0], 0.0, places=6)
        self.assertAlmostEqual(l_sh[1] - chest[1], 0.115, places=6)
        self.assertAlmostEqual(l_sh[2] - chest[2], 0.024, places=6)


class TestContractValidation(unittest.TestCase):
    def test_builtin_mit_scenes_validate(self) -> None:
        for name, recipe in pc.BUILTIN_MIT_SCENES.items():
            with self.subTest(scene=name):
                normalized = pc.validate_scene_contract(recipe)
                self.assertEqual(normalized["label"], recipe["label"])
                self.assertEqual(normalized["seconds"], float(recipe["seconds"]))

    def test_all_ten_event_kinds_validate(self) -> None:
        scene = {
            "label": "AllEvents",
            "seconds": 8.0,
            "events": [
                {"kind": "look", "at": 0.1, "duration": 1.0, "yaw": 15, "pitch": 5, "roll": -3},
                {"kind": "nod", "at": 0.2, "duration": 1.0, "amount": 10, "cycles": 2},
                {"kind": "shake", "at": 1.5, "duration": 1.2, "amount": 12, "cycles": 2},
                {"kind": "bow", "at": 0.3, "duration": 1.2, "amount": 15},
                {"kind": "shift", "at": 0.2, "duration": 1.5, "side": "left", "amount": 0.03},
                {"kind": "squat", "at": 2.0, "duration": 1.5, "depth": 0.2},
                {"kind": "walk", "at": 0.5, "duration": 2.4, "count": 4, "stride": 0.35, "side": "right"},
                {"kind": "wave", "at": 3.5, "duration": 2.0, "side": "right", "cycles": 2.0, "size": 0.6, "yaw": 5},
                {
                    "kind": "arm",
                    "at": 5.6,
                    "duration": 1.4,
                    "side": "left",
                    "lift": 40,
                    "spread": 15,
                    "bend": 25,
                    "twist": 5,
                    "wrist": 4,
                    "roll": -2,
                },
                {"kind": "rotate", "at": 6.0, "duration": 1.0, "joint": 5, "xyz": [5.0, -10.0, 2.0]},
            ],
        }
        normalized = pc.validate_scene_contract(scene)
        self.assertEqual(len(normalized["events"]), 10)

    def test_scene_contract_rejects_invalid_inputs(self) -> None:
        base = {"label": "Valid", "seconds": 4.0, "events": [{"kind": "bow", "at": 0.5, "duration": 1.2}]}
        bad_cases = [
            ("unknown_top_key", {**base, "extra": 1}),
            ("empty_label", {**base, "label": ""}),
            ("long_label", {**base, "label": "x" * 33}),
            ("html_label", {**base, "label": "hi<tag>"}),
            ("short_seconds", {**base, "seconds": 1.1}),
            ("long_seconds", {**base, "seconds": 18.5}),
            ("bool_seconds", {**base, "seconds": True}),
            ("nan_seconds", {**base, "seconds": float("nan")}),
            ("empty_events", {**base, "events": []}),
            ("unknown_kind", {**base, "events": [{"kind": "jump", "at": 0.5, "duration": 1.0}]}),
            ("unknown_event_field", {**base, "events": [{"kind": "bow", "at": 0.5, "duration": 1.0, "bogus": 1}]}),
            ("past_end", {**base, "events": [{"kind": "bow", "at": 3.0, "duration": 0.995}]}),
            ("fractional_nod_cycles", {**base, "events": [{"kind": "nod", "at": 0.5, "duration": 1.5, "cycles": 1.5}]}),
            ("fast_shake", {**base, "events": [{"kind": "shake", "at": 0.5, "duration": 1.0, "cycles": 3}]}),
            ("short_wave", {**base, "events": [{"kind": "wave", "side": "right", "at": 0.5, "duration": 0.8}]}),
            ("fast_wave", {**base, "events": [{"kind": "wave", "side": "right", "at": 0.5, "duration": 1.0, "cycles": 2.0}]}),
            ("duplicate_walk", {
                **base,
                "seconds": 6.0,
                "events": [
                    {"kind": "walk", "at": 0.4, "duration": 1.2, "count": 2},
                    {"kind": "walk", "at": 2.0, "duration": 1.2, "count": 2},
                ],
            }),
            ("walk_margin_too_small", {**base, "events": [{"kind": "walk", "at": 0.1, "duration": 1.2, "count": 2}]}),
            ("bad_rotate_joint", {**base, "events": [{"kind": "rotate", "at": 0.5, "duration": 1.0, "joint": 71, "xyz": [0, 0, 0]}]}),
            ("bad_rotate_xyz", {**base, "events": [{"kind": "rotate", "at": 0.5, "duration": 1.0, "joint": 5, "xyz": [70, 0, 0]}]}),
            ("overlap_depth", {
                **base,
                "events": [
                    {"kind": "squat", "at": 0.5, "duration": 2.0, "depth": 0.30},
                    {"kind": "squat", "at": 0.5, "duration": 2.0, "depth": 0.25},
                ],
            }),
            ("overlap_yaw", {
                **base,
                "events": [
                    {"kind": "look", "at": 0.5, "duration": 2.0, "yaw": 50.0},
                    {"kind": "look", "at": 0.5, "duration": 2.0, "yaw": 50.0},
                ],
            }),
        ]
        for case_name, bad in bad_cases:
            with self.subTest(case=case_name):
                with self.assertRaises(pc.ParityError):
                    pc.validate_scene_contract(bad)

    def test_clip_contract_rejects_invalid_inputs(self) -> None:
        good = _make_synthetic_clip(frames=4, duration=1.5)
        pc.validate_clip_contract(good)

        with self.assertRaises(pc.ParityError):
            pc.validate_clip_contract({"duration": 0.05, "poses": good["poses"]})
        with self.assertRaises(pc.ParityError):
            pc.validate_clip_contract({"duration": 1.0, "poses": [good["poses"][0]]})
        with self.assertRaises(pc.ParityError):
            pc.validate_clip_contract({"duration": 1.0, "poses": [[0.0] * 10, [0.0] * 10]})

        bad_quat = _make_rest_pose_row(joint_quats={1: (0.0, 0.0, 0.0, 2.0)})
        with self.assertRaises(pc.ParityError):
            pc.validate_clip_contract({"duration": 1.0, "poses": [_make_rest_pose_row(), bad_quat]})

    def test_public_mit_boundary_guard(self) -> None:
        for forbidden in (
            Path("Ajian-AC02.ajian"),
            Path("Start.html"),
            Path("private_scene.json"),
            Path("beta_fixture.json"),
            Path("nsfw_test.json"),
        ):
            with self.assertRaises(pc.ParityError):
                pc.assert_public_mit_path(forbidden)

        # System ancestor paths (e.g. macOS /private/var/...) must not false-positive
        # when relative_to is provided for the repository root.
        repo_root = Path("/private/tmp/ajian-motion")
        pc.assert_public_mit_path(repo_root / "examples" / "walk.json", relative_to=repo_root)
        with self.assertRaises(pc.ParityError):
            pc.assert_public_mit_path(repo_root / "private" / "walk.json", relative_to=repo_root)


class TestVectorSchemaAndDeterminism(unittest.TestCase):
    def test_clip_fixture_schema_and_values(self) -> None:
        clip = _make_synthetic_clip(frames=9, duration=2.0)
        fixture = pc.build_clip_fixture(
            "synthetic",
            "examples/synthetic.json",
            clip,
            max_samples=5,
            key_joints=["hips", "head", "left_foot", "right_foot"],
        )
        self.assertEqual(fixture["kind"], "clip")
        self.assertEqual(fixture["backend"], "stdlib_clip_fk")
        self.assertTrue(fixture["contract_valid"])
        self.assertEqual(fixture["frame_count"], 9)
        self.assertEqual(len(fixture["samples"]), 5)
        self.assertEqual([s["t_s"] for s in fixture["samples"]], [0.0, 0.5, 1.0, 1.5, 2.0])
        self.assertEqual(fixture["samples"][0]["root_pos"], [0.0, 0.91, 0.0])
        self.assertEqual(fixture["samples"][-1]["root_pos"], [0.0, 0.91, 0.5])

        for sample in fixture["samples"]:
            self.assertEqual(set(sample["joints"].keys()), {"hips", "head", "left_foot", "right_foot"})
            for jdata in sample["joints"].values():
                self.assertEqual(len(jdata["pos"]), 3)
                self.assertEqual(len(jdata["rot_xyzw"]), 4)
                norm = math.sqrt(sum(c * c for c in jdata["rot_xyzw"]))
                self.assertAlmostEqual(norm, 1.0, places=4)

        self.assertEqual(len(fixture["sha256"]), 64)

    def test_scene_fixture_stdlib_fallback_schema(self) -> None:
        fixture = pc.build_scene_fixture(
            "hello",
            "builtin:hello",
            pc.BUILTIN_MIT_SCENES["hello"],
            mode="validate",
            max_samples=5,
        )
        self.assertEqual(fixture["kind"], "scene")
        self.assertEqual(fixture["backend"], "stdlib_scene_contract")
        self.assertTrue(fixture["contract_valid"])
        self.assertEqual(fixture["frame_count"], 241)
        self.assertEqual([s["t_s"] for s in fixture["samples"]], [0.0, 1.0, 2.0, 3.0, 4.0])
        for sample in fixture["samples"]:
            self.assertIsNone(sample["root_pos"])
            self.assertIsNone(sample["joints"])
            self.assertIn("envelopes", sample)
            self.assertIn("shift_m", sample["envelopes"])
            self.assertIn("nod_deg", sample["envelopes"])
        # At t=2.0 s, right weight shift is active (positive +X).
        self.assertGreater(fixture["samples"][2]["envelopes"]["shift_m"], 0.0)

    def test_scene_fixture_compile_motion_schema_with_mock_compiler(self) -> None:
        fixture = pc.build_scene_fixture(
            "hello",
            "builtin:hello",
            pc.BUILTIN_MIT_SCENES["hello"],
            mode="compile",
            max_samples=5,
            key_joints=["hips", "head", "right_hand"],
            compiler=_mock_compile_motion,
        )
        self.assertEqual(fixture["backend"], "python_compile_motion")
        self.assertEqual(len(fixture["samples"]), 5)
        self.assertEqual(fixture["samples"][0]["root_pos"], [0.0, 0.904, 0.0])
        self.assertEqual(fixture["samples"][-1]["root_pos"], [0.0, 0.904, 0.2])
        self.assertEqual(set(fixture["samples"][0]["joints"].keys()), {"hips", "head", "right_hand"})
        self.assertNotIn("envelopes", fixture["samples"][0])

    def test_bundle_determinism_independent_of_order_and_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            p1, p2 = Path(d1), Path(d2)
            for root in (p1, p2):
                (root / "examples").mkdir()
                (root / "scenes").mkdir()
                (root / "examples" / "walk.json").write_text(
                    json.dumps(_make_synthetic_clip(frames=9, duration=2.0)), encoding="utf-8"
                )
                (root / "scenes" / "hello.json").write_text(
                    json.dumps(pc.BUILTIN_MIT_SCENES["hello"]), encoding="utf-8"
                )
                (root / "scenes" / "squat.json").write_text(
                    json.dumps(pc.BUILTIN_MIT_SCENES["squat_and_bow"]), encoding="utf-8"
                )

            b1 = pc.generate_parity_bundle(
                ajian_python_dir=p1,
                mode="validate",
                max_samples=5,
            )
            b2 = pc.generate_parity_bundle(
                ajian_python_dir=p2,
                mode="validate",
                max_samples=5,
            )
            j1 = pc.canonical_json(b1)
            j2 = pc.canonical_json(b2)
            self.assertEqual(j1, j2)
            self.assertEqual(b1["bundle_sha256"], b2["bundle_sha256"])
            self.assertIsNone(re.search(r"(?<![0-9])-0\.0(?![0-9])", j1))
            self.assertEqual(math.copysign(1.0, pc.clean_float(-0.0)), 1.0)
            self.assertEqual(math.copysign(1.0, pc.clean_float(-1e-12)), 1.0)
            self.assertEqual(b1["summary"], {"total": 3, "scenes": 2, "clips": 1, "compiled_with_python": 0, "validated_only": 2})

            # Explicit scene argument order must not alter deterministic output.
            s_a = p1 / "scenes" / "hello.json"
            s_b = p1 / "scenes" / "squat.json"
            ba = pc.generate_parity_bundle(scene_files=[s_a, s_b], mode="validate", max_samples=5)
            bb = pc.generate_parity_bundle(scene_files=[s_b, s_a], mode="validate", max_samples=5)
            self.assertEqual(pc.canonical_json(ba), pc.canonical_json(bb))


class TestCLIValidationAndExecution(unittest.TestCase):
    def _assert_cli_parse_error(self, argv: list[str]) -> str:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as ctx:
                pc.parse_args(argv)
        self.assertEqual(ctx.exception.code, 2)
        return stderr.getvalue()

    def test_cli_argument_validation_errors(self) -> None:
        self._assert_cli_parse_error([])
        self._assert_cli_parse_error(["--builtin-scenes", "--samples", "1"])
        self._assert_cli_parse_error(["--builtin-scenes", "--samples", "5000"])
        self._assert_cli_parse_error(["--builtin-scenes", "--precision", "0"])
        self._assert_cli_parse_error(["--builtin-scenes", "--precision", "10"])
        self._assert_cli_parse_error(["--builtin-scenes", "--joints", "not_a_joint"])
        self._assert_cli_parse_error(["--builtin-scenes", "--mode", "compile"])
        self._assert_cli_parse_error(["--builtin-scenes", "--mode", "invalid"])

    def test_cli_end_to_end_write_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out1 = root / "out1.json"
            out2 = root / "out2.json"

            rc1 = pc.main(
                [
                    "--builtin-scenes",
                    "--filter",
                    "hello",
                    "--mode",
                    "validate",
                    "--samples",
                    "5",
                    "--joints",
                    "hips",
                    "head",
                    "--out",
                    str(out1),
                ]
            )
            rc2 = pc.main(
                [
                    "--builtin-scenes",
                    "--filter",
                    "hello",
                    "--mode",
                    "validate",
                    "--samples",
                    "5",
                    "--joints",
                    "hips",
                    "head",
                    "--out",
                    str(out2),
                ]
            )
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            t1 = out1.read_text(encoding="utf-8")
            t2 = out2.read_text(encoding="utf-8")
            self.assertEqual(t1, t2)

            parsed = json.loads(t1)
            self.assertEqual(parsed["schema_version"], pc.SCHEMA_VERSION)
            self.assertEqual(parsed["key_joints"], ["hips", "head"])
            self.assertEqual(len(parsed["fixtures"]), 1)
            self.assertEqual(parsed["fixtures"][0]["id"], "hello")

    def test_cli_compile_mode_fails_cleanly_without_compose_or_scipy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "scenes").mkdir()
            (repo / "scenes" / "hello.json").write_text(
                json.dumps(pc.BUILTIN_MIT_SCENES["hello"]), encoding="utf-8"
            )
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = pc.main(["--ajian-python-dir", str(repo), "--mode", "compile"])
            self.assertEqual(rc, 1)
            self.assertIn("compile", stderr.getvalue().lower())

    def test_cli_rejects_unsafe_index_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "examples").mkdir()
            (repo / "examples" / "index.json").write_text(
                json.dumps([{"id": "escape", "path": "../secret.json"}]), encoding="utf-8"
            )
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = pc.main(["--ajian-python-dir", str(repo), "--mode", "validate"])
            self.assertEqual(rc, 1)
            self.assertIn("unsafe path", stderr.getvalue().lower())


class TestPublicMitCheckoutSmoke(unittest.TestCase):
    """Optional smoke test against local public MIT `ajian-motion` checkout when present."""

    MIT_DIR = Path(__file__).resolve().parents[2] / "ajian-motion"

    def test_rig_offsets_and_public_examples_when_checkout_present(self) -> None:
        if not (self.MIT_DIR / "rig.json").is_file() or not (self.MIT_DIR / "examples" / "walk.json").is_file():
            self.skipTest("public MIT ajian-motion checkout not present alongside ajian-motion-rs")

        rig_json = json.loads((self.MIT_DIR / "rig.json").read_text(encoding="utf-8"))
        self.assertEqual(rig_json["ids"], list(pc.RIG_IDS))
        _, fk_pos, _ = pc.forward_kinematics_pose_row(_make_rest_pose_row())
        for jid in pc.RIG_IDS:
            for axis in range(3):
                self.assertAlmostEqual(fk_pos[jid][axis], rig_json["rest"][jid][axis], places=12)

        bundle = pc.generate_parity_bundle(
            ajian_python_dir=self.MIT_DIR,
            include_builtin_scenes=True,
            filters=["walk", "06-wave", "hello"],
            mode="auto",
            max_samples=5,
        )
        self.assertEqual(bundle["summary"]["clips"], 2)
        self.assertEqual(bundle["summary"]["scenes"], 1)
        by_id = {f["id"]: f for f in bundle["fixtures"]}
        self.assertEqual(by_id["walk"]["frame_count"], 241)
        self.assertEqual(by_id["06-wave"]["backend"], "stdlib_clip_fk")
        self.assertTrue(by_id["hello"]["contract_valid"])


if __name__ == "__main__":
    unittest.main()
