import copy
import hashlib
import json
import math
import tempfile
import unittest
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from body_variants import (
    DESIGN_OVERLAP_EXCLUSIONS,
    MODELS,
    PRESET_SPECS,
    UPRIGHT_TOUCHDOWN_ROOT_Z_M,
    check,
    generate,
    variant,
)
from gait_env import (
    ParallelGaitVecEnv,
    SingleGaitEnv,
    build_body_condition_xml,
    render_policy_video_mp4,
    run_open_loop_torque_replay_detailed,
    verify_parallel_bit_exactness,
)
from p1_evaluate import run_full_p1_evaluation
from ppo_train import (
    ActorCritic,
    RunningMeanStd,
    evaluate_frozen_policy_and_extract_openloop,
    load_atomic_checkpoint,
    resolve_eval_body_context,
    save_atomic_checkpoint,
    select_representative_checkpoint,
)


class TestBodies(unittest.TestCase):
    def test_independence(self):
        for i in range(6):
            xml = (MODELS / f"M{i}.xml").read_text()
            self.assertEqual(variant(xml, {}), xml)
            cases = [({"hip_width_m": 0.22}, "body", "thigh", "pos", None)]
            for axis in ("hip_x", "hip_y", "hip_z"):
                for key, value in (("range_deg", [-23, 12]), ("stiffness", 8),
                                   ("damping", 3), ("gear", 120)):
                    cases.append(({axis: {key: value}}, "motor" if key == "gear" else "joint",
                                  axis, "range" if key == "range_deg" else key,
                                  value if isinstance(value, list) else [value]))
            for spec, tag, suffix, field, target in cases:
                with self.subTest(model=i, spec=spec):
                    expected = ET.fromstring(xml)
                    actual = ET.fromstring(variant(xml, spec))
                    for side, sign in (("left", 1), ("right", -1)):
                        path = f".//{tag}[@name='{side}_{suffix}']"
                        changed = actual.find(path).get(field)
                        self.assertEqual(list(map(float, changed.split())),
                                         target or [0, sign * 0.11, -0.04])
                        expected.find(path).set(field, changed)
                    self.assertEqual(ET.tostring(expected), ET.tostring(actual))

    def test_factorial(self):
        for i in range(6):
            xml = (MODELS / f"M{i}.xml").read_text()
            for width in (0.18, 0.20, 0.22, 0.24):
                for angle in (5, 10):
                    a = {"hip_width_m": width}
                    b = {"hip_x": {"range_deg": [-25, angle]}}
                    self.assertEqual(variant(xml, {**a, **b}), variant(variant(xml, b), a))

    def test_reject(self):
        xml = (MODELS / "M0.xml").read_text()
        for spec in ({"width": 1}, {"hip_width_m": -1}, {"hip_width_m": float("nan")},
                     {"hip_z": {"range_deg": [10, -5]}}, {"hip_y": {"stiffness": -1}},
                     {"hip_x": {"gear": False}}, {"hip_x": {"damp": 1}}):
            with self.assertRaises(ValueError):
                variant(xml, spec)

    def test_output(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baseline"
            generate(MODELS, out, {}, True)
            for i in range(6):
                name = f"M{i}.xml"
                self.assertEqual((out / name).read_bytes(), (MODELS / name).read_bytes())
            with self.assertRaises(FileExistsError):
                generate(MODELS, out, {}, True)

    def test_counterexample_disabled_glute_sphere_rejected(self):
        """Regression A1: M4 left_glute_geom reverted to r=78 mm sphere (contype=0) must fail (~ -30.181 mm)."""
        root = ET.fromstring((MODELS / "M4.xml").read_text())
        glute = root.find(".//geom[@name='left_glute_geom']")
        self.assertEqual(glute.get("contype"), "0")
        self.assertEqual(glute.get("conaffinity"), "0")
        glute.set("type", "sphere")
        glute.set("size", "0.078")
        glute.set("pos", "0 0 0")
        bad_xml = ET.tostring(root, encoding="unicode")

        with self.assertRaises(ValueError) as ctx:
            check(bad_xml, condition_id="M4")
        msg = str(ctx.exception)
        self.assertIn("left_glute_geom", msg)
        self.assertIn("left_thigh1", msg)
        self.assertIn("-0.030181", msg)

    def test_counterexample_narrow_0p14m_disabled_feet_rejected(self):
        """Regression A2: hip_width_m=0.14 m with foot contype=0/conaffinity=0 must fail (~ -30.000 mm)."""
        narrow_xml = variant((MODELS / "M4.xml").read_text(), {"hip_width_m": 0.14})
        root = ET.fromstring(narrow_xml)
        for foot_name in ("left_foot", "right_foot"):
            fg = root.find(f".//geom[@name='{foot_name}']")
            fg.set("contype", "0")
            fg.set("conaffinity", "0")
        bad_xml = ET.tostring(root, encoding="unicode")

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            with self.assertRaises(ValueError) as ctx:
                check(bad_xml, condition_id="M4", spec={"hip_width_m": 0.14})
        msg = str(ctx.exception)
        self.assertIn("left_foot", msg)
        self.assertIn("right_foot", msg)
        self.assertIn("-0.030000", msg)

    def test_option_c_ellipsoid_and_vis_sphere_not_falsely_rejected(self):
        """Valid Option C ellipsoid and group=1 *_vis spheres must pass aerial and 1.293 m grounded checks."""
        for preset_id, spec in PRESET_SPECS.items():
            for cid in ("M0", "M1", "M2", "M3", "M4", "M5"):
                xml = variant((MODELS / f"{cid}.xml").read_text(), spec)
                rep = check(xml, condition_id=cid, spec=spec)
                self.assertEqual(rep["reference_touchdown_root_z_m"], UPRIGHT_TOUCHDOWN_ROOT_Z_M)
                self.assertFalse(rep["poses"]["aerial_qpos0"]["floor_contact_confirmed"])
                self.assertTrue(rep["poses"]["p1_grounded_touchdown"]["floor_contact_confirmed"])
                self.assertTrue(rep["poses"]["p1_grounded_reset"]["floor_contact_confirmed"])

    def test_no_wildcard_parent_child_exclusion(self):
        """Unlisted parent-child penetration (e.g. left_chest_geom shifted into head on parent torso) must fail."""
        self.assertEqual(len(DESIGN_OVERLAP_EXCLUSIONS), 15)
        root = ET.fromstring((MODELS / "M4.xml").read_text())
        # Shift left_chest body upward onto 'head' (parent body is 'torso', pair ('head', 'left_chest_geom') is NOT excluded)
        lc_body = root.find(".//body[@name='left_chest']")
        lc_body.set("pos", "0 0 0.19")
        bad_xml = ET.tostring(root, encoding="unicode")
        with self.assertRaises(ValueError) as ctx:
            check(bad_xml, condition_id="M4")
        self.assertIn("head", str(ctx.exception))
        self.assertIn("left_chest_geom", str(ctx.exception))

    def test_advisory_width_warning_and_direct_pose_penetration_guard(self):
        """hip_width_m outside [0.17, 0.32] m warns without failing when clear; direct penetrating pose is rejected."""
        wide_033_xml = variant((MODELS / "M4.xml").read_text(), {"hip_width_m": 0.33})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rep = check(wide_033_xml, condition_id="M4", spec={"hip_width_m": 0.33})
        self.assertEqual(len(caught), 1)
        self.assertEqual(len(rep["advisory_warnings"]), 1)

        env_rom = SingleGaitEnv("M4", body_spec=PRESET_SPECS["rom"], body_variant_id="rom")
        # Valid small direct pose succeeds
        obs_ok = env_rom.reset_direct_joint_pose({"right_hip_x": math.radians(1.0), "left_hip_x": math.radians(1.0)})
        self.assertEqual(obs_ok.shape, (62,))
        # Bilateral +10 deg adduction causes -98 mm shin overlap -> rejected
        with self.assertRaises(ValueError) as ctx:
            env_rom.reset_direct_joint_pose({"right_hip_x": math.radians(10.0), "left_hip_x": math.radians(10.0)})
        self.assertIn("shin1", str(ctx.exception))

    def test_p1_propagation_strict_and_transfer_guards(self):
        """Verify B0 identity, non-standard env check, parallel bit-exactness, legacy, Strict, and Transfer."""
        # 1. B0 None and {} produce byte-identical XML and trajectories
        xml_none, vid_n, spec_n, sha_n = build_body_condition_xml("M4", timestep_s=0.001, body_spec=None)
        xml_empty, vid_e, spec_e, sha_e = build_body_condition_xml("M4", timestep_s=0.001, body_spec={})
        self.assertEqual(xml_none, xml_empty)
        self.assertEqual(vid_n, "baseline")
        self.assertEqual(vid_e, "baseline")
        self.assertEqual(spec_n, {})
        self.assertEqual(spec_e, {})
        self.assertEqual(sha_n, sha_e)

        # 2. Penetrating non-standard body_spec rejected before compilation in SingleGaitEnv & ParallelGaitVecEnv
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            with self.assertRaises(ValueError):
                SingleGaitEnv("M1", body_spec={"hip_width_m": 0.14})
            with self.assertRaises(ValueError):
                ParallelGaitVecEnv("M1", num_envs=2, n_workers=1, body_spec={"hip_width_m": 0.14})

        # 3. Derived variant ('both') maintains 62-dim obs, 17-dim act, and serial-vs-parallel 0.0 bit-exactness
        bit = verify_parallel_bit_exactness(
            condition_id="M4",
            num_envs=4,
            n_workers=2,
            n_ctrl_steps=20,
            base_seed=7,
            body_spec=PRESET_SPECS["both"],
            body_variant_id="both",
        )
        self.assertTrue(bit["bit_exact"])
        self.assertEqual(bit["body_variant_id"], "both")

        # 4. Checkpoint provenance, legacy compatibility, Strict auto-restore/rejection, cross-M eval, and Transfer
        device = torch.device("cpu")
        torch.manual_seed(0)
        ac = ActorCritic(obs_dim=62, act_dim=17)
        rms = RunningMeanStd((62,))

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # Save new-format 'both' checkpoint trained on M1
            both_dir = tdir / "p1_M1_both_seed0"
            both_ckpt = both_dir / "selected_checkpoint.pt"
            save_atomic_checkpoint(
                both_ckpt,
                ac,
                rms,
                update_idx=10,
                control_steps=81920,
                seed=0,
                condition_id="M1",
                is_smoke_only=False,
                body_variant_id="both",
                body_spec=PRESET_SPECS["both"],
            )
            both_sha_before = hashlib.sha256(both_ckpt.read_bytes()).hexdigest()

            # Validation selection auto-restores 'both' and rejects Strict mismatch
            sel_path, df_sel, sel_row = select_representative_checkpoint(
                [both_ckpt], device, condition_id="M1", val_seeds=(50, 51)
            )
            self.assertEqual(sel_path, both_ckpt)
            self.assertEqual(sel_row["body_variant_id"], "both")
            with self.assertRaises(ValueError):
                select_representative_checkpoint(
                    [both_ckpt], device, condition_id="M1", val_seeds=(50, 51), body_variant_id="wide"
                )

            # Strict cross-M evaluation (M0..M5) on auto-restored 'both' succeeds without comparing M4 XML to M1 train_xml
            strict_out = tdir / "eval_strict_both"
            res_strict = run_full_p1_evaluation(
                train_seeds=(0,),
                eval_seeds=(100,),
                results_root=tdir,
                out_dir=strict_out,
                render_videos=True,
                checkpoint_dir_pattern="p1_M1_both_seed{seed}",
            )
            self.assertEqual(res_strict["total_closed_loop_episodes"], 6)
            rec_s = res_strict["selected_checkpoints"][0]
            self.assertEqual(rec_s["body_eval_mode"], "strict_auto_restored")
            self.assertEqual(rec_s["train_body_variant_id"], "both")
            self.assertEqual(rec_s["eval_body_variant_id"], "both")
            self.assertNotEqual(
                rec_s["eval_xml_sha256_by_condition"]["M4"],
                rec_s["train_xml_sha256"],
            )
            self.assertEqual(
                rec_s["eval_xml_sha256_by_condition"]["M1"],
                rec_s["train_xml_sha256"],
            )
            self.assertEqual(len(res_strict["representative_videos"]), 2)

            # Strict mode rejects explicit mismatch
            with self.assertRaises(ValueError):
                run_full_p1_evaluation(
                    train_seeds=(0,),
                    eval_seeds=(100,),
                    results_root=tdir,
                    out_dir=tdir / "eval_strict_fail",
                    render_videos=False,
                    checkpoint_dir_pattern="p1_M1_both_seed{seed}",
                    body_variant_id="baseline",
                )

            # Transfer mode (explicit allow_body_transfer=True) permits evaluating 'both'-trained ckpt on 'wide'
            transfer_out = tdir / "eval_transfer_both_to_wide"
            res_tr = run_full_p1_evaluation(
                train_seeds=(0,),
                eval_seeds=(100,),
                results_root=tdir,
                out_dir=transfer_out,
                render_videos=False,
                checkpoint_dir_pattern="p1_M1_both_seed{seed}",
                body_spec=PRESET_SPECS["wide"],
                body_variant_id="wide",
                allow_body_transfer=True,
            )
            rec_t = res_tr["selected_checkpoints"][0]
            self.assertEqual(rec_t["body_eval_mode"], "explicit_transfer")
            self.assertTrue(rec_t["is_cross_body_transfer"])
            self.assertEqual(rec_t["train_body_variant_id"], "both")
            self.assertEqual(rec_t["eval_body_variant_id"], "wide")
            self.assertEqual(rec_t["train_body_spec"], PRESET_SPECS["both"])
            self.assertEqual(rec_t["eval_body_spec"], PRESET_SPECS["wide"])
            self.assertNotEqual(
                rec_t["train_xml_sha256"],
                rec_t["eval_xml_sha256_by_condition"]["M1"],
            )
            # Source checkpoint on disk must remain byte-for-byte untouched
            self.assertEqual(hashlib.sha256(both_ckpt.read_bytes()).hexdigest(), both_sha_before)

            # Legacy checkpoint (missing body_* keys) treated as B0 with 'legacy_unrecorded_assumed_B0'
            _, _, loaded_meta = load_atomic_checkpoint(both_ckpt, device)
            legacy_payload = {
                k: v
                for k, v in loaded_meta.items()
                if k not in (
                    "body_variant_id",
                    "body_spec",
                    "body_provenance",
                    "train_condition",
                    "train_xml_gen_settings",
                    "train_xml_sha256",
                )
            }
            leg_ckpt = tdir / "legacy_B0.pt"
            torch.save(legacy_payload, leg_ckpt)
            _, _, leg_meta = load_atomic_checkpoint(leg_ckpt, device)
            leg_meta_before = copy.deepcopy(list(leg_meta.keys()))
            ctx_leg = resolve_eval_body_context(leg_meta)
            self.assertEqual(ctx_leg["train_body_variant_id"], "baseline")
            self.assertEqual(ctx_leg["train_body_spec"], {})
            self.assertEqual(ctx_leg["train_body_provenance"], "legacy_unrecorded_assumed_B0")
            self.assertIsNone(ctx_leg["train_xml_sha256"])
            self.assertEqual(list(leg_meta.keys()), leg_meta_before)

            # Strict rejects evaluating legacy B0 checkpoint on 'rom' without allow_body_transfer=True
            with self.assertRaises(ValueError):
                resolve_eval_body_context(leg_meta, requested_body_variant_id="rom", allow_body_transfer=False)

            # Tampered train_xml_sha256 is rejected
            tampered = copy.deepcopy(loaded_meta)
            tampered["train_xml_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                resolve_eval_body_context(tampered)

            # Open-loop replay & frozen evaluation propagate body_spec cleanly
            _, seg_w = evaluate_frozen_policy_and_extract_openloop(
                ac, rms, device, "M1", (100,), body_spec=PRESET_SPECS["wide"], body_variant_id="wide"
            )
            rep_w = run_open_loop_torque_replay_detailed(
                seg_w["base_init_qpos_24"],
                seg_w["base_init_qvel_23"],
                seg_w["ctrl_sequence_134x17"],
                body_spec=PRESET_SPECS["wide"],
                body_variant_id="wide",
            )
            self.assertTrue(all(r["eval_body_variant_id"] == "wide" for r in rep_w["condition_rows"]))


if __name__ == "__main__":
    unittest.main()
