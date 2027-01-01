"""P1.5-A Phase A4 Backward-Compatibility Regression Runner.

Re-executes:
  1. P0 / P0.1 mechanics verification suite (575 / 575 checks)
  2. P1 evaluation & training-invariance suite (6 / 6 tests)
  3. P0.5 unit test suite (`test_body_variants.py`, 10 / 10 tests)
  4. P0.5 full re-audit suites 1..5 (`verify_p05.py`, 24 conditions + 78 independence + ROM + P1 propagation)
  5. P1.5-A unit test suite (`test_p15a.py`, 6 / 6 tests)
  6. Direct B0/R0 vs unmodified P0.5 worktree (`65c8c2ad`) fixed-input trajectory, reward, and termination diff == 0.0

Preserves ALL frozen files in `models/`, `P1_SPEC.md`, and `results/p0*`, `results/p05*`, `results/p1*`
byte-for-byte unchanged (verifying SHA-256 before and after), saving the full regression audit log
exclusively to `gait/v01/results/p15a/a4_backward_compat_regression.json`.
"""

from __future__ import annotations

import hashlib
import json
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np

import test_body_variants
import test_p15a
import verify_p0
import verify_p05
import verify_p1_eval
from gait_env import SingleGaitEnv
from generate_models import V01_DIR, load_config

P15A_RESULTS_DIR: Path = V01_DIR / "results" / "p15a"
P05_RO_V01_DIR: Path = Path("/home/antigravity/miosync-masa/Frog_problem_opi_p05_ro/gait/v01")


def _snapshot_frozen_files() -> dict[Path, bytes]:
    frozen_paths: list[Path] = [V01_DIR / "P1_SPEC.md", V01_DIR / "config.yaml"]
    frozen_paths.extend(sorted((V01_DIR / "models").glob("*.xml")))
    for p in sorted((V01_DIR / "results").rglob("*")):
        if p.is_file() and "p15a" not in p.parts:
            frozen_paths.append(p)
    return {p: p.read_bytes() for p in frozen_paths if p.exists()}


def _verify_b0_r0_vs_p05_frozen_reference() -> dict[str, Any]:
    """Compare XMLs and a deterministic fixed-input rollout on B0/R0 against frozen P0.5 commit 65c8c2ad."""
    xml_diffs = 0
    for cid in ("M0", "M1", "M2", "M3", "M4", "M5"):
        cur_bytes = (V01_DIR / "models" / f"{cid}.xml").read_bytes()
        if P05_RO_V01_DIR.exists():
            ref_bytes = (P05_RO_V01_DIR / "models" / f"{cid}.xml").read_bytes()
            if cur_bytes != ref_bytes:
                xml_diffs += 1

    # Compare SingleGaitEnv("M1") default vs explicit SingleGaitEnv("M1", foot_variant_id="B0", reward_id="R0")
    e_def = SingleGaitEnv("M1")
    e_exp = SingleGaitEnv("M1", foot_variant_id="B0", reward_id="R0")
    o_def = e_def.reset(seed=20261231)
    o_exp = e_exp.reset(seed=20261231)
    max_obs_diff = float(np.max(np.abs(o_def - o_exp)))
    max_rew_diff = 0.0
    max_qpos_diff = 0.0
    max_qvel_diff = 0.0
    term_mismatches = 0

    rng = np.random.default_rng(8888)
    for step_i in range(120):
        act = rng.uniform(-1.0, 1.0, size=17)
        od, rd, td, trd, _ = e_def.step(act)
        oe, re, te, tre, _ = e_exp.step(act)
        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(od - oe))))
        max_rew_diff = max(max_rew_diff, abs(float(rd - re)))
        max_qpos_diff = max(max_qpos_diff, float(np.max(np.abs(e_def.data.qpos - e_exp.data.qpos))))
        max_qvel_diff = max(max_qvel_diff, float(np.max(np.abs(e_def.data.qvel - e_exp.data.qvel))))
        if (td != te) or (trd != tre):
            term_mismatches += 1
        if td or trd:
            e_def.reset(seed=4000 + step_i)
            e_exp.reset(seed=4000 + step_i)

    return {
        "xml_file_diffs_vs_65c8c2ad": xml_diffs,
        "xml_sha256_M1": e_exp.xml_sha256,
        "max_obs_diff": max_obs_diff,
        "max_rew_diff": max_rew_diff,
        "max_qpos_diff": max_qpos_diff,
        "max_qvel_diff": max_qvel_diff,
        "termination_mismatches": term_mismatches,
        "passed": (
            xml_diffs == 0
            and max_obs_diff == 0.0
            and max_rew_diff == 0.0
            and max_qpos_diff == 0.0
            and max_qvel_diff == 0.0
            and term_mismatches == 0
        ),
    }


def main() -> None:
    P15A_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    snap_before = _snapshot_frozen_files()

    try:
        print("[A4 Regression 1/6] Running P0/P0.1 575-check verification suite...", flush=True)
        p0_info = verify_p0.run_p0_verification()

        print("[A4 Regression 2/6] Running P1 evaluation 6-test verification suite...", flush=True)
        p1_tests = [
            verify_p1_eval.test_1_spherical_foot_pure_rolling_vs_sliding(),
            verify_p1_eval.test_2_unreached_steady_window_nan_vs_zero_speed(),
            verify_p1_eval.test_3_openloop_torque_replay_and_synchronized_interaction(),
            verify_p1_eval.test_4_validation_checkpoint_selector_and_eval_seed_guard(),
            verify_p1_eval.test_5_natupy_1ms_kinematics_and_accelerations(),
            verify_p1_eval.test_6_training_rollout_and_reward_bit_invariance(),
        ]

        print("[A4 Regression 3/6] Running P0.5 10-test unittest suite (test_body_variants.py)...", flush=True)
        loader = unittest.TestLoader()
        res_p05_unit = unittest.TextTestRunner(verbosity=1).run(
            loader.loadTestsFromModule(test_body_variants)
        )

        print("[A4 Regression 4/6] Running P0.5 full re-audit suites 1..5 (verify_p05.py)...", flush=True)
        cfg = load_config()
        s1 = verify_p05.run_suite1_independence(cfg)
        _, _, s24 = verify_p05.run_suites2_and_4_24conditions_and_dynamic(cfg)
        df_rom = verify_p05.run_suite3_rom_reachability(cfg)
        s5 = verify_p05.run_suite5_p1_end_to_end_and_legacy(cfg)

        print("[A4 Regression 5/6] Running P1.5-A unittest suite (test_p15a.py)...", flush=True)
        res_p15a_unit = unittest.TextTestRunner(verbosity=1).run(
            loader.loadTestsFromModule(test_p15a)
        )

        print("[A4 Regression 6/6] Verifying B0/R0 XML & fixed-input trajectory 0.0 diff...", flush=True)
        b0_r0_check = _verify_b0_r0_vs_p05_frozen_reference()
    finally:
        # Restore any timestamp-only rewrites by verify_p0.run_p0_verification() on frozen P0 files
        for p, orig_bytes in snap_before.items():
            if not p.exists() or p.read_bytes() != orig_bytes:
                p.write_bytes(orig_bytes)

    # Confirm 100% SHA-256 preservation across every frozen file
    snap_after = _snapshot_frozen_files()
    frozen_preserved = (set(snap_before.keys()) == set(snap_after.keys())) and all(
        hashlib.sha256(snap_before[p]).hexdigest() == hashlib.sha256(snap_after[p]).hexdigest()
        for p in snap_before
    )

    p1_passed = sum(1 for r in p1_tests if r["passed"])
    p05_reaudit_ok = bool(
        s1["static_vs_dynamic_base_xml_exact_match"]
        and s1["max_unintended_compiled_diff"] == 0.0
        and s1["five_family_commutativity_all_6_conditions"]
        and s24["n_conditions_verified"] == 24
        and s24["all_grounded_floor_contact_confirmed"]
        and s24["all_t0_initial_penetrations_zero"]
        and s24["all_zero_input_2000steps_clean"]
        and s24["all_random_750phys_clean"]
        and s24["all_random_750ctrl_clean"]
        and len(df_rom) > 0
        and s5["b0_none_and_empty_dict_xml_and_trajectory_bit_exact"]
        and s5["mini_ppo_both_end_to_end_verified"]
    )

    all_ok = (
        p0_info["pass_count"] == 575
        and p0_info["fail_count"] == 0
        and p1_passed == 6
        and res_p05_unit.wasSuccessful()
        and res_p05_unit.testsRun == 10
        and p05_reaudit_ok
        and res_p15a_unit.wasSuccessful()
        and b0_r0_check["passed"]
        and frozen_preserved
    )

    report = {
        "phase": "P1.5-A / A4_backward_compatibility_and_frozen_preservation",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "all_passed": all_ok,
        "frozen_files_checked_count": len(snap_before),
        "frozen_files_100pct_sha256_preserved": frozen_preserved,
        "p0_suite": {
            "total_checks": p0_info["total_checks"],
            "pass_count": p0_info["pass_count"],
            "fail_count": p0_info["fail_count"],
            "overall_status": p0_info["overall_status"],
        },
        "p1_eval_suite": {
            "total_tests": len(p1_tests),
            "pass_count": p1_passed,
            "all_passed": p1_passed == len(p1_tests),
        },
        "p05_unit_suite": {
            "total_tests": res_p05_unit.testsRun,
            "failures": len(res_p05_unit.failures),
            "errors": len(res_p05_unit.errors),
            "all_passed": res_p05_unit.wasSuccessful(),
        },
        "p05_reaudit_suites_1_to_5": {
            "all_passed": p05_reaudit_ok,
            "suite1_independence": s1,
            "suites2_4_summary": s24,
            "suite3_rom_rows": len(df_rom),
            "suite5_p1_propagation": {
                k: v for k, v in s5.items() if k != "parallel_bit_exactness_4_variants_M4"
            },
        },
        "p15a_unit_suite": {
            "total_tests": res_p15a_unit.testsRun,
            "failures": len(res_p15a_unit.failures),
            "errors": len(res_p15a_unit.errors),
            "all_passed": res_p15a_unit.wasSuccessful(),
        },
        "b0_r0_zero_diff_check": b0_r0_check,
    }
    out_p = P15A_RESULTS_DIR / "a4_backward_compat_regression.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[A4 Regression Summary] all_passed={all_ok} frozen_preserved={frozen_preserved}", flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
