"""End-to-End Scientific & Provenance Invariant Suite for GluteStudy v0.1 Phase G5."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import unittest
import numpy as np
import pandas as pd


MAIN_REPO_ROOT = Path(__file__).resolve().parents[3]
GLUTE_V01_DIR = Path(__file__).resolve().parents[1]
G5_RESULTS_DIR = GLUTE_V01_DIR / "results" / "g5"
P05_RO_WORKTREE = Path("/home/antigravity/miosync-masa/Frog_problem_opi_p05_ro")
STAGE2_BASE_SHA = "24519998cc0bbaad7185f067e57c6a1ca1ee3ce5"


class TestG5EndToEndInvariants(unittest.TestCase):
    def test_01_readonly_p05_worktree_untouched(self) -> None:
        if P05_RO_WORKTREE.exists():
            sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=P05_RO_WORKTREE, text=True).strip()
            st = subprocess.check_output(["git", "status", "--porcelain"], cwd=P05_RO_WORKTREE, text=True).strip()
            self.assertEqual(sha, "65c8c2ad4f1cd5702805a7ec669cfe58f2df7fd8")
            self.assertEqual(st, "")

    def test_02_g5a_ledger_and_bit_exact_reproducibility(self) -> None:
        ledger = pd.read_csv(G5_RESULTS_DIR / "g5a_trial_ledger.csv")
        self.assertEqual(len(ledger), 30)
        self.assertEqual(int(ledger["strict_non_hopping_gait_4criteria"].sum()), 0)
        self.assertTrue((ledger["p1_locomotion_mode"] == "running_or_hopping").all())
        self.assertEqual(int((ledger["g5_role"] == "primary_M1").sum()), 4)
        self.assertEqual(int((ledger["g5_role"] == "comparison_M4").sum()), 4)
        self.assertEqual(int((ledger["g5_role"] == "reserved_holdout_for_G6").sum()), 2)

        repro = pd.read_csv(G5_RESULTS_DIR / "g5a_reproducibility_audit.csv")
        self.assertEqual(len(repro), 10)
        self.assertTrue((repro["reproducibility_verdict"] == "PASS").all())
        for col in (
            "on_vs_off_max_ctrl_abs_diff",
            "on_vs_off_max_qpos_abs_diff",
            "on_vs_off_max_qvel_abs_diff",
            "on_vs_off_survival_time_abs_diff_s",
            "vs_saved_p1_survival_time_abs_diff_s",
            "vs_saved_p1_mean_vx_steady_abs_diff_mps",
            "vs_saved_p1_foot_slip_abs_diff_m",
        ):
            self.assertEqual(float(repro[col].max()), 0.0)

    def test_03_g5b_holdout_isolation_and_slip_column_separation(self) -> None:
        df_all = pd.read_csv(G5_RESULTS_DIR / "g5b_all_runs_summary.csv")
        self.assertEqual(len(df_all), 40)
        self.assertNotIn(4, set(df_all["train_seed"].tolist()))
        self.assertTrue((np.abs(df_all["t_start_s"] - 2.010) < 1.0e-9).all())
        self.assertTrue((np.abs(df_all["t_end_s"] - 4.060) < 1.0e-9).all())
        self.assertTrue((df_all["n_steps"] == 2050).all())
        self.assertIn("u_slip_mat_rms_mm", df_all.columns)
        self.assertIn("u_slip_proj_apparent_rms_mm", df_all.columns)

        # Conformal L1 has identically zero material slip, but non-zero closest-point projection shift
        l1_rows = df_all[df_all["config_label"] == "L1"]
        self.assertEqual(float(l1_rows["u_slip_mat_rms_mm"].max()), 0.0)
        self.assertGreater(float(l1_rows["u_slip_proj_apparent_rms_mm"].min()), 0.1)

        # L2_Slip has >10x larger true material slip than L2_Tied on every trajectory
        idx = df_all.set_index(["train_seed", "condition_id", "config_label"])
        for s in (0, 1, 2, 3):
            for c in ("M1", "M4"):
                sl_slip = float(idx.loc[(s, c, "L2_Slip")]["u_slip_mat_rms_mm"])
                sl_tied = float(idx.loc[(s, c, "L2_Tied")]["u_slip_mat_rms_mm"])
                self.assertGreater(sl_slip, 10.0 * max(sl_tied, 1.0e-9))

        # Numerical health invariants across all 40 runs (strictly positive Jacobian, zero inversions)
        self.assertGreater(float(df_all["j_min_overall"].min()), 0.005)
        self.assertGreaterEqual(float(df_all["min_p_diss_w"].min()), -1.0e-12)
        self.assertLessEqual(float(df_all["max_converged_force_residual_n"].max()), 5.0e-5)

        # Exact mean-square decomposition identity <u_s^2> = <u_m^2> + <u_f^2> + 2<u_m . u_f>
        df_reg = pd.read_csv(G5_RESULTS_DIR / "g5b_regional_5regions_3axis.csv")
        self.assertEqual(len(df_reg), 240)
        self.assertLess(float(df_reg["identity_ms_residual_mm2"].max()), 1.0e-8)

    def test_04_spectral_weak_input_masking_and_frozen_stage12_preservation(self) -> None:
        df_band = pd.read_csv(G5_RESULTS_DIR / "g5b_spectral_bands_by_run.csv")
        self.assertEqual(len(df_band), 160)

        acc_masked = df_band[df_band["acc_input_weak_masked"]]
        if len(acc_masked) > 0:
            self.assertTrue(acc_masked["gain_u_s_over_acc_mm_per_mps2"].isna().all())
            self.assertTrue(acc_masked["gain_u_f_over_acc_mm_per_mps2"].isna().all())
            self.assertTrue(acc_masked["apparent_band_eff_mass_kg"].isna().all())

        hip_masked = df_band[df_band["hip_input_weak_masked"]]
        if len(hip_masked) > 0:
            self.assertTrue(hip_masked["gain_u_m_over_q_hip_mm_per_deg"].isna().all())

        # Ensure zero Stage 1/2 frozen solvers, reports, or top-level results CSVs were modified
        changed = subprocess.check_output(
            ["git", "diff", "--name-only", STAGE2_BASE_SHA],
            cwd=MAIN_REPO_ROOT,
            text=True,
        ).splitlines()
        forbidden_prefixes = (
            "gait/",
            "glute_study/v01/solvers/fem3d_solver.py",
            "glute_study/v01/solvers/fem3d_stage2.py",
            "glute_study/v01/solvers/fem3d_core.cpp",
            "glute_study/v01/reports/STAGE1_REPORT.md",
            "glute_study/v01/reports/STAGE2_REPORT.md",
        )
        for ch in changed:
            for fp in forbidden_prefixes:
                self.assertFalse(ch.startswith(fp), msg=f"Forbidden modification to frozen file: {ch}")
            if ch.startswith("glute_study/v01/results/"):
                self.assertTrue(
                    ch.startswith("glute_study/v01/results/g5/"),
                    msg=f"G5 output leaked outside dedicated results/g5/ path: {ch}",
                )


if __name__ == "__main__":
    unittest.main()
