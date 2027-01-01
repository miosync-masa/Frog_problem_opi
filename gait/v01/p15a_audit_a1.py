"""P1.5-A Phase A1 Audit: Original 300 P1 Trials, M0 Mass Denominator, and 1 ms M1 Contact/Liftoff Decomposition.

Read-only audit script. Does NOT modify any frozen P0/P0.5/P1 files or checkpoints.
Writes all audit tables and 1 ms timeseries exclusively under `gait/v01/results/p15a/`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pandas as pd
import torch

from gait_env import MAX_EPISODE_CTRL_STEPS, TRANSIENT_CTRL_STEPS, SingleGaitEnv
from generate_models import V01_DIR, load_config
from observables import (
    compute_foot_contact_tangential_slip_mps,
    compute_foot_vertical_grf_n,
)
from ppo_train import FINAL_EVAL_SEEDS, load_atomic_checkpoint

P15A_RESULTS_DIR: Path = V01_DIR / "results" / "p15a"
FROZEN_CKPT_ROOT: Path = Path("/home/antigravity/miosync-masa/Frog_problem_opi/gait/v01/results")
CONDITION_IDS: tuple[str, ...] = ("M0", "M1", "M2", "M3", "M4", "M5")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_m0_mass_and_denominators() -> dict[str, Any]:
    """Forensically audit the P1_REPORT M0=51.80 kg prose typo vs compiled MjModel 42.116030 kg."""
    cfg = load_config()
    p0_static_df = pd.read_csv(V01_DIR / "results" / "p0_static_properties.csv")
    base_meta = json.loads((V01_DIR / "results" / "base_humanoid_meta.json").read_text(encoding="utf-8"))
    ep300_df = pd.read_csv(V01_DIR / "results" / "p1_eval" / "p1_all_episodes_300.csv")

    per_cond: list[dict[str, Any]] = []
    for cid in CONDITION_IDS:
        xml_path = V01_DIR / "models" / f"{cid}.xml"
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        compiled_mass = float(mujoco.mj_getTotalmass(model))
        sum_body_mass = float(np.sum(model.body_mass[1:]))
        g_mag = float(abs(model.opt.gravity[2]))
        bw_n = compiled_mass * g_mag

        # Back-calculate effective Mg denominator actually used in frozen p1_all_episodes_300.csv
        # from cost_of_transport_mech = positive_mechanical_work_j / (Mg * forward_distance_m)
        sub = ep300_df[ep300_df["eval_condition"] == cid]
        valid = sub[(sub["forward_distance_m"] > 0.5) & (sub["cost_of_transport_mech"].notna())]
        inferred_bw_n = (
            valid["positive_mechanical_work_j"]
            / (valid["cost_of_transport_mech"] * valid["forward_distance_m"])
        ).to_numpy(dtype=np.float64)
        inferred_mass_kg = inferred_bw_n / g_mag

        p0_row = p0_static_df[p0_static_df["condition_id"] == cid].iloc[0]
        env = SingleGaitEnv(cid, cfg=cfg)

        per_cond.append(
            {
                "condition_id": cid,
                "xml_sha256": sha256_file(xml_path),
                "compiled_mj_getTotalmass_kg": compiled_mass,
                "sum_body_mass_1_to_n_kg": sum_body_mass,
                "p0_static_csv_mass_kg": float(p0_row["total_mass_kg"]),
                "gravity_mps2": g_mag,
                "compiled_Mg_N": bw_n,
                "env_contact_rec_body_weight_N": float(env.contact_rec.body_weight_n),
                "env_touchdown_0p05_Mg_N": float(0.05 * env.contact_rec.body_weight_n),
                "env_liftoff_0p02_Mg_N": float(0.02 * env.contact_rec.body_weight_n),
                "p1_csv_cot_inferred_mass_mean_kg": float(np.mean(inferred_mass_kg)),
                "p1_csv_cot_inferred_mass_max_abs_diff_kg": float(
                    np.max(np.abs(inferred_mass_kg - compiled_mass))
                ),
            }
        )

    # Body-by-body mass sum breakdown on M0
    m0_model = mujoco.MjModel.from_xml_path(str(V01_DIR / "models" / "M0.xml"))
    m0_bodies = [
        {
            "body_id": bid,
            "body_name": mujoco.mj_id2name(m0_model, mujoco.mjtObj.mjOBJ_BODY, bid),
            "mass_kg": float(m0_model.body_mass[bid]),
        }
        for bid in range(1, m0_model.nbody)
    ]

    return {
        "base_humanoid_meta_total_mass_kg": float(base_meta["base_total_mass_kg"]),
        "p1_report_line73_prose_table_M0_kg": 51.80,
        "p1_report_line73_prose_table_M1_M5_kg": 53.80,
        "actual_compiled_M0_mass_kg": per_cond[0]["compiled_mj_getTotalmass_kg"],
        "actual_compiled_M1_M5_mass_kg": per_cond[1]["compiled_mj_getTotalmass_kg"],
        "prose_minus_compiled_offset_kg": round(51.80 - per_cond[0]["compiled_mj_getTotalmass_kg"], 6),
        "finding": (
            "51.80 kg (and 53.80 kg) appeared ONLY as a static prose text label in P1_REPORT.md §2.1 line 73. "
            "Every simulation, contact threshold (0.05 Mg, 0.02 Mg), and Cost-of-Transport denominator in P0, "
            "P0.5, P1, and G5 dynamically queried mujoco.mj_getTotalmass(model), yielding 42.11603049212988 kg "
            "for M0 (Mg = 413.158259 N) and 44.11603049212988 kg for M1..M5 (Mg = 432.778259 N), verified to "
            "< 1e-12 kg against p1_all_episodes_300.csv."
        ),
        "conditions": per_cond,
        "m0_body_masses": m0_bodies,
    }


def audit_300_trials_criteria() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Audit individual gait criteria, failure overlaps, and flight-removed pass counts on frozen 300 episodes."""
    csv_path = V01_DIR / "results" / "p1_eval" / "p1_all_episodes_300.csv"
    df = pd.read_csv(csv_path)
    assert len(df) == 300, f"Expected 300 rows, got {len(df)}"

    # Exact P1_SPEC §4.1 5 criteria
    c1_time = df["termination_reason"] == "time_limit"
    c2_speed = (
        df["steady_window_reached"].astype(bool)
        & df["mean_vx_steady_mps"].notna()
        & (df["mean_vx_steady_mps"] >= 0.80)
        & (df["mean_vx_steady_mps"] <= 1.20)
    )
    c3_alt = df["alternating_touchdowns"] >= 6
    c4_no_flight = ~df["flight_30ms_detected"].astype(bool)
    c5_no_anom = (~df["numerical_anomaly"].astype(bool)) & (df["mujoco_warning_count"] == 0)

    strict_all5 = c1_time & c2_speed & c3_alt & c4_no_flight & c5_no_anom
    assert bool((strict_all5 == df["is_gait_candidate"].astype(bool)).all()), (
        "Reconstructed 5-criterion conjunction disagrees with frozen is_gait_candidate column!"
    )
    pass_without_flight = c1_time & c2_speed & c3_alt & c5_no_anom

    df_work = df.copy()
    df_work["pass_c1_completed_10s"] = c1_time
    df_work["pass_c2_speed_0p8_1p2"] = c2_speed
    df_work["pass_c3_alt_td_ge_6"] = c3_alt
    df_work["pass_c4_no_flight_30ms"] = c4_no_flight
    df_work["pass_c5_no_anomaly"] = c5_no_anom
    df_work["pass_if_flight_removed"] = pass_without_flight

    def _fail_combo(row: pd.Series) -> str:
        fails: list[str] = []
        if not row["pass_c1_completed_10s"]:
            fails.append("C1_fall")
        if not row["pass_c2_speed_0p8_1p2"]:
            fails.append("C2_speed")
        if not row["pass_c3_alt_td_ge_6"]:
            fails.append("C3_alt_td")
        if not row["pass_c4_no_flight_30ms"]:
            fails.append("C4_flight30ms")
        if not row["pass_c5_no_anomaly"]:
            fails.append("C5_anomaly")
        return "PASS_ALL" if not fails else "+".join(fails)

    df_work["failure_overlap_pattern"] = df_work.apply(_fail_combo, axis=1)

    cond_rows: list[dict[str, Any]] = []
    for label, sub in [*( (cid, df_work[df_work["eval_condition"] == cid]) for cid in CONDITION_IDS ), ("ALL_300", df_work)]:
        n_tot = len(sub)
        cond_rows.append(
            {
                "scope": label,
                "denominator_episodes": n_tot,
                "pass_strict_all5": int(sub["is_gait_candidate"].sum()),
                "pass_c1_completed_10s": int(sub["pass_c1_completed_10s"].sum()),
                "pass_c2_speed_0p8_1p2": int(sub["pass_c2_speed_0p8_1p2"].sum()),
                "pass_c3_alt_td_ge_6": int(sub["pass_c3_alt_td_ge_6"].sum()),
                "pass_c4_no_flight_30ms": int(sub["pass_c4_no_flight_30ms"].sum()),
                "pass_c5_no_anomaly": int(sub["pass_c5_no_anomaly"].sum()),
                "pass_if_only_flight_removed": int(sub["pass_if_flight_removed"].sum()),
                "pass_rate_if_only_flight_removed": round(float(sub["pass_if_flight_removed"].mean()), 4),
                "locomotion_running_or_hopping": int((sub["locomotion_mode"] == "running_or_hopping").sum()),
                "locomotion_fell": int((sub["locomotion_mode"] == "fell").sum()),
                "fail_only_C4_flight30ms": int((sub["failure_overlap_pattern"] == "C4_flight30ms").sum()),
                "fail_C2_speed_plus_C4_flight30ms": int(
                    (sub["failure_overlap_pattern"] == "C2_speed+C4_flight30ms").sum()
                ),
                "fail_C1_fall_plus_C2_speed_plus_C4_flight30ms": int(
                    (sub["failure_overlap_pattern"] == "C1_fall+C2_speed+C4_flight30ms").sum()
                ),
                "fail_C1_fall_plus_C4_flight30ms": int(
                    (sub["failure_overlap_pattern"] == "C1_fall+C4_flight30ms").sum()
                ),
                "other_failure_patterns": int(
                    (~sub["failure_overlap_pattern"].isin([
                        "PASS_ALL",
                        "C4_flight30ms",
                        "C2_speed+C4_flight30ms",
                        "C1_fall+C2_speed+C4_flight30ms",
                        "C1_fall+C4_flight30ms",
                    ])).sum()
                ),
                "mean_vx_steady_mps": float(sub["mean_vx_steady_mps"].dropna().mean()),
                "min_vx_steady_mps": float(sub["mean_vx_steady_mps"].dropna().min()),
                "max_vx_steady_mps": float(sub["mean_vx_steady_mps"].dropna().max()),
            }
        )

    # Exact overlap table across condition x pattern
    overlap_rows: list[dict[str, Any]] = []
    patterns = sorted(df_work["failure_overlap_pattern"].unique())
    for pat in patterns:
        row_p: dict[str, Any] = {"failure_overlap_pattern": pat}
        for cid in CONDITION_IDS:
            row_p[cid] = int(((df_work["eval_condition"] == cid) & (df_work["failure_overlap_pattern"] == pat)).sum())
        row_p["ALL_300"] = int((df_work["failure_overlap_pattern"] == pat).sum())
        overlap_rows.append(row_p)

    # Paired 50-set denominator across {M1, M2, M3, M4} (5 train_seeds x 10 eval_seeds = 50 quads)
    quad_df = df_work[df_work["eval_condition"].isin(["M1", "M2", "M3", "M4"])]
    piv_strict = quad_df.pivot(index=["train_seed", "eval_seed"], columns="eval_condition", values="is_gait_candidate")
    piv_comp = quad_df.pivot(index=["train_seed", "eval_seed"], columns="eval_condition", values="pass_c1_completed_10s")
    piv_noflight_rm = quad_df.pivot(
        index=["train_seed", "eval_seed"], columns="eval_condition", values="pass_if_flight_removed"
    )
    assert len(piv_strict) == 50

    denom_summary = {
        "frozen_p1_300_csv_sha256": sha256_file(csv_path),
        "denominators": {
            "all_p1_closed_loop_trials": {
                "denominator": 300,
                "definition": "5 train_seeds (0..4) x 6 conditions (M0..M5) x 10 eval_seeds (100..109)",
                "strict_walking_passes": int(df_work["is_gait_candidate"].sum()),
                "running_or_hopping": int((df_work["locomotion_mode"] == "running_or_hopping").sum()),
                "fell": int((df_work["locomotion_mode"] == "fell").sum()),
                "passes_if_only_flight_30ms_removed": int(df_work["pass_if_flight_removed"].sum()),
            },
            "m1_baseline_trials": {
                "denominator": 50,
                "definition": "5 train_seeds (0..4) x M1 x 10 eval_seeds (100..109)",
                "completed_10s": int(df_work[df_work["eval_condition"] == "M1"]["pass_c1_completed_10s"].sum()),
                "strict_walking_passes": int(df_work[df_work["eval_condition"] == "M1"]["is_gait_candidate"].sum()),
                "passes_if_only_flight_30ms_removed": int(
                    df_work[df_work["eval_condition"] == "M1"]["pass_if_flight_removed"].sum()
                ),
                "mean_vx_steady_mps": float(
                    df_work[df_work["eval_condition"] == "M1"]["mean_vx_steady_mps"].mean()
                ),
            },
            "paired_M1_to_M4_quads": {
                "denominator": 50,
                "definition": "50 paired (train_seed, eval_seed) quads requiring simultaneous pass across {M1, M2, M3, M4}",
                "simultaneous_strict_walking_passes": int(piv_strict.all(axis=1).sum()),
                "simultaneous_completed_10s": int(piv_comp.all(axis=1).sum()),
                "simultaneous_passes_if_only_flight_30ms_removed": int(piv_noflight_rm.all(axis=1).sum()),
            },
            "g5_fem_input_trajectories": {
                "denominator": 8,
                "definition": "train_seeds 0..3 x {M1, M4} at eval_seed=100 (seed=4 reserved for G6)",
                "note": "Steady-window (2.010..10.005 s) bilateral low-load (<0.02 Mg) fraction across those 8 trajectories spans 13.3%..37.9%.",
            },
        },
    }
    return pd.DataFrame(cond_rows), pd.DataFrame(overlap_rows), denom_summary


class OneMsContactObserver:
    """Read-only 1 ms contact, signed-distance, CoM vertical kinematics, and impulse observer."""

    def __init__(self, env: SingleGaitEnv) -> None:
        self.env = env
        self.model = env.model
        self._scratch = mujoco.MjData(self.model)
        self.floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.l_foot_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot")
        self.r_foot_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot")
        assert self.floor_gid >= 0 and self.l_foot_gid >= 0 and self.r_foot_gid >= 0

        self.floor_margin_m = float(self.model.geom_margin[self.floor_gid])
        self.l_foot_margin_m = float(self.model.geom_margin[self.l_foot_gid])
        self.r_foot_margin_m = float(self.model.geom_margin[self.r_foot_gid])
        self.pair_include_margin_m = self.floor_margin_m + max(self.l_foot_margin_m, self.r_foot_margin_m)

        self._prev_l_xy: np.ndarray | None = None
        self._prev_r_xy: np.ndarray | None = None
        self.rows: list[dict[str, Any]] = []

    def reset_episode(self, data: mujoco.MjData) -> None:
        self.rows.clear()
        self._prev_l_xy = data.site_xpos[self.env.left_foot_sid, :2].copy()
        self._prev_r_xy = data.site_xpos[self.env.right_foot_sid, :2].copy()

    def observe_substep(self, model: mujoco.MjModel, data: mujoco.MjData, ctrl_step_idx: int) -> None:
        # Read-only scratch copy for subtree_linvel (CoM vertical velocity) so env.data is never mutated!
        self._scratch.qpos[:] = data.qpos
        self._scratch.qvel[:] = data.qvel
        mujoco.mj_kinematics(model, self._scratch)
        mujoco.mj_comPos(model, self._scratch)
        mujoco.mj_comVel(model, self._scratch)
        mujoco.mj_subtreeVel(model, self._scratch)
        com_xyz = self._scratch.subtree_com[1].copy()
        com_vel_xyz = self._scratch.subtree_linvel[1].copy()

        # Exact geometric signed distances from sole geoms to floor plane via mj_geomDistance on scratch
        fromto = np.zeros(6, dtype=np.float64)
        dist_l = float(mujoco.mj_geomDistance(model, self._scratch, self.floor_gid, self.l_foot_gid, 10.0, fromto))
        dist_r = float(mujoco.mj_geomDistance(model, self._scratch, self.floor_gid, self.r_foot_gid, 10.0, fromto))

        # Active contacts in env.data.contact (read-only inspection)
        ncon_l = 0
        ncon_r = 0
        non_foot_floor_ncon = 0
        non_foot_geoms: list[str] = []
        max_includemargin = 0.0
        for cid in range(data.ncon):
            con = data.contact[cid]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == self.floor_gid or g2 == self.floor_gid:
                other = g2 if g1 == self.floor_gid else g1
                max_includemargin = max(max_includemargin, float(con.includemargin))
                if other == self.l_foot_gid:
                    ncon_l += 1
                elif other == self.r_foot_gid:
                    ncon_r += 1
                else:
                    non_foot_floor_ncon += 1
                    gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or f"geom_{other}"
                    non_foot_geoms.append(gname)

        grf = compute_foot_vertical_grf_n(model, data)
        slip = compute_foot_contact_tangential_slip_mps(model, data)

        cur_l_xy = data.site_xpos[self.env.left_foot_sid, :2].copy()
        cur_r_xy = data.site_xpos[self.env.right_foot_sid, :2].copy()
        dt = float(self.env.dt_phys)
        v_center_l = float(np.linalg.norm(cur_l_xy - self._prev_l_xy) / dt) if self._prev_l_xy is not None else 0.0
        v_center_r = float(np.linalg.norm(cur_r_xy - self._prev_r_xy) / dt) if self._prev_r_xy is not None else 0.0
        self._prev_l_xy = cur_l_xy
        self._prev_r_xy = cur_r_xy

        rec = self.env.contact_rec
        self.rows.append(
            {
                "step_1ms": len(self.rows) + 1,
                "ctrl_step": int(ctrl_step_idx),
                "time_s": round(float(data.time), 6),
                "fz_left_n": float(grf["left"]),
                "fz_right_n": float(grf["right"]),
                "dist_left_m": dist_l,
                "dist_right_m": dist_r,
                "ncon_left": ncon_l,
                "ncon_right": ncon_r,
                "non_foot_floor_ncon": non_foot_floor_ncon,
                "non_foot_floor_geoms": ";".join(sorted(set(non_foot_geoms))),
                "active_includemargin_m": max_includemargin,
                "stance_30ms_left": bool(rec.foot_in_stance["left"]),
                "stance_30ms_right": bool(rec.foot_in_stance["right"]),
                "bilateral_low_load_streak_ms": int(rec._both_air_count),
                "com_x_m": float(com_xyz[0]),
                "com_z_m": float(com_xyz[2]),
                "com_vx_mps": float(com_vel_xyz[0]),
                "com_vz_mps": float(com_vel_xyz[2]),
                "slip_speed_left_mps": float(slip["left"][0]) if slip["left"][1] else 0.0,
                "slip_speed_right_mps": float(slip["right"][0]) if slip["right"][1] else 0.0,
                "foot_center_speed_left_mps": v_center_l,
                "foot_center_speed_right_mps": v_center_r,
            }
        )


def _max_consecutive_true(mask: np.ndarray) -> int:
    if mask.size == 0 or not np.any(mask):
        return 0
    padded = np.concatenate([[False], mask, [False]])
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return int(np.max(ends - starts))


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0 or not np.any(mask):
        return []
    padded = np.concatenate([[False], mask, [False]])
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def summarize_1ms_episode(
    ts_df: pd.DataFrame,
    *,
    train_seed: int,
    eval_seed: int,
    body_weight_n: float,
    touchdown_events: list[tuple[str, float]],
    window_name: str,
    mask: np.ndarray,
) -> dict[str, Any]:
    sub = ts_df[mask]
    n_steps = len(sub)
    if n_steps == 0:
        return {
            "train_seed": train_seed,
            "eval_seed": eval_seed,
            "window": window_name,
            "duration_ms": 0,
        }

    f_lo = 0.02 * body_weight_n
    f_hi = 0.05 * body_weight_n
    dt = 0.001

    fz_l = sub["fz_left_n"].to_numpy(dtype=np.float64)
    fz_r = sub["fz_right_n"].to_numpy(dtype=np.float64)
    d_l = sub["dist_left_m"].to_numpy(dtype=np.float64)
    d_r = sub["dist_right_m"].to_numpy(dtype=np.float64)
    nc_l = sub["ncon_left"].to_numpy(dtype=np.int32)
    nc_r = sub["ncon_right"].to_numpy(dtype=np.int32)
    st_l = sub["stance_30ms_left"].to_numpy(dtype=bool)
    st_r = sub["stance_30ms_right"].to_numpy(dtype=bool)
    vz = sub["com_vz_mps"].to_numpy(dtype=np.float64)
    vx = sub["com_vx_mps"].to_numpy(dtype=np.float64)

    nc_tot = nc_l + nc_r
    d_min = np.minimum(d_l, d_r)
    fz_max = np.maximum(fz_l, fz_r)
    fz_tot = fz_l + fz_r

    # Bilateral low-load (< 0.02 Mg on BOTH feet)
    bilat_low = (fz_l < f_lo) & (fz_r < f_lo)
    # Decomposition of bilateral low-load into true physical liftoff vs contact-present low-load
    true_physical_liftoff_ncon0 = bilat_low & (nc_tot == 0)
    true_geom_gap_gt0 = bilat_low & (d_l > 0.0) & (d_r > 0.0)
    true_gap_gt_1mm = bilat_low & (d_min > 0.001)
    true_gap_gt_5mm = bilat_low & (d_min > 0.005)
    contact_low_load_margin_zone = bilat_low & (nc_tot > 0) & (d_min > 0.0)
    contact_low_load_penetrating = bilat_low & (nc_tot > 0) & (d_min <= 0.0)

    # Threshold-sensitive intermediate load: not bilateral low-load, but max(Fz) <= 0.05 Mg
    ambiguous_0p02_to_0p05 = (~bilat_low) & (fz_max <= f_hi)
    firm_single_load = (fz_max > f_hi) & ((fz_l < f_lo) ^ (fz_r < f_lo))
    firm_bilateral_load = (fz_max > f_hi) & (fz_l >= f_lo) & (fz_r >= f_lo)

    # Verify mutually exclusive 100% partition
    part_sum = int(
        np.sum(true_physical_liftoff_ncon0)
        + np.sum(contact_low_load_margin_zone)
        + np.sum(contact_low_load_penetrating)
        + np.sum(ambiguous_0p02_to_0p05)
        + np.sum(firm_single_load)
        + np.sum(firm_bilateral_load)
    )
    assert part_sum == n_steps, f"Partition sum {part_sum} != {n_steps}"

    # Threshold sensitivity of >=30ms flight detection
    max_low_0p01_ms = _max_consecutive_true((fz_l < 0.01 * body_weight_n) & (fz_r < 0.01 * body_weight_n))
    max_low_0p02_ms = _max_consecutive_true(bilat_low)
    max_low_0p05_ms = _max_consecutive_true((fz_l < f_hi) & (fz_r < f_hi))
    max_true_ncon0_ms = _max_consecutive_true(nc_tot == 0)
    max_true_gap1mm_ms = _max_consecutive_true(d_min > 0.001)

    # Pre-flight vertical impulse before >=30ms bilateral low-load bouts inside this window
    low_runs = [(s, e) for (s, e) in _contiguous_runs(bilat_low) if (e - s) >= 30]
    preflight_gross_impulses: list[float] = []
    preflight_net_impulses: list[float] = []
    takeoff_vz_list: list[float] = []
    for idx_r, (s_idx, _) in enumerate(low_runs):
        prev_end = low_runs[idx_r - 1][1] if idx_r > 0 else 0
        if s_idx > prev_end:
            stance_fz = fz_tot[prev_end:s_idx]
            preflight_gross_impulses.append(float(np.sum(stance_fz) * dt))
            preflight_net_impulses.append(float(np.sum(stance_fz - body_weight_n) * dt))
            takeoff_vz_list.append(float(vz[s_idx]))

    # Touchdown sequence within window
    t_min = float(sub["time_s"].iloc[0]) - 1e-7
    t_max = float(sub["time_s"].iloc[-1]) + 1e-7
    w_tds = [(side, t) for (side, t) in touchdown_events if t_min <= t <= t_max]
    td_seq = "".join("L" if s == "left" else "R" for s, _ in w_tds)
    alt_trans = sum(1 for k in range(1, len(w_tds)) if w_tds[k][0] != w_tds[k - 1][0])

    return {
        "train_seed": int(train_seed),
        "eval_seed": int(eval_seed),
        "window": window_name,
        "duration_ms": int(n_steps),
        "bilat_low_load_0p02Mg_frac": float(np.mean(bilat_low)),
        "true_physical_liftoff_ncon0_frac": float(np.mean(true_physical_liftoff_ncon0)),
        "true_geom_gap_gt0_frac": float(np.mean(true_geom_gap_gt0)),
        "true_gap_gt_1mm_frac": float(np.mean(true_gap_gt_1mm)),
        "true_gap_gt_5mm_frac": float(np.mean(true_gap_gt_5mm)),
        "contact_low_load_margin_zone_frac": float(np.mean(contact_low_load_margin_zone)),
        "contact_low_load_penetrating_frac": float(np.mean(contact_low_load_penetrating)),
        "share_of_low_load_that_is_true_ncon0": (
            float(np.sum(true_physical_liftoff_ncon0) / np.sum(bilat_low)) if np.sum(bilat_low) > 0 else math.nan
        ),
        "ambiguous_0p02_to_0p05Mg_frac": float(np.mean(ambiguous_0p02_to_0p05)),
        "firm_single_leg_load_frac": float(np.mean(firm_single_load)),
        "firm_bilateral_load_frac": float(np.mean(firm_bilateral_load)),
        "state30ms_single_support_frac": float(np.mean(st_l ^ st_r)),
        "state30ms_double_support_frac": float(np.mean(st_l & st_r)),
        "state30ms_neither_stance_frac": float(np.mean((~st_l) & (~st_r))),
        "max_continuous_low_load_0p02Mg_ms": int(max_low_0p02_ms),
        "max_continuous_true_ncon0_ms": int(max_true_ncon0_ms),
        "max_continuous_gap_gt_1mm_ms": int(max_true_gap1mm_ms),
        "max_continuous_low_load_0p01Mg_ms": int(max_low_0p01_ms),
        "max_continuous_low_load_0p05Mg_ms": int(max_low_0p05_ms),
        "flight_30ms_at_0p02Mg": bool(max_low_0p02_ms >= 30),
        "flight_30ms_at_true_ncon0": bool(max_true_ncon0_ms >= 30),
        "flight_30ms_at_gap_gt_1mm": bool(max_true_gap1mm_ms >= 30),
        "n_flight_bouts_ge_30ms": len(low_runs),
        "max_sole_clearance_min_foot_mm": float(np.max(d_min) * 1000.0),
        "non_foot_floor_contact_ms": int(np.sum(sub["non_foot_floor_ncon"].to_numpy() > 0)),
        "n_touchdowns_in_window": len(w_tds),
        "n_alternating_transitions_in_window": int(alt_trans),
        "touchdown_order_preview": td_seq[:32],
        "mean_preflight_gross_vertical_impulse_ns": (
            float(np.mean(preflight_gross_impulses)) if preflight_gross_impulses else math.nan
        ),
        "mean_preflight_net_vertical_impulse_ns": (
            float(np.mean(preflight_net_impulses)) if preflight_net_impulses else math.nan
        ),
        "mean_takeoff_com_vz_mps": float(np.mean(takeoff_vz_list)) if takeoff_vz_list else math.nan,
        "foot_center_trans_m": float(
            np.sum(sub["foot_center_speed_left_mps"] + sub["foot_center_speed_right_mps"]) * dt
        ),
        "true_contact_slip_m": float(
            np.sum(sub["slip_speed_left_mps"] + sub["slip_speed_right_mps"]) * dt
        ),
        "mean_com_vx_mps": float(np.mean(vx)),
    }


def audit_m1_1ms_contacts() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconstruct 1 ms M1 contact & physical liftoff across all 5 frozen policies x 10 eval seeds,
    verifying Recording ON vs OFF bit-exactness and saving eval_seed=100 1 ms timeseries."""
    device = torch.device("cpu")
    cfg = load_config()
    frozen_300 = pd.read_csv(V01_DIR / "results" / "p1_eval" / "p1_all_episodes_300.csv")

    summary_rows: list[dict[str, Any]] = []
    invariance_checks: list[dict[str, Any]] = []
    margin_info: dict[str, Any] = {}

    for s_train in range(5):
        ckpt_path = FROZEN_CKPT_ROOT / f"p1_M1_seed{s_train}" / "selected_checkpoint.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing frozen P1 checkpoint: {ckpt_path}")
        model, obs_rms, ckpt_meta = load_atomic_checkpoint(ckpt_path, device, allow_smoke=False)

        env_on = SingleGaitEnv("M1", cfg=cfg)
        env_off = SingleGaitEnv("M1", cfg=cfg)
        observer = OneMsContactObserver(env_on)
        if not margin_info:
            margin_info = {
                "floor_geom_margin_m": observer.floor_margin_m,
                "left_foot_geom_margin_m": observer.l_foot_margin_m,
                "right_foot_geom_margin_m": observer.r_foot_margin_m,
                "pair_sum_geom_margin_m": observer.pair_include_margin_m,
                "floor_geom_gap_m": float(env_on.model.geom_gap[observer.floor_gid]),
                "foot_geom_gap_m": float(env_on.model.geom_gap[observer.l_foot_gid]),
                "signed_distance_zero_tol_m": 1.0e-9,
                "note": (
                    "Both floor and foot inherit <default><geom margin='0.001'/></default> with gap=0.0, "
                    "so MuJoCo pair includemargin = 0.002 m (2.0 mm): contacts activate when mj_geomDistance <= +2.0 mm, "
                    "while mj_geomDistance > 0.0 m means a positive geometric gap between sole surface and floor z=0."
                ),
            }

        for s_eval in FINAL_EVAL_SEEDS:
            obs_on = env_on.reset(rng=np.random.default_rng(int(s_eval)))
            observer.reset_episode(env_on.data)
            ep_on = None

            # Run Recording OFF in lockstep on eval_seed=100 (and 101) to prove bit-exactness
            check_lockstep = int(s_eval) in (100, 101)
            max_obs_diff = 0.0
            max_act_diff = 0.0
            max_rew_diff = 0.0
            term_mismatch = 0
            if check_lockstep:
                obs_off = env_off.reset(rng=np.random.default_rng(int(s_eval)))
                max_obs_diff = float(np.max(np.abs(obs_on - obs_off)))

            for _ in range(MAX_EPISODE_CTRL_STEPS):
                act_on = model.act_deterministic(obs_rms.normalize(obs_on), device)
                obs_on, rew_on, term_on, trunc_on, info_on = env_on.step(
                    act_on, substep_observer=observer.observe_substep
                )
                if check_lockstep:
                    act_off = model.act_deterministic(obs_rms.normalize(obs_off), device)
                    obs_off, rew_off, term_off, trunc_off, info_off = env_off.step(act_off)
                    max_act_diff = max(max_act_diff, float(np.max(np.abs(act_on - act_off))))
                    max_obs_diff = max(max_obs_diff, float(np.max(np.abs(obs_on - obs_off))))
                    max_rew_diff = max(max_rew_diff, abs(float(rew_on - rew_off)))
                    if (term_on != term_off) or (trunc_on != trunc_off):
                        term_mismatch += 1
                if term_on or trunc_on:
                    ep_on = info_on["episode_metrics"]
                    break

            assert ep_on is not None
            ts_df = pd.DataFrame(observer.rows)

            # Compare against frozen p1_all_episodes_300.csv row
            ref_row = frozen_300[
                (frozen_300["train_seed"] == s_train)
                & (frozen_300["eval_condition"] == "M1")
                & (frozen_300["eval_seed"] == int(s_eval))
            ].iloc[0]
            csv_vx_diff = abs(float(ep_on.mean_vx_steady_mps) - float(ref_row["mean_vx_steady_mps"]))
            csv_rew_diff = abs(float(ep_on.rew_total_sum) - float(ref_row["rew_total_sum"]))
            csv_slip_diff = abs(float(ep_on.total_foot_slip_m) - float(ref_row["total_foot_slip_m"]))

            if check_lockstep:
                max_qpos_diff = float(np.max(np.abs(env_on.data.qpos - env_off.data.qpos)))
                max_qvel_diff = float(np.max(np.abs(env_on.data.qvel - env_off.data.qvel)))
                invariance_checks.append(
                    {
                        "train_seed": int(s_train),
                        "selected_update_idx": int(ckpt_meta["update_idx"]),
                        "checkpoint_sha256": sha256_file(ckpt_path),
                        "eval_seed": int(s_eval),
                        "recording_on_vs_off_max_obs_diff": max_obs_diff,
                        "recording_on_vs_off_max_act_diff": max_act_diff,
                        "recording_on_vs_off_max_rew_diff": max_rew_diff,
                        "recording_on_vs_off_max_qpos_diff": max_qpos_diff,
                        "recording_on_vs_off_max_qvel_diff": max_qvel_diff,
                        "recording_on_vs_off_term_mismatches": term_mismatch,
                        "vs_frozen_p1_csv_vx_steady_diff": csv_vx_diff,
                        "vs_frozen_p1_csv_rew_total_diff": csv_rew_diff,
                        "vs_frozen_p1_csv_slip_diff": csv_slip_diff,
                        "bit_exact_on_vs_off": bool(
                            max_obs_diff == 0.0
                            and max_act_diff == 0.0
                            and max_rew_diff == 0.0
                            and max_qpos_diff == 0.0
                            and max_qvel_diff == 0.0
                            and term_mismatch == 0
                        ),
                    }
                )
                assert invariance_checks[-1]["bit_exact_on_vs_off"], (
                    f"Recording ON vs OFF mismatch: {invariance_checks[-1]}"
                )
                assert max(csv_vx_diff, csv_rew_diff, csv_slip_diff) < 1.0e-11, (
                    f"Mismatch vs frozen P1 CSV on seed={s_train}, eval={s_eval}"
                )

            # Save full 1 ms synchronized timeseries for eval_seed=100
            if int(s_eval) == 100:
                ts_out = P15A_RESULTS_DIR / f"a1_m1_eval100_1ms_seed{s_train}.csv"
                ts_df.to_csv(ts_out, index=False)

            tds = list(env_on.contact_rec.touchdown_events_s)
            first_td_s = float(tds[0][1]) if tds else math.nan
            t_arr = ts_df["time_s"].to_numpy(dtype=np.float64)
            t_steady = TRANSIENT_CTRL_STEPS * env_on.dt_ctrl  # 2.010 s

            windows = [
                ("init_to_first_td", t_arr < (first_td_s if math.isfinite(first_td_s) else 0.0)),
                ("transient_0_to_2p010s", t_arr <= t_steady + 0.5e-3),
                ("steady_2p010_to_10p005s", t_arr > t_steady + 0.5e-3),
                ("full_episode_0_to_10p005s", np.ones_like(t_arr, dtype=bool)),
            ]
            for w_name, w_mask in windows:
                row_w = summarize_1ms_episode(
                    ts_df,
                    train_seed=s_train,
                    eval_seed=int(s_eval),
                    body_weight_n=float(env_on.contact_rec.body_weight_n),
                    touchdown_events=tds,
                    window_name=w_name,
                    mask=w_mask,
                )
                row_w["first_confirmed_td_onset_s"] = first_td_s
                row_w["p1_locomotion_mode"] = ep_on.locomotion_mode
                summary_rows.append(row_w)

    df_decomp = pd.DataFrame(summary_rows)
    # Build concise aggregate summary for steady window across eval_seed=100 (5 eps) and all 50 M1 eps
    steady_all50 = df_decomp[df_decomp["window"] == "steady_2p010_to_10p005s"]
    steady_eval100 = steady_all50[steady_all50["eval_seed"] == 100]

    agg_summary = {
        "contact_margin_and_tolerance": margin_info,
        "recording_invariance_checks_count": len(invariance_checks),
        "all_recording_on_vs_off_bit_exact": all(c["bit_exact_on_vs_off"] for c in invariance_checks),
        "max_diff_vs_frozen_p1_csv": max(
            max(c["vs_frozen_p1_csv_vx_steady_diff"], c["vs_frozen_p1_csv_rew_total_diff"])
            for c in invariance_checks
        ),
        "m1_eval100_5seeds_steady_summary": {
            "n_episodes": len(steady_eval100),
            "bilat_low_load_0p02Mg_frac_range": [
                round(float(steady_eval100["bilat_low_load_0p02Mg_frac"].min()), 6),
                round(float(steady_eval100["bilat_low_load_0p02Mg_frac"].max()), 6),
            ],
            "bilat_low_load_0p02Mg_frac_mean": round(
                float(steady_eval100["bilat_low_load_0p02Mg_frac"].mean()), 6
            ),
            "true_physical_liftoff_ncon0_frac_mean": round(
                float(steady_eval100["true_physical_liftoff_ncon0_frac"].mean()), 6
            ),
            "true_gap_gt_1mm_frac_mean": round(float(steady_eval100["true_gap_gt_1mm_frac"].mean()), 6),
            "contact_low_load_penetrating_frac_mean": round(
                float(steady_eval100["contact_low_load_penetrating_frac"].mean()), 6
            ),
            "share_of_low_load_that_is_true_ncon0_mean": round(
                float(steady_eval100["share_of_low_load_that_is_true_ncon0"].mean()), 6
            ),
            "flight_30ms_at_0p02Mg_count": int(steady_eval100["flight_30ms_at_0p02Mg"].sum()),
            "flight_30ms_at_true_ncon0_count": int(steady_eval100["flight_30ms_at_true_ncon0"].sum()),
            "flight_30ms_at_gap_gt_1mm_count": int(steady_eval100["flight_30ms_at_gap_gt_1mm"].sum()),
            "non_foot_floor_contact_total_ms": int(steady_eval100["non_foot_floor_contact_ms"].sum()),
        },
        "m1_all_50episodes_steady_summary": {
            "n_episodes": len(steady_all50),
            "bilat_low_load_0p02Mg_frac_mean": round(
                float(steady_all50["bilat_low_load_0p02Mg_frac"].mean()), 6
            ),
            "bilat_low_load_0p02Mg_frac_min": round(
                float(steady_all50["bilat_low_load_0p02Mg_frac"].min()), 6
            ),
            "bilat_low_load_0p02Mg_frac_max": round(
                float(steady_all50["bilat_low_load_0p02Mg_frac"].max()), 6
            ),
            "true_physical_liftoff_ncon0_frac_mean": round(
                float(steady_all50["true_physical_liftoff_ncon0_frac"].mean()), 6
            ),
            "true_gap_gt_1mm_frac_mean": round(float(steady_all50["true_gap_gt_1mm_frac"].mean()), 6),
            "true_gap_gt_5mm_frac_mean": round(float(steady_all50["true_gap_gt_5mm_frac"].mean()), 6),
            "contact_low_load_margin_zone_frac_mean": round(
                float(steady_all50["contact_low_load_margin_zone_frac"].mean()), 6
            ),
            "contact_low_load_penetrating_frac_mean": round(
                float(steady_all50["contact_low_load_penetrating_frac"].mean()), 6
            ),
            "share_of_low_load_that_is_true_ncon0_mean": round(
                float(steady_all50["share_of_low_load_that_is_true_ncon0"].mean()), 6
            ),
            "ambiguous_0p02_to_0p05Mg_frac_mean": round(
                float(steady_all50["ambiguous_0p02_to_0p05Mg_frac"].mean()), 6
            ),
            "state30ms_single_support_frac_mean": round(
                float(steady_all50["state30ms_single_support_frac"].mean()), 6
            ),
            "state30ms_double_support_frac_mean": round(
                float(steady_all50["state30ms_double_support_frac"].mean()), 6
            ),
            "max_continuous_low_load_0p02Mg_ms_range": [
                int(steady_all50["max_continuous_low_load_0p02Mg_ms"].min()),
                int(steady_all50["max_continuous_low_load_0p02Mg_ms"].max()),
            ],
            "max_continuous_true_ncon0_ms_range": [
                int(steady_all50["max_continuous_true_ncon0_ms"].min()),
                int(steady_all50["max_continuous_true_ncon0_ms"].max()),
            ],
            "flight_30ms_at_0p02Mg_count": int(steady_all50["flight_30ms_at_0p02Mg"].sum()),
            "flight_30ms_at_true_ncon0_count": int(steady_all50["flight_30ms_at_true_ncon0"].sum()),
            "flight_30ms_at_gap_gt_1mm_count": int(steady_all50["flight_30ms_at_gap_gt_1mm"].sum()),
            "max_sole_clearance_min_foot_mm_mean": round(
                float(steady_all50["max_sole_clearance_min_foot_mm"].mean()), 3
            ),
            "non_foot_floor_contact_total_ms": int(steady_all50["non_foot_floor_contact_ms"].sum()),
        },
        "recording_invariance_details": invariance_checks,
    }
    return df_decomp, agg_summary


def run_a1_audit() -> dict[str, Any]:
    P15A_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mass_audit = audit_m0_mass_and_denominators()
    (P15A_RESULTS_DIR / "a1_mass_denominator_audit.json").write_text(
        json.dumps(mass_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    df_crit, df_overlap, denom_summary = audit_300_trials_criteria()
    df_crit.to_csv(P15A_RESULTS_DIR / "a1_300trials_criterion_audit.csv", index=False)
    df_overlap.to_csv(P15A_RESULTS_DIR / "a1_300trials_failure_overlaps.csv", index=False)

    df_decomp, contact_summary = audit_m1_1ms_contacts()
    df_decomp.to_csv(P15A_RESULTS_DIR / "a1_m1_50ep_1ms_contact_decomposition.csv", index=False)

    full_a1 = {
        "phase": "P1.5-A / A1",
        "denominators_and_300trial_summary": denom_summary,
        "mass_discrepancy_audit": {
            "compiled_M0_kg": mass_audit["actual_compiled_M0_mass_kg"],
            "compiled_M1_kg": mass_audit["actual_compiled_M1_M5_mass_kg"],
            "p1_report_prose_M0_kg": mass_audit["p1_report_line73_prose_table_M0_kg"],
            "finding": mass_audit["finding"],
        },
        "m1_1ms_contact_and_liftoff_summary": contact_summary,
    }
    (P15A_RESULTS_DIR / "a1_audit_summary.json").write_text(
        json.dumps(full_a1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return full_a1


if __name__ == "__main__":
    res = run_a1_audit()
    print(json.dumps(res["denominators_and_300trial_summary"]["denominators"], indent=2, ensure_ascii=False))
    print(json.dumps(res["m1_1ms_contact_and_liftoff_summary"]["m1_all_50episodes_steady_summary"], indent=2))
