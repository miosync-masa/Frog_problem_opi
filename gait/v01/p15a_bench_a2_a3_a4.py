"""P1.5-A Phase A2, A3, and A4 Benchmarks:
  - A2: 4-foot-variant specification table, mass/CoM/inertia/<inertial> audit, neutral FK parity,
        spherical-foot rotational symmetry (concentric S-A vs eccentric probe vs flat B1), and whole-body ankle actuation bench.
  - A3: Frozen M1 50-episode offline R0/R1 term decomposition and analytical single-candidate lambda_B derivation.
  - A4: Grounding & dynamic stability (2,000 phys unactuated; 750 phys vs 750 ctrl fixed-RNG random drive),
        and 8-condition ({B0, B1-L, S-A, B1} x {R0, R1}) end-to-end wiring + 1-update temporary PPO verification.

Writes all outputs exclusively under `gait/v01/results/p15a/`. Never modifies frozen P0/P0.5/P1 artifacts.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pandas as pd
import torch

from body_variants import MODELS
from foot_variants import (
    ANKLE_ACTUATOR_NAMES,
    B0_SINGLE_FOOT_INERTIA_KGM2,
    B0_SINGLE_FOOT_MASS_KG,
    B0_SPHERE_RADIUS_M,
    FLAT_SOLE_BOX_HALF_SIZE_M,
    FLAT_SOLE_BOX_POS_LOCAL_M,
    FOOT_VARIANT_IDS,
    PRE_EXPERIMENT_FOOT_SPECS,
    REWARD_IDS,
    apply_foot_variant,
    check_foot_variant_xml,
)
from gait_env import (
    ACTION_SCALE,
    MAX_EPISODE_CTRL_STEPS,
    SingleGaitEnv,
    verify_parallel_bit_exactness,
)
from generate_models import V01_DIR, load_config
from observables import (
    compute_foot_contact_tangential_slip_mps,
    compute_foot_vertical_grf_n,
    compute_torso_tilt_rad,
    compute_whole_body_com_and_locked_inertia,
)
from ppo_train import (
    FINAL_EVAL_SEEDS,
    ActorCritic,
    RunningMeanStd,
    load_atomic_checkpoint,
    resolve_eval_body_context,
    run_ppo,
    save_atomic_checkpoint,
)
from verify_p05 import _audit_bilateral_symmetry

P15A_RESULTS_DIR: Path = V01_DIR / "results" / "p15a"
FROZEN_CKPT_ROOT: Path = Path("/home/antigravity/miosync-masa/Frog_problem_opi/gait/v01/results")
RANDOM_BENCH_SEED: int = 202615


def run_a2_specs_mass_inertia_and_fk_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export pre-experiment foot specification table and mass/CoM/inertia/FK/symmetry audit."""
    spec_rows: list[dict[str, Any]] = []
    for fid in FOOT_VARIANT_IDS:
        sp = PRE_EXPERIMENT_FOOT_SPECS[fid]
        drv = sp["ankle_drive"]
        spec_rows.append(
            {
                "foot_variant_id": fid,
                "sole_shape": sp["sole_shape"],
                "ankle_mode": sp["ankle_mode"],
                "added_ankle_dofs": sp["added_ankle_dofs_total"],
                "obs_dim": sp["obs_dim"],
                "act_dim": sp["act_dim"],
                "foot_length_m": sp["foot_length_m"],
                "foot_width_m": sp["foot_width_m"],
                "foot_thickness_m": sp["foot_thickness_m"],
                "heel_overhang_m": sp["heel_overhang_m"],
                "forefoot_overhang_m": sp["forefoot_overhang_m"],
                "sole_bottom_local_z_m": sp["sole_bottom_local_z_m"],
                "ankle_axis_local_pos_m": (
                    "none" if sp["ankle_axis_local_pos_m"] is None else str(sp["ankle_axis_local_pos_m"])
                ),
                "pitch_range_deg": "locked_0" if drv is None else f"{drv['pitch_range_deg']}",
                "roll_range_deg": "locked_0" if drv is None else f"{drv['roll_range_deg']}",
                "pitch_stiff_damp_arm": (
                    "locked"
                    if drv is None
                    else f"k={drv['pitch_stiffness_nm_per_rad']},c={drv['pitch_damping_nms_per_rad']},arm={drv['pitch_armature_kgm2']}"
                ),
                "roll_stiff_damp_arm": (
                    "locked"
                    if drv is None
                    else f"k={drv['roll_stiffness_nm_per_rad']},c={drv['roll_damping_nms_per_rad']},arm={drv['roll_armature_kgm2']}"
                ),
                "pitch_max_torque_nm": 0.0 if drv is None else drv["pitch_max_torque_nm"],
                "roll_max_torque_nm": 0.0 if drv is None else drv["roll_max_torque_nm"],
                "single_foot_mass_kg": sp["single_foot_mass_kg"],
                "single_foot_com_local_m": str(sp["single_foot_com_local_m"]),
                "contact_condim": sp["contact_condim_pair"],
                "contact_friction": str(sp["contact_friction_pair"]),
                "contact_includemargin_m": sp["contact_includemargin_pair_m"],
                "solver": sp["contact_solver"],
                "initial_pose_policy": sp["initial_pose_policy"],
                "provenance": sp["provenance"],
            }
        )
    df_specs = pd.DataFrame(spec_rows)

    m1_raw = (MODELS / "M1.xml").read_text(encoding="utf-8")
    b0_m = mujoco.MjModel.from_xml_string(m1_raw)
    b0_d = mujoco.MjData(b0_m)
    mujoco.mj_resetData(b0_m, b0_d)
    mujoco.mj_forward(b0_m, b0_d)
    ref_mass, ref_com, ref_itot = compute_whole_body_com_and_locked_inertia(b0_m, b0_d)

    # Also build B1-L reference for neutral FK pair check (B1-L vs B1)
    b1l_m = mujoco.MjModel.from_xml_string(apply_foot_variant(m1_raw, "B1-L"))
    b1l_d = mujoco.MjData(b1l_m)
    mujoco.mj_resetData(b1l_m, b1l_d)
    mujoco.mj_forward(b1l_m, b1l_d)

    audit_cases = [
        ("B0", apply_foot_variant(m1_raw, "B0"), True),
        ("B1-L", apply_foot_variant(m1_raw, "B1-L"), True),
        ("S-A", apply_foot_variant(m1_raw, "S-A"), True),
        ("B1", apply_foot_variant(m1_raw, "B1"), True),
        ("B1-L_uncontrolled_auto_inertia", apply_foot_variant(m1_raw, "B1-L", include_explicit_inertial=False), False),
    ]

    audit_rows: list[dict[str, Any]] = []
    for label, xml_s, is_controlled in audit_cases:
        m = mujoco.MjModel.from_xml_string(xml_s)
        d = mujoco.MjData(m)
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        tot_m, com, itot = compute_whole_body_com_and_locked_inertia(m, d, ref_com=ref_com)

        rf_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_foot")
        foot_m = float(m.body_mass[rf_bid])
        foot_ipos = m.body_ipos[rf_bid].copy()
        foot_iner = m.body_inertia[rf_bid].copy()

        fk_ref_d = b0_d if label in ("B0", "S-A") else b1l_d
        fk_xpos_diff = float(np.max(np.abs(d.xpos - fk_ref_d.xpos)))
        fk_xmat_diff = float(np.max(np.abs(d.xmat - fk_ref_d.xmat)))
        fk_geom_diff = float(np.max(np.abs(d.geom_xpos - fk_ref_d.geom_xpos)))

        sym_diffs = _audit_bilateral_symmetry(m)
        base_fid = "B1-L" if label.startswith("B1-L") else label
        chk = check_foot_variant_xml(xml_s, condition_id="M1", foot_variant_id=base_fid)

        audit_rows.append(
            {
                "case_id": label,
                "explicit_inertial_control": is_controlled,
                "xml_sha256": chk["xml_sha256"],
                "nq": int(m.nq),
                "nv": int(m.nv),
                "nu": int(m.nu),
                "total_mass_kg": tot_m,
                "mass_diff_vs_B0_kg": tot_m - ref_mass,
                "whole_com_diff_norm_vs_B0_m": float(np.linalg.norm(com - ref_com)),
                "whole_locked_inertia_max_diff_vs_B0_kgm2": float(np.max(np.abs(itot - ref_itot))),
                "single_foot_mass_kg": foot_m,
                "single_foot_mass_diff_vs_B0_kg": foot_m - B0_SINGLE_FOOT_MASS_KG,
                "single_foot_local_com_shift_vs_B0_mm": float(
                    np.linalg.norm(foot_ipos - np.array([0.0, 0.0, 0.1])) * 1000.0
                ),
                "single_foot_inertia_max_diff_vs_B0_kgm2": float(
                    np.max(np.abs(foot_iner - np.full(3, B0_SINGLE_FOOT_INERTIA_KGM2)))
                ),
                "neutral_fk_max_body_pos_diff_m": fk_xpos_diff,
                "neutral_fk_max_body_rot_diff": fk_xmat_diff,
                "neutral_fk_max_geom_pos_diff_m": fk_geom_diff,
                "bilateral_asymmetry_count": len(sym_diffs),
                "grounded_reset_root_z_m": chk["poses"]["p1_grounded_reset"]["root_z_m"],
                "grounded_reset_min_sole_dist_mm": min(
                    chk["poses"]["p1_grounded_reset"]["foot_floor_dist_m"].values()
                )
                * 1000.0,
                "grounded_reset_min_body_clearance_mm": chk["poses"]["p1_grounded_reset"]["min_checked_dist_m"]
                * 1000.0,
                "grounded_reset_max_left_grf_n": chk["poses"]["p1_grounded_reset"]["max_foot_floor_force_n"][
                    "left_foot"
                ],
                "grounded_reset_max_right_grf_n": chk["poses"]["p1_grounded_reset"]["max_foot_floor_force_n"][
                    "right_foot"
                ],
            }
        )

    return df_specs, pd.DataFrame(audit_rows)


def _build_isolated_loaded_foot_xml(
    *,
    sole_shape: str,
    pivot_local_z_m: float = 0.100,
    total_load_mass_kg: float = 22.05801524606494,  # exact 0.5 * M1 mass (216.389 N vertical load)
) -> str:
    """Build an isolated upright-shin single-foot test rig (shin allowed to translate in X,Y,Z; rotation locked)
    with identical floor contact, ankle impedance, and motor specs to M1."""
    shin_mass = total_load_mass_kg - B0_SINGLE_FOOT_MASS_KG
    if sole_shape == "sphere":
        geom_xml = f'<geom name="right_foot" type="sphere" size="{B0_SPHERE_RADIUS_M}" pos="0 0 0.1"/>'
    else:
        hx, hy, hz = FLAT_SOLE_BOX_HALF_SIZE_M
        px, py, pz = FLAT_SOLE_BOX_POS_LOCAL_M
        geom_xml = f'<geom name="right_foot" type="box" size="{hx} {hy} {hz}" pos="{px} {py} {pz}"/>'

    return f"""
    <mujoco model="isolated_foot_bench_{sole_shape}">
      <compiler angle="degree" inertiafromgeom="auto"/>
      <default>
        <joint armature="1" damping="1" limited="true"/>
        <geom conaffinity="1" condim="1" contype="1" margin="0.001"/>
        <motor ctrllimited="true" ctrlrange="-0.4 0.4"/>
      </default>
      <option integrator="RK4" iterations="50" solver="PGS" timestep="0.001"/>
      <worldbody>
        <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.125" condim="3" friction="1 0.1 0.1"/>
        <body name="shin_carriage" pos="0 0 0.425">
          <inertial pos="0 0 0" mass="{shin_mass:.16g}" diaginertia="0.05 0.05 0.05"/>
          <joint name="shin_tx" type="slide" axis="1 0 0" limited="false" damping="0" armature="0"/>
          <joint name="shin_ty" type="slide" axis="0 1 0" limited="false" damping="0" armature="0"/>
          <joint name="shin_tz" type="slide" axis="0 0 1" limited="false" damping="0" armature="0"/>
          <body name="right_foot" pos="0 0 -0.45">
            <inertial pos="0 0 0.1" mass="{B0_SINGLE_FOOT_MASS_KG:.16g}"
                      diaginertia="{B0_SINGLE_FOOT_INERTIA_KGM2:.16g} {B0_SINGLE_FOOT_INERTIA_KGM2:.16g} {B0_SINGLE_FOOT_INERTIA_KGM2:.16g}"/>
            <joint name="right_ankle_y" type="hinge" pos="0 0 {pivot_local_z_m}" axis="0 1 0"
                   range="-25 45" stiffness="5" damping="2" armature="0.004"/>
            <joint name="right_ankle_x" type="hinge" pos="0 0 {pivot_local_z_m}" axis="1 0 0"
                   range="-20 20" stiffness="5" damping="1.5" armature="0.004"/>
            {geom_xml}
            <site name="right_foot_center" pos="0 0 0.1" size="0.005"/>
            <site name="ankle_pivot_site" pos="0 0 {pivot_local_z_m}" size="0.005"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="right_ankle_y" joint="right_ankle_y" gear="150"/>
        <motor name="right_ankle_x" joint="right_ankle_x" gear="50"/>
      </actuator>
    </mujoco>
    """


def _extract_foot_floor_wrench_and_cop(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    foot_body_name: str,
    ankle_world_pos: np.ndarray,
) -> dict[str, float]:
    """Aggregate 3D GRF, normal-force-weighted CoP, and normal vs tangential GRF moments about ankle_world_pos."""
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    fbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, foot_body_name)
    wrench = np.zeros(6, dtype=np.float64)

    f_tot = np.zeros(3, dtype=np.float64)
    m_norm_about_ankle = np.zeros(3, dtype=np.float64)
    m_tang_about_ankle = np.zeros(3, dtype=np.float64)
    cop_num_xy = np.zeros(2, dtype=np.float64)
    fz_sum = 0.0
    n_pts = 0

    for cid in range(int(data.ncon)):
        con = data.contact[cid]
        g1, g2 = int(con.geom1), int(con.geom2)
        if g1 == floor_gid:
            other, sign_on_foot = g2, 1.0
        elif g2 == floor_gid:
            other, sign_on_foot = g1, -1.0
        else:
            continue
        if int(model.geom_bodyid[other]) != fbid:
            continue

        n_pts += 1
        mujoco.mj_contactForce(model, data, cid, wrench)
        c_frame = con.frame.reshape(3, 3)
        f_world = sign_on_foot * (c_frame.T @ wrench[:3])
        f_tot += f_world

        fn_vec = np.array([0.0, 0.0, max(0.0, float(f_world[2]))], dtype=np.float64)
        ft_vec = np.array([float(f_world[0]), float(f_world[1]), 0.0], dtype=np.float64)
        r_arm = con.pos - ankle_world_pos
        m_norm_about_ankle += np.cross(r_arm, fn_vec)
        m_tang_about_ankle += np.cross(r_arm, ft_vec)

        if fn_vec[2] > 0.0:
            cop_num_xy += fn_vec[2] * con.pos[:2]
            fz_sum += fn_vec[2]

    if fz_sum > 1.0e-6:
        cop_xy = cop_num_xy / fz_sum
        cop_dx = float(cop_xy[0] - ankle_world_pos[0])
        cop_dy = float(cop_xy[1] - ankle_world_pos[1])
    else:
        cop_dx, cop_dy = math.nan, math.nan

    return {
        "n_contacts": float(n_pts),
        "fx_n": float(f_tot[0]),
        "fy_n": float(f_tot[1]),
        "fz_n": float(f_tot[2]),
        "cop_rel_ankle_x_m": cop_dx,
        "cop_rel_ankle_y_m": cop_dy,
        "m_normal_lever_x_nm": float(m_norm_about_ankle[0]),
        "m_normal_lever_y_nm": float(m_norm_about_ankle[1]),
        "m_tang_shear_x_nm": float(m_tang_about_ankle[0]),
        "m_tang_shear_y_nm": float(m_tang_about_ankle[1]),
    }


def run_a2_spherical_symmetry_and_actuation_bench() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run isolated loaded-foot symmetry bench (S-A concentric vs S-A eccentric vs B1 flat) + full M1 4-axis bench."""
    configs = [
        ("S-A", "sphere", 0.100, 0.0),
        ("S-A_ecc25mm_probe", "sphere", 0.125, 25.0),
        ("B1", "flat_box", 0.100, 0.0),
    ]
    iso_rows: list[dict[str, Any]] = []
    ts_rows: list[dict[str, Any]] = []

    for model_label, shape, piv_z, ecc_mm in configs:
        xml_iso = _build_isolated_loaded_foot_xml(sole_shape=shape, pivot_local_z_m=piv_z)
        m = mujoco.MjModel.from_xml_string(xml_iso)
        d = mujoco.MjData(m)
        piv_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ankle_pivot_site")
        ctr_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_foot_center")
        shin_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "shin_carriage")

        for axis_idx, axis_name in ((0, "pitch_ankle_y"), (1, "roll_ankle_x")):
            jname = "right_ankle_y" if axis_idx == 0 else "right_ankle_x"
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            qadr = int(m.jnt_qposadr[jid])
            dadr = int(m.jnt_dofadr[jid])
            j_lo, j_hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])

            for cmd_norm in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0):
                mujoco.mj_resetData(m, d)
                # Settle vertically for 80 ms under zero torque first
                for _ in range(80):
                    mujoco.mj_step(m, d)
                shin_pos0 = d.xpos[shin_bid].copy()
                prev_ctr_xy = d.site_xpos[ctr_sid, :2].copy()

                d.ctrl[:] = 0.0
                d.ctrl[axis_idx] = ACTION_SCALE * cmd_norm

                work_j = 0.0
                slip_m = 0.0
                ctr_trans_m = 0.0
                max_cop_shift_mm = 0.0
                max_m_norm_nm = 0.0
                max_m_tang_nm = 0.0
                max_f_horiz_n = 0.0
                max_shin_dz_mm = 0.0
                min_shin_dz_mm = 0.0
                peak_tau_nm = 0.0
                rec_ts = (model_label in ("S-A", "B1")) and (axis_idx == 0) and (cmd_norm in (-0.5, 0.5, 1.0))

                for step_k in range(1, 251):
                    mujoco.mj_step(m, d)
                    mujoco.mj_kinematics(m, d)
                    mujoco.mj_comPos(m, d)

                    ank_pos = d.site_xpos[piv_sid].copy()
                    w_info = _extract_foot_floor_wrench_and_cop(
                        m, d, foot_body_name="right_foot", ankle_world_pos=ank_pos
                    )
                    sl_v, sl_ok = compute_foot_contact_tangential_slip_mps(m, d)["right"]
                    if sl_ok:
                        slip_m += sl_v * 0.001

                    cur_ctr_xy = d.site_xpos[ctr_sid, :2].copy()
                    ctr_trans_m += float(np.linalg.norm(cur_ctr_xy - prev_ctr_xy))
                    prev_ctr_xy = cur_ctr_xy

                    tau = float(d.qfrc_actuator[dadr])
                    qd = float(d.qvel[dadr])
                    work_j += tau * qd * 0.001
                    peak_tau_nm = max(peak_tau_nm, abs(tau))

                    cop_ax = w_info["cop_rel_ankle_x_m"] if axis_idx == 0 else w_info["cop_rel_ankle_y_m"]
                    if math.isfinite(cop_ax) and abs(cop_ax) * 1000.0 > abs(max_cop_shift_mm):
                        max_cop_shift_mm = cop_ax * 1000.0

                    mn_ax = w_info["m_normal_lever_y_nm"] if axis_idx == 0 else w_info["m_normal_lever_x_nm"]
                    mt_ax = w_info["m_tang_shear_y_nm"] if axis_idx == 0 else w_info["m_tang_shear_x_nm"]
                    if abs(mn_ax) > abs(max_m_norm_nm):
                        max_m_norm_nm = mn_ax
                    if abs(mt_ax) > abs(max_m_tang_nm):
                        max_m_tang_nm = mt_ax

                    fh = w_info["fx_n"] if axis_idx == 0 else w_info["fy_n"]
                    if abs(fh) > abs(max_f_horiz_n):
                        max_f_horiz_n = fh

                    dz_mm = float((d.xpos[shin_bid, 2] - shin_pos0[2]) * 1000.0)
                    max_shin_dz_mm = max(max_shin_dz_mm, dz_mm)
                    min_shin_dz_mm = min(min_shin_dz_mm, dz_mm)

                    if rec_ts:
                        ts_rows.append(
                            {
                                "variant": model_label,
                                "cmd_norm": cmd_norm,
                                "time_ms": step_k,
                                "q_deg": math.degrees(float(d.qpos[qadr])),
                                "cop_rel_ankle_x_mm": (
                                    w_info["cop_rel_ankle_x_m"] * 1000.0
                                    if math.isfinite(w_info["cop_rel_ankle_x_m"])
                                    else math.nan
                                ),
                                "fx_n": w_info["fx_n"],
                                "fz_n": w_info["fz_n"],
                                "m_normal_lever_y_nm": w_info["m_normal_lever_y_nm"],
                                "m_tang_shear_y_nm": w_info["m_tang_shear_y_nm"],
                                "shin_dx_mm": float((d.xpos[shin_bid, 0] - shin_pos0[0]) * 1000.0),
                                "shin_dz_mm": dz_mm,
                                "slip_cum_mm": slip_m * 1000.0,
                            }
                        )

                q_end = float(d.qpos[qadr])
                hit_rom = (q_end <= j_lo + math.radians(0.5)) or (q_end >= j_hi - math.radians(0.5))
                shin_disp = d.xpos[shin_bid] - shin_pos0
                iso_rows.append(
                    {
                        "variant": model_label,
                        "sole_shape": shape,
                        "axis_to_sphere_center_offset_mm": ecc_mm if shape == "sphere" else math.nan,
                        "axis": axis_name,
                        "cmd_norm": cmd_norm,
                        "peak_motor_torque_nm": round(peak_tau_nm, 4),
                        "end_angle_deg": round(math.degrees(q_end), 3),
                        "rom_limit_reached": bool(hit_rom),
                        "peak_signed_cop_shift_mm": round(max_cop_shift_mm, 4),
                        "peak_normal_lever_moment_nm": round(max_m_norm_nm, 4),
                        "peak_tangential_shear_moment_nm": round(max_m_tang_nm, 4),
                        "peak_signed_horizontal_traction_n": round(max_f_horiz_n, 4),
                        "shin_horiz_travel_mm": round(
                            float(shin_disp[0 if axis_idx == 0 else 1] * 1000.0), 3
                        ),
                        "max_shin_vertical_lift_mm": round(max_shin_dz_mm, 4),
                        "min_shin_vertical_drop_mm": round(min_shin_dz_mm, 4),
                        "foot_center_trans_mm": round(ctr_trans_m * 1000.0, 3),
                        "true_contact_slip_mm": round(slip_m * 1000.0, 3),
                        "net_ankle_work_j": round(work_j, 5),
                    }
                )

    # Whole-body M1 articulated single-axis & bilateral sweep across S-A and B1 (300 ms = 20 ctrl steps)
    wb_rows: list[dict[str, Any]] = []
    for fid in ("S-A", "B1"):
        env = SingleGaitEnv("M1", foot_variant_id=fid, reward_id="R0")
        for idx_a, aname in enumerate(ANKLE_ACTUATOR_NAMES):
            act_slot = 17 + idx_a
            side = "right" if aname.startswith("right_") else "left"
            jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, aname)
            qadr = int(env.model.jnt_qposadr[jid])
            j_lo, j_hi = float(env.model.jnt_range[jid, 0]), float(env.model.jnt_range[jid, 1])

            for cmd_norm in (-1.0, -0.5, 0.5, 1.0):
                env.reset(perturbation=(np.zeros(21), np.zeros(27)))
                com0 = env.data.subtree_com[1].copy()
                act_vec = np.zeros(21, dtype=np.float64)
                act_vec[act_slot] = cmd_norm

                max_fz_side = 0.0
                max_tau = 0.0
                for _ in range(20):
                    _, _, term, _, inf = env.step(act_vec)
                    fz_now = compute_foot_vertical_grf_n(env.model, env.data)[side]
                    max_fz_side = max(max_fz_side, fz_now)
                    max_tau = max(max_tau, inf["tau_ankle4_rms_nm"] * 2.0)  # single driven axis of 4
                    if term:
                        break

                q_end = float(env.data.qpos[qadr])
                hit_rom = (q_end <= j_lo + math.radians(0.5)) or (q_end >= j_hi - math.radians(0.5))
                d_com = (env.data.subtree_com[1] - com0) * 1000.0
                wb_rows.append(
                    {
                        "foot_variant_id": fid,
                        "driven_actuator": aname,
                        "cmd_norm": cmd_norm,
                        "torque_saturated": abs(cmd_norm) >= 1.0,
                        "peak_driven_axis_torque_nm": round(max_tau, 3),
                        "end_joint_angle_deg": round(math.degrees(q_end), 3),
                        "rom_limit_reached": bool(hit_rom),
                        "peak_driven_foot_fz_n": round(max_fz_side, 2),
                        "foot_center_trans_mm": round(env._all_contact_center_trans_m[side] * 1000.0, 3),
                        "true_contact_slip_mm": round(env._all_contact_slip_m[side] * 1000.0, 3),
                        "ankle_pos_work_j": round(env._ankle_pos_mech_work_j, 4),
                        "com_dx_mm": round(float(d_com[0]), 3),
                        "com_dy_mm": round(float(d_com[1]), 3),
                        "com_dz_mm": round(float(d_com[2]), 3),
                        "warnings": int(np.sum(env.data.warning.number)),
                    }
                )

    return pd.DataFrame(iso_rows), pd.DataFrame(ts_rows), pd.DataFrame(wb_rows)


def run_a3_offline_reward_audit_and_lambda_proposal() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate frozen M1 policies (50 episodes) offline under R0 and R1 reference lambdas; derive single lambda_B."""
    device = torch.device("cpu")
    cfg = load_config()
    ep_rows: list[dict[str, Any]] = []

    for s_train in range(5):
        ckpt_path = FROZEN_CKPT_ROOT / f"p1_M1_seed{s_train}" / "selected_checkpoint.pt"
        model, obs_rms, _ = load_atomic_checkpoint(ckpt_path, device, allow_smoke=False)
        env = SingleGaitEnv("M1", cfg=cfg, foot_variant_id="B0", reward_id="R1", flight_penalty_lambda=1.0)

        for s_eval in FINAL_EVAL_SEEDS:
            obs = env.reset(rng=np.random.default_rng(int(s_eval)))
            ep_m = None
            for _ in range(MAX_EPISODE_CTRL_STEPS):
                act = model.act_deterministic(obs_rms.normalize(obs), device)
                obs, _, term, trunc, info = env.step(act)
                if term or trunc:
                    ep_m = info["episode_metrics"]
                    break
            assert ep_m is not None
            n_c = max(1, ep_m.ctrl_steps)
            r0_sum = ep_m.rew_vel_sum + ep_m.rew_alive_sum - ep_m.cost_ctrl_sum - ep_m.cost_rate_sum
            phi_sum = ep_m.cost_flight_sum  # since lambda_A == 1.0
            ep_rows.append(
                {
                    "train_seed": s_train,
                    "eval_seed": int(s_eval),
                    "ctrl_steps": ep_m.ctrl_steps,
                    "step_mean_rew_vel": ep_m.rew_vel_sum / n_c,
                    "step_mean_rew_alive": ep_m.rew_alive_sum / n_c,
                    "step_mean_cost_ctrl": ep_m.cost_ctrl_sum / n_c,
                    "step_mean_cost_rate": ep_m.cost_rate_sum / n_c,
                    "step_mean_phi_low_load": phi_sum / n_c,
                    "ep_return_R0": r0_sum,
                    "ep_return_R1_lam0p25_offline": r0_sum - 0.25 * phi_sum,
                    "ep_return_R1_lam0p50_offline": r0_sum - 0.50 * phi_sum,
                    "ep_return_R1_lam1p00_wiring": ep_m.rew_total_sum,
                }
            )

    df_r = pd.DataFrame(ep_rows)
    mean_r_vel = float(df_r["step_mean_rew_vel"].mean())
    mean_r_alive = float(df_r["step_mean_rew_alive"].mean())
    mean_c_tot = float((df_r["step_mean_cost_ctrl"] + df_r["step_mean_cost_rate"]).mean())
    mean_phi = float(df_r["step_mean_phi_low_load"].mean())
    r_vel_at_0p80 = 2.0 * math.exp(-((0.80 - 1.0) ** 2) / (0.25**2))

    proposal = {
        "phase_a_wiring_lambda": 1.0,
        "proposed_p15b_fixed_lambda": 0.50,
        "offline_recalculation_caveat": (
            "Offline reward recalculation on frozen B0 trajectories measures term magnitudes only and "
            "does NOT predict post-learning gait changes."
        ),
        "frozen_m1_50ep_per_step_means": {
            "rew_vel": round(mean_r_vel, 6),
            "rew_alive": round(mean_r_alive, 6),
            "cost_ctrl_plus_rate": round(mean_c_tot, 6),
            "phi_low_load": round(mean_phi, 6),
            "r0_net_step_reward": round(mean_r_vel + mean_r_alive - mean_c_tot, 6),
        },
        "analytical_incentive_bounds": {
            "lower_bound_exceed_ctrl_cost": round(mean_c_tot / mean_phi, 4),
            "r_vel_at_lower_walk_band_0p80mps": round(r_vel_at_0p80, 6),
            "upper_bound_avoid_standing_collapse_at_0p80mps_phi0p35": round(
                (r_vel_at_0p80 - mean_c_tot) / 0.35, 4
            ),
            "proposed_lambda_0p50_step_cost_on_B0_hopping": round(0.50 * mean_phi, 6),
            "proposed_lambda_0p50_ratio_to_ctrl_plus_rate_cost": round((0.50 * mean_phi) / mean_c_tot, 3),
            "proposed_lambda_0p50_episode_return_penalty_on_B0": round(
                0.50 * float(df_r["step_mean_phi_low_load"].mean() * 667.0), 3
            ),
        },
        "rationale": (
            "At lambda_B = 0.50, hopping at B0's mean airborne fraction (phi = 0.2785) incurs 0.1393/step "
            "(~92.9/episode), which is 2.00x the combined torque + torque-rate penalty (0.0697/step) — providing "
            "a clear gradient against unnecessary flight — while preserving r_move > r_stand (1.0/step) even during "
            "early locomotion exploration down to vx ~ 0.60 m/s (where r_vel = 0.156 > 0.50 * 0.25 = 0.125)."
        ),
    }
    return df_r, proposal


def run_a4_grounding_stability_and_8cell_wiring() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute A4 grounding/dynamic stability bench (2,000 phys; 750 phys vs 750 ctrl) and 8-cell wiring + 1-update PPO."""
    cfg = load_config()
    stab_rows: list[dict[str, Any]] = []

    for fid in FOOT_VARIANT_IDS:
        env = SingleGaitEnv("M1", cfg=cfg, foot_variant_id=fid, reward_id="R0")
        chk = check_foot_variant_xml(
            apply_foot_variant((MODELS / "M1.xml").read_text(encoding="utf-8"), fid),
            condition_id="M1",
            foot_variant_id=fid,
        )
        p_res = chk["poses"]["p1_grounded_reset"]

        # 1) Unactuated 2,000 physics steps (2.000 s) from grounded reset pose
        env.reset(perturbation=(np.zeros(len(env.hinge_joint_names)), np.zeros(len(env.iface.qvel_indices))))
        z0_warn, z0_nan, z0_fell, z0_fall_step = 0, False, False, None
        for p_idx in range(1, 2001):
            env.data.ctrl[:] = 0.0
            mujoco.mj_step(env.model, env.data)
            if not (np.all(np.isfinite(env.data.qpos)) and np.all(np.isfinite(env.data.qvel))):
                z0_nan = True
                break
            z0_warn = max(z0_warn, int(np.sum(env.data.warning.number)))
            if not z0_fell:
                pz = float(env.data.xpos[env.pelvis_bid, 2])
                tilt = compute_torso_tilt_rad(env.model, env.data)
                if pz < env.fall_pelvis_z_thresh or tilt > env.fall_tilt_rad_thresh:
                    z0_fell = True
                    z0_fall_step = p_idx

        # 2) Fixed-RNG 750 PHYSICS steps (0.750 s = 50 control steps) random actuation without auto-reset
        env.reset(seed=RANDOM_BENCH_SEED)
        rng_p750 = np.random.default_rng(RANDOM_BENCH_SEED)
        p750_warn, p750_nan, p750_fell, p750_fall_step = 0, False, False, None
        for p_idx in range(1, 751):
            if (p_idx - 1) % env.frame_skip == 0:
                a_rand = rng_p750.uniform(-1.0, 1.0, size=env.act_dim)
                env.data.ctrl[:] = ACTION_SCALE * a_rand
            mujoco.mj_step(env.model, env.data)
            if not (np.all(np.isfinite(env.data.qpos)) and np.all(np.isfinite(env.data.qvel))):
                p750_nan = True
                break
            p750_warn = max(p750_warn, int(np.sum(env.data.warning.number)))
            if not p750_fell:
                pz = float(env.data.xpos[env.pelvis_bid, 2])
                tilt = compute_torso_tilt_rad(env.model, env.data)
                if pz < env.fall_pelvis_z_thresh or tilt > env.fall_tilt_rad_thresh:
                    p750_fell = True
                    p750_fall_step = p_idx

        # 3) Fixed-RNG 750 CONTROL steps (11,250 physics steps = 11.250 s) via SingleGaitEnv.step() with episode auto-reset
        rng_env = np.random.default_rng(RANDOM_BENCH_SEED)
        rng_act = np.random.default_rng(RANDOM_BENCH_SEED + 1000)
        env.reset(rng=rng_env)
        c750_warn, c750_nan, c750_falls = 0, False, 0
        for _ in range(750):
            a_rand = rng_act.uniform(-1.0, 1.0, size=env.act_dim)
            _, _, term, trunc, inf = env.step(a_rand)
            c750_warn += int(inf["mujoco_warnings"])
            if inf["numerical_anomaly"]:
                c750_nan = True
                break
            if term:
                c750_falls += 1
            if term or trunc:
                env.reset(rng=rng_env)

        stab_rows.append(
            {
                "foot_variant_id": fid,
                "obs_dim": env.obs_dim,
                "act_dim": env.act_dim,
                "grounded_root_z_m": round(p_res["root_z_m"], 6),
                "initial_sole_floor_dist_mm": round(min(p_res["foot_floor_dist_m"].values()) * 1000.0, 4),
                "initial_bilateral_grf_confirmed": p_res["floor_contact_confirmed"],
                "initial_max_left_grf_n": round(p_res["max_foot_floor_force_n"]["left_foot"], 2),
                "initial_max_right_grf_n": round(p_res["max_foot_floor_force_n"]["right_foot"], 2),
                "unactuated_2000phys_warnings": z0_warn,
                "unactuated_2000phys_nonfinite": z0_nan,
                "unactuated_2000phys_fell_uncontrolled": z0_fell,
                "unactuated_2000phys_fall_time_s": (z0_fall_step * 0.001) if z0_fall_step is not None else math.nan,
                "rand_750phys_warnings": p750_warn,
                "rand_750phys_nonfinite": p750_nan,
                "rand_750phys_fell_uncontrolled": p750_fell,
                "rand_750phys_fall_time_s": (p750_fall_step * 0.001) if p750_fall_step is not None else math.nan,
                "rand_750ctrl_11250phys_warnings": c750_warn,
                "rand_750ctrl_11250phys_nonfinite": c750_nan,
                "rand_750ctrl_uncontrolled_falls_logged_separately": c750_falls,
                "numerical_stability_pass": bool(
                    p_res["floor_contact_confirmed"]
                    and z0_warn == 0
                    and (not z0_nan)
                    and p750_warn == 0
                    and (not p750_nan)
                    and c750_warn == 0
                    and (not c750_nan)
                ),
            }
        )

    # 8-cell ({B0, B1-L, S-A, B1} x {R0, R1}) end-to-end wiring + 1-update temporary PPO check
    cell_rows: list[dict[str, Any]] = []
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        troot = Path(td)
        for fid in FOOT_VARIANT_IDS:
            for rid in REWARD_IDS:
                lam = 1.0 if rid == "R1" else None
                t0_c = time.perf_counter()

                # 1. Single env rollout & recording check
                env = SingleGaitEnv("M1", cfg=cfg, foot_variant_id=fid, reward_id=rid, flight_penalty_lambda=lam)
                obs = env.reset(seed=100)
                rng_a = np.random.default_rng(555)
                for _ in range(30):
                    a = rng_a.uniform(-0.5, 0.5, size=env.act_dim)
                    obs, _, term, trunc, _ = env.step(a)
                    if term or trunc:
                        obs = env.reset(seed=101)

                # 2. Parallel VecEnv vs serial bit-exactness
                par = verify_parallel_bit_exactness(
                    condition_id="M1",
                    num_envs=4,
                    n_workers=2,
                    n_ctrl_steps=25,
                    base_seed=17,
                    foot_variant_id=fid,
                    reward_id=rid,
                    flight_penalty_lambda=lam,
                )

                # 3. Checkpoint save/restore + Strict & cross-dim rejection
                ckpt_p = troot / f"ckpt_{fid}_{rid}.pt"
                ac = ActorCritic(env.obs_dim, env.act_dim)
                rms = RunningMeanStd((env.obs_dim,))
                rms.update(obs)
                save_atomic_checkpoint(
                    ckpt_p,
                    ac,
                    rms,
                    update_idx=1,
                    control_steps=256,
                    seed=0,
                    condition_id="M1",
                    is_smoke_only=False,
                    foot_variant_id=fid,
                    reward_id=rid,
                    flight_penalty_lambda=lam,
                )
                ac2, rms2, meta2 = load_atomic_checkpoint(ckpt_p, device)
                probe = np.linspace(-0.1, 0.1, env.obs_dim)
                rt_diff = float(
                    np.max(
                        np.abs(
                            ac.act_deterministic(rms.normalize(probe), device)
                            - ac2.act_deterministic(rms2.normalize(probe), device)
                        )
                    )
                )
                ctx_auto = resolve_eval_body_context(meta2)
                other_diff_dim = "B1" if env.act_dim == 17 else "B0"
                cross_dim_rejected = False
                try:
                    resolve_eval_body_context(meta2, requested_foot_variant_id=other_diff_dim, allow_body_transfer=True)
                except ValueError:
                    cross_dim_rejected = True

                # 4. 1-update PPO smoke run in ephemeral temp subdir (strictly wiring check, not gait performance!)
                ppo_sub = troot / f"ppo1_{fid}_{rid}"
                ppo_sum = run_ppo(
                    mode="smoke",
                    seed=0,
                    condition_id="M1",
                    num_envs=8,
                    n_steps=32,
                    n_workers=2,
                    updates_override=1,
                    out_dir=ppo_sub,
                    skip_video=True,
                    foot_variant_id=fid,
                    reward_id=rid,
                    flight_penalty_lambda=lam,
                )

                cell_rows.append(
                    {
                        "cell_id": f"{fid}_{rid}",
                        "foot_variant_id": fid,
                        "reward_id": rid,
                        "phase_a_lambda": 0.0 if rid == "R0" else 1.0,
                        "obs_dim": env.obs_dim,
                        "act_dim": env.act_dim,
                        "xml_sha256": env.xml_sha256,
                        "parallel_bit_exact": bool(par["bit_exact"]),
                        "ckpt_roundtrip_action_diff": rt_diff,
                        "strict_auto_restore_ok": ctx_auto["eval_foot_variant_id"] == fid,
                        "cross_dim_zero_pad_rejected": cross_dim_rejected,
                        "ppo_1update_completed": ppo_sum["updates_completed"] == 1,
                        "ppo_1update_anomalies": ppo_sum["numerical_anomalies"],
                        "ppo_1update_warnings": ppo_sum["mujoco_warnings"],
                        "ppo_cpu_ctrl_sps_8env": round(float(ppo_sum["measured_ctrl_steps_per_sec"]), 1),
                        "cell_elapsed_s": round(time.perf_counter() - t0_c, 2),
                        "wiring_pass": bool(
                            par["bit_exact"]
                            and rt_diff == 0.0
                            and ctx_auto["eval_foot_variant_id"] == fid
                            and cross_dim_rejected
                            and ppo_sum["updates_completed"] == 1
                            and ppo_sum["numerical_anomalies"] == 0
                            and ppo_sum["mujoco_warnings"] == 0
                        ),
                    }
                )

    return pd.DataFrame(stab_rows), pd.DataFrame(cell_rows)


def main() -> None:
    P15A_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("[P1.5-A A2 1/4] Auditing 4-variant specs, mass/CoM/inertia/<inertial>, and neutral FK...", flush=True)
    df_specs, df_mass = run_a2_specs_mass_inertia_and_fk_audit()
    df_specs.to_csv(P15A_RESULTS_DIR / "a2_foot_specs_table.csv", index=False)
    df_mass.to_csv(P15A_RESULTS_DIR / "a2_mass_inertia_fk_audit.csv", index=False)

    print("[P1.5-A A2 2/4] Running spherical-foot rotational symmetry & whole-body ankle actuation benches...", flush=True)
    df_iso, df_iso_ts, df_wb = run_a2_spherical_symmetry_and_actuation_bench()
    df_iso.to_csv(P15A_RESULTS_DIR / "a2_isolated_foot_symmetry_bench.csv", index=False)
    df_iso_ts.to_csv(P15A_RESULTS_DIR / "a2_isolated_foot_timeseries.csv", index=False)
    df_wb.to_csv(P15A_RESULTS_DIR / "a2_wholebody_ankle_drive_bench.csv", index=False)

    print("[P1.5-A A3 3/4] Running offline frozen-M1 R0/R1 decomposition & analytical lambda_B derivation...", flush=True)
    df_r, lam_prop = run_a3_offline_reward_audit_and_lambda_proposal()
    df_r.to_csv(P15A_RESULTS_DIR / "a3_frozen_m1_reward_decomposition.csv", index=False)
    (P15A_RESULTS_DIR / "a3_lambda_proposal.json").write_text(
        json.dumps(lam_prop, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("[P1.5-A A4 4/4] Running grounding/dynamic stability & 8-cell end-to-end wiring + 1-update PPO...", flush=True)
    df_stab, df_8cell = run_a4_grounding_stability_and_8cell_wiring()
    df_stab.to_csv(P15A_RESULTS_DIR / "a4_grounding_and_dynamic_stability.csv", index=False)
    df_8cell.to_csv(P15A_RESULTS_DIR / "a4_8cell_wiring_matrix.csv", index=False)

    assert bool(df_stab["numerical_stability_pass"].all()), f"Stability failure:\n{df_stab}"
    assert bool(df_8cell["wiring_pass"].all()), f"8-cell wiring failure:\n{df_8cell}"
    print(f"[P1.5-A A2/A3/A4 Benches DONE in {time.perf_counter() - t0:.2f}s] ALL GATES PASSED.", flush=True)


if __name__ == "__main__":
    main()
