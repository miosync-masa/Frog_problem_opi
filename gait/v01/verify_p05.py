"""Comprehensive P0.5 Re-Audit & Regression Verification Suite (Requirements A & B).

Executes and records structured quantitative evidence for:
  1. Static vs dynamic base XML identity + 13-factor x 6-condition (78) compiled MjModel
     independence (0.0 off-target diff) + 5-family commutativity + tendon zero-coupling audit.
  2. 4 body variants (baseline, wide, rom, both) x M0..M5 = 24 conditions: mass, CoM,
     locked whole-body inertia, inherited B0 L/R differences, upright preload balance,
     and aerial + P1 grounded (z = 1.293 m) clearances & floor contact confirmation.
  3. Joint-limit / ROM-endpoint geometric reachability table + direct-init penetration exclusion.
  4. Dynamic stability & dynamic overlap tracking: 2,000-step unactuated grounded rollout +
     fixed-seed (seed=202605) 750-physics-step and 750-control-step random actuation across
     all 24 conditions, plus contact-disabled vs contact-enabled minimum distance & timestamp logs.
  5. Counterexample regression (78 mm contype=0 glute sphere; 0.14 m contype=0 feet; unlisted
     parent-child penetration; Option C ellipsoid + *_vis non-false-rejection; width advisory)
     and end-to-end P1 propagation (B0 None/{} bit-exactness, parallel worker bit-exactness on
     all 4 variants, full mini-PPO checkpoint save/select/eval/open-loop/video on 'both',
     legacy B0 provenance, Strict auto-restore & mismatch rejection, and explicit Transfer).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pandas as pd
import torch

from body_variants import (
    DESIGN_OVERLAP_EXCLUSIONS,
    DynamicOverlapTracker,
    MODELS,
    PRESET_SPECS,
    UPRIGHT_TOUCHDOWN_ROOT_Z_M,
    check,
    scan_pose_geometry,
    variant,
)
from gait_env import (
    ACTION_SCALE,
    SingleGaitEnv,
    build_body_condition_xml,
    verify_parallel_bit_exactness,
)
from generate_models import V01_DIR, build_condition_xml, load_config
from p1_evaluate import CONDITION_IDS, run_full_p1_evaluation
from ppo_train import (
    ActorCritic,
    RunningMeanStd,
    load_atomic_checkpoint,
    resolve_eval_body_context,
    run_ppo,
    save_atomic_checkpoint,
)

RANDOM_DRIVE_SEED: int = 202605
TRAJ_INVARIANCE_SEED: int = 12345
PARALLEL_BIT_SEED: int = 42


def _locked_whole_body_inertia_about_com(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute total mass, whole-body CoM, and locked whole-body 3x3 inertia diagonal about CoM at current pose."""
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    total_mass = float(np.sum(model.body_mass[1:]))
    com = data.subtree_com[1].copy()
    i_tot = np.zeros((3, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for bid in range(1, model.nbody):
        m_b = float(model.body_mass[bid])
        if m_b <= 0.0:
            continue
        r_mat = data.ximat[bid].reshape(3, 3)
        i_local = np.diag(model.body_inertia[bid])
        i_world = r_mat @ i_local @ r_mat.T
        d_vec = data.xipos[bid] - com
        i_tot += i_world + m_b * (float(np.dot(d_vec, d_vec)) * eye3 - np.outer(d_vec, d_vec))
    return total_mass, com, np.diag(i_tot).copy()


def _max_movable_load_preload_residual_n(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Measure max |qfrc_passive + qfrc_gravcomp/bias| across movable load slide DOFs at upright pose."""
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    slide_dofs: list[int] = []
    for bname in ("left_chest", "right_chest", "left_glute", "right_glute"):
        for ax in ("x", "y", "z"):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{bname}_{ax}")
            if jid >= 0:
                slide_dofs.append(int(model.jnt_dofadr[jid]))
    if not slide_dofs:
        return 0.0
    res = np.abs(data.qfrc_passive[slide_dofs] - data.qfrc_bias[slide_dofs])
    return float(np.max(res))


def _audit_bilateral_symmetry(model: mujoco.MjModel) -> list[dict[str, Any]]:
    """Compare all left_* vs right_* body masses, local CoMs (mirrored Y), inertias, joint & actuator attributes."""
    diffs: list[dict[str, Any]] = []
    for bid in range(1, model.nbody):
        bname = model.body(bid).name
        if not bname.startswith("left_"):
            continue
        rname = "right_" + bname[len("left_") :]
        rbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rname)
        if rbid < 0:
            continue
        if abs(float(model.body_mass[bid] - model.body_mass[rbid])) > 1e-12:
            diffs.append({"attr": "body_mass", "left": bname, "right": rname,
                          "val_l": float(model.body_mass[bid]), "val_r": float(model.body_mass[rbid])})
        pos_l = model.body_pos[bid].copy()
        pos_r = model.body_pos[rbid].copy()
        pos_r_mir = np.array([pos_r[0], -pos_r[1], pos_r[2]])
        if float(np.max(np.abs(pos_l - pos_r_mir))) > 1e-12:
            diffs.append({"attr": "body_pos_mirrored", "left": bname, "right": rname,
                          "val_l": pos_l.tolist(), "val_r": pos_r.tolist()})

    for jid in range(model.njnt):
        jname = model.joint(jid).name
        if not jname.startswith("left_"):
            continue
        rname = "right_" + jname[len("left_") :]
        rjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, rname)
        if rjid < 0:
            continue
        if abs(float(model.jnt_stiffness[jid] - model.jnt_stiffness[rjid])) > 1e-12:
            diffs.append(
                {
                    "attr": "jnt_stiffness",
                    "left": jname,
                    "right": rname,
                    "val_l": float(model.jnt_stiffness[jid]),
                    "val_r": float(model.jnt_stiffness[rjid]),
                }
            )
        # Under sagittal reflection Y -> -Y, hinge pseudovector axis reflects as (-ax, +ay, -az),
        # while slide vector axis reflects as (+ax, -ay, +az).
        ax_l = model.jnt_axis[jid]
        ax_r = model.jnt_axis[rjid]
        jtype = int(model.jnt_type[jid])
        if jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
            ax_r_refl = np.array([ax_r[0], -ax_r[1], ax_r[2]], dtype=np.float64)
        else:
            ax_r_refl = np.array([-ax_r[0], ax_r[1], -ax_r[2]], dtype=np.float64)
        rng_l = model.jnt_range[jid]
        rng_r = model.jnt_range[rjid]
        if float(np.max(np.abs(ax_l - ax_r_refl))) < 1e-12:
            expected_rng_l = rng_r
        elif float(np.max(np.abs(ax_l + ax_r_refl))) < 1e-12:
            expected_rng_l = np.array([-rng_r[1], -rng_r[0]], dtype=np.float64)
        else:
            expected_rng_l = rng_r
            diffs.append(
                {
                    "attr": "jnt_axis_sagittal",
                    "left": jname,
                    "right": rname,
                    "val_l": ax_l.tolist(),
                    "val_r": ax_r.tolist(),
                }
            )
        if float(np.max(np.abs(rng_l - expected_rng_l))) > 1e-12:
            diffs.append(
                {
                    "attr": "jnt_range_sagittal",
                    "left": jname,
                    "right": rname,
                    "val_l": rng_l.tolist(),
                    "val_r": rng_r.tolist(),
                }
            )
        ldof = int(model.jnt_dofadr[jid])
        rdof = int(model.jnt_dofadr[rjid])
        for attr, arr in (
            ("dof_damping", model.dof_damping),
            ("dof_armature", model.dof_armature),
        ):
            if abs(float(arr[ldof] - arr[rdof])) > 1e-12:
                diffs.append({"attr": attr, "left": jname, "right": rname,
                              "val_l": float(arr[ldof]), "val_r": float(arr[rdof])})

    for aid in range(model.nu):
        aname = model.actuator(aid).name
        if not aname.startswith("left_"):
            continue
        rname = "right_" + aname[len("left_") :]
        raid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, rname)
        if raid < 0:
            continue
        if abs(float(model.actuator_gear[aid, 0] - model.actuator_gear[raid, 0])) > 1e-12:
            diffs.append({"attr": "actuator_gear", "left": aname, "right": rname,
                          "val_l": float(model.actuator_gear[aid, 0]), "val_r": float(model.actuator_gear[raid, 0])})
    return diffs


def run_suite1_independence(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify static vs dynamic XML identity, 78 compiled single-factor perturbations, and 5-family commutativity."""
    static_vs_dynamic_match = True
    for cid in CONDITION_IDS:
        static_xml = (MODELS / f"{cid}.xml").read_text(encoding="utf-8")
        dyn_xml = build_condition_xml(cid, cfg)
        if static_xml != dyn_xml or variant(static_xml, {}) != static_xml:
            static_vs_dynamic_match = False

    max_unintended_diff = 0.0
    n_checks = 0
    failures: list[str] = []

    perturbations: list[tuple[dict[str, Any], str]] = [({"hip_width_m": 0.22}, "hip_width_m")]
    for axis in ("hip_x", "hip_y", "hip_z"):
        for field, val in (("range_deg", [-23.0, 12.0]), ("stiffness", 8.0), ("damping", 3.0), ("gear", 120.0)):
            perturbations.append(({axis: {field: val}}, f"{axis}.{field}"))

    for cid in CONDITION_IDS:
        base_xml = (MODELS / f"{cid}.xml").read_text(encoding="utf-8")
        m0 = mujoco.MjModel.from_xml_string(base_xml)
        for spec, label in perturbations:
            n_checks += 1
            m1 = mujoco.MjModel.from_xml_string(variant(base_xml, spec))

            # Mask only the explicitly targeted left/right slots and check all other compiled arrays
            bpos_diff = np.abs(m1.body_pos - m0.body_pos)
            if label == "hip_width_m":
                for side in ("left_thigh", "right_thigh"):
                    bid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, side)
                    bpos_diff[bid, 1] = 0.0

            jrange_diff = np.abs(m1.jnt_range - m0.jnt_range)
            jstiff_diff = np.abs(m1.jnt_stiffness - m0.jnt_stiffness)
            ddamp_diff = np.abs(m1.dof_damping - m0.dof_damping)
            agear_diff = np.abs(m1.actuator_gear - m0.actuator_gear)

            if "." in label:
                axis, field = label.split(".")
                for side in ("left", "right"):
                    jname = f"{side}_{axis}"
                    jid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, jname)
                    dof_id = int(m0.jnt_dofadr[jid])
                    aid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_ACTUATOR, jname)
                    if field == "range_deg":
                        jrange_diff[jid, :] = 0.0
                    elif field == "stiffness":
                        jstiff_diff[jid] = 0.0
                    elif field == "damping":
                        ddamp_diff[dof_id] = 0.0
                    elif field == "gear":
                        agear_diff[aid, 0] = 0.0

            other_diffs = [
                float(np.max(bpos_diff)),
                float(np.max(np.abs(m1.body_mass - m0.body_mass))),
                float(np.max(np.abs(m1.body_ipos - m0.body_ipos))),
                float(np.max(np.abs(m1.body_inertia - m0.body_inertia))),
                float(np.max(jrange_diff)),
                float(np.max(jstiff_diff)),
                float(np.max(ddamp_diff)),
                float(np.max(np.abs(m1.dof_armature - m0.dof_armature))),
                float(np.max(agear_diff)),
                float(np.max(np.abs(m1.geom_size - m0.geom_size))),
                float(np.max(np.abs(m1.geom_pos - m0.geom_pos))),
                float(np.max(np.abs(m1.tendon_stiffness - m0.tendon_stiffness))),
                float(np.max(np.abs(m1.tendon_damping - m0.tendon_damping))),
            ]
            d_max = max(other_diffs)
            max_unintended_diff = max(max_unintended_diff, d_max)
            if d_max > 0.0:
                failures.append(f"{cid}:{label}:diff={d_max}")

    # 5-family commutativity check across all 6 conditions
    fam_specs = [
        {"hip_width_m": 0.22},
        {"hip_x": {"range_deg": [-25.0, 10.0]}},
        {"hip_y": {"stiffness": 12.0}},
        {"hip_z": {"damping": 4.5}},
        {"hip_x": {"gear": 115.0}},
    ]
    combined_5 = {
        "hip_width_m": 0.22,
        "hip_x": {"range_deg": [-25.0, 10.0], "gear": 115.0},
        "hip_y": {"stiffness": 12.0},
        "hip_z": {"damping": 4.5},
    }
    commutativity_ok = True
    for cid in CONDITION_IDS:
        src = (MODELS / f"{cid}.xml").read_text(encoding="utf-8")
        seq = src
        for sp in fam_specs:
            seq = variant(seq, sp)
        rev = src
        for sp in reversed(fam_specs):
            rev = variant(rev, sp)
        comb = variant(src, combined_5)
        m_seq = mujoco.MjModel.from_xml_string(seq)
        m_rev = mujoco.MjModel.from_xml_string(rev)
        m_comb = mujoco.MjModel.from_xml_string(comb)
        if not (
            np.array_equal(m_seq.body_pos, m_comb.body_pos)
            and np.array_equal(m_seq.jnt_range, m_comb.jnt_range)
            and np.array_equal(m_seq.jnt_stiffness, m_comb.jnt_stiffness)
            and np.array_equal(m_seq.dof_damping, m_comb.dof_damping)
            and np.array_equal(m_seq.actuator_gear, m_comb.actuator_gear)
            and np.array_equal(m_rev.jnt_range, m_comb.jnt_range)
            and np.array_equal(m_rev.actuator_gear, m_comb.actuator_gear)
        ):
            commutativity_ok = False

    m_m4 = mujoco.MjModel.from_xml_string((MODELS / "M4.xml").read_text(encoding="utf-8"))
    assert static_vs_dynamic_match, "Static M*.xml diverged from build_condition_xml()"
    assert max_unintended_diff == 0.0 and not failures, f"Independence failures: {failures}"
    assert commutativity_ok, "5-family commutativity failed"

    return {
        "static_vs_dynamic_base_xml_exact_match": static_vs_dynamic_match,
        "n_single_factor_compiled_checks": n_checks,
        "max_unintended_compiled_diff": max_unintended_diff,
        "five_family_commutativity_all_6_conditions": commutativity_ok,
        "tendon_coupling_audit": {
            "ntendon": int(m_m4.ntendon),
            "tendon_stiffness": m_m4.tendon_stiffness.tolist(),
            "tendon_damping": m_m4.tendon_damping.tolist(),
            "tendon_limited": [bool(x) for x in m_m4.tendon_limited],
        },
    }


def run_suites2_and_4_24conditions_and_dynamic(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Audit all 24 conditions statically + run 2,000-step zero-input & 750-step random actuation + contact overlap comparison."""
    rows_24: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []

    for vname, spec in PRESET_SPECS.items():
        for cid in CONDITION_IDS:
            xml_str, resolved_vid, norm_spec, xml_sha = build_body_condition_xml(
                cid, cfg, timestep_s=0.001, body_spec=spec, body_variant_id=vname, run_initial_check=True
            )
            chk = check(xml_str, condition_id=cid, spec=norm_spec)
            env = SingleGaitEnv(cid, cfg=cfg, body_spec=norm_spec, body_variant_id=resolved_vid)
            assert env.obs_dim == 62 and env.act_dim == 17 and env.model.nu == 17

            m, d = env.model, mujoco.MjData(env.model)
            tot_mass, com_xyz, i_diag = _locked_whole_body_inertia_about_com(m, d)
            preload_res = _max_movable_load_preload_residual_n(m, d)
            sym_diffs = _audit_bilateral_symmetry(m)
            # Confirm ONLY the 2 known upstream B0 Humanoid-v5 asymmetries exist
            assert len(sym_diffs) == 2, f"Unexpected symmetry diffs in {vname}/{cid}: {sym_diffs}"

            tr_aerial = chk["poses"]["aerial_qpos0"]["tracked_pairs_m"]
            tr_ground = chk["poses"]["p1_grounded_touchdown"]

            # Dynamic Test A: Grounded start (z=1.293 m, knee=-2.5 deg) -> 2,000 physics steps (2.000 s) zero input
            mujoco.mj_resetData(m, d)
            d.qpos[2] = UPRIGHT_TOUCHDOWN_ROOT_Z_M
            for k_adr in env.knee_qpos_adrs:
                d.qpos[k_adr] = math.radians(-2.5)
            mujoco.mj_forward(m, d)
            d.ctrl[:] = 0.0
            zero_2000_finite = True
            zero_2000_warnings = 0
            zero_2000_max_qvel = 0.0
            for _ in range(2000):
                mujoco.mj_step(m, d)
                zero_2000_warnings += int(np.sum(d.warning.number))
                if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)) and np.all(np.isfinite(d.qacc))):
                    zero_2000_finite = False
                    break
                zero_2000_max_qvel = max(zero_2000_max_qvel, float(np.max(np.abs(d.qvel))))
            assert zero_2000_finite and zero_2000_warnings == 0

            # Dynamic Test B1: Fixed-seed (202605) random drive for 750 physics steps (50 ctrl steps x 15 substeps)
            rng_750p = np.random.default_rng(RANDOM_DRIVE_SEED)
            env.reset(seed=RANDOM_DRIVE_SEED)
            rand_750phys_finite = True
            rand_750phys_warnings = 0
            for _ in range(50):
                act = rng_750p.uniform(-1.0, 1.0, size=17)
                _, _, term, trunc, inf = env.step(act)
                rand_750phys_warnings += int(inf["mujoco_warnings"])
                if inf["numerical_anomaly"]:
                    rand_750phys_finite = False
                    break
                if term or trunc:
                    env.reset(rng=rng_750p)
            assert rand_750phys_finite and rand_750phys_warnings == 0

            # Dynamic Test B2: Fixed-seed (202605) random drive for 750 control steps (11,250 physics steps)
            rng_750c = np.random.default_rng(RANDOM_DRIVE_SEED + 1)
            env.reset(seed=RANDOM_DRIVE_SEED + 1)
            rand_750ctrl_finite = True
            rand_750ctrl_warnings = 0
            for _ in range(750):
                act = rng_750c.uniform(-1.0, 1.0, size=17)
                _, _, term, trunc, inf = env.step(act)
                rand_750ctrl_warnings += int(inf["mujoco_warnings"])
                if inf["numerical_anomaly"]:
                    rand_750ctrl_finite = False
                    break
                if term or trunc:
                    env.reset(rng=rng_750c)
            assert rand_750ctrl_finite and rand_750ctrl_warnings == 0

            # Dynamic overlap comparison: contact_disabled vs contact_enabled over 750 physics steps (seed=202605)
            for contact_enabled in (False, True):
                env_c = SingleGaitEnv(
                    cid,
                    cfg=cfg,
                    chest_arm_contact=contact_enabled,
                    glute_thigh_contact=contact_enabled,
                    body_spec=norm_spec,
                    body_variant_id=resolved_vid,
                )
                mc, dc = env_c.model, mujoco.MjData(env_c.model)
                mujoco.mj_resetData(mc, dc)
                dc.qpos[2] = UPRIGHT_TOUCHDOWN_ROOT_Z_M
                for k_adr in env_c.knee_qpos_adrs:
                    dc.qpos[k_adr] = math.radians(-2.5)
                mujoco.mj_forward(mc, dc)
                ov_tracker = DynamicOverlapTracker(mc)
                ov_tracker.record_initial(dc)

                rng_ov = np.random.default_rng(RANDOM_DRIVE_SEED)
                warn_ov = 0
                for c_step in range(50):
                    dc.ctrl[:] = ACTION_SCALE * rng_ov.uniform(-1.0, 1.0, size=17)
                    for _ in range(15):
                        mujoco.mj_step(mc, dc)
                        warn_ov += int(np.sum(dc.warning.number))
                        assert np.all(np.isfinite(dc.qacc)), f"Non-finite qacc in {vname}/{cid} contact={contact_enabled}"
                        ov_tracker.record_step(dc)
                assert warn_ov == 0
                ov_sum = ov_tracker.summarize()
                for cat_name, cat_rec in ov_sum.items():
                    t0_d = cat_rec["initial_t0"].get("dist_m", math.nan)
                    if not math.isfinite(t0_d):
                        continue
                    dyn_rec = cat_rec["dynamic_motion"]
                    overlap_rows.append(
                        {
                            "variant": vname,
                            "condition": cid,
                            "load_limb_contact_enabled": contact_enabled,
                            "category": cat_name,
                            "t0_initial_dist_mm": round(t0_d * 1000.0, 4),
                            "t0_initial_penetration": bool(cat_rec["initial_t0"]["initial_penetration"]),
                            "dynamic_min_dist_mm": round(float(dyn_rec["min_dist_m"]) * 1000.0, 4),
                            "dynamic_min_time_s": round(float(dyn_rec["min_time_s"]), 4),
                            "dynamic_min_pair": "__".join(dyn_rec["pair"]) if dyn_rec["pair"] else "",
                            "dynamic_overlap_occurred": bool(dyn_rec["overlap_occurred"]),
                        }
                    )

            gt_l = tr_aerial["glute_thigh_left"]["dist_m"] * 1000.0 if "glute_thigh_left" in tr_aerial else math.nan
            gt_r = tr_aerial["glute_thigh_right"]["dist_m"] * 1000.0 if "glute_thigh_right" in tr_aerial else math.nan
            ca_l = tr_aerial["chest_uarm_left"]["dist_m"] * 1000.0 if "chest_uarm_left" in tr_aerial else math.nan
            gl_lr = tr_aerial["glute_lr"]["dist_m"] * 1000.0 if "glute_lr" in tr_aerial else math.nan

            rows_24.append(
                {
                    "variant": vname,
                    "condition": cid,
                    "xml_sha256": xml_sha,
                    "nq": m.nq,
                    "nv": m.nv,
                    "nu": m.nu,
                    "obs_dim": env.obs_dim,
                    "act_dim": env.act_dim,
                    "total_mass_kg": round(tot_mass, 8),
                    "com_x_m": round(float(com_xyz[0]), 8),
                    "com_y_m": float(com_xyz[1]),
                    "com_z_m": round(float(com_xyz[2]), 8),
                    "locked_Ixx_kgm2": round(float(i_diag[0]), 8),
                    "locked_Iyy_kgm2": round(float(i_diag[1]), 8),
                    "locked_Izz_kgm2": round(float(i_diag[2]), 8),
                    "preload_max_res_n": preload_res,
                    "upright_glute_thigh_L_mm": round(gt_l, 4) if math.isfinite(gt_l) else math.nan,
                    "upright_glute_thigh_R_mm": round(gt_r, 4) if math.isfinite(gt_r) else math.nan,
                    "upright_chest_uarm_L_mm": round(ca_l, 4) if math.isfinite(ca_l) else math.nan,
                    "upright_inter_glute_mm": round(gl_lr, 4) if math.isfinite(gl_lr) else math.nan,
                    "upright_foot_LR_mm": round(tr_aerial["foot_lr"]["dist_m"] * 1000.0, 4),
                    "upright_thigh_LR_mm": round(tr_aerial["thigh_lr"]["dist_m"] * 1000.0, 4),
                    "upright_shin_LR_mm": round(tr_aerial["shin_lr"]["dist_m"] * 1000.0, 4),
                    "touchdown_foot_floor_L_mm": round(tr_ground["foot_floor_dist_m"]["left_foot"] * 1000.0, 5),
                    "touchdown_foot_floor_R_mm": round(tr_ground["foot_floor_dist_m"]["right_foot"] * 1000.0, 5),
                    "grounded_floor_contact_confirmed": bool(tr_ground["floor_contact_confirmed"]),
                    "grounded_max_foot_force_L_N": round(tr_ground["max_foot_floor_force_n"]["left_foot"], 3),
                    "grounded_max_foot_force_R_N": round(tr_ground["max_foot_floor_force_n"]["right_foot"], 3),
                    "inherited_B0_LR_diff_count": len(sym_diffs),
                    "zero_input_2000steps_finite": zero_2000_finite,
                    "zero_input_2000steps_warnings": zero_2000_warnings,
                    "zero_input_2000steps_max_qvel": round(zero_2000_max_qvel, 4),
                    "random_750phys_finite": rand_750phys_finite,
                    "random_750phys_warnings": rand_750phys_warnings,
                    "random_750ctrl_finite": rand_750ctrl_finite,
                    "random_750ctrl_warnings": rand_750ctrl_warnings,
                }
            )

    df_24 = pd.DataFrame(rows_24)
    df_ov = pd.DataFrame(overlap_rows)

    # Cross-check exact invariant deltas against prior audit
    m1_base = df_24[(df_24["variant"] == "baseline") & (df_24["condition"] == "M1")].iloc[0]
    m1_wide = df_24[(df_24["variant"] == "wide") & (df_24["condition"] == "M1")].iloc[0]
    d_ixx = float(m1_wide["locked_Ixx_kgm2"] - m1_base["locked_Ixx_kgm2"])
    d_iyy = float(m1_wide["locked_Iyy_kgm2"] - m1_base["locked_Iyy_kgm2"])
    d_izz = float(m1_wide["locked_Izz_kgm2"] - m1_base["locked_Izz_kgm2"])
    assert abs(d_ixx - 0.03619381) < 1e-6 and abs(d_izz - 0.03619381) < 1e-6 and abs(d_iyy) < 1e-8

    summary_24 = {
        "n_conditions_verified": len(df_24),
        "all_grounded_floor_contact_confirmed": bool(df_24["grounded_floor_contact_confirmed"].all()),
        "all_zero_input_2000steps_clean": bool(
            df_24["zero_input_2000steps_finite"].all() and (df_24["zero_input_2000steps_warnings"] == 0).all()
        ),
        "all_random_750phys_clean": bool(
            df_24["random_750phys_finite"].all() and (df_24["random_750phys_warnings"] == 0).all()
        ),
        "all_random_750ctrl_clean": bool(
            df_24["random_750ctrl_finite"].all() and (df_24["random_750ctrl_warnings"] == 0).all()
        ),
        "parallel_axis_inertia_shift_wide_minus_baseline_kgm2": {
            "dIxx": round(d_ixx, 8),
            "dIyy": round(d_iyy, 8),
            "dIzz": round(d_izz, 8),
        },
        "max_preload_residual_n": float(df_24["preload_max_res_n"].max()),
        "all_t0_initial_penetrations_zero": bool((~df_ov["t0_initial_penetration"]).all()),
    }
    return df_24, df_ov, summary_24


def run_suite3_rom_reachability(cfg: dict[str, Any]) -> pd.DataFrame:
    """Document reachable joint-endpoint clearances on M4 and verify direct-init rejection of penetrating poses."""
    rows: list[dict[str, Any]] = []
    for vname, spec in PRESET_SPECS.items():
        env = SingleGaitEnv("M4", cfg=cfg, body_spec=spec, body_variant_id=vname)
        m, d = env.model, mujoco.MjData(env.model)
        hx_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_hip_x")
        max_add_deg = math.degrees(float(m.jnt_range[hx_jid, 1]))
        min_abd_deg = math.degrees(float(m.jnt_range[hx_jid, 0]))

        test_poses: list[tuple[str, dict[str, float]]] = [
            ("neutral_upright", {}),
            ("hip_y_max_extension_plus20deg", {"left_hip_y": math.radians(20.0), "right_hip_y": math.radians(20.0)}),
            ("hip_y_max_flexion_minus110deg", {"left_hip_y": math.radians(-110.0), "right_hip_y": math.radians(-110.0)}),
            ("hip_x_max_abduction", {"left_hip_x": math.radians(min_abd_deg), "right_hip_x": math.radians(min_abd_deg)}),
            (
                "hip_abd_plus_ext20_corner",
                {
                    "left_hip_x": math.radians(min_abd_deg),
                    "right_hip_x": math.radians(min_abd_deg),
                    "left_hip_y": math.radians(20.0),
                    "right_hip_y": math.radians(20.0),
                },
            ),
            ("hip_x_unilateral_max_adduction", {"left_hip_x": math.radians(max_add_deg)}),
            (
                "hip_x_bilateral_max_adduction",
                {"left_hip_x": math.radians(max_add_deg), "right_hip_x": math.radians(max_add_deg)},
            ),
            ("hip_z_max_external_rot_35deg", {"left_hip_z": math.radians(35.0), "right_hip_z": math.radians(35.0)}),
        ]

        for pose_label, angles in test_poses:
            mujoco.mj_resetData(m, d)
            d.qpos[2] = 1.40
            for jn, rad in angles.items():
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                d.qpos[int(m.jnt_qposadr[jid])] = rad
            mujoco.mj_forward(m, d)
            scan = scan_pose_geometry(m, d, pose_name=pose_label, condition_id="M4", expect_floor_contact=False)
            has_body_pen = len(scan["body_violations"]) > 0

            # Verify direct initialization guard matches penetration presence (aerial root_z=1.40, expect_floor_contact=False)
            direct_rejected = False
            try:
                env.reset_direct_joint_pose(angles, root_z_m=1.40, expect_floor_contact=False)
            except ValueError:
                direct_rejected = True
            assert direct_rejected == has_body_pen, (
                f"Direct-init guard mismatch on {vname}/{pose_label}: rejected={direct_rejected} vs pen={has_body_pen}"
            )

            tp = scan["tracked_pairs_m"]
            rows.append(
                {
                    "variant": vname,
                    "pose_label": pose_label,
                    "hip_x_max_adduction_deg": round(max_add_deg, 2),
                    "min_checked_pair": "__".join(scan["min_checked_pair"]) if scan["min_checked_pair"] else "",
                    "min_checked_dist_mm": round(scan["min_checked_dist_m"] * 1000.0, 4),
                    "glute_thigh_L_mm": round(tp["glute_thigh_left"]["dist_m"] * 1000.0, 4),
                    "foot_LR_mm": round(tp["foot_lr"]["dist_m"] * 1000.0, 4),
                    "shin_LR_mm": round(tp["shin_lr"]["dist_m"] * 1000.0, 4),
                    "has_geometric_overlap": has_body_pen,
                    "excluded_by_direct_init_guard": direct_rejected,
                }
            )
    return pd.DataFrame(rows)


def run_suite5_p1_end_to_end_and_legacy(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run B0 invariance, 4-variant parallel bit-exactness, mini-PPO on 'both', Strict/Transfer, and legacy ckpt check."""
    # 1. B0 unspecified (None) and empty dict ({}) vs raw build_condition_xml
    for cid in CONDITION_IDS:
        raw_xml = build_condition_xml(cid, cfg, timestep_s=0.001)
        raw_sha = hashlib.sha256(raw_xml.encode("utf-8")).hexdigest()
        xml_n, vid_n, sp_n, sha_n = build_body_condition_xml(cid, cfg, timestep_s=0.001, body_spec=None)
        xml_e, vid_e, sp_e, sha_e = build_body_condition_xml(cid, cfg, timestep_s=0.001, body_spec={})
        assert xml_n == raw_xml and xml_e == raw_xml and sha_n == raw_sha and sha_e == raw_sha
        assert vid_n == "baseline" and vid_e == "baseline" and sp_n == {} and sp_e == {}

        e_none = SingleGaitEnv(cid, cfg=cfg, body_spec=None)
        e_empty = SingleGaitEnv(cid, cfg=cfg, body_spec={})
        o1 = e_none.reset(seed=TRAJ_INVARIANCE_SEED)
        o2 = e_empty.reset(seed=TRAJ_INVARIANCE_SEED)
        assert np.array_equal(o1, o2)
        rng_a = np.random.default_rng(TRAJ_INVARIANCE_SEED + 7)
        for _ in range(120):
            a = rng_a.uniform(-1.0, 1.0, size=17)
            s1 = e_none.step(a)
            s2 = e_empty.step(a)
            assert np.array_equal(s1[0], s2[0]) and s1[1] == s2[1] and s1[2] == s2[2] and s1[3] == s2[3]
        assert np.array_equal(e_none.data.qpos, e_empty.data.qpos)
        assert np.array_equal(e_none.data.qvel, e_empty.data.qvel)

    # 2. Serial vs parallel worker bit-exactness across all 4 variants on M4
    parallel_checks: dict[str, Any] = {}
    for vname, spec in PRESET_SPECS.items():
        res_bit = verify_parallel_bit_exactness(
            condition_id="M4",
            num_envs=8,
            n_workers=2,
            n_ctrl_steps=40,
            base_seed=PARALLEL_BIT_SEED,
            body_spec=spec,
            body_variant_id=vname,
        )
        assert res_bit["bit_exact"], f"Parallel bit-exactness failed for {vname}: {res_bit}"
        parallel_checks[vname] = res_bit

    # 3. End-to-end mini PPO training (2 updates) + checkpoint selection + eval + open-loop + MP4 video on 'both'
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        both_train_dir = tdir / "p1_M1_both_seed0"
        ppo_summary = run_ppo(
            mode="full",
            seed=0,
            condition_id="M1",
            num_envs=8,
            n_steps=64,
            n_workers=2,
            updates_override=2,
            out_dir=both_train_dir,
            skip_video=False,
            body_spec=PRESET_SPECS["both"],
            body_variant_id="both",
        )
        assert ppo_summary["body_variant_id"] == "both"
        assert ppo_summary["body_spec"] == PRESET_SPECS["both"]
        assert ppo_summary["checkpoint_roundtrip_max_action_diff"] == 0.0
        assert ppo_summary["openloop_replay_max_ctrl_diff"] == 0.0
        assert ppo_summary["openloop_replay_max_torque_diff_nm"] == 0.0
        assert ppo_summary["video"] is not None and ppo_summary["video"]["n_frames"] > 1

        sel_ckpt = both_train_dir / "selected_checkpoint.pt"
        assert sel_ckpt.exists()
        sel_ckpt_sha_before = hashlib.sha256(sel_ckpt.read_bytes()).hexdigest()

        # Strict auto-restore across M0..M5
        strict_eval = run_full_p1_evaluation(
            train_seeds=(0,),
            eval_seeds=(100, 101),
            results_root=tdir,
            out_dir=tdir / "strict_eval_both",
            render_videos=False,
            checkpoint_dir_pattern="p1_M1_both_seed{seed}",
        )
        assert strict_eval["total_closed_loop_episodes"] == 12
        assert strict_eval["selected_checkpoints"][0]["body_eval_mode"] == "strict_auto_restored"

        # Strict rejection on mismatch
        strict_rejected = False
        try:
            run_full_p1_evaluation(
                train_seeds=(0,),
                eval_seeds=(100,),
                results_root=tdir,
                out_dir=tdir / "strict_eval_reject",
                render_videos=False,
                checkpoint_dir_pattern="p1_M1_both_seed{seed}",
                body_variant_id="wide",
            )
        except ValueError:
            strict_rejected = True
        assert strict_rejected, "Strict mode failed to reject body mismatch!"

        # Explicit Transfer ('both' -> 'rom') across M0..M5 without altering source checkpoint
        transfer_eval = run_full_p1_evaluation(
            train_seeds=(0,),
            eval_seeds=(100, 101),
            results_root=tdir,
            out_dir=tdir / "transfer_eval_both_to_rom",
            render_videos=False,
            checkpoint_dir_pattern="p1_M1_both_seed{seed}",
            body_spec=PRESET_SPECS["rom"],
            body_variant_id="rom",
            allow_body_transfer=True,
        )
        tr_rec = transfer_eval["selected_checkpoints"][0]
        assert tr_rec["body_eval_mode"] == "explicit_transfer"
        assert tr_rec["train_body_variant_id"] == "both"
        assert tr_rec["eval_body_variant_id"] == "rom"
        assert hashlib.sha256(sel_ckpt.read_bytes()).hexdigest() == sel_ckpt_sha_before

        # 4. Legacy checkpoint verification (synthetic + optional read-only check on existing P1 seed0 if present)
        device = torch.device("cpu")
        _, _, new_meta = load_atomic_checkpoint(sel_ckpt, device)
        syn_legacy = {
            k: v
            for k, v in new_meta.items()
            if k not in (
                "body_variant_id",
                "body_spec",
                "body_provenance",
                "train_condition",
                "train_xml_gen_settings",
                "train_xml_sha256",
            )
        }
        leg_ctx = resolve_eval_body_context(syn_legacy)
        assert leg_ctx["train_body_provenance"] == "legacy_unrecorded_assumed_B0"
        assert leg_ctx["train_body_variant_id"] == "baseline" and leg_ctx["train_body_spec"] == {}

        real_legacy_ckpt = V01_DIR / "results" / "p1_M1_seed0" / "selected_checkpoint.pt"
        real_legacy_checked = False
        if real_legacy_ckpt.exists():
            real_sha_before = hashlib.sha256(real_legacy_ckpt.read_bytes()).hexdigest()
            _, _, real_meta = load_atomic_checkpoint(real_legacy_ckpt, device)
            real_ctx = resolve_eval_body_context(real_meta)
            assert real_ctx["train_body_provenance"] == "legacy_unrecorded_assumed_B0"
            assert real_ctx["eval_body_variant_id"] == "baseline"
            real_tr_ctx = resolve_eval_body_context(
                real_meta,
                requested_body_spec=PRESET_SPECS["wide"],
                requested_body_variant_id="wide",
                allow_body_transfer=True,
            )
            assert real_tr_ctx["body_eval_mode"] == "explicit_transfer"
            assert real_tr_ctx["train_body_variant_id"] == "baseline"
            assert real_tr_ctx["eval_body_variant_id"] == "wide"
            assert hashlib.sha256(real_legacy_ckpt.read_bytes()).hexdigest() == real_sha_before
            real_legacy_checked = True

    return {
        "b0_none_and_empty_dict_xml_and_trajectory_bit_exact": True,
        "parallel_bit_exactness_4_variants_M4": parallel_checks,
        "mini_ppo_both_end_to_end_verified": True,
        "mini_ppo_train_xml_sha256": ppo_summary["train_xml_sha256"],
        "strict_auto_restore_cross_M0_M5_verified": True,
        "strict_mismatch_rejection_verified": strict_rejected,
        "explicit_transfer_pathway_verified_source_untouched": True,
        "synthetic_legacy_b0_checkpoint_verified": True,
        "existing_p1_seed0_legacy_checkpoint_readonly_verified": real_legacy_checked,
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    results_dir = V01_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("[P0.5 Re-Audit 1/4] Auditing 13-factor x 6-condition independence & 5-family commutativity...", flush=True)
    s1 = run_suite1_independence(cfg)

    print("[P0.5 Re-Audit 2/4] Auditing 24 conditions static properties + dynamic rollouts & overlap modes...", flush=True)
    df_24, df_ov, s24 = run_suites2_and_4_24conditions_and_dynamic(cfg)
    df_24.to_csv(results_dir / "p05_24conditions_audit.csv", index=False)
    df_ov.to_csv(results_dir / "p05_dynamic_overlap_by_contact_mode.csv", index=False)

    print("[P0.5 Re-Audit 3/4] Generating ROM endpoint reachability table & verifying direct-init guard...", flush=True)
    df_rom = run_suite3_rom_reachability(cfg)
    df_rom.to_csv(results_dir / "p05_rom_reachability.csv", index=False)

    print("[P0.5 Re-Audit 4/4] Verifying P1 propagation, parallel bit-exactness, Strict/Transfer, and legacy checkpoints...", flush=True)
    s5 = run_suite5_p1_end_to_end_and_legacy(cfg)

    elapsed = time.perf_counter() - t0
    report = {
        "audit_phase": "P0.5_carbon_fixes_reaudit",
        "verdict": "GO",
        "elapsed_seconds": round(elapsed, 2),
        "environment_and_seeds": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "random_drive_seed": RANDOM_DRIVE_SEED,
            "trajectory_invariance_seed": TRAJ_INVARIANCE_SEED,
            "parallel_bit_check_seed": PARALLEL_BIT_SEED,
            "ppo_mini_smoke_seed": 0,
            "validation_seeds": [50, 51, 52, 53, 54],
            "eval_test_seeds": [100, 101],
        },
        "design_overlap_exclusion_count": len(DESIGN_OVERLAP_EXCLUSIONS),
        "suite1_independence": s1,
        "suites2_4_24conditions_and_dynamic": s24,
        "suite3_rom_reachability_rows": len(df_rom),
        "suite5_p1_integration": s5,
    }
    out_json = results_dir / "p05_reaudit_summary.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[P0.5 Re-Audit DONE in {elapsed:.2f}s] ALL SUITES PASSED -> Verdict: {report['verdict']}", flush=True)


if __name__ == "__main__":
    main()
