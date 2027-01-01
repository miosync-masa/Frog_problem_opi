"""Stage 2 Requirements 2, 3, and 5: G2/G3 Factor Separation, Ablations & 5-Component Motion Decomposition.

Executes on CPU (4-core parallel across independent constitutive variants):
  1. Skin Non-Double-Counting Audit (§11.2 / Req 5):
     Compares Stage 1 L1_SetA (lumped 1850 Pa skin+fat) against L2/L3 pure adipose (650 Pa) + explicit
     1.8 mm skin membrane (and a Category-D counterfactual double-counted diagnostic).
  2. G2 Passive/Active Hip Flexion-Extension Sweep (q_hip in [-20, +40] deg):
     Compares L2_Tied (a=0), L2_Slip (a=0), L3_PasAniso (a=0), and L3_Full (a=0.50) by incremental
     stepping from q_hip = 0 deg.
  3. G3 Activation Sweep & Mechanism Separation (a in [0, 0.1, 0.25, 0.5, 0.75, 1.0]):
     Separates passive fiber anisotropy (L3_PasAniso - L2_Slip), activation-dependent stiffening
     (L3_ActStiffOnly - L3_PasAniso), active contractile stress (L3_ActStressOnly - L3_PasAniso),
     and full active-stiffening coupling (L3_Full), including linearized modal frequencies f1..f4(a).
  4. 2x2 Factorial Comparison under Identical Boundary Conditions (C00, C10, C01, C11):
     Evaluates main effects and interaction (C11 - C10 - C01 + C00) for both hip flexion (+30 deg)
     and hip extension (-15 deg) at a = 0.75 and a = 1.0.
  5. Full 5-Region x (3-Axis + Outward Normal) Decomposition Tables:
     Saves mean-squares, cross-terms 2<u_m.u_f>, RMS ratios, local normal bulging, and direct
     Lagrangian material-pair tangential slip vs closest-point projection apparent shift.
"""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from glute_study.v01.geometry.glute_geometry import GlutealGeometryParams, REGION_NAMES
from glute_study.v01.materials.constitutive import build_material_configs, load_config
from glute_study.v01.meshes.mesh_generator import generate_gluteal_mesh
from glute_study.v01.meshes.mesh_stage2 import generate_split_interface_gluteal_mesh
from glute_study.v01.solvers.fem3d_solver import FEM3DSolver
from glute_study.v01.solvers.fem3d_stage2 import (
    Stage2ConstitutiveSpec,
    Stage2EquilibriumResult,
    Stage2FEM3DSolver,
)


def _flatten_equilibrium_summary(
    experiment_group: str,
    condition_id: str,
    variant_id: str,
    provenance_tier: str,
    eq: Stage2EquilibriumResult,
    modal: dict | None = None,
) -> tuple[dict, list[dict]]:
    """Build top-level summary row and detailed 5-region x (3-axis + normal) rows."""
    dall = eq.decomposition["all"]
    dcen = eq.decomposition["central"]
    ftot = eq.f_pelvis_n + eq.f_femur_n

    row = {
        "experiment_group": experiment_group,
        "condition_id": condition_id,
        "variant_id": variant_id,
        "provenance_tier": provenance_tier,
        "q_hip_deg": eq.q_hip_deg,
        "activation": eq.activation,
        "active_work_mj": eq.active_work_j * 1e3,
        "passive_strain_energy_mj": eq.passive_strain_energy_j * 1e3,
        "muscle_strain_energy_mj": eq.muscle_strain_energy_j * 1e3,
        "fat_strain_energy_mj": eq.fat_strain_energy_j * 1e3,
        "membrane_strain_energy_mj": eq.membrane_strain_energy_j * 1e3,
        "interface_strain_energy_mj": eq.interface_strain_energy_j * 1e3,
        "mean_fiber_stretch": eq.mean_fiber_stretch,
        "vol_ratio": eq.vol_ratio,
        "j_min": eq.j_min,
        "residual_force_n": eq.residual_force_n,
        "u_s_rms_all_mm": dall["u_s_rms_mm"],
        "u_m_rms_all_mm": dall["u_m_rms_mm"],
        "u_f_rms_all_mm": dall["u_f_rms_mm"],
        "u_f_bulk_rms_all_mm": dall["u_f_bulk_rms_mm"],
        "u_slip_mat_rms_all_mm": dall["u_slip_mat_rms_mm"],
        "u_slip_proj_apparent_rms_all_mm": dall["u_slip_proj_apparent_rms_mm"],
        "rel_ratio_uf_over_us_all": dall["rel_ratio_uf_over_us"],
        "ms_u_s_all_mm2": dall["ms_u_s_mm2"],
        "ms_u_m_all_mm2": dall["ms_u_m_mm2"],
        "ms_u_f_all_mm2": dall["ms_u_f_mm2"],
        "ms_u_slip_mat_all_mm2": dall["ms_u_slip_mat_mm2"],
        "cross_2um_uf_all_mm2": dall["cross_2um_uf_mm2"],
        "normal_bulge_s_mean_all_mm": dall["normal_bulge_s_mean_mm"],
        "normal_bulge_s_mean_central_mm": dcen["normal_bulge_s_mean_mm"],
        "normal_bulge_m_mean_central_mm": dcen["normal_bulge_m_mean_mm"],
        "normal_bulge_f_mean_central_mm": dcen["normal_bulge_f_mean_mm"],
        "f_pelvis_x_n": float(eq.f_pelvis_n[0]),
        "f_pelvis_y_n": float(eq.f_pelvis_n[1]),
        "f_pelvis_z_n": float(eq.f_pelvis_n[2]),
        "f_pelvis_norm_n": float(np.linalg.norm(eq.f_pelvis_n)),
        "m_pelvis_y_nm": float(eq.m_pelvis_nm[1]),
        "f_femur_x_n": float(eq.f_femur_n[0]),
        "f_femur_y_n": float(eq.f_femur_n[1]),
        "f_femur_z_n": float(eq.f_femur_n[2]),
        "f_femur_norm_n": float(np.linalg.norm(eq.f_femur_n)),
        "m_femur_y_nm": float(eq.m_femur_nm[1]),
        "f_total_z_n": float(ftot[2]),
        "identity_max_err_m": dall["identity_max_err_m"],
        "f1_hz": float(modal["freqs_hz"][0]) if modal is not None else np.nan,
        "f2_hz": float(modal["freqs_hz"][1]) if modal is not None else np.nan,
        "f3_hz": float(modal["freqs_hz"][2]) if modal is not None else np.nan,
        "f4_hz": float(modal["freqs_hz"][3]) if modal is not None else np.nan,
    }

    reg_rows = []
    for r_key in ("all",) + tuple(REGION_NAMES):
        rd = eq.decomposition[r_key]
        base_r = {
            "experiment_group": experiment_group,
            "condition_id": condition_id,
            "variant_id": variant_id,
            "q_hip_deg": eq.q_hip_deg,
            "activation": eq.activation,
            "region": r_key,
            "area_cm2": rd["area_cm2"],
        }
        # 3D total + normal row
        reg_rows.append({
            **base_r,
            "direction": "3D_total",
            "pelvis_rigid_rms_mm": rd["pelvis_rigid_rms_mm"],
            "u_s_rms_mm": rd["u_s_rms_mm"],
            "u_m_rms_mm": rd["u_m_rms_mm"],
            "u_f_rms_mm": rd["u_f_rms_mm"],
            "u_f_bulk_rms_mm": rd["u_f_bulk_rms_mm"],
            "u_slip_mat_rms_mm": rd["u_slip_mat_rms_mm"],
            "u_slip_proj_apparent_rms_mm": rd["u_slip_proj_apparent_rms_mm"],
            "rel_ratio_uf_over_us": rd["rel_ratio_uf_over_us"],
            "ms_u_s_mm2": rd["ms_u_s_mm2"],
            "ms_u_m_mm2": rd["ms_u_m_mm2"],
            "ms_u_f_mm2": rd["ms_u_f_mm2"],
            "ms_u_slip_mat_mm2": rd["ms_u_slip_mat_mm2"],
            "cross_2um_uf_mm2": rd["cross_2um_uf_mm2"],
            "normal_bulge_s_mean_mm": rd["normal_bulge_s_mean_mm"],
            "normal_bulge_s_rms_mm": rd["normal_bulge_s_rms_mm"],
            "normal_bulge_m_mean_mm": rd["normal_bulge_m_mean_mm"],
            "normal_bulge_f_mean_mm": rd["normal_bulge_f_mean_mm"],
        })
        for ax_k in ("x", "y", "z"):
            ad = rd["axes"][ax_k]
            reg_rows.append({
                **base_r,
                "direction": ax_k.upper(),
                "pelvis_rigid_rms_mm": 0.0,
                "u_s_rms_mm": ad["u_s_rms_mm"],
                "u_m_rms_mm": ad["u_m_rms_mm"],
                "u_f_rms_mm": ad["u_f_rms_mm"],
                "u_f_bulk_rms_mm": np.nan,
                "u_slip_mat_rms_mm": ad["u_slip_mat_rms_mm"],
                "u_slip_proj_apparent_rms_mm": np.nan,
                "rel_ratio_uf_over_us": float(np.sqrt(ad["ms_u_f_mm2"] / ad["ms_u_s_mm2"])) if ad["ms_u_s_mm2"] > 1e-18 else 0.0,
                "ms_u_s_mm2": ad["ms_u_s_mm2"],
                "ms_u_m_mm2": ad["ms_u_m_mm2"],
                "ms_u_f_mm2": ad["ms_u_f_mm2"],
                "ms_u_slip_mat_mm2": ad["u_slip_mat_rms_mm"] ** 2,
                "cross_2um_uf_mm2": ad["cross_2um_uf_mm2"],
                "normal_bulge_s_mean_mm": ad["mean_u_s_mm"],
                "normal_bulge_s_rms_mm": ad["u_s_rms_mm"],
                "normal_bulge_m_mean_mm": np.nan,
                "normal_bulge_f_mean_mm": np.nan,
            })

    return row, reg_rows


def _worker_g2_hip_branch(args: tuple) -> tuple[list[dict], list[dict]]:
    """Run either positive (>=0) or negative (<0) G2 hip sweep branch for one constitutive variant."""
    variant_id, fixed_act, branch_sign, hip_angles, cap_dv, cfg = args
    t_w = time.perf_counter()
    gp = GlutealGeometryParams.from_config(cfg)
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]
    mesh = generate_split_interface_gluteal_mesh(gp, **mesh_spec, capsule_transition_dv=cap_dv)
    spec = Stage2ConstitutiveSpec.from_config(cfg, variant_id)
    slv = Stage2FEM3DSolver(mesh, spec)
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    eq_q0_a0 = slv.solve_equilibrium_continuation(g_vec, q_hip_deg=0.0, activation=0.0)
    if fixed_act > 0.0:
        eq_origin = slv.solve_equilibrium_continuation(
            g_vec, q_hip_deg=0.0, activation=fixed_act, n_steps=2,
            x_start=eq_q0_a0.x_eq, q_hip_start_deg=0.0, activation_start=0.0,
        )
    else:
        eq_origin = eq_q0_a0

    results_by_q: dict[float, Stage2EquilibriumResult] = {}
    if branch_sign >= 0:
        results_by_q[0.0] = eq_origin
        qs = sorted([q for q in hip_angles if q > 0.0])
    else:
        qs = sorted([q for q in hip_angles if q < 0.0], reverse=True)

    x_prev = eq_origin.x_eq
    q_prev = 0.0
    for q_t in qs:
        n_st = max(1, int(np.ceil(abs(q_t - q_prev) / 10.0)))
        eq_q = slv.solve_equilibrium_continuation(
            g_vec, q_hip_deg=q_t, activation=fixed_act, n_steps=n_st,
            x_start=x_prev, q_hip_start_deg=q_prev, activation_start=fixed_act,
        )
        results_by_q[q_t] = eq_q
        x_prev = eq_q.x_eq
        q_prev = q_t

    sum_rows = []
    reg_rows = []
    for q_t in sorted(results_by_q.keys()):
        mod = slv.solve_modal(results_by_q[q_t].x_eq, activation=fixed_act, num_modes=4) if q_t in (-15.0, 0.0, 30.0) else None
        sr, rr = _flatten_equilibrium_summary(
            "G2_hip_sweep", f"G2_{variant_id}_a{fixed_act:.2f}_q{q_t:+.0f}",
            variant_id, spec.provenance_tier, results_by_q[q_t], modal=mod,
        )
        sum_rows.append(sr)
        reg_rows.extend(rr)
    print(f"  [G2 {variant_id} branch={'pos' if branch_sign>=0 else 'neg'}] done in {time.perf_counter()-t_w:.1f}s", flush=True)
    return sum_rows, reg_rows


def _worker_g3_activation_ablation(args: tuple) -> tuple[list[dict], list[dict]]:
    """Run G3 activation sweep + modal eigenfrequencies at q_hip = 0 or +20 deg for one L3 variant."""
    variant_id, q_hip, act_levels, cap_dv, cfg = args
    t_w = time.perf_counter()
    gp = GlutealGeometryParams.from_config(cfg)
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]
    mesh = generate_split_interface_gluteal_mesh(gp, **mesh_spec, capsule_transition_dv=cap_dv)
    spec = Stage2ConstitutiveSpec.from_config(cfg, variant_id)
    slv = Stage2FEM3DSolver(mesh, spec)
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    eq_0 = slv.solve_equilibrium_continuation(g_vec, q_hip_deg=0.0, activation=0.0)
    if abs(q_hip) > 1e-9:
        n_q = max(1, int(np.ceil(abs(q_hip) / 10.0)))
        eq_prev = slv.solve_equilibrium_continuation(
            g_vec, q_hip_deg=q_hip, activation=0.0, n_steps=n_q,
            x_start=eq_0.x_eq, q_hip_start_deg=0.0, activation_start=0.0,
        )
    else:
        eq_prev = eq_0

    sum_rows = []
    reg_rows = []
    cum_w_act = 0.0
    a_prev = 0.0

    for a_val in sorted(act_levels):
        if abs(a_val - a_prev) < 1e-12:
            eq_cur = eq_prev
        else:
            n_a = max(1, int(np.ceil(abs(a_val - a_prev) / 0.30)))
            eq_step = slv.solve_equilibrium_continuation(
                g_vec, q_hip_deg=q_hip, activation=a_val, n_steps=n_a,
                x_start=eq_prev.x_eq, q_hip_start_deg=q_hip, activation_start=a_prev,
            )
            cum_w_act += eq_step.active_work_j
            eq_cur = replace(eq_step, active_work_j=cum_w_act)
            eq_prev = eq_cur
            a_prev = a_val

        mod = slv.solve_modal(eq_cur.x_eq, activation=a_val, num_modes=6)
        sr, rr = _flatten_equilibrium_summary(
            "G3_activation_sweep", f"G3_{variant_id}_q{q_hip:+.0f}_a{a_val:.2f}",
            variant_id, spec.provenance_tier, eq_cur, modal=mod,
        )
        sum_rows.append(sr)
        reg_rows.extend(rr)

    print(f"  [G3 {variant_id} q={q_hip:+.0f}] done in {time.perf_counter()-t_w:.1f}s", flush=True)
    return sum_rows, reg_rows


def _run_skin_non_double_counting_audit(cfg: dict, cap_dv: float) -> list[dict]:
    """Requirement 5: Quantitative audit of pure adipose (650 Pa) + skin membrane vs lumped SetA (1850 Pa)."""
    gp = GlutealGeometryParams.from_config(cfg)
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    rows = []
    m_s1 = generate_gluteal_mesh(gp, **mesh_spec, elem_type="hex8_fbar")
    mat_s1 = build_material_configs(cfg, 5.586e-4, 4.810e-4)["L1_SetA_Then2012"]
    slv_s1 = FEM3DSolver.from_gluteal_mesh(m_s1, mat_s1)
    eq_s1 = slv_s1.solve_static_equilibrium(g_vec, tol_force_n=1e-8)
    mod_s1 = slv_s1.solve_modal_and_harmonic(eq_s1.x_eq, num_modes=4)
    rows.append({
        "audit_case": "Stage1_L1_SetA_LumpedSkinFat",
        "provenance_tier": "A",
        "skin_double_counted": False,
        "mu_fat_bulk_pa": 1850.0,
        "has_skin_membrane": False,
        "has_fascia_membrane": False,
        "interface_mode": "bonded_single_node",
        "total_mass_kg": eq_s1.total_mass_kg,
        "g0_u_s_rms_mm": eq_s1.decomposition["all"]["u_s_rms_mm"],
        "g0_u_f_rms_mm": eq_s1.decomposition["all"]["u_f_rms_mm"],
        "g0_rel_ratio_uf_us": eq_s1.decomposition["all"]["rel_ratio_uf_over_us"],
        "g0_u_slip_mat_rms_mm": 0.0,
        "f1_hz": float(mod_s1.freqs_hz[0]),
        "f2_hz": float(mod_s1.freqs_hz[1]),
    })

    m_s2 = generate_split_interface_gluteal_mesh(gp, **mesh_spec, capsule_transition_dv=cap_dv)
    base_tied = Stage2ConstitutiveSpec.from_config(cfg, "L2_Tied")
    audit_specs = [
        ("Stage2_PureAdipose_NoMembranes", False, replace(base_tied, variant_id="PureAdipose_NoMem", enable_fascia_membrane=False, enable_skin_membrane=False)),
        ("Stage2_L2_SkinOnly_PureAdipose", False, Stage2ConstitutiveSpec.from_config(cfg, "L2_SkinOnly_NoFascia")),
        ("Stage2_L2_Tied_PureAdipose", False, base_tied),
        ("Stage2_L2_Slip_PureAdipose", False, Stage2ConstitutiveSpec.from_config(cfg, "L2_Slip")),
        ("Stage2_L3_PasAniso_PureAdipose", False, Stage2ConstitutiveSpec.from_config(cfg, "L3_PasAniso")),
        ("Diagnostic_CatD_DoubleCounted_SetA1850_Plus_Skin", True, replace(base_tied, variant_id="DoubleCounted_Diagnostic", provenance_tier="D", mu_fat_pure=1850.0)),
    ]
    for label, is_dc, sp_obj in audit_specs:
        slv = Stage2FEM3DSolver(m_s2, sp_obj)
        eq = slv.solve_equilibrium_continuation(g_vec, q_hip_deg=0.0, activation=0.0)
        mod = slv.solve_modal(eq.x_eq, activation=0.0, num_modes=4)
        rows.append({
            "audit_case": label,
            "provenance_tier": sp_obj.provenance_tier,
            "skin_double_counted": is_dc,
            "mu_fat_bulk_pa": sp_obj.mu_fat_pure,
            "has_skin_membrane": sp_obj.enable_skin_membrane,
            "has_fascia_membrane": sp_obj.enable_fascia_membrane,
            "interface_mode": "sliding_35kPa_m" if sp_obj.k_int_tangent < 1e6 else "tied_50MPa_m",
            "total_mass_kg": slv.total_mass_kg,
            "g0_u_s_rms_mm": eq.decomposition["all"]["u_s_rms_mm"],
            "g0_u_f_rms_mm": eq.decomposition["all"]["u_f_rms_mm"],
            "g0_rel_ratio_uf_us": eq.decomposition["all"]["rel_ratio_uf_over_us"],
            "g0_u_slip_mat_rms_mm": eq.decomposition["all"]["u_slip_mat_rms_mm"],
            "f1_hz": float(mod["freqs_hz"][0]),
            "f2_hz": float(mod["freqs_hz"][1]),
        })
    return rows


def _worker_factorial_branch(args: tuple) -> list[tuple[str, Stage2EquilibriumResult, dict]]:
    """Evaluate one independent branch of the 2x2 factorial starting from pre-solved C00 x_eq."""
    branch_name, x_c00, q_target, a_fac, cap_dv, cfg = args
    t_b = time.perf_counter()
    gp = GlutealGeometryParams.from_config(cfg)
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]
    mesh = generate_split_interface_gluteal_mesh(gp, **mesh_spec, capsule_transition_dv=cap_dv)
    spec = Stage2ConstitutiveSpec.from_config(cfg, "L3_Full")
    slv = Stage2FEM3DSolver(mesh, spec)
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    out = []
    if branch_name == "c01_isometric":
        eq_75 = slv.solve_equilibrium_continuation(
            g_vec, q_hip_deg=0.0, activation=a_fac, n_steps=3,
            x_start=x_c00, q_hip_start_deg=0.0, activation_start=0.0,
        )
        mod_75 = slv.solve_modal(eq_75.x_eq, activation=a_fac, num_modes=4)
        eq_100_s = slv.solve_equilibrium_continuation(
            g_vec, q_hip_deg=0.0, activation=1.0, n_steps=1,
            x_start=eq_75.x_eq, q_hip_start_deg=0.0, activation_start=a_fac,
        )
        eq_100 = replace(eq_100_s, active_work_j=eq_75.active_work_j + eq_100_s.active_work_j)
        mod_100 = slv.solve_modal(eq_100.x_eq, activation=1.0, num_modes=4)
        out.append(("C01_q0_a0p75", eq_75, mod_75))
        out.append(("C01_q0_a1p00", eq_100, mod_100))
    else:
        n_q = max(2, int(np.ceil(abs(q_target) / 10.0)))
        eq_c10 = slv.solve_equilibrium_continuation(
            g_vec, q_hip_deg=q_target, activation=0.0, n_steps=n_q,
            x_start=x_c00, q_hip_start_deg=0.0, activation_start=0.0,
        )
        mod_c10 = slv.solve_modal(eq_c10.x_eq, activation=0.0, num_modes=4)
        eq_c11 = slv.solve_equilibrium_continuation(
            g_vec, q_hip_deg=q_target, activation=a_fac, n_steps=3,
            x_start=eq_c10.x_eq, q_hip_start_deg=q_target, activation_start=0.0,
        )
        mod_c11 = slv.solve_modal(eq_c11.x_eq, activation=a_fac, num_modes=4)
        tag = "flex30" if q_target > 0 else "ext15"
        out.append((f"C10_{tag}_a0", eq_c10, mod_c10))
        out.append((f"C11_{tag}_a0p75", eq_c11, mod_c11))

    print(f"  [Factorial {branch_name}] done in {time.perf_counter()-t_b:.1f}s", flush=True)
    return out


def _run_2x2_factorial_and_cache_fields(cfg: dict, cap_dv: float, cache_npz_path: Path) -> tuple[list[dict], list[dict], dict]:
    """Requirement 2: Parallel 2x2 factorial (C00, C10, C01, C11) on L3_Full under identical BCs + cache fields."""
    gp = GlutealGeometryParams.from_config(cfg)
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]
    mesh = generate_split_interface_gluteal_mesh(gp, **mesh_spec, capsule_transition_dv=cap_dv)
    spec = Stage2ConstitutiveSpec.from_config(cfg, "L3_Full")
    slv = Stage2FEM3DSolver(mesh, spec)
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    g23 = cfg["stage2"]["g2_g3_experiments"]
    q_flex = float(g23["factorial_hip_flex_deg"])   # +30 deg
    q_ext = float(g23["factorial_hip_ext_deg"])     # -15 deg
    a_fac = float(g23["factorial_activation"])      # 0.75

    eq_c00 = slv.solve_equilibrium_continuation(g_vec, q_hip_deg=0.0, activation=0.0)
    mod_c00 = slv.solve_modal(eq_c00.x_eq, activation=0.0, num_modes=4)

    b_tasks = [
        ("c01_isometric", eq_c00.x_eq, 0.0, a_fac, cap_dv, cfg),
        ("flex30", eq_c00.x_eq, q_flex, a_fac, cap_dv, cfg),
        ("ext15", eq_c00.x_eq, q_ext, a_fac, cap_dv, cfg),
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        b_lists = list(pool.map(_worker_factorial_branch, b_tasks))

    cells = [("C00_q0_a0", eq_c00, mod_c00)] + [item for sub in b_lists for item in sub]

    sum_rows = []
    reg_rows = []
    by_id = {}
    for cid, eq_obj, mod_obj in cells:
        sr, rr = _flatten_equilibrium_summary("G2_G3_factorial_2x2", cid, "L3_Full", spec.provenance_tier, eq_obj, modal=mod_obj)
        sum_rows.append(sr)
        reg_rows.extend(rr)
        by_id[cid] = (sr, eq_obj)

    def _compute_interaction(c00_k: str, c10_k: str, c01_k: str, c11_k: str) -> dict:
        s00, e00 = by_id[c00_k]
        s10, e10 = by_id[c10_k]
        s01, e01 = by_id[c01_k]
        s11, e11 = by_id[c11_k]
        s_ids = mesh.skin_node_ids
        inter_vec = e11.x_eq[s_ids] - e10.x_eq[s_ids] - e01.x_eq[s_ids] + e00.x_eq[s_ids]
        w = mesh.skin_patch_area
        inter_rms_mm = float(np.sqrt(np.sum(w * np.sum(inter_vec ** 2, axis=1)) / np.sum(w))) * 1e3
        metrics = [
            "u_s_rms_all_mm", "u_m_rms_all_mm", "u_f_rms_all_mm",
            "u_slip_mat_rms_all_mm", "normal_bulge_s_mean_central_mm",
            "f_pelvis_norm_n", "f_femur_norm_n", "m_femur_y_nm", "f1_hz",
        ]
        out = {"skin_vector_interaction_rms_mm": inter_rms_mm}
        for m in metrics:
            d_hip = float(s10[m] - s00[m])
            d_act = float(s01[m] - s00[m])
            inter = float(s11[m] - s10[m] - s01[m] + s00[m])
            out[m] = {
                "C00": float(s00[m]),
                "C10": float(s10[m]),
                "C01": float(s01[m]),
                "C11": float(s11[m]),
                "main_effect_hip": d_hip,
                "main_effect_activation": d_act,
                "interaction_C11_minus_C10_minus_C01_plus_C00": inter,
            }
        return out

    factorial_effects = {
        "flexion_30deg_a0p75": _compute_interaction("C00_q0_a0", "C10_flex30_a0", "C01_q0_a0p75", "C11_flex30_a0p75"),
        "extension_15deg_a0p75": _compute_interaction("C00_q0_a0", "C10_ext15_a0", "C01_q0_a0p75", "C11_ext15_a0p75"),
    }

    np.savez_compressed(
        cache_npz_path,
        nodes_ref=mesh.nodes_ref,
        x_c00=by_id["C00_q0_a0"][1].x_eq,
        x_c01_75=by_id["C01_q0_a0p75"][1].x_eq,
        x_c01_100=by_id["C01_q0_a1p00"][1].x_eq,
        x_c10_flex30=by_id["C10_flex30_a0"][1].x_eq,
        x_c11_flex30_75=by_id["C11_flex30_a0p75"][1].x_eq,
        x_c10_ext15=by_id["C10_ext15_a0"][1].x_eq,
        x_c11_ext15_75=by_id["C11_ext15_a0p75"][1].x_eq,
    )
    return sum_rows, reg_rows, factorial_effects


def run_all_g2_g3_experiments(phase: str = "all") -> dict:
    t0 = time.perf_counter()
    v01_dir = Path(__file__).resolve().parents[1]
    results_dir = v01_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(v01_dir / "config.yaml")

    g23 = cfg["stage2"]["g2_g3_experiments"]
    act_levels = [float(a) for a in g23["activation_levels"]]
    hip_angles = [float(q) for q in g23["hip_angles_deg"]]
    cap_dv = float(g23["capsule_transition_dv"])

    ckpt_dir = Path("/tmp/glute_stage2_ckpt")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if phase == "audit" or (phase == "all" and not (results_dir / "stage2_skin_non_double_counting_audit.csv").exists()):
        audit_rows = _run_skin_non_double_counting_audit(cfg, cap_dv)
        pd.DataFrame(audit_rows).to_csv(results_dir / "stage2_skin_non_double_counting_audit.csv", index=False)
        if phase == "audit":
            return {"phase": "audit", "wall_time_s": time.perf_counter() - t0}

    if phase in ("all", "g3"):
        g3_tasks = [
            ("L3_ActStiffOnly", 0.0, act_levels, cap_dv, cfg),
            ("L3_ActStressOnly", 0.0, act_levels, cap_dv, cfg),
            ("L3_Full", 0.0, act_levels, cap_dv, cfg),
            ("L3_Full", 20.0, act_levels, cap_dv, cfg),
        ]
        with ProcessPoolExecutor(max_workers=4) as pool:
            g3_res = list(pool.map(_worker_g3_activation_ablation, g3_tasks))
        pd.DataFrame([r for sr, _ in g3_res for r in sr]).to_csv(ckpt_dir / "g3_sum.csv", index=False)
        pd.DataFrame([r for _, rr in g3_res for r in rr]).to_csv(ckpt_dir / "g3_reg.csv", index=False)
        if phase == "g3":
            return {"phase": "g3", "wall_time_s": time.perf_counter() - t0}

    if phase in ("all", "factorial"):
        fac_sum, fac_reg, fac_effects = _run_2x2_factorial_and_cache_fields(
            cfg, cap_dv, results_dir / "_stage2_fields_cache.npz"
        )
        pd.DataFrame(fac_sum).to_csv(ckpt_dir / "fac_sum.csv", index=False)
        pd.DataFrame(fac_reg).to_csv(ckpt_dir / "fac_reg.csv", index=False)
        with open(ckpt_dir / "fac_effects.json", "w", encoding="utf-8") as f:
            json.dump(fac_effects, f)
        if phase == "factorial":
            return {"phase": "factorial", "wall_time_s": time.perf_counter() - t0}

    if phase in ("all", "g2_pos"):
        g2p_tasks = [
            ("L2_Tied", 0.0, +1, hip_angles, cap_dv, cfg),
            ("L2_Slip", 0.0, +1, hip_angles, cap_dv, cfg),
            ("L3_PasAniso", 0.0, +1, hip_angles, cap_dv, cfg),
            ("L3_Full", 0.5, +1, hip_angles, cap_dv, cfg),
        ]
        with ProcessPoolExecutor(max_workers=4) as pool:
            g2p_res = list(pool.map(_worker_g2_hip_branch, g2p_tasks))
        pd.DataFrame([r for sr, _ in g2p_res for r in sr]).to_csv(ckpt_dir / "g2p_sum.csv", index=False)
        pd.DataFrame([r for _, rr in g2p_res for r in rr]).to_csv(ckpt_dir / "g2p_reg.csv", index=False)
        if phase == "g2_pos":
            return {"phase": "g2_pos", "wall_time_s": time.perf_counter() - t0}

    if phase in ("all", "g2_neg"):
        g2n_tasks = [
            ("L2_Tied", 0.0, -1, hip_angles, cap_dv, cfg),
            ("L2_Slip", 0.0, -1, hip_angles, cap_dv, cfg),
            ("L3_PasAniso", 0.0, -1, hip_angles, cap_dv, cfg),
            ("L3_Full", 0.5, -1, hip_angles, cap_dv, cfg),
        ]
        with ProcessPoolExecutor(max_workers=4) as pool:
            g2n_res = list(pool.map(_worker_g2_hip_branch, g2n_tasks))
        pd.DataFrame([r for sr, _ in g2n_res for r in sr]).to_csv(ckpt_dir / "g2n_sum.csv", index=False)
        pd.DataFrame([r for _, rr in g2n_res for r in rr]).to_csv(ckpt_dir / "g2n_reg.csv", index=False)
        if phase == "g2_neg":
            return {"phase": "g2_neg", "wall_time_s": time.perf_counter() - t0}

    # Final merge across all completed sub-tables
    df_sum = pd.concat(
        [pd.read_csv(ckpt_dir / fn) for fn in ("g2p_sum.csv", "g2n_sum.csv", "g3_sum.csv", "fac_sum.csv")],
        ignore_index=True,
    )
    df_reg = pd.concat(
        [pd.read_csv(ckpt_dir / fn) for fn in ("g2p_reg.csv", "g2n_reg.csv", "g3_reg.csv", "fac_reg.csv")],
        ignore_index=True,
    )
    df_sum.to_csv(results_dir / "stage2_g2_g3_conditions_summary.csv", index=False)
    df_reg.to_csv(results_dir / "stage2_g2_g3_regional_3axis_decomposition.csv", index=False)

    audit_rows = pd.read_csv(results_dir / "stage2_skin_non_double_counting_audit.csv").to_dict(orient="records")
    with open(ckpt_dir / "fac_effects.json", "r", encoding="utf-8") as f:
        fac_effects = json.load(f)

    df_g3_q0 = df_sum[(df_sum["experiment_group"] == "G3_activation_sweep") & (df_sum["q_hip_deg"] == 0.0)]
    df_l2_slip_q0 = df_sum[(df_sum["experiment_group"] == "G2_hip_sweep") & (df_sum["variant_id"] == "L2_Slip") & (df_sum["q_hip_deg"] == 0.0)].iloc[0]
    df_pas_aniso_q0 = df_sum[(df_sum["experiment_group"] == "G2_hip_sweep") & (df_sum["variant_id"] == "L3_PasAniso") & (df_sum["q_hip_deg"] == 0.0)].iloc[0]

    mech_rows = []
    for a_val in act_levels:
        r_stiff = df_g3_q0[(df_g3_q0["variant_id"] == "L3_ActStiffOnly") & (np.isclose(df_g3_q0["activation"], a_val))].iloc[0]
        r_stress = df_g3_q0[(df_g3_q0["variant_id"] == "L3_ActStressOnly") & (np.isclose(df_g3_q0["activation"], a_val))].iloc[0]
        r_full = df_g3_q0[(df_g3_q0["variant_id"] == "L3_Full") & (np.isclose(df_g3_q0["activation"], a_val))].iloc[0]
        mech_rows.append({
            "activation": a_val,
            "passive_anisotropy_delta_bulge_central_mm": float(df_pas_aniso_q0["normal_bulge_s_mean_central_mm"] - df_l2_slip_q0["normal_bulge_s_mean_central_mm"]),
            "active_stiffening_only_delta_bulge_central_mm": float(r_stiff["normal_bulge_s_mean_central_mm"] - df_pas_aniso_q0["normal_bulge_s_mean_central_mm"]),
            "active_stress_only_delta_bulge_central_mm": float(r_stress["normal_bulge_s_mean_central_mm"] - df_pas_aniso_q0["normal_bulge_s_mean_central_mm"]),
            "full_l3_delta_bulge_central_mm": float(r_full["normal_bulge_s_mean_central_mm"] - df_pas_aniso_q0["normal_bulge_s_mean_central_mm"]),
            "f1_pas_aniso_hz": float(df_pas_aniso_q0["f1_hz"]),
            "f1_act_stiff_only_hz": float(r_stiff["f1_hz"]),
            "f1_act_stress_only_hz": float(r_stress["f1_hz"]),
            "f1_l3_full_hz": float(r_full["f1_hz"]),
            "active_work_stress_only_mj": float(r_stress["active_work_mj"]),
            "active_work_l3_full_mj": float(r_full["active_work_mj"]),
            "rel_ratio_uf_us_l3_full": float(r_full["rel_ratio_uf_over_us_all"]),
            "u_slip_mat_rms_l3_full_mm": float(r_full["u_slip_mat_rms_all_mm"]),
            "u_slip_proj_apparent_rms_l3_full_mm": float(r_full["u_slip_proj_apparent_rms_all_mm"]),
        })
    pd.DataFrame(mech_rows).to_csv(results_dir / "stage2_g3_mechanism_separation.csv", index=False)

    summary = {
        "wall_time_s": time.perf_counter() - t0,
        "n_condition_rows": int(len(df_sum)),
        "n_regional_3axis_rows": int(len(df_reg)),
        "max_decomposition_identity_err_m": float(df_sum["identity_max_err_m"].max()),
        "min_jacobian_det": float(df_sum["j_min"].min()),
        "skin_non_double_counting_audit": audit_rows,
        "factorial_2x2_effects": fac_effects,
        "g3_mechanism_separation_q0": mech_rows,
    }
    with open(results_dir / "stage2_g2_g3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("all", "audit", "g3", "factorial", "g2_pos", "g2_neg", "merge"), default="all")
    args = ap.parse_args()
    s = run_all_g2_g3_experiments(phase=args.phase)
    if args.phase != "all" and args.phase != "merge":
        print(f"G2/G3 Phase '{args.phase}' completed in {s['wall_time_s']:.2f}s", flush=True)
    else:
        print(f"G2/G3 finalized in {s['wall_time_s']:.2f}s | rows={s['n_condition_rows']} | j_min={s['min_jacobian_det']:.3f} | id_err={s['max_decomposition_identity_err_m']:.2e}", flush=True)
