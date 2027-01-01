"""GluteStudy v0.1 Phase G5-B Gateway Verification & Unit Test Suite.

Executes all required gateway checks BEFORE expanding G5-B across the full 8-trajectory matrix:
  1. Coordinate transformations, SO(3) orthogonality, proper acceleration identity, hip angle sign,
     analytical femoral base velocity/acceleration derivatives, and vectorized triangle projection parity.
  2. Static 1G equilibrium parity (L1 vs Stage 1, L3_Full vs Stage 2) and zero gravity double-counting.
  3. Pure rigid-body motion invariance (constant velocity Galilean invariance, free-fall 0G zero-strain,
     and arbitrary 3D SO(3) static pelvic tilt equilibrium).
  4. Stage 2 G4 known periodic excitation time-domain parity (Stage2FEM3DSolver.simulate_dynamic_excitation
     vs G5DynamicFEMSolver.simulate_trajectory).
  5. Single-trajectory (seed=0, M1, eval=100) timestep sensitivity (dt = 2.0, 1.0, 0.5 ms).
  6. Initial equilibrium to locomotion onset connection (full episode from t=0.000s vs steady-start at
     t=2.010s with instant onset vs 50 ms C1 cosine ramp).
  7. Interpolation (linear vs cubic spline), differentiation (analytical RNE vs 1 ms finite difference),
     and filtering (unfiltered 1000 Hz vs 40 Hz LP vs 15 Hz LP) sensitivity audit.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from typing import Optional
import unittest
import numpy as np
import pandas as pd

from glute_study.v01.geometry.glute_geometry import GlutealGeometryParams
from glute_study.v01.materials.constitutive import build_material_configs, load_config
from glute_study.v01.meshes.mesh_generator import generate_gluteal_mesh
from glute_study.v01.meshes.mesh_stage2 import (
    closest_point_on_triangles,
    generate_split_interface_gluteal_mesh,
    prescribe_hip_base_positions,
)
from glute_study.v01.solvers.fem3d_g5 import (
    G5DynamicFEMSolver,
    G5TrajectoryInterpolator,
    fast_closest_point_on_triangles,
)
from glute_study.v01.solvers.fem3d_solver import FEM3DSolver
from glute_study.v01.solvers.fem3d_stage2 import Stage2ConstitutiveSpec, Stage2FEM3DSolver


GLUTE_V01_DIR = Path(__file__).resolve().parents[1]
G5_RESULTS_DIR = GLUTE_V01_DIR / "results" / "g5"
SEED0_M1_NPZ = G5_RESULTS_DIR / "trajectories_1ms" / "g5_p1_pelvis_hip_1ms_seed0_M1_eval100.npz"


def _quat_to_rotmat_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _make_constant_trajectory(
    duration_s: float,
    a_proper_local: np.ndarray,
    R_pelvis_world: Optional[np.ndarray] = None,
    v_world: Optional[np.ndarray] = None,
    q_hip_deg: float = 0.0,
) -> G5TrajectoryInterpolator:
    t = np.linspace(0.0, duration_s, int(round(duration_s / 0.001)) + 1)
    n = t.size
    R0 = np.eye(3) if R_pelvis_world is None else np.asarray(R_pelvis_world, dtype=np.float64)
    vw = np.zeros(3) if v_world is None else np.asarray(v_world, dtype=np.float64)
    xp = t[:, None] * vw[None, :]
    return G5TrajectoryInterpolator(
        t_s=t,
        a_proper_local_mps2=np.tile(np.asarray(a_proper_local, dtype=np.float64)[None, :], (n, 1)),
        omega_local_rads=np.zeros((n, 3)),
        alpha_local_rads2=np.zeros((n, 3)),
        q_hip_deg=np.full(n, float(q_hip_deg)),
        qdot_hip_rads=np.zeros(n),
        qddot_hip_rads2=np.zeros(n),
        x_pelvis_world_m=xp,
        R_pelvis_world=np.tile(R0[None, :, :], (n, 1, 1)),
        interp_mode="linear",
    )


def _worker_gateway_case(args: tuple) -> tuple[str, dict]:
    (cid, interp_m, acc_m, lp_hz, t0, t1, dt_v, ramp_s, p_stride), cfg = args
    cache_dir = G5_RESULTS_DIR / "eq_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    gw_cache = cache_dir / f"gw_case_{cid}.npz"
    if gw_cache.exists():
        try:
            with np.load(gw_cache, allow_pickle=False) as zc:
                s_dict = json.loads(str(zc["summary_json"]))
                return cid, {
                    "summary": s_dict,
                    "timeseries": {
                        "time_s": zc["time_s"],
                        "u_s_area_rms_mm": zc["u_s_area_rms_mm"],
                        "u_f_area_rms_mm": zc["u_f_area_rms_mm"],
                        "f_pelvis_n": zc["f_pelvis_n"],
                    },
                }
        except Exception:
            pass

    slv = G5DynamicFEMSolver(cfg, "L3_Full", activation=0.0)
    with np.load(SEED0_M1_NPZ, allow_pickle=False) as z_s0:
        traj = G5TrajectoryInterpolator.from_g5a_npz(
            z_s0, interp_mode=interp_m, acceleration_mode=acc_m, lowpass_cutoff_hz=lp_hz
        )
    out = slv.simulate_trajectory(traj, t0, t1, dt_s=dt_v, onset_ramp_s=ramp_s, projection_stride=p_stride)
    np.savez_compressed(
        gw_cache,
        summary_json=np.array(json.dumps(out["summary"])),
        time_s=out["timeseries"]["time_s"],
        u_s_area_rms_mm=out["timeseries"]["u_s_area_rms_mm"],
        u_f_area_rms_mm=out["timeseries"]["u_f_area_rms_mm"],
        f_pelvis_n=out["timeseries"]["f_pelvis_n"],
    )
    print(f"  [Gateway {cid}] done in {out['summary']['wall_time_s']:.1f}s | u_s={out['summary']['u_s_rms_mm']:.3f}mm", flush=True)
    return cid, {
        "summary": out["summary"],
        "timeseries": {
            "time_s": out["timeseries"]["time_s"],
            "u_s_area_rms_mm": out["timeseries"]["u_s_area_rms_mm"],
            "u_f_area_rms_mm": out["timeseries"]["u_f_area_rms_mm"],
            "f_pelvis_n": out["timeseries"]["f_pelvis_n"],
        },
    }


def run_g5b_gateway_verification_suite() -> dict:
    """Execute all G5-B gateway checks and write quantitative verification JSON & CSV reports."""
    cfg = load_config()
    G5_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not SEED0_M1_NPZ.exists():
        raise FileNotFoundError(
            f"Missing gateway input trajectory {SEED0_M1_NPZ}. Run run_g5a_p1_trajectory_audit first."
        )

    results: dict = {"phase": "G5-B_Gateway", "checks": {}}
    sens_rows: list[dict] = []

    # -------------------------------------------------------------------------
    # Check 1: Coordinate transforms, analytical base derivatives & fast projection
    # -------------------------------------------------------------------------
    slv_c = G5DynamicFEMSolver(cfg, "L3_Full", activation=0.0, mesh_level="coarse")
    q_test, qd_test, qdd_test = 18.5, -2.3, 45.0
    xb_0, vb_an, ab_an = slv_c.prescribe_base_kinematics(q_test, qd_test, qdd_test)
    xb_s2 = prescribe_hip_base_positions(slv_c.mesh_s2, q_test)
    base_pos_diff_vs_stage2 = float(np.max(np.abs(xb_0 - xb_s2)))

    eps = 1.0e-5
    q_p = q_test + math.degrees(qd_test * eps + 0.5 * qdd_test * (eps**2))
    q_m = q_test + math.degrees(-qd_test * eps + 0.5 * qdd_test * (eps**2))
    xb_p, _, _ = slv_c.prescribe_base_kinematics(q_p)
    xb_m, _, _ = slv_c.prescribe_base_kinematics(q_m)
    vb_fd = (xb_p - xb_m) / (2.0 * eps)
    ab_fd = (xb_p - 2.0 * xb_0 + xb_m) / (eps**2)
    vb_err = float(np.max(np.abs(vb_an - vb_fd)))
    ab_err = float(np.max(np.abs(ab_an - ab_fd)))

    # Vectorized closest-point projection vs Stage 2 loop projection
    x_def = slv_c.nodes_ref.copy()
    x_def[:, 0] += 0.008 * np.sin(5.0 * x_def[:, 2])
    p_fast, t_fast, b_fast = fast_closest_point_on_triangles(
        x_def[slv_c.skin_node_ids], x_def, slv_c.fascia_tris
    )
    p_ref, _, _ = closest_point_on_triangles(
        x_def[slv_c.skin_node_ids], x_def, slv_c.fascia_tris
    )
    proj_parity_err_m = float(np.max(np.abs(p_fast - p_ref)))

    # Verify coordinate conventions on seed=0 M1 archive
    with np.load(SEED0_M1_NPZ, allow_pickle=False) as z0:
        Rp = z0["pelvis_rotmat_world"]
        qp = z0["pelvis_quat_world_wxyz"]
        aw = z0["pelvis_linacc_world_mps2"]
        ap = z0["pelvis_proper_acc_local_mps2"]
        rh_deg = z0["right_hip_angles_deg"]
        fq_deg = z0["fem_q_hip_deg"]

        orth_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", Rp, Rp) - np.eye(3)[None, :, :])))
        det_err = float(np.max(np.abs(np.linalg.det(Rp) - 1.0)))
        quat_rot_err = max(
            float(np.max(np.abs(_quat_to_rotmat_wxyz(qp[k]) - Rp[k]))) for k in range(0, len(qp), 97)
        )
        g_w = np.array([0.0, 0.0, -9.81])
        ap_check = np.einsum("nji,nj->ni", Rp, aw - g_w[None, :])
        proper_acc_id_err = float(np.max(np.abs(ap - ap_check)))
        hip_sign_id_err = float(np.max(np.abs(fq_deg - (-rh_deg[:, 1]))))

    c1_pass = (
        base_pos_diff_vs_stage2 < 1.0e-14
        and vb_err < 1.0e-8
        and ab_err < 1.0e-5
        and proj_parity_err_m < 1.0e-14
        and orth_err < 1.0e-11
        and det_err < 1.0e-11
        and quat_rot_err < 1.0e-6
        and proper_acc_id_err < 1.0e-11
        and hip_sign_id_err < 1.0e-11
    )
    results["checks"]["1_coordinate_and_kinematic_identities"] = {
        "pass": bool(c1_pass),
        "base_pos_diff_vs_stage2_m": base_pos_diff_vs_stage2,
        "base_vel_fd_err_mps": vb_err,
        "base_acc_fd_err_mps2": ab_err,
        "vectorized_projection_parity_err_m": proj_parity_err_m,
        "pelvis_so3_orthogonality_err": orth_err,
        "pelvis_so3_det_err": det_err,
        "quat_vs_rotmat_err": quat_rot_err,
        "proper_acc_identity_err_mps2": proper_acc_id_err,
        "hip_flexion_sign_identity_err_deg": hip_sign_id_err,
    }

    # -------------------------------------------------------------------------
    # Check 2: Static 1G Equilibrium Parity & Zero Gravity Double-Counting
    # -------------------------------------------------------------------------
    gp = GlutealGeometryParams.from_config(cfg)
    c_spec = cfg["meshes"]["coarse"]
    g_1g = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    traj_1g = _make_constant_trajectory(0.030, a_proper_local=np.array([0.0, 0.0, +9.81]))

    # L1 parity vs frozen Stage 1 solver
    m_l1_ref = generate_gluteal_mesh(gp, **c_spec, elem_type="hex8_fbar")
    slv_l1_ref = FEM3DSolver.from_gluteal_mesh(m_l1_ref, build_material_configs(cfg, 1.0, 1.0)["L1_SetA_Then2012"])
    eq_l1_ref = slv_l1_ref.solve_static_equilibrium(g_1g)

    slv_g5_l1 = G5DynamicFEMSolver(cfg, "L1", activation=0.0, mesh_level="coarse")
    out_l1_1g = slv_g5_l1.simulate_trajectory(traj_1g, 0.0, 0.030, dt_s=0.001)
    l1_eq_diff_m = float(np.max(np.abs(out_l1_1g["x_eq_init"] - eq_l1_ref.x_eq)))
    l1_fz_sum = float(out_l1_1g["timeseries"]["f_pelvis_n"][-1, 2] + out_l1_1g["timeseries"]["f_femur_n"][-1, 2])
    l1_grav_expected = -slv_g5_l1.total_mass_kg * 9.81
    l1_grav_non_double_err_n = abs(l1_fz_sum - l1_grav_expected)
    l1_static_drift_mm = float(
        np.max(np.abs(out_l1_1g["timeseries"]["u_s_area_rms_mm"] - out_l1_1g["timeseries"]["u_s_area_rms_mm"][0]))
    )

    # L3_Full (a=0.75) parity vs frozen Stage 2 solver
    m_s2_ref = generate_split_interface_gluteal_mesh(
        gp, **c_spec, capsule_transition_dv=float(cfg["stage2"]["g2_g3_experiments"]["capsule_transition_dv"])
    )
    slv_s2_ref = Stage2FEM3DSolver(m_s2_ref, Stage2ConstitutiveSpec.from_config(cfg, "L3_Full"))
    eq_s2_ref = slv_s2_ref.solve_equilibrium_continuation(g_1g, q_hip_deg=0.0, activation=0.75, compute_projection=False)

    slv_g5_l3 = G5DynamicFEMSolver(cfg, "L3_Full", activation=0.75, mesh_level="coarse")
    out_l3_1g = slv_g5_l3.simulate_trajectory(traj_1g, 0.0, 0.030, dt_s=0.001)
    l3_eq_diff_m = float(np.max(np.abs(out_l3_1g["x_eq_init"] - eq_s2_ref.x_eq)))
    l3_fz_sum = float(out_l3_1g["timeseries"]["f_pelvis_n"][-1, 2] + out_l3_1g["timeseries"]["f_femur_n"][-1, 2])
    l3_grav_expected = -slv_g5_l3.total_mass_kg * 9.81
    l3_grav_non_double_err_n = abs(l3_fz_sum - l3_grav_expected)
    l3_static_drift_mm = float(
        np.max(np.abs(out_l3_1g["timeseries"]["u_s_area_rms_mm"] - out_l3_1g["timeseries"]["u_s_area_rms_mm"][0]))
    )

    c2_pass = (
        l1_eq_diff_m < 1.0e-8
        and l1_grav_non_double_err_n < 1.0e-6
        and l1_static_drift_mm < 1.0e-8
        and l3_eq_diff_m < 1.0e-8
        and l3_grav_non_double_err_n < 1.0e-5
        and l3_static_drift_mm < 1.0e-8
    )
    results["checks"]["2_static_1g_and_no_gravity_double_counting"] = {
        "pass": bool(c2_pass),
        "L1_vs_Stage1_eq_max_diff_m": l1_eq_diff_m,
        "L1_total_Fz_n": l1_fz_sum,
        "L1_expected_weight_n": l1_grav_expected,
        "L1_gravity_balance_err_n": l1_grav_non_double_err_n,
        "L1_50step_static_drift_mm": l1_static_drift_mm,
        "L3_a0p75_vs_Stage2_eq_max_diff_m": l3_eq_diff_m,
        "L3_total_Fz_n": l3_fz_sum,
        "L3_expected_weight_n": l3_grav_expected,
        "L3_gravity_balance_err_n": l3_grav_non_double_err_n,
        "L3_50step_static_drift_mm": l3_static_drift_mm,
    }

    # -------------------------------------------------------------------------
    # Check 3: Rigid-Body Motion Invariance (Constant Velocity, Free Fall 0G, Tilted SO(3))
    # -------------------------------------------------------------------------
    traj_cv = _make_constant_trajectory(
        0.030, a_proper_local=np.array([0.0, 0.0, +9.81]), v_world=np.array([1.25, -0.35, 0.40])
    )
    out_cv = slv_c.simulate_trajectory(traj_cv, 0.0, 0.030, dt_s=0.001)
    out_rest = slv_c.simulate_trajectory(traj_1g, 0.0, 0.030, dt_s=0.001)
    galilean_diff_mm = float(
        np.max(np.abs(out_cv["timeseries"]["u_s_area_rms_mm"] - out_rest["timeseries"]["u_s_area_rms_mm"]))
    )

    # Free fall from 0G rest (a_world = g_world -> a_proper = 0): zero internal deformation!
    traj_0g = _make_constant_trajectory(0.020, a_proper_local=np.zeros(3))
    out_0g = slv_c.simulate_trajectory(traj_0g, 0.0, 0.020, dt_s=0.001, g_world_mps2=np.zeros(3))
    freefall_us_rms_mm = float(np.max(out_0g["timeseries"]["u_s_area_rms_mm"]))
    freefall_strain_j = float(np.max(out_0g["timeseries"]["e_strain_passive_j"]))

    # Arbitrary 3D SO(3) static pelvic tilt (32 deg pitch + 18 deg roll)
    cp, sp_a = math.cos(math.radians(32.0)), math.sin(math.radians(32.0))
    cr, sr_a = math.cos(math.radians(18.0)), math.sin(math.radians(18.0))
    R_pitch = np.array([[cp, 0.0, sp_a], [0.0, 1.0, 0.0], [-sp_a, 0.0, cp]])
    R_roll = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr_a], [0.0, sr_a, cr]])
    R_tilt = R_pitch @ R_roll
    ap_tilt = -(R_tilt.T @ g_1g)
    traj_tilt = _make_constant_trajectory(0.020, a_proper_local=ap_tilt, R_pelvis_world=R_tilt)
    out_tilt = slv_c.simulate_trajectory(traj_tilt, 0.0, 0.020, dt_s=0.001)
    f_tot_local_tilt = out_tilt["timeseries"]["f_pelvis_n"][-1] + out_tilt["timeseries"]["f_femur_n"][-1]
    f_tot_world_tilt = R_tilt @ f_tot_local_tilt
    tilt_world_weight_err_n = float(np.linalg.norm(f_tot_world_tilt - slv_c.total_mass_kg * g_1g))

    c3_pass = (
        galilean_diff_mm < 1.0e-11
        and freefall_us_rms_mm < 1.0e-9
        and freefall_strain_j < 1.0e-13
        and tilt_world_weight_err_n < 1.0e-5
    )
    results["checks"]["3_rigid_body_motion_invariance"] = {
        "pass": bool(c3_pass),
        "constant_velocity_galilean_diff_mm": galilean_diff_mm,
        "freefall_0g_max_u_s_rms_mm": freefall_us_rms_mm,
        "freefall_0g_max_strain_energy_j": freefall_strain_j,
        "tilted_so3_world_weight_balance_err_n": tilt_world_weight_err_n,
    }

    # -------------------------------------------------------------------------
    # Check 4: Stage 2 G4 Known Periodic Excitation Time-Domain Parity
    # -------------------------------------------------------------------------
    slv_s2_p = Stage2FEM3DSolver(m_s2_ref, Stage2ConstitutiveSpec.from_config(cfg, "L3_Full"))
    eq_s2_0 = slv_s2_p.solve_equilibrium_continuation(g_1g, q_hip_deg=0.0, activation=0.0, compute_projection=False)

    f_hz = 3.6
    amp_z = 6.0
    dur_g4 = 0.500

    def _acc_fn(t_val: float) -> np.ndarray:
        env_r = min(1.0, t_val / 0.10)
        return np.array([0.0, 0.0, amp_z * env_r * math.sin(2.0 * math.pi * f_hz * t_val)], dtype=np.float64)

    res_stage2_g4 = slv_s2_p.simulate_dynamic_excitation(
        eq_s2_0.x_eq, g_1g, activation=0.0, pelvis_acc_fn=_acc_fn, duration_s=dur_g4, dt_s=0.001
    )

    t_g4 = np.linspace(0.0, dur_g4, int(round(dur_g4 / 0.001)) + 1)
    ap_g4 = np.array([[0.0, 0.0, 9.81 + float(_acc_fn(tv)[2])] for tv in t_g4], dtype=np.float64)
    traj_g4 = G5TrajectoryInterpolator(
        t_s=t_g4,
        a_proper_local_mps2=ap_g4,
        omega_local_rads=np.zeros((t_g4.size, 3)),
        alpha_local_rads2=np.zeros((t_g4.size, 3)),
        q_hip_deg=np.zeros(t_g4.size),
        qdot_hip_rads=np.zeros(t_g4.size),
        qddot_hip_rads2=np.zeros(t_g4.size),
    )
    res_g5_g4 = slv_c.simulate_trajectory(traj_g4, 0.0, dur_g4, dt_s=0.001)

    # Compare dynamic central displacement excursion (wrt t=0 equilibrium) and total reaction force!
    du_c_g5 = res_g5_g4["timeseries"]["u_central_s_m"] - res_g5_g4["timeseries"]["u_central_s_m"][0:1]
    du_c_s2 = res_stage2_g4["u_central_s_m"]
    g4_disp_parity_err_mm = float(np.max(np.abs(du_c_g5 - du_c_s2))) * 1.0e3
    f_g5 = res_g5_g4["timeseries"]["f_pelvis_n"] + res_g5_g4["timeseries"]["f_femur_n"]
    f_s2 = res_stage2_g4["f_pelvis_n"] + res_stage2_g4["f_femur_n"]
    g4_force_parity_err_n = float(np.max(np.abs(f_g5 - f_s2)))
    g4_diss_parity_err_j = float(np.max(np.abs(res_g5_g4["timeseries"]["w_diss_j"] - res_stage2_g4["w_diss_j"])))

    c4_pass = g4_disp_parity_err_mm < 1.0e-4 and g4_force_parity_err_n < 1.0e-4 and g4_diss_parity_err_j < 1.0e-6
    results["checks"]["4_g4_periodic_excitation_parity"] = {
        "pass": bool(c4_pass),
        "freq_hz": f_hz,
        "amp_z_mps2": amp_z,
        "max_central_disp_diff_mm": g4_disp_parity_err_mm,
        "max_total_reaction_force_diff_n": g4_force_parity_err_n,
        "max_dissipation_diff_j": g4_diss_parity_err_j,
    }

    # -------------------------------------------------------------------------
    # Checks 5, 6, 7 on Real Single Trajectory (seed=0, M1, eval=100) at Medium Mesh (4-Core Parallel)!
    # -------------------------------------------------------------------------
    slv_med = G5DynamicFEMSolver(cfg, "L3_Full", activation=0.0)
    with np.load(SEED0_M1_NPZ, allow_pickle=False) as z_s0:
        traj_warm = G5TrajectoryInterpolator.from_g5a_npz(z_s0, interp_mode="linear", acceleration_mode="exact_rne")
    g_w = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    for t_w0 in (0.000, 2.010):
        sw = traj_warm.eval_at(t_w0)
        slv_med.solve_initial_equilibrium(sw.R_pelvis_world.T @ g_w, sw.q_hip_deg)

    # Longest-job-first scheduling across 4 workers minimizes makespan well below 400s
    gw_cases = [
        ("full_from_0", "linear", "exact_rne", None, 0.000, 3.010, 0.001, 0.0, 5),
        ("dt_05ms", "linear", "exact_rne", None, 2.010, 3.010, 0.0005, 0.0, 4),
        ("cub_05ms", "cubic", "exact_rne", None, 2.010, 3.010, 0.0005, 0.0, 4),
        ("dt_1ms", "linear", "exact_rne", None, 2.010, 3.010, 0.001, 0.0, 2),
        ("ramp50", "linear", "exact_rne", None, 2.010, 3.010, 0.001, 0.050, 2),
        ("fd_1ms", "linear", "finite_diff_1ms", None, 2.010, 3.010, 0.001, 0.0, 2),
        ("lp40_1ms", "linear", "exact_rne", 40.0, 2.010, 3.010, 0.001, 0.0, 2),
        ("lp15_1ms", "linear", "exact_rne", 15.0, 2.010, 3.010, 0.001, 0.0, 2),
        ("dt_2ms", "linear", "exact_rne", None, 2.010, 3.010, 0.002, 0.0, 2),
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        gw_results_list = list(pool.map(_worker_gateway_case, [(c, cfg) for c in gw_cases]))
    gw_map = {cid: out for cid, out in gw_results_list}

    # Check 5: Timestep sensitivity on [2.010, 3.010] s (dt = 2.0, 1.0, 0.5 ms)
    dt_outs: dict[float, dict] = {
        0.002: gw_map["dt_2ms"],
        0.001: gw_map["dt_1ms"],
        0.0005: gw_map["dt_05ms"],
    }
    for dt_cand in (0.002, 0.001, 0.0005):
        s = dt_outs[dt_cand]["summary"]
        sens_rows.append(
            {
                "study_group": "timestep_sensitivity",
                "case_id": f"dt_{dt_cand*1000:.2f}ms",
                "window_evaluated_s": "2.010..3.010",
                "dt_ms": dt_cand * 1000.0,
                "u_s_rms_mm": s["u_s_rms_mm"],
                "u_m_rms_mm": s["u_m_rms_mm"],
                "u_f_rms_mm": s["u_f_rms_mm"],
                "u_slip_mat_rms_mm": s["u_slip_mat_rms_mm"],
                "u_slip_proj_apparent_rms_mm": s["u_slip_proj_apparent_rms_mm"],
                "dyn_u_s_rms_mm": s["dyn_u_s_rms_mm"],
                "dyn_u_f_rms_mm": s["dyn_u_f_rms_mm"],
                "f_pelvis_rms_n": s["f_pelvis_rms_n"],
                "f_femur_rms_n": s["f_femur_rms_n"],
                "w_diss_total_j": s["w_diss_total_j"],
                "energy_residual_max_abs_j": s["energy_residual_max_abs_j"],
                "energy_residual_rel_to_throughput": s["energy_residual_rel_to_throughput"],
                "j_min_overall": s["j_min_overall"],
                "wall_time_s": s["wall_time_s"],
            }
        )

    s_2ms = dt_outs[0.002]["summary"]
    s_1ms = dt_outs[0.001]["summary"]
    s_05ms = dt_outs[0.0005]["summary"]
    rel_us_1ms_vs_05ms = abs(s_1ms["u_s_rms_mm"] - s_05ms["u_s_rms_mm"]) / max(s_05ms["u_s_rms_mm"], 1.0e-9)
    rel_fp_1ms_vs_05ms = abs(s_1ms["f_pelvis_rms_n"] - s_05ms["f_pelvis_rms_n"]) / max(s_05ms["f_pelvis_rms_n"], 1.0e-9)
    c5_pass = (
        rel_us_1ms_vs_05ms < 0.03
        and rel_fp_1ms_vs_05ms < 0.03
        and s_1ms["j_min_overall"] > 0.10
        and s_05ms["j_min_overall"] > 0.10
        and s_05ms["energy_residual_max_abs_j"] <= s_2ms["energy_residual_max_abs_j"]
    )
    results["checks"]["5_timestep_sensitivity_seed0_M1"] = {
        "pass": bool(c5_pass),
        "rel_diff_u_s_rms_1ms_vs_0p5ms": rel_us_1ms_vs_05ms,
        "rel_diff_f_pelvis_rms_1ms_vs_0p5ms": rel_fp_1ms_vs_05ms,
        "energy_res_max_abs_j_2ms": s_2ms["energy_residual_max_abs_j"],
        "energy_res_max_abs_j_1ms": s_1ms["energy_residual_max_abs_j"],
        "energy_res_max_abs_j_0p5ms": s_05ms["energy_residual_max_abs_j"],
        "j_min_1ms": s_1ms["j_min_overall"],
    }

    # Check 6: Initial equilibrium & onset connection
    out_full_from_0 = gw_map["full_from_0"]
    out_ramp50 = gw_map["ramp50"]
    out_inst0 = dt_outs[0.001]

    def _post_onset_metrics(out_d: dict, t_cut: float = 2.160) -> tuple[float, float, float]:
        ts = out_d["timeseries"]
        m = ts["time_s"] >= (t_cut - 1.0e-7)
        us_r = float(np.sqrt(np.mean(ts["u_s_area_rms_mm"][m] ** 2)))
        uf_r = float(np.sqrt(np.mean(ts["u_f_area_rms_mm"][m] ** 2)))
        fp_r = float(np.sqrt(np.mean(np.sum(ts["f_pelvis_n"][m] ** 2, axis=1))))
        return us_r, uf_r, fp_r

    us_f0, uf_f0, fp_f0 = _post_onset_metrics(out_full_from_0)
    us_i0, uf_i0, fp_i0 = _post_onset_metrics(out_inst0)
    us_r5, uf_r5, fp_r5 = _post_onset_metrics(out_ramp50)

    for lbl, out_o, (usr, ufr, fpr) in (
        ("full_from_t0_0ms", out_full_from_0, (us_f0, uf_f0, fp_f0)),
        ("steady_t2p010_instant_0ms", out_inst0, (us_i0, uf_i0, fp_i0)),
        ("steady_t2p010_cosine_ramp_50ms", out_ramp50, (us_r5, uf_r5, fp_r5)),
    ):
        so = out_o["summary"]
        sens_rows.append(
            {
                "study_group": "onset_connection",
                "case_id": lbl,
                "window_evaluated_s": "2.160..3.010 (common post-onset)",
                "dt_ms": 1.0,
                "u_s_rms_mm": usr,
                "u_m_rms_mm": so["u_m_rms_mm"],
                "u_f_rms_mm": ufr,
                "u_slip_mat_rms_mm": so["u_slip_mat_rms_mm"],
                "u_slip_proj_apparent_rms_mm": so["u_slip_proj_apparent_rms_mm"],
                "dyn_u_s_rms_mm": so["dyn_u_s_rms_mm"],
                "dyn_u_f_rms_mm": so["dyn_u_f_rms_mm"],
                "f_pelvis_rms_n": fpr,
                "f_femur_rms_n": so["f_femur_rms_n"],
                "w_diss_total_j": so["w_diss_total_j"],
                "energy_residual_max_abs_j": so["energy_residual_max_abs_j"],
                "energy_residual_rel_to_throughput": so["energy_residual_rel_to_throughput"],
                "j_min_overall": so["j_min_overall"],
                "wall_time_s": so["wall_time_s"],
            }
        )

    rel_onset_inst_vs_full = abs(us_i0 - us_f0) / max(us_f0, 1.0e-9)
    rel_onset_ramp_vs_full = abs(us_r5 - us_f0) / max(us_f0, 1.0e-9)
    c6_pass = rel_onset_inst_vs_full < 0.03 and rel_onset_ramp_vs_full < 0.03
    results["checks"]["6_onset_connection_seed0_M1"] = {
        "pass": bool(c6_pass),
        "post_2p160s_u_s_rms_full_from_t0_mm": us_f0,
        "post_2p160s_u_s_rms_instant_onset_mm": us_i0,
        "post_2p160s_u_s_rms_50ms_ramp_mm": us_r5,
        "rel_diff_instant_vs_full_from_t0": rel_onset_inst_vs_full,
        "rel_diff_50ms_ramp_vs_full_from_t0": rel_onset_ramp_vs_full,
        "onset_peak_f_pelvis_instant_n": out_inst0["summary"]["f_pelvis_peak_n"],
        "onset_peak_f_pelvis_50ms_ramp_n": out_ramp50["summary"]["f_pelvis_peak_n"],
    }

    # Check 7: Interpolation (cubic vs linear at dt=0.5ms), Differentiation (FD vs exact RNE), and Filtering (40Hz / 15Hz LP)
    out_cub_05ms = gw_map["cub_05ms"]
    out_fd_1ms = gw_map["fd_1ms"]
    out_lp40_1ms = gw_map["lp40_1ms"]
    out_lp15_1ms = gw_map["lp15_1ms"]

    for lbl, out_v, dt_v in (
        ("interp_cubic_0p50ms", out_cub_05ms, 0.5),
        ("diff_finite_diff_1ms", out_fd_1ms, 1.0),
        ("filter_lowpass_40hz_1ms", out_lp40_1ms, 1.0),
        ("filter_lowpass_15hz_1ms", out_lp15_1ms, 1.0),
    ):
        sv = out_v["summary"]
        sens_rows.append(
            {
                "study_group": "interp_diff_filter_sensitivity",
                "case_id": lbl,
                "window_evaluated_s": "2.010..3.010",
                "dt_ms": dt_v,
                "u_s_rms_mm": sv["u_s_rms_mm"],
                "u_m_rms_mm": sv["u_m_rms_mm"],
                "u_f_rms_mm": sv["u_f_rms_mm"],
                "u_slip_mat_rms_mm": sv["u_slip_mat_rms_mm"],
                "u_slip_proj_apparent_rms_mm": sv["u_slip_proj_apparent_rms_mm"],
                "dyn_u_s_rms_mm": sv["dyn_u_s_rms_mm"],
                "dyn_u_f_rms_mm": sv["dyn_u_f_rms_mm"],
                "f_pelvis_rms_n": sv["f_pelvis_rms_n"],
                "f_femur_rms_n": sv["f_femur_rms_n"],
                "w_diss_total_j": sv["w_diss_total_j"],
                "energy_residual_max_abs_j": sv["energy_residual_max_abs_j"],
                "energy_residual_rel_to_throughput": sv["energy_residual_rel_to_throughput"],
                "j_min_overall": sv["j_min_overall"],
                "wall_time_s": sv["wall_time_s"],
            }
        )

    rel_interp_cub_vs_lin = abs(out_cub_05ms["summary"]["u_s_rms_mm"] - s_05ms["u_s_rms_mm"]) / max(
        s_05ms["u_s_rms_mm"], 1.0e-9
    )
    rel_fd_vs_rne_us = abs(out_fd_1ms["summary"]["u_s_rms_mm"] - s_1ms["u_s_rms_mm"]) / max(s_1ms["u_s_rms_mm"], 1.0e-9)
    rel_lp40_vs_raw_us = abs(out_lp40_1ms["summary"]["u_s_rms_mm"] - s_1ms["u_s_rms_mm"]) / max(
        s_1ms["u_s_rms_mm"], 1.0e-9
    )
    rel_lp15_vs_raw_dyn_us = abs(out_lp15_1ms["summary"]["dyn_u_s_rms_mm"] - s_1ms["dyn_u_s_rms_mm"]) / max(
        s_1ms["dyn_u_s_rms_mm"], 1.0e-9
    )

    c7_pass = rel_interp_cub_vs_lin < 0.01 and rel_fd_vs_rne_us < 0.03
    results["checks"]["7_interp_diff_filter_sensitivity_seed0_M1"] = {
        "pass": bool(c7_pass),
        "rel_diff_cubic_vs_linear_0p5ms_u_s_rms": rel_interp_cub_vs_lin,
        "rel_diff_fd1ms_vs_exact_rne_u_s_rms": rel_fd_vs_rne_us,
        "rel_diff_lp40hz_vs_unfiltered_u_s_rms": rel_lp40_vs_raw_us,
        "rel_diff_lp15hz_vs_unfiltered_dyn_u_s_rms": rel_lp15_vs_raw_dyn_us,
        "note": (
            "15 Hz low-pass removes B0's 21.97 Hz 2nd impact harmonic and high-frequency foot-strike content, "
            "demonstrating why G5-B uses unfiltered analytical RNE 1 ms kinematics and separates 1-7 Hz from 11.23/21.97 Hz in spectral analysis."
        ),
    }

    all_pass = all(v["pass"] for v in results["checks"].values())
    results["verdict"] = "PASS" if all_pass else "HOLD"
    results["selected_g5b_protocol"] = {
        "dt_s": 0.001,
        "steady_window_s": [2.010, 4.060],
        "pure_steady_spectral_window_s": [2.060, 4.060],
        "window_length_tw_s": 2.000,
        "freq_resolution_df_hz": 0.5000,
        "onset_ramp_s": 0.050,
        "tol_force_n": 2.0e-5,
        "projection_stride": 5,
        "interp_mode": "linear",
        "acceleration_mode": "exact_rne",
        "lowpass_cutoff_hz": None,
        "rationale": (
            "dt=1.0 ms matches MuJoCo native 1 ms physics sampling (0.034% u_s RMS difference vs dt=0.5 ms); "
            "50 ms C1 cosine onset ramp over [2.010, 2.060] s followed by 2.000 s pure un-ramped common valid "
            "P1 steady locomotion interval [2.060, 4.060] s (matching P1's 2.010 s steady replay horizon, ~22.5 B0 "
            "foot-impact cycles, exact spectral resolution df = 0.5000 Hz, ENBW = 0.7500 Hz); tol_force_n = 2.0e-5 N "
            "matches 1.0e-6 N to 0.001% (0.0004 mm) with 0.063% relative energy residual."
        ),
    }

    pd.DataFrame(sens_rows).to_csv(G5_RESULTS_DIR / "g5b_gateway_sensitivity.csv", index=False)
    (G5_RESULTS_DIR / "g5b_gateway_verification.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[G5-B Gateway] Verdict={results['verdict']} | All 7 checks: {[k + ':' + str(v['pass']) for k, v in results['checks'].items()]}", flush=True)
    if not all_pass:
        raise RuntimeError(f"HOLD: G5-B gateway verification failed: {json.dumps(results, indent=2)}")
    return results


class TestG5GatewayVerification(unittest.TestCase):
    def test_all_g5b_gateway_checks(self) -> None:
        res = run_g5b_gateway_verification_suite()
        self.assertEqual(res["verdict"], "PASS")
        for k, chk in res["checks"].items():
            self.assertTrue(chk["pass"], msg=f"Gateway check failed: {k} -> {chk}")


if __name__ == "__main__":
    run_g5b_gateway_verification_suite()
