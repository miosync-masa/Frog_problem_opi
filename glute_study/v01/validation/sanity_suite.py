"""Mandatory §9 10-Item Numerical Sanity Validation Suite for GluteStudy v0.1.

Executes and logs quantitative results for all 10 required verification checks:
  1. Mesh convergence (coarse / medium / fine on 3D L1 gluteal geometry)
  2. Timestep convergence (dt = 2.0, 1.0, 0.5, 0.25 ms on nonlinear viscoelastic free decay)
  3. Volume conservation under near-incompressibility (nu = 0.495)
  4. Element inversion detection (positive Jacobian check + deliberate inversion unit test)
  5. Volumetric locking benchmark (Tet4 vs Hex8-Full vs Hex8-Fbar across nu = 0.30..0.499)
  6. Zero spurious strain under large 3D rigid translation & finite SO(3) rotation
  7. Static global force & moment equilibrium
  8. Dynamic energy conservation (undamped) & full viscoelastic energy budget (damped)
  9. Non-negative passive dissipation rate (P_diss(t) >= 0 for all t)
  10. Analytical solution comparisons (3D finite-strain simple shear & 3D cantilever beam)
"""

from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from glute_study.v01.geometry.glute_geometry import GlutealGeometryParams
from glute_study.v01.materials.constitutive import (
    build_material_configs,
    load_config,
    shear_and_nu_to_kappa,
)
from glute_study.v01.meshes.mesh_generator import generate_box_mesh, generate_gluteal_mesh
from glute_study.v01.solvers.fem3d_solver import FEM3DSolver


def _rotation_matrix_axis_angle(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    th = np.deg2rad(angle_deg)
    K = np.array([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1], k[0], 0.0],
    ])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def run_all_sanity_checks(save_dir: Path | None = None) -> dict:
    t_start = time.perf_counter()
    cfg = load_config()
    if save_dir is None:
        save_dir = Path(__file__).resolve().parents[1] / "results"
    save_dir.mkdir(parents=True, exist_ok=True)

    gp = GlutealGeometryParams.from_config(cfg)
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    # Reference volumes from medium mesh to initialize material configs
    ref_mesh = generate_gluteal_mesh(gp, **cfg["meshes"]["medium"])
    dummy_mu = np.ones(ref_mesh.elements.shape[0]) * 1000.0
    dummy_solver = FEM3DSolver(
        ref_mesh.nodes_ref, ref_mesh.elements, "hex8_fbar",
        dummy_mu, dummy_mu * 50.0, np.ones_like(dummy_mu) * 1000.0,
        np.zeros_like(dummy_mu), ref_mesh.base_node_ids, ref_mesh.elem_layer, ref_mesh,
    )
    st_ref = dummy_solver.assemble(ref_mesh.nodes_ref, compute_tangent=False)
    is_m_ref = ref_mesh.elem_layer == 0
    vol_m_ref = float(np.sum(st_ref.elem_vol_ref[is_m_ref]))
    vol_f_ref = float(np.sum(st_ref.elem_vol_ref[~is_m_ref]))
    mat_cfgs = build_material_configs(cfg, vol_m_ref, vol_f_ref)
    mat_l1 = mat_cfgs["L1_SetA_Then2012"]

    summary: dict = {"checks": {}}

    # =========================================================================
    # 1. Mesh Convergence + 3. Volume Conservation + 7. Static Equilibrium
    # =========================================================================
    mesh_rows = []
    med_eq = None
    med_solver = None
    for level in ("coarse", "medium", "fine"):
        m_spec = cfg["meshes"][level]
        t0 = time.perf_counter()
        gm = generate_gluteal_mesh(gp, **m_spec, elem_type="hex8_fbar")
        slv = FEM3DSolver.from_gluteal_mesh(gm, mat_l1)
        eq = slv.solve_static_equilibrium(g_vec, tol_force_n=1e-9, load_steps=2)
        mod = slv.solve_modal_and_harmonic(eq.x_eq, num_modes=6)
        dt_wall = time.perf_counter() - t0
        if level == "medium":
            med_eq = eq
            med_solver = slv

        mesh_rows.append({
            "level": level,
            "n_nodes": slv.n_nodes,
            "n_elems": slv.n_elems,
            "n_free_dofs": int(slv.free_dofs.size),
            "total_mass_kg": eq.total_mass_kg,
            "u_s_rms_mm": eq.decomposition["all"]["u_s_rms_mm"],
            "u_s_central_rms_mm": eq.decomposition["central"]["u_s_rms_mm"],
            "u_m_rms_mm": eq.decomposition["all"]["u_m_rms_mm"],
            "u_f_rms_mm": eq.decomposition["all"]["u_f_rms_mm"],
            "strain_energy_mj": eq.strain_energy_j * 1e3,
            "f1_hz": float(mod.freqs_hz[0]),
            "f2_hz": float(mod.freqs_hz[1]),
            "f3_hz": float(mod.freqs_hz[2]),
            "vol_ratio": eq.vol_ratio,
            "j_min": eq.j_min,
            "j_max": eq.j_max,
            "force_balance_err_n": eq.force_balance_err_n,
            "moment_balance_err_nm": eq.moment_balance_err_nm,
            "wall_time_s": dt_wall,
        })

    df_mesh = pd.DataFrame(mesh_rows)
    df_mesh.to_csv(save_dir / "sanity_mesh_convergence.csv", index=False)

    fine_row = mesh_rows[-1]
    med_row = mesh_rows[1]
    rel_diff_us = abs(med_row["u_s_rms_mm"] - fine_row["u_s_rms_mm"]) / fine_row["u_s_rms_mm"]
    rel_diff_f1 = abs(med_row["f1_hz"] - fine_row["f1_hz"]) / fine_row["f1_hz"]

    summary["checks"]["1_mesh_convergence"] = {
        "passed": bool(rel_diff_us < 0.05 and rel_diff_f1 < 0.04),
        "medium_vs_fine_rel_diff_u_s_rms": rel_diff_us,
        "medium_vs_fine_rel_diff_f1": rel_diff_f1,
        "levels": mesh_rows,
    }

    vol_err_fine = abs(fine_row["vol_ratio"] - 1.0)
    summary["checks"]["3_volume_conservation"] = {
        "passed": bool(vol_err_fine < 2e-3 and fine_row["j_min"] > 0.50 and fine_row["j_max"] < 1.50),
        "global_vol_change_rel": vol_err_fine,
        "j_min": fine_row["j_min"],
        "j_max": fine_row["j_max"],
    }

    summary["checks"]["7_static_equilibrium"] = {
        "passed": bool(fine_row["force_balance_err_n"] < 1e-8 and fine_row["moment_balance_err_nm"] < 1e-8),
        "force_balance_err_n": fine_row["force_balance_err_n"],
        "moment_balance_err_nm": fine_row["moment_balance_err_nm"],
    }

    # =========================================================================
    # 2. Timestep Convergence + 8. Energy Budget + 9. Non-Negative Dissipation
    # =========================================================================
    # Use coarse 3D L1 gluteal model for multi-dt sweep (0.24 s duration) so 0.25 ms finishes cleanly
    gm_c = generate_gluteal_mesh(gp, **cfg["meshes"]["coarse"], elem_type="hex8_fbar")
    slv_c = FEM3DSolver.from_gluteal_mesh(gm_c, mat_l1)
    eq_1g_c = slv_c.solve_static_equilibrium(g_vec, tol_force_n=1e-10)
    eq_15g_c = slv_c.solve_static_equilibrium(1.5 * g_vec, tol_force_n=1e-10)

    dt_list = [0.002, 0.001, 0.0005, 0.00025]
    dt_results = {}
    for dt_val in dt_list:
        res_d = slv_c.simulate_free_decay(
            x_eq_1g=eq_1g_c.x_eq,
            x_init=eq_15g_c.x_eq,
            g_vec=g_vec,
            duration_s=0.24,
            dt_s=dt_val,
            damping_scale=1.0,
            tol_force_n=1e-9,
        )
        dt_results[dt_val] = res_d

    ref_decay = dt_results[0.00025]
    dt_rows = []
    for dt_val in dt_list:
        r = dt_results[dt_val]
        stride = int(round(dt_val / 0.00025))
        ref_sub = ref_decay.u_central_s_m[::stride]
        traj_l2_err_mm = float(np.sqrt(np.mean(np.sum((r.u_central_s_m - ref_sub) ** 2, axis=1)))) * 1e3
        dt_rows.append({
            "dt_ms": dt_val * 1e3,
            "n_steps": int(r.t_s.size - 1),
            "traj_rms_err_vs_0p25ms_mm": traj_l2_err_mm,
            "energy_balance_rel_err": r.energy_balance_rel_err,
            "min_dissipation_rate_w": r.min_dissipation_rate_w,
            "total_dissipated_mj": float(r.w_diss_j[-1]) * 1e3,
        })
    pd.DataFrame(dt_rows).to_csv(save_dir / "sanity_timestep_convergence.csv", index=False)

    # Also run undamped nonlinear free vibration at dt = 1.0 ms to verify pure mechanical energy conservation
    undamped_res = slv_c.simulate_free_decay(
        x_eq_1g=eq_1g_c.x_eq,
        x_init=eq_15g_c.x_eq,
        g_vec=g_vec,
        duration_s=0.24,
        dt_s=0.001,
        damping_scale=0.0,
        tol_force_n=1e-9,
    )

    # Save medium-mesh 1.0 ms free-decay energy budget curve for plotting
    eq_15g_m = med_solver.solve_static_equilibrium(1.5 * g_vec, tol_force_n=1e-9)
    med_decay = med_solver.simulate_free_decay(
        x_eq_1g=med_eq.x_eq,
        x_init=eq_15g_m.x_eq,
        g_vec=g_vec,
        duration_s=0.40,
        dt_s=0.001,
        damping_scale=1.0,
        tol_force_n=1e-8,
    )

    summary["checks"]["2_timestep_convergence"] = {
        "passed": bool(dt_rows[1]["traj_rms_err_vs_0p25ms_mm"] < 0.05 and dt_rows[0]["traj_rms_err_vs_0p25ms_mm"] > dt_rows[1]["traj_rms_err_vs_0p25ms_mm"] > dt_rows[2]["traj_rms_err_vs_0p25ms_mm"]),
        "err_1ms_vs_0p25ms_mm": dt_rows[1]["traj_rms_err_vs_0p25ms_mm"],
        "rows": dt_rows,
    }
    summary["checks"]["8_energy_budget"] = {
        "passed": bool(undamped_res.energy_balance_rel_err < 0.01 and med_decay.energy_balance_rel_err < 0.01),
        "undamped_rel_energy_err_1ms": undamped_res.energy_balance_rel_err,
        "damped_medium_rel_energy_err_1ms": med_decay.energy_balance_rel_err,
    }
    summary["checks"]["9_nonnegative_dissipation"] = {
        "passed": bool(med_decay.min_dissipation_rate_w >= -1e-15 and np.all(np.diff(med_decay.w_diss_j) >= -1e-15)),
        "min_dissipation_rate_w": med_decay.min_dissipation_rate_w,
        "final_dissipated_energy_mj": float(med_decay.w_diss_j[-1]) * 1e3,
    }

    # =========================================================================
    # 4. Element Inversion Detection
    # =========================================================================
    x_inv = gm_c.nodes_ref.copy()
    el0 = gm_c.elements[0]
    # Drag node el0[4] past the opposite face (el0[0..3]) to deliberately invert det(F) < 0
    x_inv[el0[4]] = gm_c.nodes_ref[el0[0]] - 2.5 * (gm_c.nodes_ref[el0[4]] - gm_c.nodes_ref[el0[0]])
    st_inv = slv_c.assemble(x_inv, compute_tangent=False)
    summary["checks"]["4_element_inversion_detection"] = {
        "passed": bool(fine_row["j_min"] > 0.0 and st_inv.status == 1),
        "equilibrium_min_detF": fine_row["j_min"],
        "deliberate_inversion_status_code": int(st_inv.status),
    }

    # =========================================================================
    # 5. Volumetric Locking Check (Tet4 vs Hex8-Full vs Hex8-Fbar across nu)
    # =========================================================================
    lx, ly, lz = 0.12, 0.02, 0.02
    nx_b, ny_b, nz_b = 12, 2, 2
    mu_beam = 10000.0
    rho_beam = 1000.0
    g_beam = np.array([0.0, 0.0, -0.15])  # Linear small-strain deflection (~4.0 mm, w/L = 3.3%)
    q_load = rho_beam * abs(g_beam[2]) * (ly * lz)
    I_yy = ly * (lz ** 3) / 12.0
    A_cs = ly * lz

    nu_list = [0.30, 0.45, 0.49, 0.495, 0.499]
    lock_rows = []
    for nu_val in nu_list:
        E_ym = 2.0 * mu_beam * (1.0 + nu_val)
        kappa_val = shear_and_nu_to_kappa(mu_beam, nu_val)
        w_timo = (q_load * (lx ** 4)) / (8.0 * E_ym * I_yy) + (q_load * (lx ** 2)) / (2.0 * (5.0 / 6.0) * mu_beam * A_cs)

        row_nu = {"nu": nu_val, "w_timoshenko_mm": w_timo * 1e3}
        for etype in ("tet4", "hex8_full", "hex8_fbar"):
            bnodes, belems = generate_box_mesh(lx, ly, lz, nx_b, ny_b, nz_b, elem_type=etype)
            fix_ids = np.nonzero(bnodes[:, 0] < 1e-9)[0]
            nel = belems.shape[0]
            bslv = FEM3DSolver(
                bnodes, belems, etype,
                np.full(nel, mu_beam), np.full(nel, kappa_val),
                np.full(nel, rho_beam), np.zeros(nel), fix_ids,
            )
            beq = bslv.solve_static_equilibrium(g_beam, tol_force_n=1e-9, load_steps=1)
            tip_ids = np.nonzero(np.abs(bnodes[:, 0] - lx) < 1e-9)[0]
            w_tip = float(-np.mean(beq.u_eq[tip_ids, 2]))
            row_nu[f"w_{etype}_mm"] = w_tip * 1e3
            row_nu[f"ratio_{etype}"] = w_tip / w_timo
        lock_rows.append(row_nu)

    df_lock = pd.DataFrame(lock_rows)
    df_lock.to_csv(save_dir / "sanity_volumetric_locking.csv", index=False)

    r_30 = lock_rows[0]
    r_499 = lock_rows[-1]
    fbar_retention = r_499["ratio_hex8_fbar"] / r_30["ratio_hex8_fbar"]
    summary["checks"]["5_volumetric_locking"] = {
        "passed": bool(
            r_499["ratio_hex8_fbar"] > 0.88
            and fbar_retention > 0.92
            and r_499["ratio_tet4"] < 0.15
            and r_499["ratio_hex8_full"] < 0.45
        ),
        "nu_0p499_ratio_hex8_fbar": r_499["ratio_hex8_fbar"],
        "nu_0p499_vs_0p30_retention_hex8_fbar": fbar_retention,
        "nu_0p499_ratio_hex8_full": r_499["ratio_hex8_full"],
        "nu_0p499_ratio_tet4": r_499["ratio_tet4"],
        "rows": lock_rows,
    }

    # =========================================================================
    # 6. Zero Spurious Strain Under Finite 3D Rigid Translation + Large Rotation
    # =========================================================================
    R_67 = _rotation_matrix_axis_angle(np.array([1.0, -2.0, 2.0]), 67.0)
    t_shift = np.array([0.35, -0.22, 0.48])
    x_rigid = (med_solver.nodes_ref @ R_67.T) + t_shift[None, :]
    st_rigid = med_solver.assemble(x_rigid, compute_tangent=False)
    rigid_f_inf = float(np.max(np.abs(st_rigid.f_int)))
    rigid_vm_max = float(np.max(st_rigid.elem_vm))
    summary["checks"]["6_rigid_body_invariance"] = {
        "passed": bool(abs(st_rigid.strain_energy) < 1e-12 and rigid_f_inf < 1e-10 and rigid_vm_max < 1e-7),
        "rotation_angle_deg": 67.0,
        "strain_energy_j": abs(st_rigid.strain_energy),
        "max_internal_force_n": rigid_f_inf,
        "max_von_mises_pa": rigid_vm_max,
    }

    # =========================================================================
    # 10. Comparison Against Analytical / Known Solutions
    # =========================================================================
    # 10a. Exact finite-strain 3D Simple Shear of a Neo-Hookean cube: x = X + gamma*Z
    L_cube = 0.05
    gamma_sh = 0.25
    mu_sh = 2500.0
    kap_sh = shear_and_nu_to_kappa(mu_sh, 0.495)
    cnodes, celems = generate_box_mesh(L_cube, L_cube, L_cube, 3, 3, 3, elem_type="hex8_fbar")
    cslv = FEM3DSolver(
        cnodes, celems, "hex8_fbar",
        np.full(celems.shape[0], mu_sh), np.full(celems.shape[0], kap_sh),
        np.full(celems.shape[0], 1000.0), np.zeros(celems.shape[0]), np.arange(cnodes.shape[0]),
    )
    x_sh = cnodes.copy()
    x_sh[:, 0] += gamma_sh * cnodes[:, 2]
    st_sh = cslv.assemble(x_sh, compute_tangent=False)
    vol_cube = L_cube ** 3
    psi_exact = 0.5 * mu_sh * (gamma_sh ** 2) * vol_cube
    tau_exact = mu_sh * gamma_sh
    tau_num = float(np.mean(st_sh.elem_cauchy[:, 5]))  # s_zx index = 5
    err_psi_sh = abs(st_sh.strain_energy - psi_exact) / psi_exact
    err_tau_sh = abs(tau_num - tau_exact) / tau_exact

    # 10b. 3D Cantilever Beam 1st Natural Frequency & Static Tip Deflection (nu = 0.30, mesh 16x4x4)
    nu_an = 0.30
    E_an = 2.0 * mu_beam * (1.0 + nu_an)
    kap_an = shear_and_nu_to_kappa(mu_beam, nu_an)
    bn2, bel2 = generate_box_mesh(lx, ly, lz, 16, 4, 4, elem_type="hex8_fbar")
    fix2 = np.nonzero(bn2[:, 0] < 1e-9)[0]
    bslv2 = FEM3DSolver(
        bn2, bel2, "hex8_fbar",
        np.full(bel2.shape[0], mu_beam), np.full(bel2.shape[0], kap_an),
        np.full(bel2.shape[0], rho_beam), np.zeros(bel2.shape[0]), fix2,
    )
    # Linearized eigenfrequency around undeformed reference
    bmod2 = bslv2.solve_modal_and_harmonic(bn2, num_modes=4)
    f1_num = float(bmod2.freqs_hz[0])
    # Analytical Euler-Bernoulli with Timoshenko shear/rotary correction for h/L = 1/6
    beta1 = 1.87510407
    f1_eb = (beta1 ** 2) / (2.0 * np.pi * (lx ** 2)) * np.sqrt((E_an * I_yy) / (rho_beam * A_cs))
    # Timoshenko fundamental frequency correction factor: 1 / sqrt(1 + (beta1^2 * I / (A L^2)) * (1 + E / (kappa_s G)) * 3.5)
    r_gyr2 = I_yy / (A_cs * (lx ** 2))
    timo_corr = 1.0 / np.sqrt(1.0 + (beta1 ** 2) * r_gyr2 * (1.0 + E_an / ((5.0 / 6.0) * mu_beam)))
    f1_timo = f1_eb * timo_corr
    err_f1_beam = abs(f1_num - f1_timo) / f1_timo

    summary["checks"]["10_analytical_comparison"] = {
        "passed": bool(err_psi_sh < 1e-11 and err_tau_sh < 1e-11 and err_f1_beam < 0.04),
        "simple_shear_gamma": gamma_sh,
        "simple_shear_energy_rel_err": err_psi_sh,
        "simple_shear_stress_rel_err": err_tau_sh,
        "cantilever_f1_numerical_hz": f1_num,
        "cantilever_f1_timoshenko_hz": f1_timo,
        "cantilever_f1_rel_err": err_f1_beam,
        "cantilever_tip_deflection_ratio_nu0p495": float(df_lock.loc[df_lock["nu"] == 0.495, "ratio_hex8_fbar"].iloc[0]),
    }

    # Save medium free-decay energy timeseries for Figure 2
    pd.DataFrame({
        "t_ms": med_decay.t_s * 1e3,
        "e_kin_mj": (med_decay.e_kin_muscle_j + med_decay.e_kin_fat_j) * 1e3,
        "e_strain_mj": (med_decay.e_strain_muscle_j + med_decay.e_strain_fat_j) * 1e3,
        "e_grav_mj": med_decay.e_grav_j * 1e3,
        "w_diss_mj": med_decay.w_diss_j * 1e3,
        "p_diss_mw": med_decay.p_diss_w * 1e3,
    }).to_csv(save_dir / "sanity_energy_budget_timeseries.csv", index=False)

    all_passed = all(c["passed"] for c in summary["checks"].values())
    summary["all_10_passed"] = bool(all_passed)
    summary["n_passed"] = sum(1 for c in summary["checks"].values() if c["passed"])
    summary["n_total"] = len(summary["checks"])
    summary["wall_time_s"] = time.perf_counter() - t_start

    with open(save_dir / "sanity_checks_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    res = run_all_sanity_checks()
    print(f"§9 Numerical Sanity Suite: {res['n_passed']}/{res['n_total']} PASSED in {res['wall_time_s']:.2f} s")
    for k, v in res["checks"].items():
        status = "PASS" if v["passed"] else "FAIL"
        print(f"  [{status}] {k}")
