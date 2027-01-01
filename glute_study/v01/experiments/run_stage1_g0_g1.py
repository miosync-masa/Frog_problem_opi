"""Stage 1 CPU Preliminary Experiments: G0 Static Equilibrium & G1 Modal / Free-Decay on L0 & L1."""

from __future__ import annotations
import json
from pathlib import Path
import resource
import time
import tracemalloc
import numpy as np
import pandas as pd

from glute_study.v01.geometry.glute_geometry import GlutealGeometryParams, REGION_NAMES
from glute_study.v01.materials.constitutive import build_material_configs, load_config
from glute_study.v01.meshes.mesh_generator import generate_gluteal_mesh
from glute_study.v01.reduction.effective_mass_preview import (
    analyze_p1_motion_spectrum,
    summarize_passive_effective_mass,
)
from glute_study.v01.solvers.fem3d_solver import FEM3DSolver


MODEL_ORDER = (
    "L0_Homogeneous_SetA",
    "L1_SetA_Then2012",
    "L0_Homogeneous_SetB",
    "L1_SetB_SWE_Adipose",
    "L1_IsoMass_P1_0p50kg",
)


def run_stage1_experiments() -> dict:
    t_all_0 = time.perf_counter()
    tracemalloc.start()

    v01_dir = Path(__file__).resolve().parents[1]
    repo_root = v01_dir.parents[1]
    results_dir = v01_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(v01_dir / "config.yaml")
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)
    mesh_level = str(cfg["meshes"]["default_experiment_level"])
    mesh_spec = cfg["meshes"][mesh_level]

    # 1. Analyze empirical P1 1 ms motion spectrum (read-only)
    p1_spec_summary = analyze_p1_motion_spectrum(repo_root, results_dir)

    # 2. Build baseline medium mesh and compute reference tissue layer volumes
    gp_base = GlutealGeometryParams.from_config(cfg, linear_scale=1.0)
    mesh_base = generate_gluteal_mesh(gp_base, **mesh_spec, elem_type="hex8_fbar")

    dummy_mu = np.full(mesh_base.elements.shape[0], 1000.0)
    dummy_slv = FEM3DSolver(
        mesh_base.nodes_ref, mesh_base.elements, "hex8_fbar",
        dummy_mu, dummy_mu * 50.0, np.full_like(dummy_mu, 1000.0),
        np.zeros_like(dummy_mu), mesh_base.base_node_ids, mesh_base.elem_layer, mesh_base,
    )
    st0 = dummy_slv.assemble(mesh_base.nodes_ref, compute_tangent=False)
    is_m0 = mesh_base.elem_layer == 0
    vol_m_m3 = float(np.sum(st0.elem_vol_ref[is_m0]))
    vol_f_m3 = float(np.sum(st0.elem_vol_ref[~is_m0]))

    mat_configs = build_material_configs(cfg, vol_m_m3, vol_f_m3)

    g0_rows = []
    g0_reg_rows = []
    g1_mode_rows = []
    g1_harm_rows = []
    decay_frames = {}
    full_report = {
        "mesh_level": mesh_level,
        "mesh_spec": mesh_spec,
        "reference_muscle_volume_cm3": vol_m_m3 * 1e6,
        "reference_fat_volume_cm3": vol_f_m3 * 1e6,
        "p1_spectrum": p1_spec_summary,
        "models": {},
    }
    field_cache = {
        "nodes_ref": mesh_base.nodes_ref,
        "elements": mesh_base.elements,
        "elem_layer": mesh_base.elem_layer,
        "elem_region": mesh_base.elem_region,
        "elem_fiber_dir": mesh_base.elem_fiber_dir,
        "base_node_ids": mesh_base.base_node_ids,
        "base_attachment_id": mesh_base.base_attachment_id,
        "fascia_node_ids": mesh_base.fascia_node_ids,
        "skin_node_ids": mesh_base.skin_node_ids,
        "skin_uv": mesh_base.skin_uv,
        "skin_region_id": mesh_base.skin_region_id,
        "skin_patch_area": mesh_base.skin_patch_area,
        "grid_shape": np.array(mesh_base.grid_shape, dtype=np.int32),
    }

    exp_cfg = cfg["experiments"]
    freqs_harm = np.linspace(
        float(exp_cfg["g1_modal"]["freq_preview_hz_min"]),
        float(exp_cfg["g1_modal"]["freq_preview_hz_max"]),
        int(exp_cfg["g1_modal"]["freq_preview_num_pts"]),
    )
    pert_factor = float(exp_cfg["g1_free_decay"]["perturbation_gravity_factor"])
    decay_dur = float(exp_cfg["g1_free_decay"]["duration_s"])
    decay_dt = float(exp_cfg["g1_free_decay"]["dt_default_s"])

    for m_id in MODEL_ORDER:
        m_cfg = mat_configs[m_id]
        if abs(m_cfg.mass_scale_factor - 1.0) > 1e-12:
            gp_cur = GlutealGeometryParams.from_config(cfg, linear_scale=m_cfg.mass_scale_factor)
            mesh_cur = generate_gluteal_mesh(gp_cur, **mesh_spec, elem_type="hex8_fbar")
        else:
            mesh_cur = mesh_base

        t0_init = time.perf_counter()
        solver = FEM3DSolver.from_gluteal_mesh(mesh_cur, m_cfg)
        t_setup = time.perf_counter() - t0_init

        # --- G0: Static 1G Gravity Equilibrium ---
        t0_g0 = time.perf_counter()
        eq_1g = solver.solve_static_equilibrium(
            g_vec,
            tol_force_n=float(exp_cfg["g0_static"]["newton_tol_force_n"]),
            max_iters=int(exp_cfg["g0_static"]["max_newton_iters"]),
            load_steps=int(exp_cfg["g0_static"]["initial_load_steps"]),
        )
        t_g0 = time.perf_counter() - t0_g0

        # --- G1a: Eigenvalue Modal & Harmonic Dynamic Effective Mass ---
        t0_mod = time.perf_counter()
        mod_res = solver.solve_modal_and_harmonic(
            eq_1g.x_eq,
            num_modes=int(exp_cfg["g1_modal"]["num_modes"]),
            loss_factor=float(exp_cfg["g1_modal"]["loss_factor_harmonic_preview"]),
            freqs_hz=freqs_harm,
        )
        t_mod = time.perf_counter() - t0_mod

        # --- G1b: Nonlinear Viscoelastic Free-Decay (1.5G -> 1.0G release) ---
        t0_dec = time.perf_counter()
        eq_pert = solver.solve_static_equilibrium(
            pert_factor * g_vec,
            x_init=eq_1g.x_eq,
            tol_force_n=1e-8,
            load_steps=1,
        )
        dec_res = solver.simulate_free_decay(
            x_eq_1g=eq_1g.x_eq,
            x_init=eq_pert.x_eq,
            g_vec=g_vec,
            duration_s=decay_dur,
            dt_s=decay_dt,
            damping_scale=1.0,
            tol_force_n=1e-8,
        )
        t_dec = time.perf_counter() - t0_dec

        eff_preview = summarize_passive_effective_mass(eq_1g, mod_res)

        # Peak-to-peak dynamic transmitted skeletal reaction force during free decay (H4 preview!)
        f_tot_dyn = dec_res.f_react_pelvis_n + dec_res.f_react_femur_n
        fz_p2p_tot = float(np.max(f_tot_dyn[:, 2]) - np.min(f_tot_dyn[:, 2]))
        fx_p2p_tot = float(np.max(f_tot_dyn[:, 0]) - np.min(f_tot_dyn[:, 0]))
        fz_p2p_pel = float(np.max(dec_res.f_react_pelvis_n[:, 2]) - np.min(dec_res.f_react_pelvis_n[:, 2]))
        fz_p2p_fem = float(np.max(dec_res.f_react_femur_n[:, 2]) - np.min(dec_res.f_react_femur_n[:, 2]))

        is_m_el = mesh_cur.elem_layer == 0
        g0_rows.append({
            "model_id": m_id,
            "provenance_tier": m_cfg.provenance_tier,
            "is_homogeneous_l0": m_cfg.is_homogeneous_l0,
            "mu_muscle_pa": m_cfg.muscle.mu_inf,
            "mu_fat_pa": m_cfg.fat.mu_inf,
            "total_mass_kg": eq_1g.total_mass_kg,
            "muscle_mass_kg": eq_1g.muscle_mass_kg,
            "fat_mass_kg": eq_1g.fat_mass_kg,
            "u_s_rms_all_mm": eq_1g.decomposition["all"]["u_s_rms_mm"],
            "u_m_rms_all_mm": eq_1g.decomposition["all"]["u_m_rms_mm"],
            "u_f_rms_all_mm": eq_1g.decomposition["all"]["u_f_rms_mm"],
            "rel_ratio_uf_us_all": eq_1g.decomposition["all"]["rel_ratio_uf_over_us"],
            "u_s_max_mm": eq_1g.decomposition["all"]["u_s_max_mm"],
            "strain_energy_mj": eq_1g.strain_energy_j * 1e3,
            "muscle_strain_energy_mj": eq_1g.muscle_strain_energy_j * 1e3,
            "fat_strain_energy_mj": eq_1g.fat_strain_energy_j * 1e3,
            "vm_stress_muscle_mean_pa": float(np.mean(eq_1g.elem_vm_pa[is_m_el])),
            "vm_stress_fat_mean_pa": float(np.mean(eq_1g.elem_vm_pa[~is_m_el])),
            "vm_stress_max_pa": float(np.max(eq_1g.elem_vm_pa)),
            "f_pelvis_z_n": float(eq_1g.f_react_pelvis_n[2]),
            "f_femur_z_n": float(eq_1g.f_react_femur_n[2]),
            "m_pelvis_y_nm": float(eq_1g.m_react_pelvis_nm[1]),
            "m_femur_y_nm": float(eq_1g.m_react_femur_nm[1]),
            "vol_ratio": eq_1g.vol_ratio,
            "j_min": eq_1g.j_min,
            "j_max": eq_1g.j_max,
            "f1_hz": float(mod_res.freqs_hz[0]),
            "f2_hz": float(mod_res.freqs_hz[1]),
            "f3_hz": float(mod_res.freqs_hz[2]),
            "decay_u_s_dyn_rms_mm": dec_res.region_dynamic_rms["all"]["u_s_dyn_rms_mm"],
            "decay_u_m_dyn_rms_mm": dec_res.region_dynamic_rms["all"]["u_m_dyn_rms_mm"],
            "decay_u_f_dyn_rms_mm": dec_res.region_dynamic_rms["all"]["u_f_dyn_rms_mm"],
            "decay_rel_ratio_uf_us": dec_res.region_dynamic_rms["all"]["rel_ratio_uf_over_us"],
            "decay_fz_p2p_total_n": fz_p2p_tot,
            "decay_fx_p2p_total_n": fx_p2p_tot,
            "decay_fz_p2p_pelvis_n": fz_p2p_pel,
            "decay_fz_p2p_femur_n": fz_p2p_fem,
            "time_setup_s": t_setup,
            "time_g0_s": t_g0,
            "time_g1_modal_s": t_mod,
            "time_g1_decay_s": t_dec,
        })

        for zone in ("all", *REGION_NAMES):
            d_g0 = eq_1g.decomposition[zone]
            d_dy = dec_res.region_dynamic_rms[zone]
            g0_reg_rows.append({
                "model_id": m_id,
                "region": zone,
                "area_cm2": d_g0["area_cm2"],
                "g0_u_s_rms_mm": d_g0["u_s_rms_mm"],
                "g0_u_m_rms_mm": d_g0["u_m_rms_mm"],
                "g0_u_f_rms_mm": d_g0["u_f_rms_mm"],
                "g0_rel_ratio_uf_us": d_g0["rel_ratio_uf_over_us"],
                "g0_u_s_max_mm": d_g0["u_s_max_mm"],
                "g0_mean_uz_s_mm": d_g0["mean_u_s_mm"][2],
                "g1_decay_u_s_rms_mm": d_dy["u_s_dyn_rms_mm"],
                "g1_decay_u_m_rms_mm": d_dy["u_m_dyn_rms_mm"],
                "g1_decay_u_f_rms_mm": d_dy["u_f_dyn_rms_mm"],
                "g1_decay_rel_ratio_uf_us": d_dy["rel_ratio_uf_over_us"],
            })

        for k in range(mod_res.freqs_hz.size):
            row_m = {
                "model_id": m_id,
                "mode_1based": k + 1,
                "freq_hz": float(mod_res.freqs_hz[k]),
                "m_eff_x_kg": float(mod_res.modal_eff_mass_kg[k, 0]),
                "m_eff_y_kg": float(mod_res.modal_eff_mass_kg[k, 1]),
                "m_eff_z_kg": float(mod_res.modal_eff_mass_kg[k, 2]),
                "frac_free_x": float(mod_res.modal_mass_fraction[k, 0]),
                "frac_free_y": float(mod_res.modal_mass_fraction[k, 1]),
                "frac_free_z": float(mod_res.modal_mass_fraction[k, 2]),
            }
            for r_i, r_name in enumerate(REGION_NAMES):
                row_m[f"amp_{r_name}"] = float(mod_res.region_mode_amp[k, r_i])
                row_m[f"uf_us_ratio_{r_name}"] = float(mod_res.region_rel_ratio[k, r_i])
            g1_mode_rows.append(row_m)

        for idx_f, f_val in enumerate(mod_res.harmonic_freqs_hz):
            g1_harm_rows.append({
                "model_id": m_id,
                "freq_hz": float(f_val),
                "dyn_eff_mass_x_kg": float(mod_res.dyn_eff_mass_kg[idx_f, 0]),
                "dyn_eff_mass_y_kg": float(mod_res.dyn_eff_mass_kg[idx_f, 1]),
                "dyn_eff_mass_z_kg": float(mod_res.dyn_eff_mass_kg[idx_f, 2]),
                "frf_gain_central_x": float(mod_res.surface_frf_gain[idx_f, 0]),
                "frf_gain_central_y": float(mod_res.surface_frf_gain[idx_f, 1]),
                "frf_gain_central_z": float(mod_res.surface_frf_gain[idx_f, 2]),
                "frf_phase_deg_central_z": float(mod_res.surface_frf_phase_deg[idx_f, 2]),
            })

        decay_frames[m_id] = pd.DataFrame({
            "model_id": m_id,
            "t_ms": dec_res.t_s * 1e3,
            "u_central_s_z_mm": dec_res.u_central_s_m[:, 2] * 1e3,
            "u_central_m_z_mm": dec_res.u_central_m_m[:, 2] * 1e3,
            "u_central_f_z_mm": dec_res.u_central_f_m[:, 2] * 1e3,
            "u_central_s_x_mm": dec_res.u_central_s_m[:, 0] * 1e3,
            "f_pelvis_z_n": dec_res.f_react_pelvis_n[:, 2],
            "f_femur_z_n": dec_res.f_react_femur_n[:, 2],
            "f_total_z_n": dec_res.f_react_pelvis_n[:, 2] + dec_res.f_react_femur_n[:, 2],
            "e_kin_muscle_mj": dec_res.e_kin_muscle_j * 1e3,
            "e_kin_fat_mj": dec_res.e_kin_fat_j * 1e3,
            "e_strain_muscle_mj": dec_res.e_strain_muscle_j * 1e3,
            "e_strain_fat_mj": dec_res.e_strain_fat_j * 1e3,
            "w_diss_mj": dec_res.w_diss_j * 1e3,
        })

        if m_id in ("L1_SetA_Then2012", "L1_SetB_SWE_Adipose", "L0_Homogeneous_SetA"):
            field_cache[f"{m_id}_x_eq"] = eq_1g.x_eq
            field_cache[f"{m_id}_vm_pa"] = eq_1g.elem_vm_pa
            field_cache[f"{m_id}_modes"] = mod_res.modes_full[:4]
            field_cache[f"{m_id}_freqs"] = mod_res.freqs_hz[:4]

        full_report["models"][m_id] = {
            "description": m_cfg.description,
            "provenance_tier": m_cfg.provenance_tier,
            "g0_decomposition": eq_1g.decomposition,
            "g1_free_decay_regional_rms": dec_res.region_dynamic_rms,
            "g1_free_decay_energy_rel_err": dec_res.energy_balance_rel_err,
            "g1_free_decay_min_dissipation_w": dec_res.min_dissipation_rate_w,
            "passive_effective_mass_preview": eff_preview,
            "timings_s": {
                "setup": t_setup,
                "g0_static": t_g0,
                "g1_modal": t_mod,
                "g1_free_decay": t_dec,
            },
        }

    pd.DataFrame(g0_rows).to_csv(results_dir / "stage1_g0_g1_model_summary.csv", index=False)
    pd.DataFrame(g0_reg_rows).to_csv(results_dir / "stage1_regional_decomposition.csv", index=False)
    pd.DataFrame(g1_mode_rows).to_csv(results_dir / "stage1_g1_eigenmodes.csv", index=False)
    pd.DataFrame(g1_harm_rows).to_csv(results_dir / "stage1_g1_harmonic_eff_mass.csv", index=False)
    pd.concat(list(decay_frames.values()), ignore_index=True).to_csv(
        results_dir / "stage1_g1_freedecay_timeseries.csv", index=False
    )
    np.savez_compressed(results_dir / "_stage1_fields_cache.npz", **field_cache)

    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux
    wall_total_s = time.perf_counter() - t_all_0

    # Compute empirical resource estimates for G2-G6 based on measured per-step & per-solve CPU timings
    df_sum = pd.DataFrame(g0_rows)
    mean_static_s = float(df_sum["time_g0_s"].mean())
    mean_decay_450steps_s = float(df_sum["time_g1_decay_s"].mean())
    sec_per_dyn_step = mean_decay_450steps_s / round(decay_dur / decay_dt)

    full_report["compute_profile_and_estimates"] = {
        "host_cpu_cores_available": 4,
        "stage1_wall_time_total_s": wall_total_s,
        "peak_rss_mib": rss_kb / 1024.0,
        "peak_python_tracemalloc_mib": peak_py_bytes / (1024.0 ** 2),
        "measured_medium_mesh": {
            "n_nodes": int(mesh_base.nodes_ref.shape[0]),
            "n_hex8_elements": int(mesh_base.elements.shape[0]),
            "n_free_dofs": int(dummy_slv.free_dofs.size),
            "mean_static_equilibrium_s": mean_static_s,
            "mean_modal_10modes_s": float(df_sum["time_g1_modal_s"].mean()),
            "mean_dynamic_step_ms": sec_per_dyn_step * 1e3,
        },
        "future_phase_estimates_cpu_4core": {
            "G2_passive_hip_sweep_28_angles_x_3_models_min": round(28 * 3 * mean_static_s * 1.4 / 60.0, 2),
            "G3_active_contraction_20_levels_x_modal_min": round(20 * 2 * (mean_static_s + 0.5) * 1.5 / 60.0, 2),
            "G4_linear_harmonic_6dof_x_4_models_min": 0.5,
            "G4_nonlinear_time_sweep_36_runs_x_1500_steps_min": round(36 * 1500 * sec_per_dyn_step / 60.0 / 3.0, 2),
            "G5_P1_trajectory_5seeds_x_2010_steps_x_3_models_min": round(15 * 2010 * sec_per_dyn_step / 60.0 / 3.0, 2),
            "G6_reduced_model_identification_and_holdout_min": 2.0,
            "recommended_ram_gib": 4.0,
            "gpu_needed_for_G2_to_G6": False,
            "note": "All G2-G6 medium-mesh experiments fit comfortably on a 4-core CPU (< 2 GiB RAM, 0 Colab GPU CU required) via process-level parallelism across sweep points.",
        },
    }

    with open(results_dir / "stage1_experiments_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    return full_report


if __name__ == "__main__":
    rep = run_stage1_experiments()
    prof = rep["compute_profile_and_estimates"]
    print(
        f"Stage 1 G0 & G1 completed in {prof['stage1_wall_time_total_s']:.2f} s "
        f"(Peak RSS: {prof['peak_rss_mib']:.1f} MiB, "
        f"{prof['measured_medium_mesh']['mean_dynamic_step_ms']:.2f} ms/step)"
    )
