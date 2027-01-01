"""Stage 2 Requirement 1: Independent Layer-Stiffness-Ratio Sensitivity Analysis (Category D).

Sweeps mu_fat / mu_muscle in [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0] across TWO strictly separated series:
  - Series D-M (fixed_muscle): mu_muscle = 2000 Pa fixed, mu_fat = ratio * 2000 Pa
  - Series D-F (fixed_fat):    mu_fat    = 2000 Pa fixed, mu_muscle = 2000 Pa / ratio

Strictly controls density (uniform rho = 1000.0647 kg/m^3 -> invariant total mass 1.03947 kg),
outer contour, mesh, boundary conditions, Poisson's ratio (0.495), and retardation time (0.012 s).
Compares every two-layer L1 state against its volume-averaged homogeneous control L0_matched
to map skeletal reaction-force changes and locate the sign-reversal boundary.
"""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from glute_study.v01.geometry.glute_geometry import GlutealGeometryParams
from glute_study.v01.materials.constitutive import (
    LayerMaterial,
    ModelMaterialConfig,
    load_config,
    shear_and_nu_to_kappa,
)
from glute_study.v01.meshes.mesh_generator import generate_gluteal_mesh
from glute_study.v01.solvers.fem3d_solver import FEM3DSolver


def _evaluate_single_ratio_pair(args: tuple) -> dict:
    series_name, ratio, mu_ref, rho_ctrl, nu, tau_d, mesh_spec, cfg = args
    gp = GlutealGeometryParams.from_config(cfg, linear_scale=1.0)
    mesh = generate_gluteal_mesh(gp, **mesh_spec, elem_type="hex8_fbar")
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    if series_name == "fixed_muscle":
        mu_m = mu_ref
        mu_f = ratio * mu_ref
    elif series_name == "fixed_fat":
        mu_f = mu_ref
        mu_m = mu_ref / ratio
    else:
        raise ValueError(series_name)

    # Measure exact reference layer volume fractions on this mesh
    dummy_mu = np.full(mesh.elements.shape[0], 1000.0)
    dummy_slv = FEM3DSolver(
        mesh.nodes_ref, mesh.elements, "hex8_fbar",
        dummy_mu, dummy_mu * 50.0, np.full_like(dummy_mu, rho_ctrl),
        np.zeros_like(dummy_mu), mesh.base_node_ids, mesh.elem_layer, mesh,
    )
    st0 = dummy_slv.assemble(mesh.nodes_ref, compute_tangent=False)
    is_m = mesh.elem_layer == 0
    vm = float(np.sum(st0.elem_vol_ref[is_m]))
    vf = float(np.sum(st0.elem_vol_ref[~is_m]))
    w_m = vm / (vm + vf)
    w_f = vf / (vm + vf)
    mu_hom = w_m * mu_m + w_f * mu_f

    def _make_cfg(cid: str, mm_val: float, mf_val: float, is_l0: bool) -> ModelMaterialConfig:
        lm = LayerMaterial("ControlledMuscle_CatD", rho_ctrl, mm_val, mm_val, shear_and_nu_to_kappa(mm_val, nu), nu, tau_d, "D", "sensitivity_cat_D")
        lf = LayerMaterial("ControlledFat_CatD", rho_ctrl, mf_val, mf_val, shear_and_nu_to_kappa(mf_val, nu), nu, tau_d, "D", "sensitivity_cat_D")
        return ModelMaterialConfig(cid, cid, "D", is_l0, lm, lf)

    # Use sufficient gravity load steps & Newton iterations when softest layer is 200 Pa
    min_mu = min(mu_m, mu_f)
    n_load = 8 if min_mu <= 300.0 else (5 if min_mu <= 600.0 else 3)
    pert_g = 1.05  # Clean +0.05G finite perturbation across full 200 Pa .. 20 kPa stiffness span

    res_pair = {}
    for tag, cfg_mat in (
        ("L1", _make_cfg(f"L1_{series_name}_{ratio}", mu_m, mu_f, False)),
        ("L0", _make_cfg(f"L0_{series_name}_{ratio}", mu_hom, mu_hom, True)),
    ):
        slv = FEM3DSolver.from_gluteal_mesh(mesh, cfg_mat)
        eq1 = slv.solve_static_equilibrium(g_vec, tol_force_n=1e-8, max_iters=80, load_steps=n_load)
        mod = slv.solve_modal_and_harmonic(
            eq1.x_eq, num_modes=8, loss_factor=0.12, freqs_hz=np.linspace(0.5, 25.0, 120)
        )
        # Step directly from 1.00G equilibrium to 1.05G in 1 step (do NOT pass load_steps=2 which unloads to 0.525G!)
        eq_p = slv.solve_static_equilibrium(
            pert_g * g_vec, x_init=eq1.x_eq, tol_force_n=1e-8, max_iters=60, load_steps=1
        )
        dec = slv.simulate_free_decay(
            x_eq_1g=eq1.x_eq, x_init=eq_p.x_eq, g_vec=g_vec,
            duration_s=0.35, dt_s=0.001, damping_scale=1.0, tol_force_n=1e-7,
        )

        # Compute static mean-square & cross-term on all skin/fascia pairs
        s_ids = mesh.skin_node_ids
        m_ids = mesh.fascia_node_ids
        us = eq1.x_eq[s_ids] - mesh.nodes_ref[s_ids]
        um = eq1.x_eq[m_ids] - mesh.nodes_ref[m_ids]
        uf = us - um
        areas = mesh.skin_patch_area
        at = float(np.sum(areas))
        ms_s = float(np.sum(areas * np.sum(us ** 2, axis=1)) / at) * 1e6
        ms_m = float(np.sum(areas * np.sum(um ** 2, axis=1)) / at) * 1e6
        ms_f = float(np.sum(areas * np.sum(uf ** 2, axis=1)) / at) * 1e6
        cr_mf = float(np.sum(areas * 2.0 * np.sum(um * uf, axis=1)) / at) * 1e6

        ftot = dec.f_react_pelvis_n + dec.f_react_femur_n
        res_pair[tag] = {
            "total_mass_kg": eq1.total_mass_kg,
            "g0_u_s_rms_mm": eq1.decomposition["all"]["u_s_rms_mm"],
            "g0_u_m_rms_mm": eq1.decomposition["all"]["u_m_rms_mm"],
            "g0_u_f_rms_mm": eq1.decomposition["all"]["u_f_rms_mm"],
            "g0_rel_ratio": eq1.decomposition["all"]["rel_ratio_uf_over_us"],
            "g0_ms_u_s_mm2": ms_s,
            "g0_ms_u_m_mm2": ms_m,
            "g0_ms_u_f_mm2": ms_f,
            "g0_cross_2um_uf_mm2": cr_mf,
            "f1_hz": float(mod.freqs_hz[0]),
            "f2_hz": float(mod.freqs_hz[1]),
            "f4_hz": float(mod.freqs_hz[3]),
            "peak_mdyn_z_kg": float(np.max(mod.dyn_eff_mass_kg[:, 2])),
            "decay_u_s_rms_mm": dec.region_dynamic_rms["all"]["u_s_dyn_rms_mm"],
            "decay_u_f_rms_mm": dec.region_dynamic_rms["all"]["u_f_dyn_rms_mm"],
            "decay_rel_ratio": dec.region_dynamic_rms["all"]["rel_ratio_uf_over_us"],
            "fz_p2p_total_n": float(np.max(ftot[:, 2]) - np.min(ftot[:, 2])),
            "fz_p2p_pelvis_n": float(np.max(dec.f_react_pelvis_n[:, 2]) - np.min(dec.f_react_pelvis_n[:, 2])),
            "fz_p2p_femur_n": float(np.max(dec.f_react_femur_n[:, 2]) - np.min(dec.f_react_femur_n[:, 2])),
            "j_min": eq1.j_min,
        }

    r1, r0 = res_pair["L1"], res_pair["L0"]
    dfz_tot = r1["fz_p2p_total_n"] - r0["fz_p2p_total_n"]
    dfz_pel = r1["fz_p2p_pelvis_n"] - r0["fz_p2p_pelvis_n"]
    dfz_fem = r1["fz_p2p_femur_n"] - r0["fz_p2p_femur_n"]

    return {
        "provenance_tier": "D",
        "series": series_name,
        "ratio_mu_fat_over_mu_muscle": ratio,
        "log10_ratio": float(np.log10(ratio)),
        "mu_muscle_pa": mu_m,
        "mu_fat_pa": mu_f,
        "mu_hom_matched_pa": mu_hom,
        "controlled_density_kg_m3": rho_ctrl,
        "total_mass_kg": r1["total_mass_kg"],
        "l1_g0_u_s_rms_mm": r1["g0_u_s_rms_mm"],
        "l1_g0_u_m_rms_mm": r1["g0_u_m_rms_mm"],
        "l1_g0_u_f_rms_mm": r1["g0_u_f_rms_mm"],
        "l1_g0_rel_ratio_uf_us": r1["g0_rel_ratio"],
        "l0_g0_rel_ratio_uf_us": r0["g0_rel_ratio"],
        "l1_g0_ms_u_s_mm2": r1["g0_ms_u_s_mm2"],
        "l1_g0_ms_u_m_mm2": r1["g0_ms_u_m_mm2"],
        "l1_g0_ms_u_f_mm2": r1["g0_ms_u_f_mm2"],
        "l1_g0_cross_2um_uf_mm2": r1["g0_cross_2um_uf_mm2"],
        "l1_f1_hz": r1["f1_hz"],
        "l0_f1_hz": r0["f1_hz"],
        "l1_f2_hz": r1["f2_hz"],
        "l0_f2_hz": r0["f2_hz"],
        "l1_decay_rel_ratio_uf_us": r1["decay_rel_ratio"],
        "l0_decay_rel_ratio_uf_us": r0["decay_rel_ratio"],
        "l1_fz_p2p_total_n": r1["fz_p2p_total_n"],
        "l0_fz_p2p_total_n": r0["fz_p2p_total_n"],
        "delta_fz_p2p_total_n": dfz_tot,
        "rel_diff_fz_p2p_total_pct": 100.0 * dfz_tot / max(r0["fz_p2p_total_n"], 1e-12),
        "l1_fz_p2p_pelvis_n": r1["fz_p2p_pelvis_n"],
        "l0_fz_p2p_pelvis_n": r0["fz_p2p_pelvis_n"],
        "rel_diff_fz_p2p_pelvis_pct": 100.0 * dfz_pel / max(r0["fz_p2p_pelvis_n"], 1e-12),
        "l1_fz_p2p_femur_n": r1["fz_p2p_femur_n"],
        "l0_fz_p2p_femur_n": r0["fz_p2p_femur_n"],
        "rel_diff_fz_p2p_femur_pct": 100.0 * dfz_fem / max(r0["fz_p2p_femur_n"], 1e-12),
        "l1_peak_mdyn_z_kg": r1["peak_mdyn_z_kg"],
        "l0_peak_mdyn_z_kg": r0["peak_mdyn_z_kg"],
        "rel_diff_peak_mdyn_z_pct": 100.0 * (r1["peak_mdyn_z_kg"] - r0["peak_mdyn_z_kg"]) / max(r0["peak_mdyn_z_kg"], 1e-12),
        "l1_j_min": r1["j_min"],
    }


def _find_sign_reversals(ratios: np.ndarray, vals: np.ndarray) -> list[float]:
    """Locate sign-reversal boundaries in log10(ratio) space (including exact zero at ratio=1)."""
    crossings = []
    log_r = np.log10(ratios)
    for i in range(len(vals)):
        if abs(vals[i]) < 1e-9:
            crossings.append(float(ratios[i]))
    for i in range(len(vals) - 1):
        if abs(vals[i]) >= 1e-9 and abs(vals[i + 1]) >= 1e-9 and (vals[i] * vals[i + 1] < 0.0):
            t = -vals[i] / (vals[i + 1] - vals[i])
            lr_c = log_r[i] + t * (log_r[i + 1] - log_r[i])
            crossings.append(float(10.0 ** lr_c))
    return sorted(set(round(c, 4) for c in crossings))


def run_stiffness_ratio_sensitivity() -> dict:
    t0 = time.perf_counter()
    v01_dir = Path(__file__).resolve().parents[1]
    results_dir = v01_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(v01_dir / "config.yaml")

    sr_cfg = cfg["stage2"]["stiffness_ratio_sensitivity"]
    ratios = [float(r) for r in sr_cfg["ratios_mu_fat_over_mu_muscle"]]
    mu_ref = float(sr_cfg["fixed_reference_modulus_pa"])
    rho_ctrl = float(sr_cfg["controlled_uniform_density_kg_m3"])
    nu = float(sr_cfg["poisson_ratio"])
    tau_d = float(sr_cfg["eta_visco_s"])
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]

    tasks = []
    for s_name in ("fixed_muscle", "fixed_fat"):
        for r_val in ratios:
            tasks.append((s_name, r_val, mu_ref, rho_ctrl, nu, tau_d, mesh_spec, cfg))

    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(_evaluate_single_ratio_pair, tasks))

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "stage2_stiffness_ratio_sensitivity.csv", index=False)

    summary = {
        "provenance_tier": "D",
        "controlled_density_kg_m3": rho_ctrl,
        "controlled_total_mass_kg": float(df["total_mass_kg"].iloc[0]),
        "mass_max_deviation_kg": float(df["total_mass_kg"].max() - df["total_mass_kg"].min()),
        "wall_time_s": time.perf_counter() - t0,
        "series": {},
    }

    for s_name in ("fixed_muscle", "fixed_fat"):
        sdf = df[df["series"] == s_name].sort_values("ratio_mu_fat_over_mu_muscle")
        r_arr = sdf["ratio_mu_fat_over_mu_muscle"].to_numpy()
        dfz_tot = sdf["rel_diff_fz_p2p_total_pct"].to_numpy()
        dfz_pel = sdf["rel_diff_fz_p2p_pelvis_pct"].to_numpy()
        summary["series"][s_name] = {
            "sign_reversal_ratios_total_fz": _find_sign_reversals(r_arr, dfz_tot),
            "sign_reversal_ratios_pelvis_fz": _find_sign_reversals(r_arr, dfz_pel),
            "min_rel_diff_total_fz_pct": float(np.min(dfz_tot)),
            "max_rel_diff_total_fz_pct": float(np.max(dfz_tot)),
            "ratio_0p1_rel_diff_total_fz_pct": float(sdf.iloc[0]["rel_diff_fz_p2p_total_pct"]),
            "ratio_1p0_rel_diff_total_fz_pct": float(sdf[sdf["ratio_mu_fat_over_mu_muscle"] == 1.0]["rel_diff_fz_p2p_total_pct"].iloc[0]),
            "ratio_10p0_rel_diff_total_fz_pct": float(sdf.iloc[-1]["rel_diff_fz_p2p_total_pct"]),
            "ratio_0p1_decay_uf_us": float(sdf.iloc[0]["l1_decay_rel_ratio_uf_us"]),
            "ratio_10p0_decay_uf_us": float(sdf.iloc[-1]["l1_decay_rel_ratio_uf_us"]),
        }

    with open(results_dir / "stage2_stiffness_ratio_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    s = run_stiffness_ratio_sensitivity()
    print(f"Stiffness-ratio sensitivity completed in {s['wall_time_s']:.2f} s")
    for k, v in s["series"].items():
        print(f"  {k}: crossings={v['sign_reversal_ratios_total_fz']}, range=[{v['min_rel_diff_total_fz_pct']:.2f}%, {v['max_rel_diff_total_fz_pct']:.2f}%]")
