"""Stage 2 Requirement 4: G4 Periodic Pelvic Excitation & 2D (Activation x Frequency) Response Maps.

Executes on CPU (4-core parallel):
  1. Exact 6-DOF Full-Space Sparse Complex Harmonic Sweep across 0.5-40.0 Hz:
     - Dense 0.20 Hz resolution across the 2.0-7.0 Hz physiological locomotion & resonance band
     - Explicit inclusion AND strict regime separation of P1 B0 spherical-foot impact artifact
       frequencies (11.2305 Hz and 21.9727 Hz) from human locomotion conditions (1.0-7.0 Hz)
     - Evaluates all 6 muscle activations a in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0] on L3_Full
       (plus L2_Tied and L2_Slip passive references at a=0.0)
  2. Extracts 2D (Activation x Frequency) maps for:
     - Relative displacement amplitude (surface u_s, fat u_f, true material slip u_slip_mat, R_{f/s})
     - Resonance frequency ridge f_res(a)
     - Phase lags (surface-vs-pelvis and fat-vs-fascia)
     - Directional dynamic effective mass |M_dyn(f, a)| and rotational effective inertia
     - Skeletal transmitted reaction forces (Pelvis, Femur, Total)
     - Viscoelastic dissipated energy per cycle E_diss
  3. Small-Amplitude Linear vs Large-Amplitude Nonlinear Time-Domain Newmark Comparison:
     - Compares 0.5 m/s^2 vs 6.0 m/s^2 vertical SI_Z periodic excitation at human locomotion
       frequencies (2.0, 3.6, 5.5 Hz) and separately at P1 B0 artifact frequencies (11.2305, 21.9727 Hz).
"""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from glute_study.v01.geometry.glute_geometry import GlutealGeometryParams
from glute_study.v01.materials.constitutive import load_config
from glute_study.v01.meshes.mesh_stage2 import generate_split_interface_gluteal_mesh
from glute_study.v01.solvers.fem3d_stage2 import Stage2ConstitutiveSpec, Stage2FEM3DSolver


def build_g4_frequency_grid(cfg: dict) -> tuple[np.ndarray, set[float], set[float]]:
    g4 = cfg["stage2"]["g4_periodic_excitation"]
    low = np.arange(g4["low_band_hz"][0], g4["low_band_hz"][1] + 1e-9, g4["low_step_hz"])
    foc = np.arange(g4["focus_band_hz"][0], g4["focus_band_hz"][1] + 1e-9, g4["focus_step_hz"])
    mid = np.arange(g4["mid_band_hz"][0], g4["mid_band_hz"][1] + 1e-9, g4["mid_step_hz"])
    ext = np.arange(g4["ext_band_hz"][0], g4["ext_band_hz"][1] + 1e-9, g4["ext_step_hz"])
    diag = np.arange(g4["diag_band_hz"][0], g4["diag_band_hz"][1] + 1e-9, g4["diag_step_hz"])
    hum_disc = np.array(g4["human_locomotion_discrete_hz"], dtype=float)
    p1_disc = np.array(g4["p1_b0_artifact_discrete_hz"], dtype=float)

    raw = np.concatenate([low, foc, mid, ext, diag, hum_disc, p1_disc])
    freqs = np.unique(np.round(raw, 4))
    return freqs, set(np.round(hum_disc, 4)), set(np.round(p1_disc, 4))


def classify_frequency_regime(f_hz: float, p1_set: set[float]) -> str:
    fr = round(float(f_hz), 4)
    if any(abs(fr - p) < 1e-3 for p in p1_set):
        return "p1_b0_spherical_foot_artifact"
    if 1.0 <= fr <= 7.0:
        return "human_locomotion"
    if fr < 1.0:
        return "quasi_static_sub1hz"
    return "extended_broadband_diagnostic"


def _presolve_l3_activation_equilibria(cfg: dict, act_levels: list[float], cap_dv: float, cache_path: Path) -> dict[float, np.ndarray]:
    gp = GlutealGeometryParams.from_config(cfg)
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]
    mesh = generate_split_interface_gluteal_mesh(gp, **mesh_spec, capsule_transition_dv=cap_dv)
    slv = Stage2FEM3DSolver(mesh, Stage2ConstitutiveSpec.from_config(cfg, "L3_Full"))
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    if cache_path.exists():
        x_prev = np.load(cache_path)["x_c00"]
    else:
        x_prev = slv.solve_equilibrium_continuation(g_vec, q_hip_deg=0.0, activation=0.0, compute_projection=False).x_eq

    out = {0.0: x_prev}
    a_prev = 0.0
    for a_val in sorted(act_levels):
        if a_val <= 0.0:
            continue
        eq = slv.solve_equilibrium_continuation(
            g_vec, q_hip_deg=0.0, activation=a_val, n_steps=1,
            x_start=x_prev, q_hip_start_deg=0.0, activation_start=a_prev, compute_projection=False,
        )
        out[a_val] = eq.x_eq
        x_prev = eq.x_eq
        a_prev = a_val
    return out


def _worker_harmonic_sweep_one_state(args: tuple) -> list[dict]:
    variant_id, activation, x_eq_opt, freqs_hz, p1_set, cap_dv, cfg = args
    t_w = time.perf_counter()
    gp = GlutealGeometryParams.from_config(cfg)
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]
    mesh = generate_split_interface_gluteal_mesh(gp, **mesh_spec, capsule_transition_dv=cap_dv)
    spec = Stage2ConstitutiveSpec.from_config(cfg, variant_id)
    slv = Stage2FEM3DSolver(mesh, spec)
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    if x_eq_opt is not None:
        x_eq = x_eq_opt
    else:
        x_eq = slv.solve_equilibrium_continuation(
            g_vec, q_hip_deg=0.0, activation=activation, compute_projection=False
        ).x_eq

    rows = slv.solve_exact_harmonic_6dof(
        x_eq, activation=activation, freqs_hz=freqs_hz,
        acc_amp_trans_mps2=1.0, ang_acc_amp_rads2=10.0,
    )
    for r in rows:
        r["variant_id"] = variant_id
        r["excitation_regime"] = classify_frequency_regime(r["freq_hz"], p1_set)
        r["in_focus_2_to_7hz"] = bool(2.0 <= r["freq_hz"] <= 7.0)
    print(f"  [G4 Harmonic {variant_id} a={activation:.2f}] done in {time.perf_counter()-t_w:.1f}s", flush=True)
    return rows


def _worker_nonlinear_time_domain_case(args: tuple) -> dict:
    case_label, regime_tag, activation, x_eq, freq_hz, acc_amp_mps2, cap_dv, cfg = args
    t_w = time.perf_counter()
    gp = GlutealGeometryParams.from_config(cfg)
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]
    mesh = generate_split_interface_gluteal_mesh(gp, **mesh_spec, capsule_transition_dv=cap_dv)
    spec = Stage2ConstitutiveSpec.from_config(cfg, "L3_Full")
    slv = Stage2FEM3DSolver(mesh, spec)
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    n_cycles = 5 if freq_hz >= 5.0 else 4
    dur_s = n_cycles / float(freq_hz)
    dt_s = 0.001 if freq_hz >= 10.0 else 0.002
    t_ramp = 1.0 / float(freq_hz)
    omega = 2.0 * np.pi * float(freq_hz)

    def _acc_fn(t: float) -> np.ndarray:
        env = 0.5 * (1.0 - np.cos(np.pi * t / t_ramp)) if t < t_ramp else 1.0
        return np.array([0.0, 0.0, env * acc_amp_mps2 * np.sin(omega * t)], dtype=float)

    dyn = slv.simulate_dynamic_excitation(
        x_eq, g_vec, activation=activation, pelvis_acc_fn=_acc_fn,
        duration_s=dur_s, dt_s=dt_s, tol_force_n=2e-6,
    )
    half_idx = len(dyn["t_s"]) // 2
    dt_half = float(dyn["t_s"][-1] - dyn["t_s"][half_idx])
    dw_diss = float(dyn["w_diss_j"][-1] - dyn["w_diss_j"][half_idx])
    cycles_half = dt_half * float(freq_hz)
    e_diss_per_cycle_mj = (dw_diss / max(cycles_half, 1e-9)) * 1e3

    m_dyn_eff_nl_kg = dyn["steady_fz_p2p_n"] / (2.0 * acc_amp_mps2)
    rel_ratio = dyn["steady_u_f_rms_mm"] / max(dyn["steady_u_s_rms_mm"], 1e-12)
    print(f"  [G4 Nonlinear {case_label}] done in {time.perf_counter()-t_w:.1f}s", flush=True)

    return {
        "case_label": case_label,
        "excitation_regime": regime_tag,
        "variant_id": "L3_Full",
        "activation": activation,
        "freq_hz": freq_hz,
        "acc_amp_z_mps2": acc_amp_mps2,
        "amplitude_regime": "small_linear_0p5mps2" if acc_amp_mps2 <= 1.0 else "large_nonlinear_6p0mps2",
        "steady_u_s_rms_mm": dyn["steady_u_s_rms_mm"],
        "steady_u_s_rms_per_mps2_mm": dyn["steady_u_s_rms_mm"] / acc_amp_mps2,
        "steady_u_m_rms_mm": dyn["steady_u_m_rms_mm"],
        "steady_u_f_rms_mm": dyn["steady_u_f_rms_mm"],
        "steady_u_slip_mat_rms_mm": dyn["steady_u_slip_mat_rms_mm"],
        "steady_rel_ratio_uf_over_us": rel_ratio,
        "steady_ms_u_s_mm2": dyn["steady_ms_u_s_mm2"],
        "steady_ms_u_m_mm2": dyn["steady_ms_u_m_mm2"],
        "steady_ms_u_f_mm2": dyn["steady_ms_u_f_mm2"],
        "steady_cross_2um_uf_mm2": dyn["steady_cross_2um_uf_mm2"],
        "steady_fz_p2p_n": dyn["steady_fz_p2p_n"],
        "nonlinear_dyn_eff_mass_z_kg": m_dyn_eff_nl_kg,
        "e_diss_per_cycle_mj": e_diss_per_cycle_mj,
        "e_diss_per_cycle_per_mps2_sq_mj": e_diss_per_cycle_mj / (acc_amp_mps2 ** 2),
    }


def run_g4_periodic_experiments() -> dict:
    t0 = time.perf_counter()
    v01_dir = Path(__file__).resolve().parents[1]
    results_dir = v01_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(v01_dir / "config.yaml")

    freqs_hz, hum_set, p1_set = build_g4_frequency_grid(cfg)
    act_levels = [float(a) for a in cfg["stage2"]["g2_g3_experiments"]["activation_levels"]]
    cap_dv = float(cfg["stage2"]["g2_g3_experiments"]["capsule_transition_dv"])
    g4_cfg = cfg["stage2"]["g4_periodic_excitation"]
    amp_lin = float(g4_cfg["linear_acc_amp_mps2"])
    amp_nl = float(g4_cfg["nonlinear_acc_amp_mps2"])

    x_eq_map = _presolve_l3_activation_equilibria(
        cfg, act_levels, cap_dv, results_dir / "_stage2_fields_cache.npz"
    )
    print(f"  [G4] Pre-solved {len(x_eq_map)} L3_Full activation equilibria in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1. Parallel 6-DOF Complex Harmonic Sweeps
    harm_tasks = [("L3_Full", a_val, x_eq_map[a_val], freqs_hz, p1_set, cap_dv, cfg) for a_val in act_levels]
    harm_tasks.append(("L2_Tied", 0.0, None, freqs_hz, p1_set, cap_dv, cfg))
    harm_tasks.append(("L2_Slip", 0.0, None, freqs_hz, p1_set, cap_dv, cfg))

    with ProcessPoolExecutor(max_workers=4) as pool:
        harm_lists = list(pool.map(_worker_harmonic_sweep_one_state, harm_tasks))

    all_harm_rows = [r for sub in harm_lists for r in sub]
    df_grid = pd.DataFrame(all_harm_rows)
    df_grid.to_csv(results_dir / "stage2_g4_2d_map_grid.csv", index=False)

    # 2. Extract resonance ridge f_res(a) across activations and DOFs on L3_Full
    df_l3 = df_grid[df_grid["variant_id"] == "L3_Full"]
    ridge_rows = []
    for dof in ("AP_X", "ML_Y", "SI_Z", "Roll_Rx", "Pitch_Ry", "Yaw_Rz"):
        for a_val in act_levels:
            sub = df_l3[(df_l3["excitation_dof"] == dof) & (np.isclose(df_l3["activation"], a_val))].sort_values("freq_hz")
            idx_pk = int(sub["u_s_rms_mm"].idxmax())
            r_pk = sub.loc[idx_pk]
            idx_md = int(sub["dyn_eff_mass_or_inertia"].idxmax())
            r_md = sub.loc[idx_md]
            ridge_rows.append({
                "excitation_dof": dof,
                "activation": a_val,
                "f_res_disp_hz": float(r_pk["freq_hz"]),
                "peak_u_s_rms_mm_per_unit": float(r_pk["u_s_rms_mm"]),
                "peak_u_f_rms_mm_per_unit": float(r_pk["u_f_rms_mm"]),
                "peak_u_slip_mat_rms_mm_per_unit": float(r_pk["u_slip_mat_rms_mm"]),
                "rel_ratio_at_res": float(r_pk["rel_ratio_uf_over_us"]),
                "phase_lag_s_at_res_deg": float(r_pk["phase_lag_s_deg"]),
                "f_res_mdyn_hz": float(r_md["freq_hz"]),
                "peak_dyn_eff_mass_or_inertia": float(r_md["dyn_eff_mass_or_inertia"]),
                "static_0p5hz_dyn_eff_mass_or_inertia": float(sub.iloc[0]["dyn_eff_mass_or_inertia"]),
                "peak_f_react_total_amp_n": float(sub["f_react_total_amp_n"].max()),
                "peak_e_diss_per_cycle_mj": float(sub["e_diss_per_cycle_mj"].max()),
            })
    df_ridge = pd.DataFrame(ridge_rows)
    df_ridge.to_csv(results_dir / "stage2_g4_resonance_ridge_by_activation.csv", index=False)

    # 3. Strictly separate Human Locomotion table vs P1 B0 Spherical-Foot Artifact table
    nl_tasks = [
        ("human_2p0Hz_a0_lin", "human_locomotion", 0.0, x_eq_map[0.0], 2.0, amp_lin, cap_dv, cfg),
        ("human_2p0Hz_a0_nl", "human_locomotion", 0.0, x_eq_map[0.0], 2.0, amp_nl, cap_dv, cfg),
        ("human_3p0Hz_a0_lin", "human_locomotion", 0.0, x_eq_map[0.0], 3.0, amp_lin, cap_dv, cfg),
        ("human_3p0Hz_a0_nl", "human_locomotion", 0.0, x_eq_map[0.0], 3.0, amp_nl, cap_dv, cfg),
        ("human_3p0Hz_a0p75_nl", "human_locomotion", 0.75, x_eq_map[0.75], 3.0, amp_nl, cap_dv, cfg),
        ("human_4p5Hz_a0p75_lin", "human_locomotion", 0.75, x_eq_map[0.75], 4.5, amp_lin, cap_dv, cfg),
        ("human_4p5Hz_a0p75_nl", "human_locomotion", 0.75, x_eq_map[0.75], 4.5, amp_nl, cap_dv, cfg),
        ("p1_b0_11p23Hz_a0_nl", "p1_b0_spherical_foot_artifact", 0.0, x_eq_map[0.0], 11.2305, amp_nl, cap_dv, cfg),
        ("p1_b0_11p23Hz_a0p75_nl", "p1_b0_spherical_foot_artifact", 0.75, x_eq_map[0.75], 11.2305, amp_nl, cap_dv, cfg),
        ("p1_b0_21p97Hz_a0_nl", "p1_b0_spherical_foot_artifact", 0.0, x_eq_map[0.0], 21.9727, amp_nl, cap_dv, cfg),
        ("p1_b0_21p97Hz_a0p75_nl", "p1_b0_spherical_foot_artifact", 0.75, x_eq_map[0.75], 21.9727, amp_nl, cap_dv, cfg),
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        nl_rows = list(pool.map(_worker_nonlinear_time_domain_case, nl_tasks))
    df_nl = pd.DataFrame(nl_rows)

    df_hum_harm = df_l3[df_l3["freq_hz"].round(4).isin(hum_set)].copy()
    df_p1_harm = df_l3[df_l3["excitation_regime"] == "p1_b0_spherical_foot_artifact"].copy()
    df_hum_harm.to_csv(results_dir / "stage2_g4_human_locomotion_harmonic.csv", index=False)
    df_p1_harm.to_csv(results_dir / "stage2_g4_p1_b0_artifact_harmonic.csv", index=False)

    df_nl[df_nl["excitation_regime"] == "human_locomotion"].to_csv(
        results_dir / "stage2_g4_human_locomotion_nonlinear_td.csv", index=False
    )
    df_nl[df_nl["excitation_regime"] == "p1_b0_spherical_foot_artifact"].to_csv(
        results_dir / "stage2_g4_p1_b0_artifact_nonlinear_td.csv", index=False
    )

    siz_ridge = df_ridge[df_ridge["excitation_dof"] == "SI_Z"].sort_values("activation")
    summary = {
        "wall_time_s": time.perf_counter() - t0,
        "n_frequencies": int(len(freqs_hz)),
        "focus_band_2_to_7hz_step_hz": float(g4_cfg["focus_step_hz"]),
        "n_total_harmonic_rows": int(len(df_grid)),
        "si_z_resonance_shift_hz": {
            "a_0p0": float(siz_ridge.iloc[0]["f_res_disp_hz"]),
            "a_0p5": float(siz_ridge[np.isclose(siz_ridge["activation"], 0.5)]["f_res_disp_hz"].iloc[0]),
            "a_1p0": float(siz_ridge.iloc[-1]["f_res_disp_hz"]),
        },
        "si_z_peak_dyn_eff_mass_kg": {
            "a_0p0": float(siz_ridge.iloc[0]["peak_dyn_eff_mass_or_inertia"]),
            "a_1p0": float(siz_ridge.iloc[-1]["peak_dyn_eff_mass_or_inertia"]),
        },
        "human_vs_p1_b0_separation": {
            "human_discrete_frequencies_hz": sorted(list(hum_set)),
            "p1_b0_artifact_frequencies_hz": sorted(list(p1_set)),
            "human_harmonic_rows": int(len(df_hum_harm)),
            "p1_b0_artifact_harmonic_rows": int(len(df_p1_harm)),
        },
        "nonlinear_time_domain_cases": nl_rows,
    }
    with open(results_dir / "stage2_g4_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    s = run_g4_periodic_experiments()
    print(f"G4 periodic experiments completed in {s['wall_time_s']:.2f}s | freqs={s['n_frequencies']} | SI_Z f_res={s['si_z_resonance_shift_hz']}", flush=True)
