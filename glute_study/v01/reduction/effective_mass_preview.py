"""P1 empirical pelvis/thorax spectrum analyzer and preliminary G1 effective-mass summary."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal

from glute_study.v01.solvers.fem3d_solver import ModalAnalysisResult, StaticEquilibriumResult


def analyze_p1_motion_spectrum(repo_root: Path, save_dir: Path) -> dict:
    """Read P1 1 ms evaluation logs (read-only) and quantify pelvis/thorax spectral bands for G4."""
    p1_dir = repo_root / "gait" / "v01" / "results" / "p1_eval"
    natupy_dir = p1_dir / "natupy_1ms"

    fs = 1000.0  # 1 ms physics sampling
    freqs_common = None
    acc_psds_m1 = []
    acc_psds_m4 = []
    vel_psds_m1 = []
    pos_psds_m1 = []

    # 1. Open-loop 1 ms pelvis trajectories (M1 steady gait window)
    for seed in range(5):
        csv_p = p1_dir / f"openloop_pelvis_1ms_seed{seed}.csv"
        if not csv_p.exists():
            continue
        df = pd.read_csv(csv_p)
        m1_cols = [c for c in ("M1_x", "M1_y", "M1_z") if c in df.columns]
        if len(m1_cols) == 3:
            pos = df[m1_cols].to_numpy(dtype=float)
            pos_det = signal.detrend(pos, axis=0, type="linear")
            vel = np.gradient(pos, 1.0 / fs, axis=0)
            acc = np.gradient(vel, 1.0 / fs, axis=0)
            nper = min(1024, pos.shape[0])
            f_p, p_pos = signal.welch(pos_det, fs=fs, nperseg=nper, axis=0)
            _, p_vel = signal.welch(vel, fs=fs, nperseg=nper, axis=0)
            _, p_acc = signal.welch(acc, fs=fs, nperseg=nper, axis=0)
            freqs_common = f_p
            pos_psds_m1.append(np.sum(p_pos, axis=1))
            vel_psds_m1.append(np.sum(p_vel, axis=1))
            acc_psds_m1.append(np.sum(p_acc, axis=1))

    # 2. Full steady-window (t >= 2.010 s) 1 ms NatuPy thorax linear acceleration (M1 & M4)
    f_nat = None
    nat_m1_list = []
    nat_m4_list = []
    for seed in range(5):
        for cond, bucket in (("M1", nat_m1_list), ("M4", nat_m4_list)):
            npz_p = natupy_dir / f"natupy_1ms_seed{seed}_{cond}_eval100.npz"
            if not npz_p.exists():
                continue
            with np.load(npz_p) as data:
                t = data["time_s"]
                acc = data["torso_linacc_world_mps2"]
                mask = t >= 2.010
                if np.sum(mask) >= 2048:
                    acc_ss = acc[mask] - np.mean(acc[mask], axis=0, keepdims=True)
                    f_w, psd_w = signal.welch(acc_ss, fs=fs, nperseg=2048, axis=0)
                    f_nat = f_w
                    bucket.append(np.sum(psd_w, axis=1))

    def _cum_frac(f_arr: np.ndarray, psd_arr: np.ndarray, f_cut: float) -> float:
        tot = float(np.trapezoid(psd_arr, f_arr))
        sub = f_arr <= f_cut
        return float(np.trapezoid(psd_arr[sub], f_arr[sub]) / max(tot, 1e-30))

    summary = {"sampling_hz": fs}
    if freqs_common is not None and len(pos_psds_m1) > 0:
        p_pos_mean = np.mean(pos_psds_m1, axis=0)
        p_vel_mean = np.mean(vel_psds_m1, axis=0)
        p_acc_mean = np.mean(acc_psds_m1, axis=0)
        summary["pelvis_openloop_M1"] = {
            "disp_energy_frac_le_15hz": _cum_frac(freqs_common, p_pos_mean, 15.0),
            "vel_energy_frac_le_15hz": _cum_frac(freqs_common, p_vel_mean, 15.0),
            "vel_energy_frac_le_25hz": _cum_frac(freqs_common, p_vel_mean, 25.0),
            "acc_energy_frac_le_15hz": _cum_frac(freqs_common, p_acc_mean, 15.0),
            "acc_energy_frac_le_25hz": _cum_frac(freqs_common, p_acc_mean, 25.0),
            "acc_energy_frac_le_40hz": _cum_frac(freqs_common, p_acc_mean, 40.0),
        }

    if f_nat is not None and len(nat_m1_list) > 0 and len(nat_m4_list) > 0:
        m1_acc_psd = np.mean(nat_m1_list, axis=0)
        m4_acc_psd = np.mean(nat_m4_list, axis=0)

        # Find dominant fundamental & 2nd harmonic peaks below 35 Hz
        band1 = (f_nat >= 5.0) & (f_nat <= 16.0)
        band2 = (f_nat > 16.0) & (f_nat <= 30.0)
        f_peak1_m4 = float(f_nat[band1][np.argmax(m4_acc_psd[band1])])
        f_peak2_m4 = float(f_nat[band2][np.argmax(m4_acc_psd[band2])])

        summary["torso_steady_1ms_acceleration"] = {
            "dominant_step_fundamental_hz": f_peak1_m4,
            "second_impact_harmonic_hz": f_peak2_m4,
            "M1_energy_frac_le_15hz": _cum_frac(f_nat, m1_acc_psd, 15.0),
            "M1_energy_frac_le_25hz": _cum_frac(f_nat, m1_acc_psd, 25.0),
            "M1_energy_frac_le_30hz": _cum_frac(f_nat, m1_acc_psd, 30.0),
            "M1_energy_frac_le_40hz": _cum_frac(f_nat, m1_acc_psd, 40.0),
            "M4_energy_frac_le_15hz": _cum_frac(f_nat, m4_acc_psd, 15.0),
            "M4_energy_frac_le_25hz": _cum_frac(f_nat, m4_acc_psd, 25.0),
            "M4_energy_frac_le_30hz": _cum_frac(f_nat, m4_acc_psd, 30.0),
            "M4_energy_frac_le_40hz": _cum_frac(f_nat, m4_acc_psd, 40.0),
        }

        keep = f_nat <= 60.0
        pd.DataFrame({
            "freq_hz": f_nat[keep],
            "torso_acc_psd_M1": m1_acc_psd[keep],
            "torso_acc_psd_M4": m4_acc_psd[keep],
        }).to_csv(save_dir / "p1_motion_psd_curves.csv", index=False)

    with open(save_dir / "p1_motion_spectrum_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def summarize_passive_effective_mass(
    eq_res: StaticEquilibriumResult,
    mod_res: ModalAnalysisResult,
) -> dict:
    """Extract directional passive modal effective mass preview (Stage 1 G1 baseline for H5 & G6)."""
    axes = ("AP_X", "ML_Y", "SI_Z")
    out = {
        "total_mass_kg": eq_res.total_mass_kg,
        "free_deformable_mass_kg": mod_res.free_mass_kg,
        "directions": {},
    }
    for a_idx, a_name in enumerate(axes):
        m_modes = mod_res.modal_eff_mass_kg[:, a_idx]
        dom_k = int(np.argmax(m_modes))
        f_dom = float(mod_res.freqs_hz[dom_k])
        m_dom = float(m_modes[dom_k])
        om_dom = 2.0 * np.pi * f_dom
        k_eq = (om_dom ** 2) * m_dom
        out["directions"][a_name] = {
            "dominant_mode_index_1based": dom_k + 1,
            "dominant_freq_hz": f_dom,
            "dominant_modal_eff_mass_kg": m_dom,
            "dominant_frac_of_total_mass": m_dom / max(eq_res.total_mass_kg, 1e-12),
            "sum_top3_modes_eff_mass_kg": float(np.sum(np.sort(m_modes)[-3:])),
            "sum_top10_modes_eff_mass_kg": float(np.sum(m_modes)),
            "equiv_single_mode_stiffness_n_per_m": k_eq,
            "peak_harmonic_dyn_eff_mass_kg": float(np.max(mod_res.dyn_eff_mass_kg[:, a_idx])),
            "peak_harmonic_freq_hz": float(
                mod_res.harmonic_freqs_hz[int(np.argmax(mod_res.dyn_eff_mass_kg[:, a_idx]))]
            ),
        }
    return out
