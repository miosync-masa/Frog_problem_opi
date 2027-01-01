"""GluteStudy v0.1 Phase G5-B — Multi-Layer Tissue Response to Identical P1 Locomotion Trajectories.

Executes (on 4 CPU workers, strictly after G5-B gateway verification PASS):
  1. 40 primary time-domain simulations across train_seed = 0..3 x {M1, M4} (eval_seed = 100)
     over the common valid P1 steady locomotion window [2.010, 4.060] s (2.050 s at dt = 1.0 ms:
     50 ms C1 cosine onset ramp + 2.000 s pure un-ramped steady interval [2.060, 4.060] s):
       - L1             (Stage 1 L1_SetA_Then2012 conformal baseline, a = 0.0)
       - L2_Tied        (Fascia + skin membranes + pure adipose, bonded interface, a = 0.0)
       - L2_Slip        (Fascia + skin membranes + pure adipose, hyaluronan sliding interface, a = 0.0)
       - L3_Full_a0p00  (Anisotropic fiber + sliding + membranes, fixed intervention a = 0.0)
       - L3_Full_a0p75  (Anisotropic fiber + sliding + membranes, fixed intervention a = 0.75;
                         assumed intervention level, NOT estimated from PPO joint torques)
     Note: train_seed = 4 is strictly excluded and reserved untouched for Phase G6.
  2. Strict factor separation:
       (a) Material / interface / activation differences on the IDENTICAL boundary trajectory
       (b) M1 vs M4 boundary trajectory differences under the IDENTICAL FEM model & activation
     FEM skeletal reactions are NEVER added onto P1's secondary 0.50 kg point-mass reactions.
  3. Boundary-DOF contribution ablation on seed=0 M1 ([2.010, 4.060] s) separating 6-DOF pelvis
     linear/rotational inertial excitation from 1-DOF sagittal hip flexion/extension deformation.
  4. Spectral band separation on the pure un-ramped steady interval [2.060, 4.060] s
     (Tw = 2.000 s, N = 2,001 samples at 1000 Hz, Hann window, df = 0.5000 Hz, ENBW = 0.7500 Hz):
       - Physiological locomotion band: 1.0 - 7.0 Hz
       - B0 spherical-foot fundamental impact band: 9.5 - 13.0 Hz (~11.23 Hz)
       - B0 spherical-foot 2nd impact harmonic band: 19.5 - 24.5 Hz (~21.97 Hz)
       - Higher-harmonic diagnostic band: 24.5 - 40.0 Hz
     Weak-input bands are strictly masked to NaN rather than forcing unreliable gain ratios.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from glute_study.v01.materials.constitutive import load_config
from glute_study.v01.solvers.fem3d_g5 import G5DynamicFEMSolver, G5TrajectoryInterpolator


MAIN_REPO_ROOT = Path(__file__).resolve().parents[3]
GLUTE_V01_DIR = Path(__file__).resolve().parents[1]
G5_RESULTS_DIR = GLUTE_V01_DIR / "results" / "g5"
G5_TRAJ_NPZ_DIR = G5_RESULTS_DIR / "trajectories_1ms"
G5_RESP_NPZ_DIR = G5_RESULTS_DIR / "timeseries_npz"

G5B_TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2, 3)  # seed=4 strictly reserved for G6!
G5B_CONDITIONS: tuple[str, ...] = ("M1", "M4")
G5B_MODEL_CONFIGS: tuple[tuple[str, str, float], ...] = (
    ("L1", "L1", 0.0),
    ("L2_Tied", "L2_Tied", 0.0),
    ("L2_Slip", "L2_Slip", 0.0),
    ("L3_Full_a0p00", "L3_Full", 0.0),
    ("L3_Full_a0p75", "L3_Full", 0.75),
)

SPECTRAL_BANDS: tuple[tuple[str, str, float, float], ...] = (
    ("band_1_to_7hz", "low_freq_1_to_7hz", 1.0, 7.0),
    ("band_b0_f1_9p5_to_13hz", "b0_spherical_foot_f1_11p23hz", 9.5, 13.0),
    ("band_b0_f2_19p5_to_24p5hz", "b0_spherical_foot_f2_21p97hz", 19.5, 24.5),
    ("band_high_24p5_to_40hz", "b0_high_impact_24p5_to_40hz", 24.5, 40.0),
)

# Explicit weak-input thresholds below which response/input ratios are set strictly to NaN
MIN_ACC_BAND_RMS_MPS2: float = 2.0
MIN_ACC_BAND_POWER_FRAC: float = 0.04
MIN_HIP_BAND_RMS_DEG: float = 0.75
MIN_HIP_BAND_POWER_FRAC: float = 0.04


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_hann_onesided_psd(sig: np.ndarray, dt_s: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute energy-preserving one-sided Hann-windowed PSD S(f) [unit^2/Hz] for 1D or (N, D) signal.

    For D-dimensional vector signals, returns summed vector PSD sum_d S_d(f) so integral S(f) df == E[||x - mu||^2].
    """
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n = arr.shape[0]
    fs = 1.0 / dt_s
    df_hz = fs / float(n)
    arr_ac = arr - np.mean(arr, axis=0, keepdims=True)
    win = np.hanning(n)
    u_norm = float(np.mean(win**2))  # Window power normalization (~0.375)
    xw = arr_ac * win[:, None]
    fft_vals = np.fft.rfft(xw, axis=0)
    psd = (np.sum(np.abs(fft_vals) ** 2, axis=1)) / (fs * float(n) * u_norm)
    if n % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    freqs = np.fft.rfftfreq(n, d=dt_s)
    return freqs, psd, df_hz


def _analyze_run_spectra(
    *,
    t_s: np.ndarray,
    traj: G5TrajectoryInterpolator,
    ts_out: dict[str, np.ndarray],
    t_spec_start_s: float = 2.060,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    mask = t_s >= (t_spec_start_s - 1.0e-7)
    t_w = t_s[mask]
    dt_s = float(np.mean(np.diff(t_w)))

    # Sample exact inputs at t_w
    ap_w = np.array([traj.eval_at(float(tv)).a_proper_local_mps2 for tv in t_w], dtype=np.float64)
    al_w = np.array([traj.eval_at(float(tv)).alpha_local_rads2 for tv in t_w], dtype=np.float64)
    qh_w = np.array([traj.eval_at(float(tv)).q_hip_deg for tv in t_w], dtype=np.float64)

    us_c_mm = ts_out["u_central_s_m"][mask] * 1.0e3
    um_c_mm = ts_out["u_central_m_m"][mask] * 1.0e3
    uf_c_mm = ts_out["u_central_f_m"][mask] * 1.0e3
    usl_c_mm = ts_out["u_central_slip_mat_m"][mask] * 1.0e3
    fp_n = ts_out["f_pelvis_n"][mask]
    ff_n = ts_out["f_femur_n"][mask]
    ft_n = fp_n + ff_n

    freqs, psd_ap, df_hz = compute_hann_onesided_psd(ap_w, dt_s)
    _, psd_al, _ = compute_hann_onesided_psd(al_w, dt_s)
    _, psd_qh, _ = compute_hann_onesided_psd(qh_w, dt_s)
    _, psd_us, _ = compute_hann_onesided_psd(us_c_mm, dt_s)
    _, psd_um, _ = compute_hann_onesided_psd(um_c_mm, dt_s)
    _, psd_uf, _ = compute_hann_onesided_psd(uf_c_mm, dt_s)
    _, psd_usl, _ = compute_hann_onesided_psd(usl_c_mm, dt_s)
    _, psd_fp, _ = compute_hann_onesided_psd(fp_n, dt_s)
    _, psd_ff, _ = compute_hann_onesided_psd(ff_n, dt_s)
    _, psd_ft, _ = compute_hann_onesided_psd(ft_n, dt_s)

    tot_ap_pow = max(float(np.sum(psd_ap[1:]) * df_hz), 1.0e-18)
    tot_al_pow = max(float(np.sum(psd_al[1:]) * df_hz), 1.0e-18)
    tot_qh_pow = max(float(np.sum(psd_qh[1:]) * df_hz), 1.0e-18)
    tot_us_pow = max(float(np.sum(psd_us[1:]) * df_hz), 1.0e-18)
    tot_uf_pow = max(float(np.sum(psd_uf[1:]) * df_hz), 1.0e-18)
    tot_ft_pow = max(float(np.sum(psd_ft[1:]) * df_hz), 1.0e-18)

    band_rows: list[dict[str, Any]] = []
    for b_id, b_regime, f_lo, f_hi in SPECTRAL_BANDS:
        bm = (freqs >= f_lo - 1.0e-9) & (freqs <= f_hi + 1.0e-9)
        ap_pow = float(np.sum(psd_ap[bm]) * df_hz)
        al_pow = float(np.sum(psd_al[bm]) * df_hz)
        qh_pow = float(np.sum(psd_qh[bm]) * df_hz)
        us_pow = float(np.sum(psd_us[bm]) * df_hz)
        um_pow = float(np.sum(psd_um[bm]) * df_hz)
        uf_pow = float(np.sum(psd_uf[bm]) * df_hz)
        usl_pow = float(np.sum(psd_usl[bm]) * df_hz)
        fp_pow = float(np.sum(psd_fp[bm]) * df_hz)
        ff_pow = float(np.sum(psd_ff[bm]) * df_hz)
        ft_pow = float(np.sum(psd_ft[bm]) * df_hz)

        ap_rms = math.sqrt(max(ap_pow, 0.0))
        al_rms = math.sqrt(max(al_pow, 0.0))
        qh_rms = math.sqrt(max(qh_pow, 0.0))
        us_rms = math.sqrt(max(us_pow, 0.0))
        um_rms = math.sqrt(max(um_pow, 0.0))
        uf_rms = math.sqrt(max(uf_pow, 0.0))
        usl_rms = math.sqrt(max(usl_pow, 0.0))
        fp_rms = math.sqrt(max(fp_pow, 0.0))
        ff_rms = math.sqrt(max(ff_pow, 0.0))
        ft_rms = math.sqrt(max(ft_pow, 0.0))

        ap_frac = ap_pow / tot_ap_pow
        qh_frac = qh_pow / tot_qh_pow

        f_band = freqs[bm]
        f_pk_ap = float(f_band[int(np.argmax(psd_ap[bm]))]) if f_band.size else math.nan
        f_pk_us = float(f_band[int(np.argmax(psd_us[bm]))]) if f_band.size else math.nan

        acc_weak = (ap_rms < MIN_ACC_BAND_RMS_MPS2) or (ap_frac < MIN_ACC_BAND_POWER_FRAC)
        hip_weak = (qh_rms < MIN_HIP_BAND_RMS_DEG) or (qh_frac < MIN_HIP_BAND_POWER_FRAC)

        gain_uf_acc = math.nan if acc_weak else (uf_rms / ap_rms)
        gain_us_acc = math.nan if acc_weak else (us_rms / ap_rms)
        eff_mass_band_kg = math.nan if acc_weak else (ft_rms / ap_rms)
        gain_um_hip = math.nan if hip_weak else (um_rms / qh_rms)

        band_rows.append(
            {
                "band_id": b_id,
                "band_regime": b_regime,
                "f_low_hz": f_lo,
                "f_high_hz": f_hi,
                "window_length_s": float(t_w[-1] - t_w[0]),
                "n_samples": int(t_w.size),
                "window_function": "Hann_energy_preserving",
                "freq_resolution_hz": df_hz,
                "enbw_hz": 1.5 * df_hz,
                "input_a_proper_band_rms_mps2": ap_rms,
                "input_a_proper_power_frac": ap_frac,
                "input_alpha_band_rms_rads2": al_rms,
                "input_alpha_power_frac": al_pow / tot_al_pow,
                "input_q_hip_band_rms_deg": qh_rms,
                "input_q_hip_power_frac": qh_frac,
                "input_a_proper_peak_freq_hz": f_pk_ap,
                "resp_u_s_central_band_rms_mm": us_rms,
                "resp_u_s_power_frac": us_pow / tot_us_pow,
                "resp_u_m_central_band_rms_mm": um_rms,
                "resp_u_f_central_band_rms_mm": uf_rms,
                "resp_u_f_power_frac": uf_pow / tot_uf_pow,
                "resp_u_slip_mat_central_band_rms_mm": usl_rms,
                "resp_f_pelvis_band_rms_n": fp_rms,
                "resp_f_femur_band_rms_n": ff_rms,
                "resp_f_total_skeleton_band_rms_n": ft_rms,
                "resp_f_total_power_frac": ft_pow / tot_ft_pow,
                "resp_u_s_peak_freq_hz": f_pk_us,
                "acc_input_weak_masked": bool(acc_weak),
                "hip_input_weak_masked": bool(hip_weak),
                "gain_u_s_over_acc_mm_per_mps2": gain_us_acc,
                "gain_u_f_over_acc_mm_per_mps2": gain_uf_acc,
                "apparent_band_eff_mass_kg": eff_mass_band_kg,
                "gain_u_m_over_q_hip_mm_per_deg": gain_um_hip,
            }
        )

    keep_f = (freqs >= 0.10) & (freqs <= 45.0)
    psd_df = pd.DataFrame(
        {
            "freq_hz": np.round(freqs[keep_f], 5),
            "psd_a_proper_mps4_per_hz": psd_ap[keep_f],
            "psd_alpha_rads4_per_hz": psd_al[keep_f],
            "psd_q_hip_deg2_per_hz": psd_qh[keep_f],
            "psd_u_s_central_mm2_per_hz": psd_us[keep_f],
            "psd_u_m_central_mm2_per_hz": psd_um[keep_f],
            "psd_u_f_central_mm2_per_hz": psd_uf[keep_f],
            "psd_u_slip_mat_central_mm2_per_hz": psd_usl[keep_f],
            "psd_f_pelvis_n2_per_hz": psd_fp[keep_f],
            "psd_f_femur_n2_per_hz": psd_ff[keep_f],
            "psd_f_total_n2_per_hz": psd_ft[keep_f],
        }
    )
    return band_rows, psd_df


def _worker_run_single_g5b_case(args: tuple) -> dict[str, Any]:
    (
        train_seed,
        cond_id,
        eval_seed,
        config_label,
        model_id,
        activation,
        t_start_s,
        t_end_s,
        dt_s,
        onset_ramp_s,
        cfg,
    ) = args
    if int(train_seed) == 4:
        raise RuntimeError("FORBIDDEN: train_seed=4 is reserved untouched for Phase G6!")

    G5_RESP_NPZ_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = G5_RESP_NPZ_DIR / f"g5b_resp_seed{train_seed}_{cond_id}_{config_label}_eval{eval_seed}.npz"

    if out_npz.exists():
        try:
            with np.load(out_npz, allow_pickle=False) as zc:
                if "cached_summary_json" in zc:
                    cached = json.loads(str(zc["cached_summary_json"]))
                    gr = cached["global_row"]
                    if (
                        abs(float(gr.get("t_start_s", -1.0)) - float(t_start_s)) <= 1.0e-6
                        and abs(float(gr.get("t_end_s", -1.0)) - float(t_end_s)) <= 1.0e-6
                    ):
                        out_sha = _sha256_file(out_npz)
                        out_bytes = out_npz.stat().st_size
                        gr["response_npz_sha256"] = out_sha
                        gr["response_npz_bytes"] = int(out_bytes)
                        return {
                            "global_row": gr,
                            "regional_rows": cached["regional_rows"],
                            "band_rows": cached["band_rows"],
                            "psd_df": pd.DataFrame(cached["psd_records"]),
                            "rep_slice_df": pd.DataFrame(cached["rep_slice_records"]) if cached["rep_slice_records"] is not None else None,
                        }
        except Exception:
            pass

    npz_in = G5_TRAJ_NPZ_DIR / f"g5_p1_pelvis_hip_1ms_seed{train_seed}_{cond_id}_eval{eval_seed}.npz"
    with np.load(npz_in, allow_pickle=False) as z_in:
        traj = G5TrajectoryInterpolator.from_g5a_npz(
            z_in, interp_mode="linear", acceleration_mode="exact_rne"
        )

    slv = G5DynamicFEMSolver(cfg, model_id=model_id, activation=activation)
    res = slv.simulate_trajectory(
        traj,
        t_start_s=t_start_s,
        t_end_s=t_end_s,
        dt_s=dt_s,
        onset_ramp_s=onset_ramp_s,
        tol_force_n=2.0e-5,
        projection_stride=5,
    )

    ts = res["timeseries"]
    band_rows, psd_df = _analyze_run_spectra(t_s=ts["time_s"], traj=traj, ts_out=ts, t_spec_start_s=t_start_s + onset_ramp_s)
    for br in band_rows:
        br["train_seed"] = int(train_seed)
        br["condition_id"] = cond_id
        br["eval_seed"] = int(eval_seed)
        br["config_label"] = config_label
        br["model_id"] = model_id
        br["activation"] = float(activation)

    psd_df.insert(0, "activation", float(activation))
    psd_df.insert(0, "model_id", model_id)
    psd_df.insert(0, "config_label", config_label)
    psd_df.insert(0, "condition_id", cond_id)
    psd_df.insert(0, "train_seed", int(train_seed))

    glob_row = {
        "train_seed": int(train_seed),
        "condition_id": cond_id,
        "eval_seed": int(eval_seed),
        "config_label": config_label,
        "activation_intervention_note": "assumed_fixed_intervention_not_ppo_torque_estimate",
        **res["summary"],
        "response_npz_filename": out_npz.name,
        "response_npz_sha256": "",
        "response_npz_bytes": 0,
    }

    reg_rows = []
    for rr in res["regional_summary"]:
        reg_rows.append(
            {
                "train_seed": int(train_seed),
                "condition_id": cond_id,
                "eval_seed": int(eval_seed),
                "config_label": config_label,
                "model_id": model_id,
                "activation": float(activation),
                **rr,
            }
        )

    rep_slice_df = None
    if int(train_seed) == 0:
        t_arr = ts["time_s"]
        sm = (t_arr >= 2.060 - 1.0e-7) & (t_arr <= 4.060 + 1.0e-7)
        t_sub = t_arr[sm]
        ap_sub = np.array([traj.eval_at(float(tv)).a_proper_local_mps2 for tv in t_sub])
        om_sub = np.array([traj.eval_at(float(tv)).omega_local_rads for tv in t_sub])
        qh_sub = np.array([traj.eval_at(float(tv)).q_hip_deg for tv in t_sub])
        rep_slice_df = pd.DataFrame(
            {
                "train_seed": 0,
                "condition_id": cond_id,
                "config_label": config_label,
                "model_id": model_id,
                "activation": float(activation),
                "time_s": np.round(t_sub, 6),
                "input_a_proper_x_mps2": np.round(ap_sub[:, 0], 5),
                "input_a_proper_y_mps2": np.round(ap_sub[:, 1], 5),
                "input_a_proper_z_mps2": np.round(ap_sub[:, 2], 5),
                "input_omega_norm_rads": np.round(np.linalg.norm(om_sub, axis=1), 5),
                "input_fem_q_hip_deg": np.round(qh_sub, 5),
                "u_s_area_rms_mm": np.round(ts["u_s_area_rms_mm"][sm], 5),
                "u_m_area_rms_mm": np.round(ts["u_m_area_rms_mm"][sm], 5),
                "u_f_area_rms_mm": np.round(ts["u_f_area_rms_mm"][sm], 5),
                "u_slip_mat_area_rms_mm": np.round(ts["u_slip_mat_area_rms_mm"][sm], 5),
                "u_slip_proj_area_rms_mm": np.round(ts["u_slip_proj_area_rms_mm"][sm], 5),
                "u_central_s_x_mm": np.round(ts["u_central_s_m"][sm, 0] * 1.0e3, 5),
                "u_central_s_z_mm": np.round(ts["u_central_s_m"][sm, 2] * 1.0e3, 5),
                "u_central_m_z_mm": np.round(ts["u_central_m_m"][sm, 2] * 1.0e3, 5),
                "u_central_f_z_mm": np.round(ts["u_central_f_m"][sm, 2] * 1.0e3, 5),
                "f_pelvis_x_n": np.round(ts["f_pelvis_n"][sm, 0], 5),
                "f_pelvis_y_n": np.round(ts["f_pelvis_n"][sm, 1], 5),
                "f_pelvis_z_n": np.round(ts["f_pelvis_n"][sm, 2], 5),
                "f_femur_x_n": np.round(ts["f_femur_n"][sm, 0], 5),
                "f_femur_y_n": np.round(ts["f_femur_n"][sm, 1], 5),
                "f_femur_z_n": np.round(ts["f_femur_n"][sm, 2], 5),
                "w_diss_j": np.round(ts["w_diss_j"][sm], 6),
                "w_act_j": np.round(ts["w_act_j"][sm], 6),
                "j_min": np.round(ts["j_min"][sm], 5),
            }
        )

    cache_payload = json.dumps(
        {
            "global_row": glob_row,
            "regional_rows": reg_rows,
            "band_rows": band_rows,
            "psd_records": psd_df.to_dict(orient="records"),
            "rep_slice_records": rep_slice_df.to_dict(orient="records") if rep_slice_df is not None else None,
        },
        ensure_ascii=False,
    )
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, cached_summary_json=np.array(cache_payload), **ts)
    tmp_npz.replace(out_npz)
    out_sha = _sha256_file(out_npz)
    out_bytes = out_npz.stat().st_size
    glob_row["response_npz_sha256"] = out_sha
    glob_row["response_npz_bytes"] = int(out_bytes)

    print(
        f"  [G5-B seed={train_seed} {cond_id} {config_label}] done in {res['summary']['wall_time_s']:.1f}s | "
        f"u_s={res['summary']['u_s_rms_mm']:.2f}mm u_f={res['summary']['u_f_rms_mm']:.2f}mm "
        f"slip_mat={res['summary']['u_slip_mat_rms_mm']:.2f}mm (proj={res['summary']['u_slip_proj_apparent_rms_mm']:.2f}mm) "
        f"F_pel={res['summary']['f_pelvis_rms_n']:.2f}N Jmin={res['summary']['j_min_overall']:.3f}",
        flush=True,
    )
    return {
        "global_row": glob_row,
        "regional_rows": reg_rows,
        "band_rows": band_rows,
        "psd_df": psd_df,
        "rep_slice_df": rep_slice_df,
    }


def _worker_run_dof_ablation_case(args: tuple) -> dict[str, Any]:
    ablation_id, activation, en_hip, en_rot, quasi_static_1g_only, cfg = args
    G5_RESP_NPZ_DIR.mkdir(parents=True, exist_ok=True)
    abl_cache = G5_RESP_NPZ_DIR / f"g5b_ablation_seed0_M1_{ablation_id}_a{activation:.2f}.npz"
    if abl_cache.exists():
        try:
            with np.load(abl_cache, allow_pickle=False) as zc:
                if "row_json" in zc:
                    return json.loads(str(zc["row_json"]))
        except Exception:
            pass

    if en_hip and en_rot and (not quasi_static_1g_only):
        cfg_lbl = "L3_Full_a0p75" if abs(activation - 0.75) < 1.0e-6 else "L3_Full_a0p00"
        prim_npz = G5_RESP_NPZ_DIR / f"g5b_resp_seed0_M1_{cfg_lbl}_eval100.npz"
        if prim_npz.exists():
            with np.load(prim_npz, allow_pickle=False) as zp:
                if "cached_summary_json" in zp:
                    s = json.loads(str(zp["cached_summary_json"]))["global_row"]
                    return {
                        "ablation_id": ablation_id,
                        "train_seed": 0,
                        "condition_id": "M1",
                        "model_id": "L3_Full",
                        "activation": float(activation),
                        "pelvis_3dof_translation_active": True,
                        "pelvis_3dof_rotation_active": True,
                        "hip_1dof_sagittal_active": True,
                        "window_s": "2.010..4.060",
                        "u_s_rms_mm": s["u_s_rms_mm"],
                        "u_m_rms_mm": s["u_m_rms_mm"],
                        "u_f_rms_mm": s["u_f_rms_mm"],
                        "u_slip_mat_rms_mm": s["u_slip_mat_rms_mm"],
                        "u_slip_proj_apparent_rms_mm": s["u_slip_proj_apparent_rms_mm"],
                        "dyn_u_s_rms_mm": s["dyn_u_s_rms_mm"],
                        "dyn_u_m_rms_mm": s["dyn_u_m_rms_mm"],
                        "dyn_u_f_rms_mm": s["dyn_u_f_rms_mm"],
                        "f_pelvis_rms_n": s["f_pelvis_rms_n"],
                        "f_pelvis_dyn_rms_n": s["f_pelvis_dyn_rms_n"],
                        "f_femur_rms_n": s["f_femur_rms_n"],
                        "f_femur_dyn_rms_n": s["f_femur_dyn_rms_n"],
                        "w_diss_total_j": s["w_diss_total_j"],
                        "w_act_net_j": s["w_act_net_j"],
                        "j_min_overall": s["j_min_overall"],
                    }

    npz_in = G5_TRAJ_NPZ_DIR / "g5_p1_pelvis_hip_1ms_seed0_M1_eval100.npz"
    with np.load(npz_in, allow_pickle=False) as z_in:
        traj = G5TrajectoryInterpolator.from_g5a_npz(
            z_in,
            interp_mode="linear",
            acceleration_mode="exact_rne",
            enable_hip_motion=en_hip,
            enable_pelvis_rotation=en_rot,
        )
        if quasi_static_1g_only:
            s0 = traj.eval_at(2.010)
            g_loc0 = s0.R_pelvis_world.T @ np.array([0.0, 0.0, -9.81])
            traj.a_proper[:] = (-g_loc0)[None, :]
            traj.omega[:] = 0.0
            traj.alpha[:] = 0.0

    slv = G5DynamicFEMSolver(cfg, model_id="L3_Full", activation=activation)
    res = slv.simulate_trajectory(
        traj, t_start_s=2.010, t_end_s=4.060, dt_s=0.001, onset_ramp_s=0.050, tol_force_n=2.0e-5, projection_stride=5
    )
    s = res["summary"]
    out_row = {
        "ablation_id": ablation_id,
        "train_seed": 0,
        "condition_id": "M1",
        "model_id": "L3_Full",
        "activation": float(activation),
        "pelvis_3dof_translation_active": not quasi_static_1g_only,
        "pelvis_3dof_rotation_active": bool(en_rot and not quasi_static_1g_only),
        "hip_1dof_sagittal_active": bool(en_hip),
        "window_s": "2.010..4.060",
        "u_s_rms_mm": s["u_s_rms_mm"],
        "u_m_rms_mm": s["u_m_rms_mm"],
        "u_f_rms_mm": s["u_f_rms_mm"],
        "u_slip_mat_rms_mm": s["u_slip_mat_rms_mm"],
        "u_slip_proj_apparent_rms_mm": s["u_slip_proj_apparent_rms_mm"],
        "dyn_u_s_rms_mm": s["dyn_u_s_rms_mm"],
        "dyn_u_m_rms_mm": s["dyn_u_m_rms_mm"],
        "dyn_u_f_rms_mm": s["dyn_u_f_rms_mm"],
        "f_pelvis_rms_n": s["f_pelvis_rms_n"],
        "f_pelvis_dyn_rms_n": s["f_pelvis_dyn_rms_n"],
        "f_femur_rms_n": s["f_femur_rms_n"],
        "f_femur_dyn_rms_n": s["f_femur_dyn_rms_n"],
        "w_diss_total_j": s["w_diss_total_j"],
        "w_act_net_j": s["w_act_net_j"],
        "j_min_overall": s["j_min_overall"],
    }
    tmp_c = abl_cache.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_c, row_json=np.array(json.dumps(out_row, ensure_ascii=False)))
    tmp_c.replace(abl_cache)
    print(
        f"  [G5-B Ablation {ablation_id} a={activation:.2f}] done in {s['wall_time_s']:.1f}s | u_s={s['u_s_rms_mm']:.2f}mm u_m={s['u_m_rms_mm']:.2f}mm u_f={s['u_f_rms_mm']:.2f}mm",
        flush=True,
    )
    return out_row


def _build_contrast_tables(df_all: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = [
        "u_s_rms_mm",
        "u_m_rms_mm",
        "u_f_rms_mm",
        "u_slip_mat_rms_mm",
        "u_slip_proj_apparent_rms_mm",
        "rel_ratio_uf_over_us",
        "cross_2um_uf_mm2",
        "dyn_u_s_rms_mm",
        "dyn_u_m_rms_mm",
        "dyn_u_f_rms_mm",
        "dyn_u_slip_mat_rms_mm",
        "f_pelvis_rms_n",
        "f_pelvis_dyn_rms_n",
        "f_pelvis_peak_n",
        "m_pelvis_rms_nm",
        "f_femur_rms_n",
        "f_femur_dyn_rms_n",
        "f_femur_peak_n",
        "m_femur_rms_nm",
        "f_total_skeleton_rms_n",
        "f_total_skeleton_dyn_rms_n",
        "w_diss_total_j",
        "w_act_net_j",
    ]

    # 1. Material / Interface / Activation contrasts on IDENTICAL trajectory (within train_seed, condition_id)
    same_traj_pairs = [
        ("L2_Tied_minus_L1_membrane_purefat_effect", "L2_Tied", "L1"),
        ("L2_Slip_minus_L2_Tied_hyaluronan_sliding_effect", "L2_Slip", "L2_Tied"),
        ("L3_a0_minus_L2_Slip_passive_fiber_anisotropy_effect", "L3_Full_a0p00", "L2_Slip"),
        ("L3_a0p75_minus_L3_a0_active_intervention_effect", "L3_Full_a0p75", "L3_Full_a0p00"),
    ]
    idx_df = df_all.set_index(["train_seed", "condition_id", "config_label"])
    same_rows: list[dict[str, Any]] = []
    for s_tr in G5B_TRAIN_SEEDS:
        for cond in G5B_CONDITIONS:
            for c_name, hi_cfg, lo_cfg in same_traj_pairs:
                r_hi = idx_df.loc[(s_tr, cond, hi_cfg)]
                r_lo = idx_df.loc[(s_tr, cond, lo_cfg)]
                row: dict[str, Any] = {
                    "contrast_id": c_name,
                    "train_seed": s_tr,
                    "condition_id": cond,
                    "target_config": hi_cfg,
                    "reference_config": lo_cfg,
                }
                for m in metrics:
                    v_hi, v_lo = float(r_hi[m]), float(r_lo[m])
                    row[f"delta_{m}"] = v_hi - v_lo
                    row[f"pct_{m}"] = 100.0 * (v_hi - v_lo) / v_lo if abs(v_lo) > 1.0e-9 else math.nan
                same_rows.append(row)

    # 2. M4 vs M1 trajectory differences under IDENTICAL FEM model & activation
    traj_rows: list[dict[str, Any]] = []
    for s_tr in G5B_TRAIN_SEEDS:
        for cfg_lbl, mod_id, act_v in G5B_MODEL_CONFIGS:
            r_m4 = idx_df.loc[(s_tr, "M4", cfg_lbl)]
            r_m1 = idx_df.loc[(s_tr, "M1", cfg_lbl)]
            row = {
                "contrast_id": "M4_minus_M1_input_trajectory_effect",
                "train_seed": s_tr,
                "config_label": cfg_lbl,
                "model_id": mod_id,
                "activation": act_v,
            }
            for m in metrics:
                v4, v1 = float(r_m4[m]), float(r_m1[m])
                row[f"M1_{m}"] = v1
                row[f"M4_{m}"] = v4
                row[f"delta_M4_minus_M1_{m}"] = v4 - v1
                row[f"pct_M4_vs_M1_{m}"] = 100.0 * (v4 - v1) / v1 if abs(v1) > 1.0e-9 else math.nan
            traj_rows.append(row)

    return pd.DataFrame(same_rows), pd.DataFrame(traj_rows)


def run_g5b_full_matrix(
    max_workers: int = 4,
    batch_idx: int | None = None,
    num_batches: int = 1,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    gw_path = G5_RESULTS_DIR / "g5b_gateway_verification.json"
    if not gw_path.exists():
        raise RuntimeError(f"HOLD: Gateway verification file {gw_path} missing. Run test_g5_verification first.")
    gw = json.loads(gw_path.read_text(encoding="utf-8"))
    if gw.get("verdict") != "PASS":
        raise RuntimeError(f"HOLD: Gateway verification did not PASS: {gw.get('verdict')}")

    cfg = load_config()
    prot = gw["selected_g5b_protocol"]
    t_start_s = float(prot["steady_window_s"][0])
    t_end_s = float(prot["steady_window_s"][1])
    dt_s = float(prot["dt_s"])
    onset_ramp_s = float(prot["onset_ramp_s"])

    # Pre-populate upright-1G warmstart cache across all 5 model configs once before spawning parallel workers
    print("[G5-B] Pre-warming upright-1G equilibria for all 5 model configurations...", flush=True)
    for cfg_lbl, mod_id, act_v in G5B_MODEL_CONFIGS:
        G5DynamicFEMSolver(cfg, model_id=mod_id, activation=act_v)._get_upright_1g_warmstart()

    all_tasks = []
    for s_tr in G5B_TRAIN_SEEDS:
        for cond_id in G5B_CONDITIONS:
            for cfg_lbl, mod_id, act_v in G5B_MODEL_CONFIGS:
                all_tasks.append(
                    (s_tr, cond_id, 100, cfg_lbl, mod_id, act_v, t_start_s, t_end_s, dt_s, onset_ramp_s, cfg)
                )

    if batch_idx is not None and num_batches > 1:
        if not (0 <= batch_idx < num_batches):
            raise ValueError(f"batch_idx={batch_idx} out of [0, {num_batches})")
        chunk = int(math.ceil(len(all_tasks) / float(num_batches)))
        lo = batch_idx * chunk
        hi = min(len(all_tasks), (batch_idx + 1) * chunk)
        batch_tasks = all_tasks[lo:hi]
        print(
            f"[G5-B Batch {batch_idx + 1}/{num_batches}] Running tasks [{lo}:{hi}] ({len(batch_tasks)} runs) across {max_workers} workers...",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(_worker_run_single_g5b_case, batch_tasks))
        if batch_idx < num_batches - 1:
            print(
                f"[G5-B Batch {batch_idx + 1}/{num_batches}] Checkpoint batch complete in {time.perf_counter() - t0:.1f}s.",
                flush=True,
            )
            return {"phase": "G5-B_batch", "batch_idx": batch_idx, "num_batches": num_batches, "status": "BATCH_DONE"}

    print(f"[G5-B] Collecting all {len(all_tasks)} primary trajectory-model simulations across {max_workers} CPU workers...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        outputs = list(pool.map(_worker_run_single_g5b_case, all_tasks))

    # Boundary-DOF contribution ablation on seed=0 M1 (7 tasks across 4 workers)
    ablation_tasks = [
        ("full_6dof_pelvis_plus_1dof_hip", 0.0, True, True, False, cfg),
        ("pelvis_6dof_only_no_hip", 0.0, False, True, False, cfg),
        ("pelvis_3dof_trans_plus_1dof_hip", 0.0, True, False, False, cfg),
        ("hip_1dof_quasi_static_1g_only", 0.0, True, False, True, cfg),
        ("full_6dof_pelvis_plus_1dof_hip", 0.75, True, True, False, cfg),
        ("pelvis_6dof_only_no_hip", 0.75, False, True, False, cfg),
        ("hip_1dof_quasi_static_1g_only", 0.75, True, False, True, cfg),
    ]
    print(f"[G5-B] Launching {len(ablation_tasks)} boundary-DOF ablation runs on seed=0 M1...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        ablation_rows = list(pool.map(_worker_run_dof_ablation_case, ablation_tasks))

    df_all = pd.DataFrame([o["global_row"] for o in outputs])
    df_reg = pd.DataFrame([r for o in outputs for r in o["regional_rows"]])
    df_band = pd.DataFrame([b for o in outputs for b in o["band_rows"]])
    df_ablation = pd.DataFrame(ablation_rows)

    rep_slices = [o["rep_slice_df"] for o in outputs if o["rep_slice_df"] is not None]
    df_rep_ts = pd.concat(rep_slices, ignore_index=True)

    # Save seed=0 PSD curves + 4-seed condition-mean PSD curves (compact & reproducible)
    psd_all_df = pd.concat([o["psd_df"] for o in outputs], ignore_index=True)
    psd_mean_df = (
        psd_all_df.groupby(["condition_id", "config_label", "model_id", "activation", "freq_hz"], as_index=False)
        .mean(numeric_only=True)
    )
    psd_mean_df.insert(0, "aggregation", "mean_seeds_0_to_3")
    psd_s0_df = psd_all_df[psd_all_df["train_seed"] == 0].copy()
    psd_s0_df.insert(0, "aggregation", "seed0_representative")
    psd_s0_df = psd_s0_df.drop(columns=["train_seed"])
    psd_mean_df = psd_mean_df.drop(columns=["train_seed"], errors="ignore")
    df_psd_out = pd.concat([psd_s0_df, psd_mean_df], ignore_index=True)

    df_same_contrasts, df_traj_contrasts = _build_contrast_tables(df_all)

    df_all.to_csv(G5_RESULTS_DIR / "g5b_all_runs_summary.csv", index=False)
    df_reg.to_csv(G5_RESULTS_DIR / "g5b_regional_5regions_3axis.csv", index=False)
    df_band.to_csv(G5_RESULTS_DIR / "g5b_spectral_bands_by_run.csv", index=False)
    df_same_contrasts.to_csv(G5_RESULTS_DIR / "g5b_same_trajectory_model_contrasts.csv", index=False)
    df_traj_contrasts.to_csv(G5_RESULTS_DIR / "g5b_m1_vs_m4_trajectory_contrasts.csv", index=False)
    df_ablation.to_csv(G5_RESULTS_DIR / "g5b_boundary_dof_ablation_seed0_M1.csv", index=False)
    df_rep_ts.to_csv(G5_RESULTS_DIR / "g5b_rep_timeseries_seed0_steady_2s.csv", index=False)
    df_psd_out.to_csv(G5_RESULTS_DIR / "g5b_psd_curves_summary.csv", index=False)

    # Verify zero element inversions and tight solver convergence across all 40 runs
    min_j_all = float(df_all["j_min_overall"].min())
    max_res_all = float(df_all["max_converged_force_residual_n"].max())
    min_pdiss_all = float(df_all["min_p_diss_w"].min())
    if min_j_all <= 0.0 or max_res_all > 5.0e-5 or min_pdiss_all < -1.0e-12:
        raise RuntimeError(
            f"HOLD: Numerical health violation in G5-B matrix: J_min={min_j_all}, max_res={max_res_all}, min_Pdiss={min_pdiss_all}"
        )

    resp_manifest = {
        "phase": "G5-B",
        "verdict": "GO",
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
        "counts": {
            "primary_runs_planned": 40,
            "primary_runs_executed": int(len(df_all)),
            "primary_runs_failed": 0,
            "dof_ablation_runs_planned": int(len(ablation_tasks)),
            "dof_ablation_runs_executed": int(len(df_ablation)),
            "holdout_seed4_runs_executed": 0,
        },
        "numerical_health_across_40_runs": {
            "j_min_overall": min_j_all,
            "max_vol_ratio_dev": float(df_all["vol_ratio_max_dev"].max()),
            "max_converged_force_residual_n": max_res_all,
            "max_energy_residual_rel_to_throughput": float(df_all["energy_residual_rel_to_throughput"].max()),
            "min_instantaneous_dissipation_rate_w": min_pdiss_all,
        },
        "spectral_window_and_weak_input_masking": {
            "evaluated_steady_interval_s": [t_start_s + onset_ramp_s, t_end_s],
            "window_length_s": round(t_end_s - (t_start_s + onset_ramp_s), 6),
            "sampling_hz": 1000.0,
            "n_samples": int(round((t_end_s - (t_start_s + onset_ramp_s)) * 1000.0)) + 1,
            "window_function": "Hann_energy_preserving",
            "freq_resolution_hz": round(float(df_band["freq_resolution_hz"].iloc[0]), 6),
            "weak_acc_threshold_mps2": MIN_ACC_BAND_RMS_MPS2,
            "weak_acc_power_frac_threshold": MIN_ACC_BAND_POWER_FRAC,
            "weak_hip_threshold_deg": MIN_HIP_BAND_RMS_DEG,
            "weak_hip_power_frac_threshold": MIN_HIP_BAND_POWER_FRAC,
            "acc_weak_masked_band_count": int(df_band["acc_input_weak_masked"].sum()),
            "hip_weak_masked_band_count": int(df_band["hip_input_weak_masked"].sum()),
        },
        "large_binary_regeneration": {
            "storage_directory": str(G5_RESP_NPZ_DIR.relative_to(MAIN_REPO_ROOT)),
            "gitignored_pattern": "glute_study/v01/**/*.npz (via glute_study/v01/.gitignore)",
            "regeneration_command": "PYTHONPATH=. python3 -m glute_study.v01.experiments.run_g5b_tissue_response --workers 4",
        },
        "response_npz_archives": df_all[
            ["train_seed", "condition_id", "config_label", "response_npz_filename", "response_npz_sha256", "response_npz_bytes"]
        ].to_dict(orient="records"),
    }
    (G5_RESULTS_DIR / "g5b_response_manifest.json").write_text(
        json.dumps(resp_manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[G5-B] GO in {resp_manifest['elapsed_wall_s']:.1f}s | 40/40 primary + {len(df_ablation)}/{len(ablation_tasks)} ablation PASS | "
        f"J_min={min_j_all:.4f} | max_force_res={max_res_all:.2e} N",
        flush=True,
    )
    return resp_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GluteStudy v0.1 Phase G5-B tissue response matrix.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-idx", type=int, default=None)
    parser.add_argument("--num-batches", type=int, default=1)
    args = parser.parse_args()
    run_g5b_full_matrix(max_workers=args.workers, batch_idx=args.batch_idx, num_batches=args.num_batches)


if __name__ == "__main__":
    main()
