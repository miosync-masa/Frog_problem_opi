"""Generate Publication-Grade Figures for GluteStudy v0.1 Phase G5 (P1 Locomotion Trajectory Replay).

Writes isolated G5 figures under glute_study/v01/figures/g5_*.png without modifying Stage 1/2 figures:
  1. g5_fig1_rep_timeseries_seed0_M1.png
  2. g5_fig2_model_vs_trajectory_contrasts.png
  3. g5_fig3_spectral_bands_1to7hz_vs_b0_impact.png
  4. g5_fig4_gateway_and_dof_ablation.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


GLUTE_V01_DIR = Path(__file__).resolve().parents[1]
G5_RESULTS_DIR = GLUTE_V01_DIR / "results" / "g5"
FIGURES_DIR = GLUTE_V01_DIR / "figures"

MODEL_ORDER = ["L1", "L2_Tied", "L2_Slip", "L3_Full_a0p00", "L3_Full_a0p75"]
MODEL_LABELS = {
    "L1": "L1 (SetA Conformal)",
    "L2_Tied": "L2_Tied (Bonded)",
    "L2_Slip": "L2_Slip (Sliding)",
    "L3_Full_a0p00": "L3_Full (a=0.00)",
    "L3_Full_a0p75": "L3_Full (a=0.75*)",
}
MODEL_COLORS = {
    "L1": "#4E79A7",
    "L2_Tied": "#59A14F",
    "L2_Slip": "#F28E2B",
    "L3_Full_a0p00": "#E15759",
    "L3_Full_a0p75": "#762A83",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "figure.dpi": 160,
        }
    )


def plot_fig1_representative_timeseries(df_ts: pd.DataFrame) -> Path:
    sub_m1 = df_ts[(df_ts["condition_id"] == "M1") & (df_ts["time_s"] >= 2.20) & (df_ts["time_s"] <= 3.70)]
    ref_in = sub_m1[sub_m1["config_label"] == "L3_Full_a0p00"].sort_values("time_s")

    fig, axes = plt.subplots(4, 1, figsize=(11.5, 11.2), sharex=True)
    t = ref_in["time_s"].to_numpy()
    ap_norm = np.sqrt(
        ref_in["input_a_proper_x_mps2"] ** 2
        + ref_in["input_a_proper_y_mps2"] ** 2
        + ref_in["input_a_proper_z_mps2"] ** 2
    )

    # Panel A: Input Pelvis Proper Acc & Mapped Sagittal Hip Angle
    ax0 = axes[0]
    ax0_r = ax0.twinx()
    l1 = ax0.plot(t, ap_norm, color="#222222", lw=1.2, label=r"$\|\mathbf{a}_{p,\mathrm{proper}}^{\mathrm{local}}\|$ [m/s$^2$]")
    l2 = ax0.plot(t, ref_in["input_a_proper_z_mps2"], color="#1F77B4", lw=0.9, alpha=0.75, label=r"$a_{p,\mathrm{proper},z}$ [m/s$^2$]")
    l3 = ax0_r.plot(t, ref_in["input_fem_q_hip_deg"], color="#D62728", lw=1.5, ls="--", label=r"$q_{\mathrm{hip,FEM}}$ [deg] (+flex / -ext)")
    ax0.set_ylabel("Pelvis Proper Acc [m/s$^2$]")
    ax0_r.set_ylabel("Right Sagittal Hip [deg]", color="#D62728")
    ax0_r.grid(False)
    lines = l1 + l2 + l3
    ax0.legend(lines, [ln.get_label() for ln in lines], loc="upper right", ncol=3)
    ax0.set_title("A. One-Way P1 Closed-Loop Boundary Input (seed=0, M1, eval=100; B0 running_or_hopping mode)")

    # Panel B: u_s, u_m, u_f across L1, L3_Full(a=0.0), L3_Full(a=0.75)
    ax1 = axes[1]
    for cfg_lbl, ls in (("L1", ":"), ("L3_Full_a0p00", "-"), ("L3_Full_a0p75", "-")):
        d = sub_m1[sub_m1["config_label"] == cfg_lbl].sort_values("time_s")
        c = MODEL_COLORS[cfg_lbl]
        ax1.plot(d["time_s"], d["u_s_area_rms_mm"], color=c, lw=1.4, ls=ls, label=f"{MODEL_LABELS[cfg_lbl]} $u_s$")
        ax1.plot(d["time_s"], d["u_f_area_rms_mm"], color=c, lw=1.0, ls="--", alpha=0.80, label=f"{MODEL_LABELS[cfg_lbl]} $u_f$")
    ax1.set_ylabel("Area-RMS Disp [mm]")
    ax1.legend(loc="upper right", ncol=3)
    ax1.set_title("B. Total Surface Displacement ($u_s$) vs Subcutaneous Fat Relative Displacement ($u_f$)")

    # Panel C: Direct Material Slip vs Closest-Point Projection Apparent Shift
    ax2 = axes[2]
    for cfg_lbl in ("L1", "L2_Tied", "L2_Slip", "L3_Full_a0p00", "L3_Full_a0p75"):
        d = sub_m1[sub_m1["config_label"] == cfg_lbl].sort_values("time_s")
        c = MODEL_COLORS[cfg_lbl]
        ax2.plot(d["time_s"], d["u_slip_mat_area_rms_mm"], color=c, lw=1.4, label=f"{MODEL_LABELS[cfg_lbl]} Mat-Slip")
    d_tied = sub_m1[sub_m1["config_label"] == "L2_Tied"].sort_values("time_s")
    d_l3a0 = sub_m1[sub_m1["config_label"] == "L3_Full_a0p00"].sort_values("time_s")
    ax2.plot(
        d_tied["time_s"], d_tied["u_slip_proj_area_rms_mm"], color="#59A14F", lw=1.1, ls="--",
        label="L2_Tied Apparent Proj-Shift",
    )
    ax2.plot(
        d_l3a0["time_s"], d_l3a0["u_slip_proj_area_rms_mm"], color="#E15759", lw=1.1, ls="--",
        label="L3(a=0) Apparent Proj-Shift",
    )
    ax2.set_ylabel("Interface Slip / Shift [mm]")
    ax2.legend(loc="upper right", ncol=3)
    ax2.set_title("C. Direct Material-Pair Tangential Slip ($u_{\\mathrm{slip,mat}}$) vs Apparent Projection Shift ($u_{\\mathrm{slip,proj}}$)")

    # Panel D: Pelvis & Femur Transmitted Reaction Force Magnitudes
    ax3 = axes[3]
    for cfg_lbl in ("L1", "L2_Slip", "L3_Full_a0p00", "L3_Full_a0p75"):
        d = sub_m1[sub_m1["config_label"] == cfg_lbl].sort_values("time_s")
        fp = np.sqrt(d["f_pelvis_x_n"] ** 2 + d["f_pelvis_y_n"] ** 2 + d["f_pelvis_z_n"] ** 2)
        ff = np.sqrt(d["f_femur_x_n"] ** 2 + d["f_femur_y_n"] ** 2 + d["f_femur_z_n"] ** 2)
        c = MODEL_COLORS[cfg_lbl]
        ax3.plot(d["time_s"], fp, color=c, lw=1.25, label=f"{MODEL_LABELS[cfg_lbl]} $|F_{{\\mathrm{{pelvis}}}}|$")
        ax3.plot(d["time_s"], ff, color=c, lw=0.9, ls="--", alpha=0.75, label=f"{MODEL_LABELS[cfg_lbl]} $|F_{{\\mathrm{{femur}}}}|$")
    ax3.set_ylabel("Transmitted Force [N]")
    ax3.set_xlabel("P1 Closed-Loop Simulation Time $t$ [s]  (*a=0.75 is an assumed fixed intervention)")
    ax3.legend(loc="upper right", ncol=4)
    ax3.set_title("D. Skeletal Transmitted Reaction Forces on Pelvis & Femur (Unilateral FEM Only; Never Added to P1 Point Mass)")

    fig.tight_layout()
    out = FIGURES_DIR / "g5_fig1_rep_timeseries_seed0_M1.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_model_vs_trajectory_contrasts(
    df_all: pd.DataFrame,
    df_reg: pd.DataFrame,
    df_same: pd.DataFrame,
    df_traj: pd.DataFrame,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))

    # Panel A: Same-trajectory (M1, seeds 0..3) displacement components across 5 models
    ax_a = axes[0, 0]
    m1_df = df_all[df_all["condition_id"] == "M1"]
    x = np.arange(len(MODEL_ORDER))
    w = 0.18
    comp_specs = [
        ("u_s_rms_mm", "$u_s$ Total", "#2B5C8F"),
        ("u_m_rms_mm", "$u_m$ Muscle/Fascia", "#E07B39"),
        ("u_f_rms_mm", "$u_f$ Fat Rel", "#54A24B"),
        ("u_slip_mat_rms_mm", "$u_{\\mathrm{slip,mat}}$ True Slip", "#B279A2"),
        ("u_slip_proj_apparent_rms_mm", "$u_{\\mathrm{slip,proj}}$ Apparent", "#9D755D"),
    ]
    for k, (col, lbl, col_hex) in enumerate(comp_specs):
        means = [m1_df[m1_df["config_label"] == m][col].mean() for m in MODEL_ORDER]
        stds = [m1_df[m1_df["config_label"] == m][col].std(ddof=1) for m in MODEL_ORDER]
        ax_a.bar(x + (k - 2) * w, means, width=w, yerr=stds, capsize=2.5, color=col_hex, label=lbl, alpha=0.9)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([MODEL_LABELS[m].replace(" (", "\n(") for m in MODEL_ORDER], fontsize=8)
    ax_a.set_ylabel("Steady RMS [mm] (mean $\\pm$ SD, seeds 0..3)")
    ax_a.set_title("A. Same-Trajectory (M1) Displacement & Slip Decomposition")
    ax_a.legend(loc="upper left", fontsize=7.8)

    # Panel B: Same-trajectory (M1, seeds 0..3) dynamic skeletal reactions
    ax_b = axes[0, 1]
    w2 = 0.20
    f_specs = [
        ("f_pelvis_rms_n", "Pelvis $|F|$ RMS [N]", "#1F77B4"),
        ("f_pelvis_dyn_rms_n", "Pelvis AC $|\\Delta F|$ RMS [N]", "#6BAED6"),
        ("f_femur_rms_n", "Femur $|F|$ RMS [N]", "#D62728"),
        ("f_femur_dyn_rms_n", "Femur AC $|\\Delta F|$ RMS [N]", "#FC9272"),
    ]
    for k, (col, lbl, col_hex) in enumerate(f_specs):
        means = [m1_df[m1_df["config_label"] == m][col].mean() for m in MODEL_ORDER]
        stds = [m1_df[m1_df["config_label"] == m][col].std(ddof=1) for m in MODEL_ORDER]
        ax_b.bar(x + (k - 1.5) * w2, means, width=w2, yerr=stds, capsize=2.5, color=col_hex, label=lbl)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([MODEL_LABELS[m].replace(" (", "\n(") for m in MODEL_ORDER], fontsize=8)
    ax_b.set_ylabel("Reaction Force RMS [N] (seeds 0..3)")
    ax_b.set_title("B. Same-Trajectory (M1) Pelvis & Femur Transmitted Reactions")
    ax_b.legend(loc="upper left", fontsize=7.8)

    # Panel C: Factor Separation — Same-Trajectory Model/Activation Effect vs M4-M1 Trajectory Effect
    ax_c = axes[1, 0]
    c_labels = [
        "L2_Tied - L1\n(Membrane+PureFat, M1)",
        "L2_Slip - L2_Tied\n(Interface Slip, M1)",
        "L3(a=0) - L2_Slip\n(Passive Fiber, M1)",
        "L3(0.75*) - L3(0)\n(Active Interv., M1)",
        "M4 - M1 Traj\n(on L1)",
        "M4 - M1 Traj\n(on L3 a=0)",
        "M4 - M1 Traj\n(on L3 a=0.75*)",
    ]
    sm1 = df_same[df_same["condition_id"] == "M1"]
    c_ids = [
        "L2_Tied_minus_L1_membrane_purefat_effect",
        "L2_Slip_minus_L2_Tied_hyaluronan_sliding_effect",
        "L3_a0_minus_L2_Slip_passive_fiber_anisotropy_effect",
        "L3_a0p75_minus_L3_a0_active_intervention_effect",
    ]
    du_s_means = [sm1[sm1["contrast_id"] == cid]["pct_dyn_u_s_rms_mm"].mean() for cid in c_ids] + [
        df_traj[df_traj["config_label"] == m]["pct_M4_vs_M1_dyn_u_s_rms_mm"].mean()
        for m in ("L1", "L3_Full_a0p00", "L3_Full_a0p75")
    ]
    df_p_means = [sm1[sm1["contrast_id"] == cid]["pct_f_pelvis_dyn_rms_n"].mean() for cid in c_ids] + [
        df_traj[df_traj["config_label"] == m]["pct_M4_vs_M1_f_pelvis_dyn_rms_n"].mean()
        for m in ("L1", "L3_Full_a0p00", "L3_Full_a0p75")
    ]
    xc = np.arange(len(c_labels))
    ax_c.bar(xc - 0.17, du_s_means, width=0.34, color="#2B5C8F", label="% Change in Dynamic $\\Delta u_s$ RMS")
    ax_c.bar(xc + 0.17, df_p_means, width=0.34, color="#E15759", label="% Change in Dynamic Pelvis $|\\Delta F|$ RMS")
    ax_c.axhline(0.0, color="black", lw=0.8)
    ax_c.axvline(3.5, color="#555555", lw=1.1, ls="--")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_labels, fontsize=7.5, rotation=18)
    ax_c.set_ylabel("Paired Relative Change [%] (seeds 0..3)")
    ax_c.set_title("C. Separation: Tissue Model/Activation Effects vs M4-M1 Trajectory Effect")
    ax_c.legend(loc="best", fontsize=8)

    # Panel D: 5-Region Ratio R_{f/s} = RMS(u_f) / RMS(u_s) on M1
    ax_d = axes[1, 1]
    regions = ["superior", "central", "inferior", "medial", "lateral"]
    reg_m1 = df_reg[(df_reg["condition_id"] == "M1") & (df_reg["region"].isin(regions))]
    xr = np.arange(len(regions))
    wr = 0.16
    for k, m in enumerate(MODEL_ORDER):
        rm = reg_m1[reg_m1["config_label"] == m]
        vals = [rm[rm["region"] == r]["dyn_rel_ratio_uf_over_us"].mean() for r in regions]
        ax_d.bar(xr + (k - 2) * wr, vals, width=wr, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
    ax_d.axhline(1.0, color="black", lw=0.8, ls=":")
    ax_d.set_xticks(xr)
    ax_d.set_xticklabels([r.capitalize() for r in regions])
    ax_d.set_ylabel("Dynamic Fat-to-Surface Ratio $R_{f/s}^{\\mathrm{dyn}}$ [-]")
    ax_d.set_title("D. 5-Region Dynamic Fat Relative Motion Ratio ($R_{f/s}^{\\mathrm{dyn}}$, M1)")
    ax_d.legend(loc="best", fontsize=7.6)

    fig.tight_layout()
    out = FIGURES_DIR / "g5_fig2_model_vs_trajectory_contrasts.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_spectral_bands(df_psd: pd.DataFrame, df_band: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.5))
    pm = df_psd[df_psd["aggregation"] == "mean_seeds_0_to_3"]

    def _shade_bands(ax):
        ax.axvspan(1.0, 7.0, color="#2CA02C", alpha=0.10, label="1-7 Hz Band")
        ax.axvspan(9.5, 13.0, color="#FF7F0E", alpha=0.13, label="B0 Foot f1 (~11.23 Hz)")
        ax.axvspan(19.5, 24.5, color="#D62728", alpha=0.11, label="B0 Foot f2 (~21.97 Hz)")

    # Panel A: Input Proper Acceleration & Sagittal Hip Angle PSD (M1 vs M4)
    ax_a = axes[0, 0]
    _shade_bands(ax_a)
    p_m1_in = pm[(pm["condition_id"] == "M1") & (pm["config_label"] == "L1")].sort_values("freq_hz")
    p_m4_in = pm[(pm["condition_id"] == "M4") & (pm["config_label"] == "L1")].sort_values("freq_hz")
    ax_a.semilogy(p_m1_in["freq_hz"], p_m1_in["psd_a_proper_mps4_per_hz"], color="#1F77B4", lw=1.4, label="M1 Input $S_{a,\\mathrm{proper}}$ [(m/s$^2$)$^2$/Hz]")
    ax_a.semilogy(p_m4_in["freq_hz"], p_m4_in["psd_a_proper_mps4_per_hz"], color="#1F77B4", lw=1.2, ls="--", label="M4 Input $S_{a,\\mathrm{proper}}$")
    ax_a.semilogy(p_m1_in["freq_hz"], p_m1_in["psd_q_hip_deg2_per_hz"], color="#2CA02C", lw=1.3, label="M1 Input $S_{q,\\mathrm{hip}}$ [deg$^2$/Hz]")
    tw_s = float(df_band["window_length_s"].iloc[0])
    df_hz = float(df_band["freq_resolution_hz"].iloc[0])
    ax_a.set_xlim(0.5, 35.0)
    ax_a.set_xlabel(f"Frequency $f$ [Hz] ($T_w={tw_s:.3f}$ s, $\\Delta f={df_hz:.4f}$ Hz)")
    ax_a.set_ylabel("Input PSD (log scale)")
    ax_a.set_title("A. Actual P1 Locomotion Input Spectra (Seeds 0..3 Mean)")
    ax_a.legend(loc="upper right", fontsize=7.4)

    # Panel B: Central Surface u_s and Fat u_f PSD on M1
    ax_b = axes[0, 1]
    _shade_bands(ax_b)
    for m in ("L1", "L2_Slip", "L3_Full_a0p00", "L3_Full_a0p75"):
        d = pm[(pm["condition_id"] == "M1") & (pm["config_label"] == m)].sort_values("freq_hz")
        ax_b.semilogy(d["freq_hz"], d["psd_u_s_central_mm2_per_hz"], color=MODEL_COLORS[m], lw=1.35, label=f"{MODEL_LABELS[m]} $u_s$")
        ax_b.semilogy(d["freq_hz"], d["psd_u_f_central_mm2_per_hz"], color=MODEL_COLORS[m], lw=0.95, ls="--", alpha=0.8)
    ax_b.set_xlim(0.5, 35.0)
    ax_b.set_xlabel("Frequency $f$ [Hz]")
    ax_b.set_ylabel("Central Disp PSD [mm$^2$/Hz] (solid $u_s$, dashed $u_f$)")
    ax_b.set_title("B. Tissue Displacement Response Spectra on Identical M1 Input")
    ax_b.legend(loc="upper right", fontsize=7.4)

    # Panel C: Total Skeletal Reaction Force PSD on M1
    ax_c = axes[1, 0]
    _shade_bands(ax_c)
    for m in MODEL_ORDER:
        d = pm[(pm["condition_id"] == "M1") & (pm["config_label"] == m)].sort_values("freq_hz")
        ax_c.semilogy(d["freq_hz"], d["psd_f_total_n2_per_hz"], color=MODEL_COLORS[m], lw=1.3, label=MODEL_LABELS[m])
    ax_c.set_xlim(0.5, 35.0)
    ax_c.set_xlabel("Frequency $f$ [Hz]")
    ax_c.set_ylabel("Total Skeletal Force PSD [N$^2$/Hz]")
    ax_c.set_title("C. Transmitted Skeletal Reaction Force Spectra (M1)")
    ax_c.legend(loc="upper right", fontsize=7.5)

    # Panel D: Band-Separated RMS & Weak-Input Masked Apparent Dynamic Mass
    ax_d = axes[1, 1]
    bm1 = df_band[df_band["condition_id"] == "M1"]
    b_order = ["band_1_to_7hz", "band_b0_f1_9p5_to_13hz", "band_b0_f2_19p5_to_24p5hz", "band_high_24p5_to_40hz"]
    b_names = ["1.0-7.0 Hz\n(Low-Freq)", "9.5-13.0 Hz\n(B0 f1 ~11.2Hz)", "19.5-24.5 Hz\n(B0 f2 ~22.0Hz)", "24.5-40.0 Hz\n(High Impact)"]
    xb = np.arange(len(b_order))
    wb = 0.16
    for k, m in enumerate(MODEL_ORDER):
        sub = bm1[bm1["config_label"] == m]
        vals = [sub[sub["band_id"] == b]["resp_u_s_central_band_rms_mm"].mean() for b in b_order]
        masked_any = [bool(sub[sub["band_id"] == b]["acc_input_weak_masked"].any()) for b in b_order]
        bars = ax_d.bar(xb + (k - 2) * wb, vals, width=wb, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
        for br, is_m in zip(bars, masked_any):
            if is_m and k == 2:
                ax_d.text(br.get_x() + br.get_width() * 0.5, br.get_height() + 0.05, "gain\nmasked", ha="center", va="bottom", fontsize=6.8, color="#AA0000")
    ax_d.set_xticks(xb)
    ax_d.set_xticklabels(b_names, fontsize=8)
    ax_d.set_ylabel("Band-Integrated Central $u_s$ RMS [mm]")
    ax_d.set_title("D. Band-Separated Central Surface RMS (Weak-Input Ratios Masked to NaN)")
    ax_d.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    out = FIGURES_DIR / "g5_fig3_spectral_bands_1to7hz_vs_b0_impact.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig4_gateway_and_ablation(df_sens: pd.DataFrame, df_abl: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6))

    # Panel A: Timestep & Onset Gateway Verification
    ax_a = axes[0]
    sub_dt = df_sens[df_sens["study_group"].isin(["timestep_sensitivity", "onset_connection"])]
    ya = np.arange(len(sub_dt))
    ax_a.barh(ya - 0.17, sub_dt["u_s_rms_mm"], height=0.34, color="#4E79A7", label="$u_s$ RMS [mm]")
    ax_a.barh(ya + 0.17, sub_dt["u_f_rms_mm"], height=0.34, color="#F28E2B", label="$u_f$ RMS [mm]")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(sub_dt["case_id"], fontsize=8)
    ax_a.set_xlabel("RMS Displacement [mm]")
    ax_a.set_title("A. Gateway: $\\Delta t$ & Onset Connection")
    ax_a.legend(loc="lower right", fontsize=7.8)

    # Panel B: Interpolation, Differentiation & Filtering Sensitivity
    ax_b = axes[1]
    base_1ms = df_sens[df_sens["case_id"] == "dt_1.00ms"]
    sub_idf = pd.concat([base_1ms, df_sens[df_sens["study_group"] == "interp_diff_filter_sensitivity"]], ignore_index=True)
    yb = np.arange(len(sub_idf))
    ax_b.barh(yb - 0.17, sub_idf["dyn_u_s_rms_mm"], height=0.34, color="#59A14F", label="Dynamic $\\Delta u_s$ RMS [mm]")
    ax_b.barh(yb + 0.17, sub_idf["f_pelvis_rms_n"], height=0.34, color="#E15759", label="Pelvis $|F|$ RMS [N]")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(sub_idf["case_id"], fontsize=8)
    ax_b.set_xlabel("mm / N")
    ax_b.set_title("B. Gateway: Interp / Diff / LP Filter")
    ax_b.legend(loc="lower right", fontsize=7.8)

    # Panel C: Boundary-DOF Contribution Ablation (seed=0, M1)
    ax_c = axes[2]
    yc = np.arange(len(df_abl))
    lbls_c = [f"{r['ablation_id']}\n(a={r['activation']:.2f})" for _, r in df_abl.iterrows()]
    ax_c.barh(yc - 0.18, df_abl["u_m_rms_mm"], height=0.35, color="#E07B39", label="$u_m$ Support RMS [mm]")
    ax_c.barh(yc + 0.18, df_abl["u_f_rms_mm"], height=0.35, color="#2B5C8F", label="$u_f$ Fat Rel RMS [mm]")
    win_lbl = str(df_abl["window_s"].iloc[0])
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(lbls_c, fontsize=7.4)
    ax_c.set_xlabel(f"Steady RMS [mm] ({win_lbl} s)")
    ax_c.set_title("C. Boundary-DOF Decomposition (seed=0, M1)")
    ax_c.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    out = FIGURES_DIR / "g5_fig4_gateway_and_dof_ablation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_g5_figures() -> list[str]:
    _setup_style()
    df_ts = pd.read_csv(G5_RESULTS_DIR / "g5b_rep_timeseries_seed0_steady_2s.csv")
    df_all = pd.read_csv(G5_RESULTS_DIR / "g5b_all_runs_summary.csv")
    df_reg = pd.read_csv(G5_RESULTS_DIR / "g5b_regional_5regions_3axis.csv")
    df_same = pd.read_csv(G5_RESULTS_DIR / "g5b_same_trajectory_model_contrasts.csv")
    df_traj = pd.read_csv(G5_RESULTS_DIR / "g5b_m1_vs_m4_trajectory_contrasts.csv")
    df_psd = pd.read_csv(G5_RESULTS_DIR / "g5b_psd_curves_summary.csv")
    df_band = pd.read_csv(G5_RESULTS_DIR / "g5b_spectral_bands_by_run.csv")
    df_sens = pd.read_csv(G5_RESULTS_DIR / "g5b_gateway_sensitivity.csv")
    df_abl = pd.read_csv(G5_RESULTS_DIR / "g5b_boundary_dof_ablation_seed0_M1.csv")

    outs = [
        plot_fig1_representative_timeseries(df_ts),
        plot_fig2_model_vs_trajectory_contrasts(df_all, df_reg, df_same, df_traj),
        plot_fig3_spectral_bands(df_psd, df_band),
        plot_fig4_gateway_and_ablation(df_sens, df_abl),
    ]
    for p in outs:
        print(f"[G5 Figures] Saved {p}", flush=True)
    return [str(p) for p in outs]


if __name__ == "__main__":
    generate_all_g5_figures()
