"""Generate P1.5-A Synchronized Contact/Liftoff Audit, 4-Variant Foot/Axis Diagrams, and Actuation/R1 Figures.

Outputs exclusively to isolated filenames under `gait/v01/figures/p15a_*.png`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from generate_models import V01_DIR

P15A_RESULTS_DIR: Path = V01_DIR / "results" / "p15a"
FIGURES_DIR: Path = V01_DIR / "figures"

BW_M1_N: float = 44.11603049212988 * 9.81
F_LO_N: float = 0.02 * BW_M1_N
F_HI_N: float = 0.05 * BW_M1_N


def plot_fig1_synchronized_contact_audit() -> Path:
    ts0 = pd.read_csv(P15A_RESULTS_DIR / "a1_m1_eval100_1ms_seed0.csv")
    decomp = pd.read_csv(P15A_RESULTS_DIR / "a1_m1_50ep_1ms_contact_decomposition.csv")
    steady_50 = decomp[decomp["window"] == "steady_2p010_to_10p005s"]

    # Steady zoom window [3.000, 3.800] s (800 ms = ~6 hopping/bounding steps)
    w = ts0[(ts0["time_s"] >= 3.000) & (ts0["time_s"] <= 3.800)].copy()
    t = w["time_s"].to_numpy()
    fzl = w["fz_left_n"].to_numpy()
    fzr = w["fz_right_n"].to_numpy()
    dl_mm = w["dist_left_m"].to_numpy() * 1000.0
    dr_mm = w["dist_right_m"].to_numpy() * 1000.0
    ncl = w["ncon_left"].to_numpy()
    ncr = w["ncon_right"].to_numpy()
    stl = w["stance_30ms_left"].to_numpy(dtype=bool)
    str_r = w["stance_30ms_right"].to_numpy(dtype=bool)
    com_z_mm = (w["com_z_m"].to_numpy() - float(np.mean(w["com_z_m"]))) * 1000.0
    com_vz = w["com_vz_mps"].to_numpy()

    bilat_low = (fzl < F_LO_N) & (fzr < F_LO_N)
    true_ncon0 = bilat_low & ((ncl + ncr) == 0)
    low_with_con = bilat_low & ((ncl + ncr) > 0)

    fig = plt.figure(figsize=(16.8, 11.4), dpi=220)
    gs = fig.add_gridspec(4, 2, width_ratios=[2.22, 1.10], hspace=0.40, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    ax4 = fig.add_subplot(gs[3, 0], sharex=ax1)

    def _shade_flight(ax: plt.Axes) -> None:
        dt_h = 0.0005
        for idx in np.where(true_ncon0)[0]:
            ax.axvspan(t[idx] - dt_h, t[idx] + dt_h, color="#fca5a5", alpha=0.35, lw=0)
        for idx in np.where(low_with_con)[0]:
            ax.axvspan(t[idx] - dt_h, t[idx] + dt_h, color="#fde047", alpha=0.55, lw=0)

    # Panel A1: L/R Vertical GRF
    _shade_flight(ax1)
    ax1.plot(t, fzl, color="#1d4ed8", lw=1.6, label="Left Foot $F_{z,L}$")
    ax1.plot(t, fzr, color="#dc2626", lw=1.6, label="Right Foot $F_{z,R}$")
    ax1.axhline(F_HI_N, color="#334155", ls="--", lw=1.0, label="Touchdown $0.05\\,Mg$ (21.6 N)")
    ax1.axhline(F_LO_N, color="#0f766e", ls=":", lw=1.1, label="Liftoff / Flight $0.02\\,Mg$ (8.7 N)")
    ax1.set_ylabel("Vertical GRF [N]", fontsize=10, fontweight="bold")
    ax1.set_title(
        "A. Synchronized 1 ms Contact, Sole Clearance & CoM Ballistics (B0 / M1, seed=0, eval=100, 3.00–3.80 s)",
        fontsize=10.2,
        fontweight="bold",
        loc="left",
    )
    ax1.legend(loc="upper right", ncol=2, fontsize=8.3, framealpha=0.92)
    ax1.grid(True, alpha=0.25)

    # Panel A2: Signed sole-floor distance mj_geomDistance
    _shade_flight(ax2)
    ax2.plot(t, dl_mm, color="#1d4ed8", lw=1.6, label="Left Sole-Floor Signed Dist $d_L$")
    ax2.plot(t, dr_mm, color="#dc2626", lw=1.6, label="Right Sole-Floor Signed Dist $d_R$")
    ax2.axhline(2.0, color="#7c3aed", ls="--", lw=1.0, label="Pair Include-Margin (+2.0 mm; $n_{\\mathrm{con}}=0$ above)")
    ax2.axhline(0.0, color="#111827", ls="-", lw=0.9, label="Geometric Floor Plane (0.0 mm)")
    ax2.set_ylabel("Signed Dist [mm]", fontsize=10, fontweight="bold")
    ax2.legend(loc="upper right", ncol=2, fontsize=8.2, framealpha=0.92)
    ax2.grid(True, alpha=0.25)

    # Panel A3: CoM vertical velocity & CoM height
    _shade_flight(ax3)
    ax3.plot(t, com_vz, color="#0f766e", lw=1.7, label="CoM Vertical Velocity $v_{z,\\mathrm{CoM}}$ [m/s]")
    ax3.axhline(0.0, color="#64748b", lw=0.8, ls=":")
    ax3.set_ylabel("$v_{z,\\mathrm{CoM}}$ [m/s]", fontsize=10, fontweight="bold", color="#0f766e")
    ax3_r = ax3.twinx()
    ax3_r.plot(t, com_z_mm, color="#b45309", lw=1.3, ls="--", label="CoM Height $\\Delta z_{\\mathrm{CoM}}$ [mm]")
    ax3_r.set_ylabel("$\\Delta z_{\\mathrm{CoM}}$ [mm]", fontsize=9.5, fontweight="bold", color="#b45309")
    lines_l, labels_l = ax3.get_legend_handles_labels()
    lines_r, labels_r = ax3_r.get_legend_handles_labels()
    ax3.legend(lines_l + lines_r, labels_l + labels_r, loc="upper right", ncol=2, fontsize=8.2, framealpha=0.92)
    ax3.grid(True, alpha=0.25)

    # Panel A4: Active contact count & state-machine stance/flight bands
    _shade_flight(ax4)
    ax4.fill_between(t, 0.05, 0.85, where=true_ncon0, color="#ef4444", alpha=0.85, step="mid", label="True Physical Flight ($n_{\\mathrm{con}}=0$)")
    ax4.fill_between(t, 0.05, 0.85, where=low_with_con, color="#eab308", alpha=0.95, step="mid", label="Contact + Low Load ($<0.02\\,Mg$)")
    ax4.fill_between(t, 1.05, 1.85, where=stl, color="#2563eb", alpha=0.80, step="mid", label="Left Stance (30 ms state)")
    ax4.fill_between(t, 2.05, 2.85, where=str_r, color="#dc2626", alpha=0.80, step="mid", label="Right Stance (30 ms state)")
    ax4.plot(t, 3.15 + 0.35 * (ncl + ncr), color="#334155", lw=1.2, drawstyle="steps-mid", label="Active Foot Contacts $n_{\\mathrm{con},L+R}$")
    ax4.set_yticks([0.45, 1.45, 2.45, 3.50])
    ax4.set_yticklabels(["Flight / Low", "L Stance", "R Stance", "$n_{\\mathrm{con}}$ (0–2)"], fontsize=8.8)
    ax4.set_ylim(-0.1, 4.15)
    ax4.set_xlim(3.000, 3.800)
    ax4.set_xlabel("Simulation Time [s]", fontsize=10.5, fontweight="bold")
    ax4.legend(loc="upper right", ncol=3, fontsize=7.8, framealpha=0.92)
    ax4.grid(True, alpha=0.25)

    # Right Top Panel B: Seed-by-seed steady decomposition across all 50 M1 episodes
    ax_b = fig.add_subplot(gs[0:2, 1])
    by_seed = steady_50.groupby("train_seed")[
        [
            "true_physical_liftoff_ncon0_frac",
            "contact_low_load_margin_zone_frac",
            "contact_low_load_penetrating_frac",
            "ambiguous_0p02_to_0p05Mg_frac",
        ]
    ].mean() * 100.0
    seeds_x = np.arange(len(by_seed))
    p1 = by_seed["true_physical_liftoff_ncon0_frac"].to_numpy()
    p2 = by_seed["contact_low_load_margin_zone_frac"].to_numpy()
    p3 = by_seed["contact_low_load_penetrating_frac"].to_numpy()
    p4 = by_seed["ambiguous_0p02_to_0p05Mg_frac"].to_numpy()

    ax_b.bar(seeds_x, p1, color="#ef4444", width=0.58, label="True Liftoff ($n_{\\mathrm{con}}=0$, $d>2$ mm)")
    ax_b.bar(seeds_x, p2, bottom=p1, color="#f59e0b", width=0.58, label="Margin Contact ($0<d\\leq 2$ mm, $<0.02\\,Mg$)")
    ax_b.bar(seeds_x, p3, bottom=p1 + p2, color="#fde047", width=0.58, label="Grazing Touch ($d\\leq 0$ mm, $<0.02\\,Mg$)")
    ax_b.bar(seeds_x, p4, bottom=p1 + p2 + p3, color="#94a3b8", width=0.58, label="Threshold Band ($0.02–0.05\\,Mg$)")
    for i in range(len(seeds_x)):
        tot_low = p1[i] + p2[i] + p3[i]
        share = 100.0 * p1[i] / max(tot_low, 1e-9)
        ax_b.text(i, tot_low + p4[i] + 0.8, f"{tot_low:.1f}%\n({share:.0f}% true)", ha="center", va="bottom", fontsize=8.0)
    ax_b.set_xticks(seeds_x)
    ax_b.set_xticklabels([f"Seed {s}" for s in by_seed.index], fontsize=9)
    ax_b.set_ylabel("Steady Time Fraction [%]", fontsize=10, fontweight="bold")
    ax_b.set_ylim(0, 57)
    ax_b.set_title("B. M1 Steady Flight vs Low-Load (n=50 eps)\n93.9% of <0.02 Mg is True ncon=0 Flight", fontsize=10.0, fontweight="bold")
    ax_b.legend(loc="upper right", fontsize=7.6, framealpha=0.92)
    ax_b.grid(True, axis="y", alpha=0.25)

    # Right Bottom Panel C: P1 300-Trial Failure Criterion Breakdown
    ax_c = fig.add_subplot(gs[2:4, 1])
    crit_df = pd.read_csv(P15A_RESULTS_DIR / "a1_300trials_criterion_audit.csv")
    all_row = crit_df[crit_df["scope"] == "ALL_300"].iloc[0]
    cats = [
        "C1: 10s Complete",
        "C2: Speed 0.8–1.2",
        "C3: Alt TD >= 6",
        "C5: No Anomaly",
        "C4: Flight <30ms",
        "Strict All 5",
        "If C4 Removed",
    ]
    vals = [
        int(all_row["pass_c1_completed_10s"]),
        int(all_row["pass_c2_speed_0p8_1p2"]),
        int(all_row["pass_c3_alt_td_ge_6"]),
        int(all_row["pass_c5_no_anomaly"]),
        int(all_row["pass_c4_no_flight_30ms"]),
        int(all_row["pass_strict_all5"]),
        int(all_row["pass_if_only_flight_removed"]),
    ]
    cols = ["#2563eb", "#2563eb", "#2563eb", "#2563eb", "#dc2626", "#991b1b", "#16a34a"]
    y_pos = np.arange(len(cats))
    ax_c.barh(y_pos, vals, color=cols, height=0.60)
    for y_i, v_i in enumerate(vals):
        ax_c.text(min(v_i + 5, 308), y_i, f"{v_i}/300 ({100*v_i/300:.1f}%)", va="center", fontsize=8.2, fontweight="bold")
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(cats, fontsize=8.6)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 405)
    ax_c.set_xlabel("Passing Episodes (out of 300 P1 Trials)", fontsize=9.5, fontweight="bold")
    ax_c.set_title("C. P1 300-Trial Audit: Flight Criterion Is Sole Blocker\non 296/296 Non-Falling Trials (M1: 50/50)", fontsize=9.8, fontweight="bold")
    ax_c.grid(True, axis="x", alpha=0.25)

    out_path = FIGURES_DIR / "p15a_fig1_b0_synchronized_contact_audit.png"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_foot_variants_and_axes() -> Path:
    """Orthographic sagittal (X-Z) and frontal (Y-Z) diagrams of B0, B1-L, S-A, B1 with axes, signs, and CoP envelopes."""
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 8.2), dpi=220)
    plt.subplots_adjust(hspace=0.30, wspace=0.20)

    variants = [
        ("B0", "sphere", False, "Sphere r=75 mm\nAnkle: Locked (0 DOF)\n62 obs / 17 act"),
        ("B1-L", "flat", False, "Flat Box 220x90x40 mm\nAnkle: Locked Neutral (0 DOF)\n62 obs / 17 act"),
        ("S-A (Provisional)", "sphere", True, "Sphere r=75 mm\nAnkle: Pitch/Roll (+4 DOF)\n74 obs / 21 act (Wheel-Shear)"),
        ("B1", "flat", True, "Flat Box 220x90x40 mm\nAnkle: Pitch/Roll (+4 DOF)\n74 obs / 21 act (CoP Lever)"),
    ]

    for col, (title, shape, actuated, subtitle) in enumerate(variants):
        # Top row: Sagittal Side View (X anterior right, Z superior up, in foot-frame mm shifted so floor z_sole=25 -> Z_plot=0)
        ax_s = axes[0, col]
        ax_s.axhline(0.0, color="#334155", lw=1.8)
        ax_s.fill_between([-120, 190], -18, 0, color="#e2e8f0", alpha=0.7)

        # Distal shin1 capsule (center x=0, radius=49 mm, hemisphere center at z_foot=150 mm -> Z_plot = 125 mm, bottom tip Z_plot = 76 mm)
        shin_rect = patches.Rectangle((-49, 125), 98, 70, facecolor="#cbd5e1", edgecolor="#475569", lw=1.3)
        shin_cap = patches.Wedge((0, 125), 49, 180, 360, facecolor="#cbd5e1", edgecolor="#475569", lw=1.3)
        ax_s.add_patch(shin_rect)
        ax_s.add_patch(shin_cap)
        ax_s.text(0, 152, "shin1", ha="center", va="center", fontsize=8.5, color="#334155", fontweight="bold")

        if shape == "sphere":
            circ = patches.Circle((0, 75), 75, facecolor="#93c5fd", edgecolor="#1d4ed8", lw=1.8, alpha=0.78)
            ax_s.add_patch(circ)
            ax_s.plot([0], [0], "o", color="#dc2626", ms=6, zorder=6)
            ax_s.text(14, 4, "Point CoP\n(0 mm lever)", fontsize=7.6, color="#b91c1c", fontweight="bold")
        else:
            # Box: x in [-65, +155], z_foot in [25, 65] -> Z_plot in [0, 40]
            box = patches.Rectangle((-65, 0), 220, 40, facecolor="#86efac", edgecolor="#15803d", lw=1.8, alpha=0.85)
            ax_s.add_patch(box)
            ax_s.annotate("", xy=(155, -9), xytext=(-65, -9), arrowprops=dict(arrowstyle="<->", color="#15803d", lw=1.5))
            ax_s.text(45, -15, "CoP [-65, +155] mm", ha="center", va="top", fontsize=7.8, color="#166534", fontweight="bold")
            # Rigid link indicator from shin/pivot (0, 75) to sole dorsal face (0, 40)
            ax_s.plot([0, 0], [40, 76], color="#475569", lw=2.5, ls="-")

        # Invariant CoM & Pivot marker at (0, 75 mm above sole = z_foot +100 mm)
        ax_s.plot([0], [75], marker="+", color="#111827", ms=9, mew=2.0, zorder=8)
        if actuated:
            ax_s.plot([0], [75], "o", markerfacecolor="#fef08a", markeredgecolor="#b45309", ms=8, mew=1.6, zorder=7)
            arc = patches.Arc((0, 75), 68, 68, angle=0, theta1=-45, theta2=25, color="#b45309", lw=1.8)
            ax_s.add_patch(arc)
            ax_s.text(38, 86, "Pitch ankle_y (+Y)\n+q: Plantar (45°)\n-q: Dorsi (-25°)\n±60 Nm", fontsize=7.3, color="#92400e", fontweight="bold")
            if shape == "sphere":
                ax_s.annotate("", xy=(-62, 4), xytext=(-6, 4), arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.0))
                ax_s.text(-106, 13, "Wheel shear $F_x$", fontsize=7.5, color="#dc2626", fontweight="bold")
        else:
            ax_s.text(10, 82, "CoM (0,0,100)\nm=1.767 kg\nLocked 0 DOF", fontsize=7.4, color="#1e293b")

        ax_s.set_xlim(-110, 185)
        ax_s.set_ylim(-25, 190)
        ax_s.set_aspect("equal")
        ax_s.set_title(f"{title}\n{subtitle}", fontsize=9.6, fontweight="bold")
        ax_s.set_xlabel("Sagittal X [mm] (+X Forward)", fontsize=8.5)
        if col == 0:
            ax_s.set_ylabel("Height Above Sole [mm]\n(Sagittal Side View)", fontsize=9.2, fontweight="bold")
        ax_s.grid(True, alpha=0.22)

        # Bottom row: Frontal View of Right Foot (Y left/medial +, Z up +)
        ax_f = axes[1, col]
        ax_f.axhline(0.0, color="#334155", lw=1.8)
        ax_f.fill_between([-110, 110], -18, 0, color="#e2e8f0", alpha=0.7)
        shin_f = patches.Rectangle((-49, 125), 98, 65, facecolor="#cbd5e1", edgecolor="#475569", lw=1.3)
        shin_fc = patches.Wedge((0, 125), 49, 180, 360, facecolor="#cbd5e1", edgecolor="#475569", lw=1.3)
        ax_f.add_patch(shin_f)
        ax_f.add_patch(shin_fc)

        if shape == "sphere":
            circ_f = patches.Circle((0, 75), 75, facecolor="#93c5fd", edgecolor="#1d4ed8", lw=1.8, alpha=0.78)
            ax_f.add_patch(circ_f)
            ax_f.plot([0], [0], "o", color="#dc2626", ms=6, zorder=6)
        else:
            box_f = patches.Rectangle((-45, 0), 90, 40, facecolor="#86efac", edgecolor="#15803d", lw=1.8, alpha=0.85)
            ax_f.add_patch(box_f)
            ax_f.annotate("", xy=(45, -9), xytext=(-45, -9), arrowprops=dict(arrowstyle="<->", color="#15803d", lw=1.5))
            ax_f.text(0, -15, "Width 90 mm (±45)", ha="center", va="top", fontsize=7.8, color="#166534", fontweight="bold")
            ax_f.plot([0, 0], [40, 76], color="#475569", lw=2.5)

        ax_f.plot([0], [75], marker="+", color="#111827", ms=9, mew=2.0, zorder=8)
        if actuated:
            ax_f.plot([0], [75], "o", markerfacecolor="#fef08a", markeredgecolor="#7c3aed", ms=8, mew=1.6, zorder=7)
            arc_f = patches.Arc((0, 75), 62, 62, angle=0, theta1=-20, theta2=20, color="#7c3aed", lw=1.8)
            ax_f.add_patch(arc_f)
            ax_f.text(0, 96, "Roll ankle_x (R:+X, L:-X)\n+q: Inversion / -q: Eversion\n[-20°, +20°], ±20 Nm", ha="center", fontsize=7.2, color="#5b21b6", fontweight="bold")

        ax_f.set_xlim(-105, 105)
        ax_f.set_ylim(-25, 185)
        ax_f.set_aspect("equal")
        ax_f.set_xlabel("Frontal Y [mm] (Right Foot: +Y Medial)", fontsize=8.5)
        if col == 0:
            ax_f.set_ylabel("Height Above Sole [mm]\n(Frontal View)", fontsize=9.2, fontweight="bold")
        ax_f.grid(True, alpha=0.22)

    fig.suptitle(
        "P1.5-A Four Foot/Ankle Variants: Invariant Mass (1.767 kg/foot), CoM (0,0,100 mm), Sole Height (z=+25 mm) & Joint Axes",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    out_path = FIGURES_DIR / "p15a_fig2_foot_variants_and_axes.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_actuation_symmetry_and_r1_audit() -> Path:
    """Plot isolated foot actuation physics (S-A wheel-rolling vs B1 CoP lever-arm push-off) and R1 lambda scaling."""
    ts = pd.read_csv(P15A_RESULTS_DIR / "a2_isolated_foot_timeseries.csv")
    lam_doc = json.loads((P15A_RESULTS_DIR / "a3_lambda_proposal.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), dpi=220)
    plt.subplots_adjust(wspace=0.25)

    # Panel A: CoP shift & Normal Lever Moment vs Tangential Shear Moment (+50% plantarflexion torque = +30 Nm)
    ax_a = axes[0]
    sa_p = ts[(ts["variant"] == "S-A") & (ts["cmd_norm"] == 0.5)]
    b1_p = ts[(ts["variant"] == "B1") & (ts["cmd_norm"] == 0.5)]
    ax_a.plot(b1_p["time_ms"], b1_p["cop_rel_ankle_x_mm"], color="#15803d", lw=2.1, label="B1 Flat: $\\Delta\\mathrm{CoP}_x$ [mm]")
    ax_a.plot(sa_p["time_ms"], sa_p["cop_rel_ankle_x_mm"], color="#1d4ed8", lw=2.1, ls="--", label="S-A Sphere: $\\Delta\\mathrm{CoP}_x \\equiv 0$ mm")
    ax_a.axhline(155.0, color="#15803d", ls=":", lw=1.0, label="B1 Forefoot Edge (+155 mm)")
    ax_a.axhline(0.0, color="#64748b", lw=0.8)
    ax_a.set_xlabel("Time [ms] (+30 N·m Plantarflexion Step)", fontsize=9.5, fontweight="bold")
    ax_a.set_ylabel("Anterior CoP Shift $\\Delta\\mathrm{CoP}_x$ [mm]", fontsize=9.5, fontweight="bold")
    ax_a.set_title("A. CoP Lever Arm: B1 Shifts +155 mm\nWhile Concentric S-A Has Zero CoP Shift", fontsize=10.0, fontweight="bold")
    ax_a.legend(loc="center right", fontsize=8.0, framealpha=0.92)
    ax_a.grid(True, alpha=0.25)

    # Panel B: Shin Vertical Push-off Lift dz vs Horizontal Wheel-Roll Travel dx (+100% plantarflexion = +60 Nm)
    ax_b = axes[1]
    sa_1 = ts[(ts["variant"] == "S-A") & (ts["cmd_norm"] == 1.0)]
    b1_1 = ts[(ts["variant"] == "B1") & (ts["cmd_norm"] == 1.0)]
    ax_b.plot(b1_1["time_ms"], b1_1["shin_dz_mm"], color="#15803d", lw=2.2, label="B1 Vertical Push-Off Lift $\\Delta z$ [mm]")
    ax_b.plot(sa_1["time_ms"], sa_1["shin_dz_mm"], color="#1d4ed8", lw=2.0, ls="--", label="S-A Vertical Lift $\\Delta z \\approx 0$ mm")
    ax_b.plot(sa_1["time_ms"], sa_1["shin_dx_mm"], color="#dc2626", lw=1.9, ls="-.", label="S-A Wheel-Roll Horiz Travel $\\Delta x$ [mm]")
    ax_b.plot(b1_1["time_ms"], b1_1["shin_dx_mm"], color="#86efac", lw=1.5, label="B1 Horiz Pivot Swing $\\Delta x$ [mm]")
    ax_b.set_xlabel("Time [ms] (+60 N·m Plantarflexion Step)", fontsize=9.5, fontweight="bold")
    ax_b.set_ylabel("Ankle/Shin Displacement [mm]", fontsize=9.5, fontweight="bold")
    ax_b.set_title("B. Mechanism Divergence: B1 Vertical Lift\nvs S-A Motorized-Wheel Horizontal Rolling", fontsize=10.0, fontweight="bold")
    ax_b.legend(loc="best", fontsize=7.8, framealpha=0.92)
    ax_b.grid(True, alpha=0.25)

    # Panel C: Offline R1 Incentive Scaling & Proposed Fixed Candidate lambda_B = 0.50
    ax_c = axes[2]
    m_means = lam_doc["frozen_m1_50ep_per_step_means"]
    phi_mean = float(m_means["phi_low_load"])
    c_tot = float(m_means["cost_ctrl_plus_rate"])
    r0_hop = float(m_means["r0_net_step_reward"])
    r_walk_0p8 = float(lam_doc["analytical_incentive_bounds"]["r_vel_at_lower_walk_band_0p80mps"]) + 1.0 - c_tot

    lams = np.linspace(0.0, 1.5, 151)
    ax_c.plot(lams, r0_hop - lams * phi_mean, color="#dc2626", lw=2.1, label=f"Frozen M1 Hopping ($\\bar{{\\phi}}={phi_mean:.3f}$)")
    ax_c.plot(lams, np.full_like(lams, r0_hop), color="#16a34a", lw=2.0, ls="--", label="Zero-Flight Target Walk ($\\phi=0, v_x\\approx 1.0$)")
    ax_c.plot(lams, r_walk_0p8 - lams * 0.35, color="#ea580c", lw=1.6, ls=":", label="Early 0.80 m/s Explore ($\\phi=0.35$)")
    ax_c.axhline(1.0, color="#475569", lw=1.5, ls="-.", label="Standing Stagnation ($v_x=0, \\phi=0 \\Rightarrow 1.0$)")
    ax_c.axvline(0.50, color="#7c3aed", lw=2.2, label="Proposed P1.5-B $\\lambda_B = 0.50$ ($2.0\\times c_{\\mathrm{ctrl+rate}}$)")
    ax_c.axvline(1.00, color="#94a3b8", lw=1.3, ls="--", label="Phase A Wiring Test $\\lambda_A = 1.00$")
    ax_c.set_xlabel("Flight Penalty Coefficient $\\lambda$", fontsize=9.5, fontweight="bold")
    ax_c.set_ylabel("Expected Per-Step Net Reward", fontsize=9.5, fontweight="bold")
    ax_c.set_title("C. Offline R1 Scaling & Pre-Registered\nSingle Candidate $\\lambda_B = 0.50$ (No Tuning)", fontsize=10.0, fontweight="bold")
    ax_c.legend(loc="lower left", fontsize=7.4, framealpha=0.92)
    ax_c.grid(True, alpha=0.25)

    out_path = FIGURES_DIR / "p15a_fig3_actuation_symmetry_and_r1_audit.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p1 = plot_fig1_synchronized_contact_audit()
    p2 = plot_fig2_foot_variants_and_axes()
    p3 = plot_fig3_actuation_symmetry_and_r1_audit()
    print(f"Generated figures:\n  {p1}\n  {p2}\n  {p3}", flush=True)


if __name__ == "__main__":
    main()
