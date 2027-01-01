"""Stage 2 Requirement 6: Static Publication Figures & Synchronized 4-View MP4 Animation.

Generates:
  1. figures/stage2_fig1_stiffness_ratio_sensitivity.png
     - Category-D independent stiffness-ratio sweep (fixed-muscle vs fixed-fat, sign-reversal boundary)
       and Req-5 skin non-double-counting audit.
  2. figures/stage2_fig2_g2_g3_factorial_and_ablation.png
     - G2 hip angle sweep, direct material slip vs apparent projection shift, G3 mechanism separation
       (passive anisotropy / active stiffening / active stress), modal shift f1(a), and 2x2 factorial effects.
  3. figures/stage2_fig3_regional_3axis_variance_decomposition.png
     - 5-region x (3-axis + local outward normal) decomposition, mean-squares <u_m^2>, <u_f^2>, and cross-term 2<u_m.u_f>.
  4. figures/stage2_fig4_g4_2d_maps_and_p1_separation.png
     - 6-panel 2D (activation x frequency) heatmaps focusing on 2-7 Hz (amplitude, fat motion, phase lag,
       |M_dyn|, skeletal reaction force, dissipated energy) + directional |M_dyn| + human vs P1 B0 separation.
  5. figures/stage2_synchronized_4view_glute.mp4
     - Synchronized 4-view (正面 Front, 側面 Side, 背面 Rear, 断面 Cross-Section) H.264 animation
       color-coding 支持面 (Support Surface), 筋組織 (Muscle), 脂肪層 (Fat Layer), and 皮膚 (Skin)
       across G2 hip motion, G3 active contraction, and G4 periodic pelvic excitation.
"""

from __future__ import annotations
import json
from pathlib import Path
import subprocess
import tempfile
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from glute_study.v01.geometry.glute_geometry import GlutealGeometryParams, REGION_NAMES
from glute_study.v01.materials.constitutive import load_config
from glute_study.v01.meshes.mesh_stage2 import (
    SplitInterfaceGlutealMesh3D,
    generate_split_interface_gluteal_mesh,
)
from glute_study.v01.solvers.fem3d_stage2 import Stage2ConstitutiveSpec, Stage2FEM3DSolver


def _configure_fonts() -> None:
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["savefig.dpi"] = 180


LAYER_COLORS = {
    "support": "#1E293B",   # 支持面 (Support Surface) - dark slate
    "femur": "#92400E",     # 大腿骨側支持面 - warm bronze-brown
    "muscle": "#DC2626",    # 筋組織 (Muscle / GMax) - crimson red
    "fascia": "#7C3AED",    # 深筋膜 (Deep Fascia) - violet
    "fat": "#F59E0B",       # 脂肪層 (Fat Layer) - golden amber
    "skin": "#0284C7",      # 皮膚 (Skin) - ocean cyan-blue
}

REGION_LABELS_JA = {
    "superior": "上部 (Sup.)",
    "central": "中央 (Cen.)",
    "inferior": "下部 (Inf.)",
    "medial": "内側 (Med.)",
    "lateral": "外側 (Lat.)",
}


def plot_stage2_fig1_stiffness_ratio(results_dir: Path, fig_dir: Path) -> Path:
    df = pd.read_csv(results_dir / "stage2_stiffness_ratio_sensitivity.csv")
    with open(results_dir / "stage2_stiffness_ratio_summary.json", "r", encoding="utf-8") as f:
        sr_sum = json.load(f)
    df_audit = pd.read_csv(results_dir / "stage2_skin_non_double_counting_audit.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4))
    fig.suptitle(
        "GluteStudy v0.1 Stage 2 — 層間剛性比 $\\chi_\\mu = \\mu_{\\mathrm{fat}}/\\mu_{\\mathrm{muscle}}$ 独立感度解析 (分類D) と皮膚剛性非二重計上監査",
        fontsize=13.5, fontweight="bold", y=0.975,
    )

    styles = {
        "fixed_muscle": ("#DC2626", "o", "-", "筋剛性固定系列 ($\\mu_m = 2000$ Pa 固定)"),
        "fixed_fat": ("#2563EB", "s", "--", "脂肪剛性固定系列 ($\\mu_f = 2000$ Pa 固定)"),
    }

    # Panel A: Skeletal vertical reaction force relative diff vs matched homogeneous L0
    ax = axes[0, 0]
    ax.axhline(0.0, color="#111827", lw=1.4, ls="-", zorder=2)
    ax.axvline(1.0, color="#6B7280", lw=1.2, ls=":", zorder=2, label="均質一致点・符号反転境界 ($\\chi_\\mu = 1.0$)")
    ax.axvspan(0.08, 1.0, color="#DBEAFE", alpha=0.25, label="軟脂肪側 ($\\chi_\\mu < 1$: 骨格反力低減域)")
    ax.axvspan(1.0, 12.5, color="#FEE2E2", alpha=0.25, label="硬表層側 ($\\chi_\\mu > 1$: 骨格反力増加域)")
    for s_key, (col, mk, ls, lbl) in styles.items():
        sub = df[df["series"] == s_key].sort_values("ratio_mu_fat_over_mu_muscle")
        ax.plot(
            sub["ratio_mu_fat_over_mu_muscle"], sub["rel_diff_fz_p2p_total_pct"],
            color=col, marker=mk, ls=ls, lw=2.2, ms=6.5, label=lbl + " [全骨格 $\\Delta F_z$]",
        )
        ax.plot(
            sub["ratio_mu_fat_over_mu_muscle"], sub["rel_diff_fz_p2p_pelvis_pct"],
            color=col, marker=mk, ls=":", lw=1.5, ms=4.5, alpha=0.75, label=lbl.split(" ")[0] + " [骨盤のみ]",
        )
    # Reference markers for Stage 1 SetB (0.203) and SetA (2.10)
    ax.axvline(650.0 / 3200.0, color="#059669", lw=1.3, ls="-.", alpha=0.85)
    ax.text(0.215, -12.8, "Stage 1 SetB\n($\\chi_\\mu=0.20$)", fontsize=8.2, color="#065F46")
    ax.axvline(1850.0 / 881.0, color="#9333EA", lw=1.3, ls="-.", alpha=0.85)
    ax.text(2.20, -4.5, "Stage 1 SetA\n($\\chi_\\mu=2.10$)", fontsize=8.2, color="#6B21A8")
    ax.set_xscale("log")
    ax.set_xlim(0.085, 11.8)
    ax.set_title("A. 均質対照 (L0) に対する動的骨格伝達反力変化率 $\\Delta F_{z,\\mathrm{p2p}}$ [%]", fontsize=11, fontweight="bold")
    ax.set_xlabel("層間剛性比 $\\chi_\\mu = \\mu_{\\mathrm{fat}} / \\mu_{\\mathrm{muscle}}$ (対数軸)")
    ax.set_ylabel("対 均質対照 L0 骨格反力変化率 [%]")
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # Panel B: Relative displacement ratio R_{f/s}
    ax = axes[0, 1]
    for s_key, (col, mk, ls, lbl) in styles.items():
        sub = df[df["series"] == s_key].sort_values("ratio_mu_fat_over_mu_muscle")
        ax.plot(
            sub["ratio_mu_fat_over_mu_muscle"], sub["l1_decay_rel_ratio_uf_us"],
            color=col, marker=mk, ls=ls, lw=2.2, ms=6.5, label=lbl + " (自由減衰 $\\mathcal{R}_{f/s}$)",
        )
        ax.plot(
            sub["ratio_mu_fat_over_mu_muscle"], sub["l1_g0_rel_ratio_uf_us"],
            color=col, marker="^", ls=":", lw=1.5, ms=5.0, alpha=0.75, label=lbl.split(" ")[0] + " (静的1G $\\mathcal{R}_{f/s}$)",
        )
    sub0 = df[df["series"] == "fixed_muscle"].sort_values("ratio_mu_fat_over_mu_muscle")
    ax.plot(
        sub0["ratio_mu_fat_over_mu_muscle"], sub0["l0_decay_rel_ratio_uf_us"],
        color="#374151", lw=1.8, ls="--", label="均質対照 L0 ($\\mathcal{R}_{f/s} \\approx 0.365$ 一定)",
    )
    ax.axvline(1.0, color="#6B7280", lw=1.1, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(0.085, 11.8)
    ax.set_ylim(0.0, 0.88)
    ax.set_title("B. 表面変位に対する脂肪層相対変位比 $\\mathcal{R}_{f/s} = u_{f,\\mathrm{RMS}}/u_{s,\\mathrm{RMS}}$ (H2検証)", fontsize=11, fontweight="bold")
    ax.set_xlabel("層間剛性比 $\\chi_\\mu = \\mu_{\\mathrm{fat}} / \\mu_{\\mathrm{muscle}}$ (対数軸)")
    ax.set_ylabel("相対変位比 $\\mathcal{R}_{f/s}$ [-]")
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # Panel C: Fundamental frequency f1 & invariant controlled mass note
    ax = axes[1, 0]
    for s_key, (col, mk, ls, lbl) in styles.items():
        sub = df[df["series"] == s_key].sort_values("ratio_mu_fat_over_mu_muscle")
        ax.plot(
            sub["ratio_mu_fat_over_mu_muscle"], sub["l1_f1_hz"],
            color=col, marker=mk, ls="-", lw=2.2, ms=6.5, label=lbl + " (2層 L1 $f_1$)",
        )
        ax.plot(
            sub["ratio_mu_fat_over_mu_muscle"], sub["l0_f1_hz"],
            color=col, marker="x", ls=":", lw=1.6, ms=6.0, alpha=0.8, label=lbl.split(" ")[0] + " (体積平均均質 L0 $f_1$)",
        )
    ax.axvline(1.0, color="#6B7280", lw=1.1, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(0.085, 11.8)
    m_ctrl = sr_sum["controlled_total_mass_kg"]
    ax.text(
        0.03, 0.92,
        f"統制条件: 均一密度 $\\rho = {sr_sum['controlled_density_kg_m3']:.2f}$ $\\mathrm{{kg/m^3}}$\n"
        f"総質量 $M_{{\\mathrm{{tot}}}} = {m_ctrl:.5f}$ kg (最大偏差 $< 10^{{-12}}$ kg)\n"
        f"$\\nu = 0.495,\\ \\tau_d = 0.012$ s, 同一メッシュ・境界条件",
        transform=ax.transAxes, va="top", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax.set_title("C. 第1固有振動数 $f_1$: 直列柔軟層支配 ($f_{1,\\mathrm{L1}} \\leq f_{1,\\mathrm{L0}}$)", fontsize=11, fontweight="bold")
    ax.set_xlabel("層間剛性比 $\\chi_\\mu = \\mu_{\\mathrm{fat}} / \\mu_{\\mathrm{muscle}}$ (対数軸)")
    ax.set_ylabel("第1固有振動数 $f_1$ [Hz]")
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # Panel D: Req 5 Skin Non-Double-Counting Audit
    ax = axes[1, 1]
    short_labels = [
        "Stage1 L1_SetA\n(複合1850 Pa, 膜なし)",
        "純脂肪650 Pa\n(膜なし基準)",
        "L2 純脂肪+皮膚膜\n(非二重計上)",
        "L2_Tied\n(純脂肪+皮膚+筋膜)",
        "L2_Slip\n(滑走界面導入)",
        "L3_PasAniso\n(受動筋線維異方性)",
        "[警告対照: 分類D]\nSetA1850+皮膚二重計上",
    ]
    x_pos = np.arange(len(df_audit))
    w_bar = 0.38
    colors_f1 = ["#64748B" if not dc else "#DC2626" for dc in df_audit["skin_double_counted"]]
    for idx_c in range(len(df_audit)):
        if idx_c in (2, 3, 4, 5):
            colors_f1[idx_c] = "#0284C7"
    ax2 = ax.twinx()
    b1 = ax.bar(x_pos - w_bar / 2, df_audit["f1_hz"], width=w_bar, color=colors_f1, alpha=0.88, label="第1固有振動数 $f_1$ [Hz]")
    b2 = ax2.bar(x_pos + w_bar / 2, df_audit["g0_rel_ratio_uf_us"], width=w_bar, color="#F59E0B", alpha=0.82, label="静的相対変位比 $\\mathcal{R}_{f/s}$ [-]")
    for rect in b1:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.05, f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels, rotation=18, ha="right", fontsize=7.8)
    ax.set_ylabel("第1固有振動数 $f_1$ [Hz]", color="#0369A1")
    ax2.set_ylabel("相対変位比 $\\mathcal{R}_{f/s}$ [-]", color="#B45309")
    ax.set_ylim(0.0, max(df_audit["f1_hz"]) * 1.24)
    ax2.set_ylim(0.0, 0.72)
    ax.set_title("D. 材料モデル監査: 純粋皮下脂肪 (650 Pa) 分離による皮膚剛性二重計上の防止 (§11.2)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.0)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.952])
    out = fig_dir / "stage2_fig1_stiffness_ratio_sensitivity.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_stage2_fig2_g2_g3_factorial(results_dir: Path, fig_dir: Path) -> Path:
    df_sum = pd.read_csv(results_dir / "stage2_g2_g3_conditions_summary.csv")
    df_mech = pd.read_csv(results_dir / "stage2_g3_mechanism_separation.csv")
    with open(results_dir / "stage2_g2_g3_summary.json", "r", encoding="utf-8") as f:
        g23_sum = json.load(f)

    fig, axes = plt.subplots(2, 3, figsize=(18.2, 10.6))
    fig.suptitle(
        "GluteStudy v0.1 Stage 2 — G2 股関節運動・G3 能動筋収縮の要因分離、界面滑走の2定義比較、および機構別アブレーション",
        fontsize=13.5, fontweight="bold", y=0.975,
    )

    df_g2 = df_sum[df_sum["experiment_group"] == "G2_hip_sweep"]
    g2_styles = [
        ("L2_Tied", 0.0, "#64748B", "s", "--", "L2_Tied (接着・受動 $a=0$)"),
        ("L2_Slip", 0.0, "#0284C7", "o", "-", "L2_Slip (滑走・受動等方 $a=0$)"),
        ("L3_PasAniso", 0.0, "#7C3AED", "^", "-.", "L3_PasAniso (滑走・受動線維異方 $a=0$)"),
        ("L3_Full", 0.5, "#DC2626", "D", "-", "L3_Full (滑走・能動収縮 $a=0.50$)"),
    ]

    # Panel A: G2 Central Outward Normal Bulging vs Hip Angle
    ax = axes[0, 0]
    ax.axhline(0.0, color="#111827", lw=1.0, ls=":")
    ax.axvline(0.0, color="#6B7280", lw=1.0, ls=":")
    for vid, act_v, col, mk, ls, lbl in g2_styles:
        sub = df_g2[(df_g2["variant_id"] == vid) & (np.isclose(df_g2["activation"], act_v))].sort_values("q_hip_deg")
        ax.plot(sub["q_hip_deg"], sub["normal_bulge_s_mean_central_mm"], color=col, marker=mk, ls=ls, lw=2.1, ms=6.0, label=lbl)
    ax.set_title("A. G2 股関節角度スイープ: 中央領域 外向き法線隆起量 $\\bar{u}_{s,n}$", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("股関節屈曲・伸展角 $q_{\\mathrm{hip}}$ [deg] ($-$: 伸展 / $+$: 屈曲)")
    ax.set_ylabel("中央領域 平均法線隆起量 $\\bar{u}_{s,n}$ [mm]")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="best", fontsize=7.8)

    # Panel B: Direct Material-Pair Slip vs Apparent Closest-Point Projection Shift
    ax = axes[0, 1]
    for vid, act_v, col, mk, _, lbl_short in [
        ("L2_Tied", 0.0, "#475569", "s", "--", "L2_Tied ($a=0$)"),
        ("L2_Slip", 0.0, "#0284C7", "o", "-", "L2_Slip ($a=0$)"),
        ("L3_Full", 0.5, "#DC2626", "D", "-", "L3_Full ($a=0.5$)"),
    ]:
        sub = df_g2[(df_g2["variant_id"] == vid) & (np.isclose(df_g2["activation"], act_v))].sort_values("q_hip_deg")
        ax.plot(
            sub["q_hip_deg"], sub["u_slip_mat_rms_all_mm"],
            color=col, marker=mk, ls="-", lw=2.2, ms=6.0, label=f"{lbl_short}: 真の物質点対滑走 $u_{{\\mathrm{{slip,mat}}}}$",
        )
        ax.plot(
            sub["q_hip_deg"], sub["u_slip_proj_apparent_rms_all_mm"],
            color=col, marker=mk, ls=":", lw=1.6, ms=4.5, alpha=0.75, label=f"{lbl_short}: 最近接射影見かけ移動 $u_{{\\mathrm{{slip,proj}}}}$",
        )
    ax.set_title("B. 界面滑走の2定義比較: 物質点対接線運動 vs 最近接射影 (§11.4)", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("股関節屈曲・伸展角 $q_{\\mathrm{hip}}$ [deg]")
    ax.set_ylabel("全表面RMS変位 [mm]")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.92)

    # Panel C: G3 Mechanism Separation on Outward Bulging & Active Work (H1)
    ax = axes[0, 2]
    ax.plot(
        df_mech["activation"], df_mech["active_stiffening_only_delta_bulge_central_mm"],
        color="#2563EB", marker="s", ls="--", lw=2.1, ms=6.0, label="活動依存剛性のみ (L3_ActStiffOnly)",
    )
    ax.plot(
        df_mech["activation"], df_mech["active_stress_only_delta_bulge_central_mm"],
        color="#F59E0B", marker="^", ls="-.", lw=2.1, ms=6.5, label="能動収縮応力のみ (L3_ActStressOnly)",
    )
    ax.plot(
        df_mech["activation"], df_mech["full_l3_delta_bulge_central_mm"],
        color="#DC2626", marker="o", ls="-", lw=2.4, ms=6.5, label="能動応力＋活動依存剛性 (L3_Full)",
    )
    ax_w = ax.twinx()
    ax_w.plot(
        df_mech["activation"], df_mech["active_work_l3_full_mj"],
        color="#059669", marker="D", ls=":", lw=2.0, ms=5.5, label="能動収縮仕事 $W_{\\mathrm{act}}$ [mJ] (L3_Full)",
    )
    ax.set_title("C. G3 筋活動機構分離: 能動隆起 $\\Delta\\bar{u}_{s,n}$ と収縮仕事 $W_{\\mathrm{act}}$ (H1検証)", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("大臀筋 筋活動率 $a$ [-]")
    ax.set_ylabel("受動基準からの追加中央法線隆起 $\\Delta\\bar{u}_{s,n}$ [mm]")
    ax_w.set_ylabel("能動機械仕事 $W_{\\mathrm{act}}$ [mJ]", color="#065F46")
    ax.grid(True, alpha=0.28)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_w.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.5, framealpha=0.92)

    # Panel D: H3 Eigenfrequency Shift Mechanism Separation f1(a)
    ax = axes[1, 0]
    ax.axhline(df_mech["f1_pas_aniso_hz"].iloc[0], color="#64748B", lw=1.3, ls=":", label="受動異方性基準 $f_1(a=0)$")
    ax.plot(
        df_mech["activation"], df_mech["f1_act_stress_only_hz"],
        color="#F59E0B", marker="^", ls="-.", lw=2.1, ms=6.0, label="能動応力のみ (幾何学的張力硬化)",
    )
    ax.plot(
        df_mech["activation"], df_mech["f1_act_stiff_only_hz"],
        color="#2563EB", marker="s", ls="--", lw=2.1, ms=6.0, label="活動依存剪断剛性のみ ($\\Delta\\mu_{\\mathrm{act}} a$)",
    )
    ax.plot(
        df_mech["activation"], df_mech["f1_l3_full_hz"],
        color="#DC2626", marker="o", ls="-", lw=2.4, ms=6.5, label="L3_Full 全結合 ($q_{\\mathrm{hip}}=0^\\circ$)",
    )
    df_g3_q20 = df_sum[(df_sum["experiment_group"] == "G3_activation_sweep") & (df_sum["variant_id"] == "L3_Full") & (df_sum["q_hip_deg"] == 20.0)].sort_values("activation")
    ax.plot(
        df_g3_q20["activation"], df_g3_q20["f1_hz"],
        color="#9333EA", marker="P", ls="-", lw=2.0, ms=6.0, label="L3_Full 股関節屈曲位 ($q_{\\mathrm{hip}}=+20^\\circ$)",
    )
    ax.set_title("D. G3 固有振動数 $f_1(a)$ シフトの機構分離 (H3検証)", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("大臀筋 筋活動率 $a$ [-]")
    ax.set_ylabel("第1固有振動数 $f_1$ [Hz]")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel E: 2x2 Factorial Conditions (C00, C10, C01, C11) Comparison
    ax = axes[1, 1]
    fac_flex = g23_sum["factorial_2x2_effects"]["flexion_30deg_a0p75"]
    fac_ext = g23_sum["factorial_2x2_effects"]["extension_15deg_a0p75"]
    cond_keys = ["C00", "C10", "C01", "C11"]
    cond_ja = [
        "C00\n(運動なし\n活動なし)",
        "C10\n(股関節運動\n活動なし)",
        "C01\n(運動なし\n筋活動0.75)",
        "C11\n(股関節運動\n筋活動0.75)",
    ]
    xp = np.arange(4)
    wb = 0.36
    vals_fl = [fac_flex["normal_bulge_s_mean_central_mm"][k] for k in cond_keys]
    vals_ex = [fac_ext["normal_bulge_s_mean_central_mm"][k] for k in cond_keys]
    ax.axhline(0.0, color="#111827", lw=1.0)
    b_fl = ax.bar(xp - wb / 2, vals_fl, width=wb, color="#2563EB", alpha=0.86, label="屈曲系列 ($q_{\\mathrm{hip}}=+30^\\circ,\\ a=0.75$)")
    b_ex = ax.bar(xp + wb / 2, vals_ex, width=wb, color="#EA580C", alpha=0.86, label="伸展系列 ($q_{\\mathrm{hip}}=-15^\\circ,\\ a=0.75$)")
    for bset in (b_fl, b_ex):
        for r in bset:
            hv = r.get_height()
            va = "bottom" if hv >= 0 else "top"
            off = 0.12 if hv >= 0 else -0.15
            ax.text(r.get_x() + r.get_width() / 2, hv + off, f"{hv:+.2f}", ha="center", va=va, fontsize=7.6)
    ax.set_xticks(xp)
    ax.set_xticklabels(cond_ja, fontsize=8.3)
    ax.set_ylabel("中央領域 平均法線隆起量 $\\bar{u}_{s,n}$ [mm]")
    ax.set_title("E. G2×G3 4条件要因比較 (C00, C10, C01, C11): 中央法線隆起", fontsize=10.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel F: 2x2 Main Effects vs Interaction (C11 - C10 - C01 + C00) on Skeletal Reaction & Surface Motion
    ax = axes[1, 2]
    eff_metrics = [
        ("u_s_rms_all_mm", "表面変位\n$u_{s,\\mathrm{RMS}}$ [mm]"),
        ("u_m_rms_all_mm", "筋支持面変位\n$u_{m,\\mathrm{RMS}}$ [mm]"),
        ("u_f_rms_all_mm", "脂肪相対変位\n$u_{f,\\mathrm{RMS}}$ [mm]"),
        ("u_slip_mat_rms_all_mm", "真の界面滑走\n$u_{\\mathrm{slip,mat}}$ [mm]"),
        ("f_femur_norm_n", "大腿骨伝達反力\n$|\\mathbf{F}_{\\mathrm{fem}}|$ [N]"),
    ]
    xm = np.arange(len(eff_metrics))
    wm = 0.26
    me_hip = [fac_flex[m]["main_effect_hip"] for m, _ in eff_metrics]
    me_act = [fac_flex[m]["main_effect_activation"] for m, _ in eff_metrics]
    inter_v = [fac_flex[m]["interaction_C11_minus_C10_minus_C01_plus_C00"] for m, _ in eff_metrics]
    ax.axhline(0.0, color="#111827", lw=1.0)
    ax.bar(xm - wm, me_hip, width=wm, color="#0284C7", label="股関節主効果 (C10 $-$ C00)")
    ax.bar(xm, me_act, width=wm, color="#DC2626", label="筋活動主効果 (C01 $-$ C00)")
    ax.bar(xm + wm, inter_v, width=wm, color="#7C3AED", label="交互作用 (C11$-$C10$-$C01$+$C00)")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in eff_metrics], fontsize=7.9)
    ax.set_ylabel("変化量 [mm または N]")
    ax.set_title(
        f"F. 屈曲 $+30^\\circ \\times a=0.75$ 主効果と交互作用 (3D皮膚交互作用RMS = {fac_flex['skin_vector_interaction_rms_mm']:.2f} mm)",
        fontsize=10.4, fontweight="bold",
    )
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.952])
    out = fig_dir / "stage2_fig2_g2_g3_factorial_and_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_stage2_fig3_regional_3axis_decomposition(results_dir: Path, fig_dir: Path) -> Path:
    df_reg = pd.read_csv(results_dir / "stage2_g2_g3_regional_3axis_decomposition.csv")
    cache = np.load(results_dir / "_stage2_fields_cache.npz")
    cfg = load_config(results_dir.parent / "config.yaml")
    gp = GlutealGeometryParams.from_config(cfg)
    mesh = generate_split_interface_gluteal_mesh(
        gp, **cfg["meshes"][cfg["meshes"]["default_experiment_level"]],
        capsule_transition_dv=float(cfg["stage2"]["g2_g3_experiments"]["capsule_transition_dv"]),
    )

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.6))
    fig.suptitle(
        "GluteStudy v0.1 Stage 2 — 5領域×3方向＋局所法線 表面運動分解：二乗平均・交差項 $2\\langle\\mathbf{u}_m\\cdot\\mathbf{u}_f\\rangle$・局所隆起マップ",
        fontsize=13.5, fontweight="bold", y=0.975,
    )

    df_fac = df_reg[df_reg["experiment_group"] == "G2_G3_factorial_2x2"]
    regs = list(REGION_NAMES)
    reg_ja = [REGION_LABELS_JA[r] for r in regs]

    # Panel A: Mean-Square Variance + Cross-Term Decomposition across 5 regions for C01 (isometric active) & C11 (flexed active)
    ax = axes[0, 0]
    x_r = np.arange(len(regs))
    wb = 0.36
    for offset, cid, tag_lbl in [(-wb / 2, "C01_q0_a0p75", "C01 ($q=0^\\circ, a=0.75$)"), (wb / 2, "C11_flex30_a0p75", "C11 ($q=+30^\\circ, a=0.75$)")]:
        sub = df_fac[(df_fac["condition_id"] == cid) & (df_fac["direction"] == "3D_total")].set_index("region").loc[regs]
        ms_m = sub["ms_u_m_mm2"].to_numpy()
        ms_f = sub["ms_u_f_mm2"].to_numpy()
        cr = sub["cross_2um_uf_mm2"].to_numpy()
        ms_tot = sub["ms_u_s_mm2"].to_numpy()

        ax.bar(x_r + offset, ms_m, width=wb * 0.9, color="#DC2626", alpha=0.88 if offset < 0 else 0.62,
               label="筋支持面 $\\langle u_m^2\\rangle$" if offset < 0 else None)
        ax.bar(x_r + offset, ms_f, bottom=ms_m, width=wb * 0.9, color="#F59E0B", alpha=0.88 if offset < 0 else 0.62,
               label="脂肪相対 $\\langle u_f^2\\rangle$" if offset < 0 else None)
        # Cross-term can be positive or negative; plot total <u_s^2> marker and cross-term bar from ms_m+ms_f
        ax.bar(x_r + offset, cr, bottom=ms_m + ms_f, width=wb * 0.9, color="#7C3AED", alpha=0.82 if offset < 0 else 0.55,
               label="交差項 $2\\langle\\mathbf{u}_m\\cdot\\mathbf{u}_f\\rangle$" if offset < 0 else None)
        ax.scatter(x_r + offset, ms_tot, color="#0F172A", marker="D" if offset < 0 else "o", s=34, zorder=5,
                   label=f"全表面 $\\langle u_s^2\\rangle$ [{tag_lbl}]")
    ax.set_xticks(x_r)
    ax.set_xticklabels(reg_ja, fontsize=8.8)
    ax.set_ylim(-45.0, 1190.0)
    ax.set_ylabel("二乗平均変位成分 [$\\mathrm{mm}^2$]")
    ax.set_title("A. 5領域別 二乗平均分解 $\\langle u_s^2\\rangle = \\langle u_m^2\\rangle + \\langle u_f^2\\rangle + 2\\langle\\mathbf{u}_m\\cdot\\mathbf{u}_f\\rangle$", fontsize=10.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper left", fontsize=7.6, ncol=2)

    # Panel B: 5-Region x 3-Axis (X, Y, Z) RMS Breakdown in C11 (q=+30, a=0.75)
    ax = axes[0, 1]
    sub_c11 = df_fac[df_fac["condition_id"] == "C11_flex30_a0p75"]
    w3 = 0.25
    ax_cols = {"X": ("#2563EB", "前後 $X$"), "Y": ("#10B981", "内外側 $Y$"), "Z": ("#EF4444", "上下 $Z$")}
    for idx_d, (d_code, (col_d, lbl_d)) in enumerate(ax_cols.items()):
        sd = sub_c11[sub_c11["direction"] == d_code].set_index("region").loc[regs]
        pos = x_r + (idx_d - 1) * w3
        ax.bar(pos, sd["u_m_rms_mm"], width=w3 * 0.88, color=col_d, alpha=0.88, label=f"{lbl_d}: 筋支持面 $u_m$")
        ax.bar(pos, sd["u_f_rms_mm"], bottom=sd["u_m_rms_mm"], width=w3 * 0.88, color=col_d, alpha=0.36, hatch="//", label=f"{lbl_d}: 脂肪相対 $u_f$")
        ax.scatter(pos, sd["u_slip_mat_rms_mm"], color="#111827", marker="x", s=30, zorder=5, label="真の界面滑走 $u_{\\mathrm{slip,mat}}$" if idx_d == 0 else None)
    ax.set_xticks(x_r)
    ax.set_xticklabels(reg_ja, fontsize=8.8)
    ax.set_ylim(0.0, 34.5)
    ax.set_ylabel("方向別RMS変位 [mm]")
    ax.set_title("B. 5領域×3方向 ($X, Y, Z$) 成分別RMS変位 (C11: 屈曲$+30^\\circ$, $a=0.75$)", fontsize=10.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper left", fontsize=7.2, ncol=2)

    # Panel C: 5-Region Local Outward Surface Normal Bulging across C00, C01(a=1), C10(flex30), C11(flex30,a=0.75)
    ax = axes[1, 0]
    c_specs = [
        ("C00_q0_a0", "#64748B", "C00: 1G静止受動 ($q=0^\\circ, a=0$)"),
        ("C01_q0_a1p00", "#DC2626", "C01: 等尺最大収縮 ($q=0^\\circ, a=1.0$)"),
        ("C10_flex30_a0", "#0284C7", "C10: 受動屈曲 ($q=+30^\\circ, a=0$)"),
        ("C11_flex30_a0p75", "#7C3AED", "C11: 能動屈曲 ($q=+30^\\circ, a=0.75$)"),
    ]
    wc = 0.20
    ax.axhline(0.0, color="#111827", lw=1.0)
    for idx_c, (cid, col_c, lbl_c) in enumerate(c_specs):
        sc = df_fac[(df_fac["condition_id"] == cid) & (df_fac["direction"] == "3D_total")].set_index("region").loc[regs]
        ax.bar(x_r + (idx_c - 1.5) * wc, sc["normal_bulge_s_mean_mm"], width=wc * 0.92, color=col_c, alpha=0.88, label=lbl_c)
    ax.set_xticks(x_r)
    ax.set_xticklabels(reg_ja, fontsize=8.8)
    ax.set_ylabel("局所外向き表面法線隆起量 $\\bar{u}_{s,n}$ [mm]")
    ax.set_title("C. 5領域別 局所表面法線方向の隆起量 ($+$: 外向き隆起 / $-$: 陥凹・下垂)", fontsize=10.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="best", fontsize=7.8)

    # Panel D: Spatial Map of Pure Active Bulging (C01 a=1.0 minus C00 a=0.0) on Posterior Y-Z Skin Surface
    ax = axes[1, 1]
    x_c00 = cache["x_c00"]
    x_c01 = cache["x_c01_100"]
    s_ids = mesh.skin_node_ids
    du_act = x_c01[s_ids] - x_c00[s_ids]
    bulge_act_mm = np.einsum("ij,ij->i", du_act, mesh.skin_normal_ref) * 1e3
    pts_yz = x_c00[s_ids][:, [1, 2]] * 1e3

    sc_plot = ax.tricontourf(
        pts_yz[:, 0], pts_yz[:, 1], mesh.skin_tris_local if hasattr(mesh, "skin_tris_local") else _map_global_tris_to_local(mesh.skin_tris, s_ids),
        bulge_act_mm, levels=16, cmap="RdBu_r",
    )
    cb = fig.colorbar(sc_plot, ax=ax, pad=0.02)
    cb.set_label("純能動法線隆起量 $\\Delta u_{s,n}(a:0\\rightarrow 1)$ [mm]")
    # Overlay subsampled tangential displacement vectors in Y-Z plane without clipping
    q_sub = np.arange(0, pts_yz.shape[0], 2)
    ax.quiver(
        pts_yz[q_sub, 0], pts_yz[q_sub, 1], du_act[q_sub, 1] * 1e3, du_act[q_sub, 2] * 1e3,
        color="#0F172A", alpha=0.72, scale=155.0, width=0.0032,
    )
    ax.set_xlim(float(pts_yz[:, 0].min()) - 14.0, float(pts_yz[:, 0].max()) + 14.0)
    ax.set_ylim(float(pts_yz[:, 1].min()) - 12.0, float(pts_yz[:, 1].max()) + 22.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("内外側座標 $Y$ [mm] ($-Y$: 外側 / $+Y$: 仙骨内側)")
    ax.set_ylabel("上下座標 $Z$ [mm] ($+Z$: 頭側)")
    ax.set_title("D. 背面図 ($Y$–$Z$): 等尺最大収縮 ($a: 0\\rightarrow 1.0$) による純能動隆起分布 (H1)", fontsize=10.8, fontweight="bold")
    ax.grid(True, alpha=0.22)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.952])
    out = fig_dir / "stage2_fig3_regional_3axis_variance_decomposition.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _map_global_tris_to_local(global_tris: np.ndarray, surf_node_ids: np.ndarray) -> np.ndarray:
    lut = {int(gid): lid for lid, gid in enumerate(surf_node_ids)}
    out = np.empty_like(global_tris)
    for r in range(global_tris.shape[0]):
        for c in range(3):
            out[r, c] = lut[int(global_tris[r, c])]
    return out


def plot_stage2_fig4_g4_2d_maps(results_dir: Path, fig_dir: Path) -> Path:
    df_grid = pd.read_csv(results_dir / "stage2_g4_2d_map_grid.csv")
    df_ridge = pd.read_csv(results_dir / "stage2_g4_resonance_ridge_by_activation.csv")
    df_nl_hum = pd.read_csv(results_dir / "stage2_g4_human_locomotion_nonlinear_td.csv")
    df_nl_p1 = pd.read_csv(results_dir / "stage2_g4_p1_b0_artifact_nonlinear_td.csv")

    df_siz = df_grid[(df_grid["variant_id"] == "L3_Full") & (df_grid["excitation_dof"] == "SI_Z") & (df_grid["freq_hz"] <= 10.0)]
    ridge_siz = df_ridge[df_ridge["excitation_dof"] == "SI_Z"].sort_values("activation")

    acts = np.sort(df_siz["activation"].unique())
    freqs = np.sort(df_siz["freq_hz"].unique())
    FF, AA = np.meshgrid(freqs, acts)

    def _piv(col_name: str) -> np.ndarray:
        p = df_siz.pivot(index="activation", columns="freq_hz", values=col_name)
        return p.loc[acts, freqs].to_numpy()

    fig, axes = plt.subplots(2, 4, figsize=(20.5, 10.6))
    fig.suptitle(
        "GluteStudy v0.1 Stage 2 — G4 骨盤周期加振：（筋活動率 $a \\times$ 周波数 $f$）二次元応答マップ（2–7 Hz重点）と人間移動 vs P1素体条件の分離",
        fontsize=13.5, fontweight="bold", y=0.975,
    )

    map_specs = [
        (axes[0, 0], "u_s_rms_mm", "viridis", "A. 表面相対変位振幅 $u_{s,\\mathrm{RMS}}$ [mm]", "mm / ($\\mathrm{m/s^2}$)"),
        (axes[0, 1], "u_f_rms_mm", "magma", "B. 脂肪層相対変位振幅 $u_{f,\\mathrm{RMS}}$ [mm]", "mm / ($\\mathrm{m/s^2}$)"),
        (axes[0, 2], "phase_lag_s_deg", "twilight_shifted", "C. 骨盤に対する表面位相遅れ $\\Delta\\phi_{s/p}$ [deg]", "位相遅れ [deg]"),
        (axes[0, 3], "dyn_eff_mass_or_inertia", "plasma", "D. 上下動的有効質量 $|M_{\\mathrm{dyn},z}(f,a)|$ [kg]", "有効質量 [kg]"),
        (axes[1, 0], "f_react_total_amp_n", "inferno", "E. 骨格伝達反力振幅 $|\\mathbf{F}_{\\mathrm{bone}}|$ [N]", "N / ($\\mathrm{m/s^2}$)"),
        (axes[1, 1], "e_diss_per_cycle_mj", "YlOrRd", "F. 1周期粘弾性散逸エネルギー $E_{\\mathrm{diss}}$ [mJ]", "mJ / ($\\mathrm{m/s^2}$)$^2$"),
    ]

    for ax, col_n, cmap_n, title_s, cb_lbl in map_specs:
        ZZ = _piv(col_n)
        cf = ax.contourf(FF, AA, ZZ, levels=18, cmap=cmap_n)
        cb = fig.colorbar(cf, ax=ax, pad=0.02)
        cb.set_label(cb_lbl, fontsize=8.0)
        # Highlight 2-7 Hz focus band boundaries & resonance ridge f_res(a)
        ax.axvline(2.0, color="white", lw=1.1, ls="--", alpha=0.85)
        ax.axvline(7.0, color="white", lw=1.1, ls="--", alpha=0.85)
        ax.plot(
            ridge_siz["f_res_disp_hz"], ridge_siz["activation"],
            color="#38BDF8" if cmap_n in ("magma", "inferno", "YlOrRd") else "#FACC15",
            marker="o", lw=2.2, ms=5.5, label="共振軌跡 $f_{\\mathrm{res}}(a)$",
        )
        if col_n == "phase_lag_s_deg":
            ax.contour(FF, AA, ZZ, levels=[90.0], colors=["#22C55E"], linewidths=1.8, linestyles="-.")
        ax.set_xlim(0.5, 10.0)
        ax.set_title(title_s, fontsize=10.3, fontweight="bold")
        ax.set_xlabel("加振周波数 $f$ [Hz] (破線内: 2–7 Hz重点帯域)")
        ax.set_ylabel("筋活動率 $a$ [-]")
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.85)

    # Panel G: Directional Dynamic Effective Mass |M_dyn(f, a)| across AP_X, ML_Y, SI_Z (H5)
    ax = axes[1, 2]
    df_l3_all = df_grid[df_grid["variant_id"] == "L3_Full"]
    dir_styles = [
        ("SI_Z", 0.0, "#DC2626", "-", "上下 SI_Z ($a=0.0$)"),
        ("SI_Z", 0.75, "#DC2626", "--", "上下 SI_Z ($a=0.75$)"),
        ("AP_X", 0.0, "#2563EB", "-", "前後 AP_X ($a=0.0$)"),
        ("AP_X", 0.75, "#2563EB", "--", "前後 AP_X ($a=0.75$)"),
        ("ML_Y", 0.0, "#059669", "-", "左右 ML_Y ($a=0.0$)"),
        ("ML_Y", 0.75, "#059669", "--", "左右 ML_Y ($a=0.75$)"),
    ]
    ax.axhline(0.50, color="#6B7280", lw=1.1, ls=":", label="P1人工比較基準 (0.50 kg)")
    for d_n, av, col, ls, lbl in dir_styles:
        sub = df_l3_all[(df_l3_all["excitation_dof"] == d_n) & (np.isclose(df_l3_all["activation"], av))].sort_values("freq_hz")
        ax.plot(sub["freq_hz"], sub["dyn_eff_mass_or_inertia"], color=col, ls=ls, lw=1.9, label=lbl)
    ax.axvspan(2.0, 7.0, color="#FEF3C7", alpha=0.35, label="人間移動重点帯域 (2–7 Hz)")
    ax.axvline(11.2305, color="#9333EA", lw=1.2, ls="-.")
    ax.axvline(21.9727, color="#9333EA", lw=1.2, ls=":")
    ax.set_xlim(0.5, 25.0)
    ax.set_title("G. 方向・周波数・活動依存の動的有効質量 $|M_{\\mathrm{dyn}}|$ (H5検証)", fontsize=10.3, fontweight="bold")
    ax.set_xlabel("加振周波数 $f$ [Hz] (紫線: P1 B0 11.23/21.97 Hz)")
    ax.set_ylabel("動的有効質量 $|M_{\\mathrm{dyn}}|$ [kg]")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.92)

    # Panel H: Strict Separation of Human Locomotion (2-4.5 Hz) vs P1 Spherical-Foot Artifact (11.23, 21.97 Hz)
    ax = axes[1, 3]
    df_comb_nl = pd.concat([
        df_nl_hum[df_nl_hum["amplitude_regime"] == "large_nonlinear_6p0mps2"],
        df_nl_p1,
    ], ignore_index=True)
    x_c = np.arange(len(df_comb_nl))
    bar_cols = ["#0284C7" if r == "human_locomotion" else "#9333EA" for r in df_comb_nl["excitation_regime"]]
    bars = ax.bar(x_c - 0.18, df_comb_nl["steady_u_s_rms_mm"], width=0.35, color=bar_cols, alpha=0.88, label="表面変位 $u_{s,\\mathrm{RMS}}$ [mm]")
    ax.bar(x_c + 0.18, df_comb_nl["steady_u_f_rms_mm"], width=0.35, color="#F59E0B", alpha=0.88, label="脂肪相対 $u_{f,\\mathrm{RMS}}$ [mm]")
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.08, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=7.2)
    # Partition line between Human Locomotion and P1 B0 Artifact
    n_hum_nl = int(np.sum(df_comb_nl["excitation_regime"] == "human_locomotion"))
    ax.axvline(n_hum_nl - 0.5, color="#DC2626", lw=1.8, ls="--")
    lbls_h = [
        f"{'人間' if row['excitation_regime']=='human_locomotion' else 'P1素体B0'}\n{row['freq_hz']:.2f} Hz\n(a={row['activation']:.2f})"
        for _, row in df_comb_nl.iterrows()
    ]
    ax.set_xticks(x_c)
    ax.set_xticklabels(lbls_h, fontsize=7.2, rotation=15)
    ax.set_ylabel("定常非線形応答 RMS [mm] ($A_z = 6.0\\ \\mathrm{m/s^2}$)")
    ax.set_title("H. 人間移動帯域 vs P1球形足素体由来高調波の厳格分離 (時間領域非線形)", fontsize=10.2, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper right", fontsize=7.6)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.952])
    out = fig_dir / "stage2_fig4_g4_2d_maps_and_p1_separation.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _worker_g4_video_segment(args: tuple) -> list[tuple[float, np.ndarray]]:
    act_g4, x_eq_g4, n_frames_seg, fps, freq_g4, acc_amp_g4, cap_dv, cfg = args
    gp = GlutealGeometryParams.from_config(cfg)
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]
    mesh = generate_split_interface_gluteal_mesh(gp, **mesh_spec, capsule_transition_dv=cap_dv)
    slv = Stage2FEM3DSolver(mesh, Stage2ConstitutiveSpec.from_config(cfg, "L3_Full"))
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    dur_seg = float(n_frames_seg) / float(fps)
    stride = 32  # dt_sim = 1 / 512 s = 1.953 ms (matches validated G4 nonlinear dt <= 2 ms)
    dt_sim = 1.0 / float(fps * stride)
    t_ramp = 1.0 / float(freq_g4)
    omega_g4 = 2.0 * np.pi * freq_g4

    def _acc_p(t: float) -> np.ndarray:
        env = 0.5 * (1.0 - np.cos(np.pi * t / t_ramp)) if t < t_ramp else 1.0
        return np.array([0.0, 0.0, -env * acc_amp_g4 * np.sin(omega_g4 * t)], dtype=float)

    dyn = slv.simulate_dynamic_excitation(
        x_eq_g4, g_vec, activation=act_g4, pelvis_acc_fn=_acc_p,
        duration_s=dur_seg, dt_s=dt_sim, tol_force_n=2e-6, record_frames_stride=stride,
    )
    return dyn["frames"][:n_frames_seg]


def _worker_static_video_knot(args: tuple) -> tuple[str, np.ndarray]:
    key, q_deg, act_val, x_start, q_start, a_start, cap_dv, cfg = args
    gp = GlutealGeometryParams.from_config(cfg)
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]
    mesh = generate_split_interface_gluteal_mesh(gp, **mesh_spec, capsule_transition_dv=cap_dv)
    slv = Stage2FEM3DSolver(mesh, Stage2ConstitutiveSpec.from_config(cfg, "L3_Full"))
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)
    x_eq = slv.solve_equilibrium_continuation(
        g_vec, q_deg, act_val, n_steps=1,
        x_start=x_start, q_hip_start_deg=q_start, activation_start=a_start, compute_projection=False,
    ).x_eq
    return key, x_eq


def _build_synchronized_fem_trajectory(cfg: dict, results_dir: Path, fps: int = 16) -> tuple[SplitInterfaceGlutealMesh3D, list[dict]]:
    """Compute genuine 3D L3_Full FEM states across G2 -> G3 -> G4 in parallel across 4 CPU workers."""
    from concurrent.futures import ProcessPoolExecutor
    t_b = time.perf_counter()
    gp = GlutealGeometryParams.from_config(cfg)
    mesh_spec = cfg["meshes"][cfg["meshes"]["default_experiment_level"]]
    cap_dv = float(cfg["stage2"]["g2_g3_experiments"]["capsule_transition_dv"])
    mesh = generate_split_interface_gluteal_mesh(gp, **mesh_spec, capsule_transition_dv=cap_dv)
    spec = Stage2ConstitutiveSpec.from_config(cfg, "L3_Full")
    slv = Stage2FEM3DSolver(mesh, spec)
    g_vec = np.array(cfg["study"]["coordinate_frame"]["gravity_mps2"], dtype=float)

    cache_path = results_dir / "_stage2_fields_cache.npz"
    if cache_path.exists():
        c_npz = np.load(cache_path)
        x_1g_ref = c_npz["x_c00"].copy()
        x_ext15 = c_npz["x_c10_ext15"].copy()
        x_flex30 = c_npz["x_c10_flex30"].copy()
        x_a075 = c_npz["x_c01_75"].copy()
        x_a100 = c_npz["x_c01_100"].copy()
    else:
        x_1g_ref = slv.solve_equilibrium_continuation(g_vec, 0.0, 0.0, compute_projection=False).x_eq
        x_ext15 = slv.solve_equilibrium_continuation(g_vec, -15.0, 0.0, n_steps=2, x_start=x_1g_ref, compute_projection=False).x_eq
        x_flex30 = slv.solve_equilibrium_continuation(g_vec, 30.0, 0.0, n_steps=3, x_start=x_1g_ref, compute_projection=False).x_eq
        x_a075 = slv.solve_equilibrium_continuation(g_vec, 0.0, 0.75, n_steps=3, x_start=x_1g_ref, compute_projection=False).x_eq
        x_a100 = slv.solve_equilibrium_continuation(g_vec, 0.0, 1.00, n_steps=1, x_start=x_a075, activation_start=0.75, compute_projection=False).x_eq

    knot_tasks = [
        ("ext7p5", -7.5, 0.0, x_1g_ref, 0.0, 0.0, cap_dv, cfg),
        ("flex10", 10.0, 0.0, x_1g_ref, 0.0, 0.0, cap_dv, cfg),
        ("flex20", 20.0, 0.0, x_flex30, 30.0, 0.0, cap_dv, cfg),
        ("a025", 0.0, 0.25, x_1g_ref, 0.0, 0.0, cap_dv, cfg),
        ("a050", 0.0, 0.50, x_a075, 0.0, 0.75, cap_dv, cfg),
    ]
    freq_g4 = 3.2
    omega_g4 = 2.0 * np.pi * freq_g4
    acc_amp_g4 = 6.0
    z_pel_amp_m = acc_amp_g4 / (omega_g4 ** 2)
    n_g4_seg = 26  # 2 segments x 26 frames = 52 frames (3.25 s -> 10.4 cycles at 3.2 Hz)

    with ProcessPoolExecutor(max_workers=4) as pool:
        fut_knots = [pool.submit(_worker_static_video_knot, kt) for kt in knot_tasks]
        fut_g4_0 = pool.submit(_worker_g4_video_segment, (0.0, x_1g_ref, n_g4_seg, fps, freq_g4, acc_amp_g4, cap_dv, cfg))
        fut_g4_75 = pool.submit(_worker_g4_video_segment, (0.75, x_a075, n_g4_seg, fps, freq_g4, acc_amp_g4, cap_dv, cfg))
        k_res = dict(f.result() for f in fut_knots)
        dyn_frames_0 = fut_g4_0.result()
        dyn_frames_75 = fut_g4_75.result()

    print(f"  [Video FEM trajectory] Solved all static knots & 2 dynamic G4 segments in {time.perf_counter()-t_b:.1f}s", flush=True)

    frames_meta: list[dict] = []

    # --- Phase I (36 frames = 2.25 s): G2 Passive Hip Extension & Flexion (0 -> -15 -> +30 -> 0 deg, a=0) ---
    q_knots = [0.0, -7.5, -15.0, -7.5, 0.0, 10.0, 20.0, 30.0, 20.0, 10.0, 0.0]
    q_map = {
        0.0: x_1g_ref, -7.5: k_res["ext7p5"], -15.0: x_ext15,
        10.0: k_res["flex10"], 20.0: k_res["flex20"], 30.0: x_flex30,
    }
    knot_states = [q_map[q] for q in q_knots]

    n_ph1 = 36
    s_param = np.linspace(0.0, len(q_knots) - 1, n_ph1, endpoint=False)
    for idx_f, sp_val in enumerate(s_param):
        k0 = min(int(np.floor(sp_val)), len(q_knots) - 2)
        alpha = sp_val - k0
        w = 0.5 * (1.0 - np.cos(np.pi * alpha))
        x_interp = (1.0 - w) * knot_states[k0] + w * knot_states[k0 + 1]
        q_interp = (1.0 - w) * q_knots[k0] + w * q_knots[k0 + 1]
        frames_meta.append({
            "phase_title": f"Phase 1/3 [G2 受動股関節運動]: $q_{{\\mathrm{{hip}}}} = {q_interp:+.1f}^\\circ$ ($a = 0.00$)",
            "t_video_s": idx_f / float(fps),
            "q_hip_deg": q_interp,
            "activation": 0.0,
            "pelvis_world_shift_m": np.zeros(3),
            "x_pelvis_frame": x_interp,
            "x_ref_1g": x_1g_ref,
        })

    # --- Phase II (32 frames = 2.00 s): G3 Isometric Active Gluteal Contraction (a: 0 -> 1.0 -> 0.0) ---
    a_states = {0.0: x_1g_ref, 0.25: k_res["a025"], 0.50: k_res["a050"], 0.75: x_a075, 1.00: x_a100}
    a_seq_knots = [0.0, 0.25, 0.50, 0.75, 1.00, 1.00, 0.75, 0.50, 0.25, 0.0]
    n_ph2 = 32
    s_param2 = np.linspace(0.0, len(a_seq_knots) - 1, n_ph2, endpoint=False)
    for idx_f, sp_val in enumerate(s_param2):
        k0 = min(int(np.floor(sp_val)), len(a_seq_knots) - 2)
        w = 0.5 * (1.0 - np.cos(np.pi * (sp_val - k0)))
        a0_k, a1_k = a_seq_knots[k0], a_seq_knots[k0 + 1]
        x_interp = (1.0 - w) * a_states[a0_k] + w * a_states[a1_k]
        a_interp = (1.0 - w) * a0_k + w * a1_k
        frames_meta.append({
            "phase_title": f"Phase 2/3 [G3 等尺性能動筋収縮]: 筋線維短縮と法線方向隆起 ($a = {a_interp:.2f}$)",
            "t_video_s": (n_ph1 + idx_f) / float(fps),
            "q_hip_deg": 0.0,
            "activation": a_interp,
            "pelvis_world_shift_m": np.zeros(3),
            "x_pelvis_frame": x_interp,
            "x_ref_1g": x_1g_ref,
        })

    # --- Phase III (52 frames = 3.25 s): G4 Periodic Pelvic Vertical Excitation (3.2 Hz, 6.0 m/s^2) ---
    t_ramp = 1.0 / float(freq_g4)
    for sub_idx, (act_g4, seg_frames, lbl_g4) in enumerate([
        (0.0, dyn_frames_0, "弛緩受動振動 $a = 0.00$"),
        (0.75, dyn_frames_75, "能動剛性化振動 $a = 0.75$"),
    ]):
        for f_i, (t_loc, x_frame) in enumerate(seg_frames):
            env = 0.5 * (1.0 - np.cos(np.pi * t_loc / t_ramp)) if t_loc < t_ramp else 1.0
            zp = env * z_pel_amp_m * np.sin(omega_g4 * t_loc)
            frames_meta.append({
                "phase_title": f"Phase 3/3 [G4 骨盤上下周期加振 $3.2$ Hz, $6.0\\ \\mathrm{{m/s^2}}$]: {lbl_g4}",
                "t_video_s": (n_ph1 + n_ph2 + n_g4_seg * sub_idx + f_i) / float(fps),
                "q_hip_deg": 0.0,
                "activation": act_g4,
                "pelvis_world_shift_m": np.array([0.0, 0.0, zp]),
                "x_pelvis_frame": x_frame,
                "x_ref_1g": x_1g_ref,
            })

    return mesh, frames_meta


def _extract_boundary_quads(mesh: SplitInterfaceGlutealMesh3D) -> dict:
    """Precompute surface/boundary quads for fast depth-sorted orthographic 4-view rendering."""
    mg = mesh.muscle_grid_node_ids  # (nu1, nv1, nwm1)
    fg = mesh.fat_grid_node_ids     # (nu1, nv1, nwf1)
    nu = mg.shape[0] - 1
    nv = mg.shape[1] - 1
    nwm = mg.shape[2] - 1
    nwf = fg.shape[2] - 1

    def _grid_quads_2d(nid_2d: np.ndarray) -> np.ndarray:
        quads = []
        for i in range(nid_2d.shape[0] - 1):
            for j in range(nid_2d.shape[1] - 1):
                quads.append([nid_2d[i, j], nid_2d[i + 1, j], nid_2d[i + 1, j + 1], nid_2d[i, j + 1]])
        return np.array(quads, dtype=np.int32)

    support_quads = _grid_quads_2d(mg[:, :, 0])
    fascia_quads = _grid_quads_2d(mg[:, :, nwm])
    skin_quads = _grid_quads_2d(fg[:, :, nwf])

    muscle_side_quads = np.vstack([
        _grid_quads_2d(mg[0, :, :]),
        _grid_quads_2d(mg[nu, :, :]),
        _grid_quads_2d(mg[:, 0, :]),
        _grid_quads_2d(mg[:, nv, :]),
    ])
    fat_side_quads = np.vstack([
        _grid_quads_2d(fg[0, :, :]),
        _grid_quads_2d(fg[nu, :, :]),
        _grid_quads_2d(fg[:, 0, :]),
        _grid_quads_2d(fg[:, nv, :]),
    ])

    imid = nu // 2
    cs_muscle_quads = _grid_quads_2d(mg[imid, :, :])
    cs_fat_quads = _grid_quads_2d(fg[imid, :, :])

    return {
        "support_quads": support_quads,
        "fascia_quads": fascia_quads,
        "skin_quads": skin_quads,
        "muscle_side_quads": muscle_side_quads,
        "fat_side_quads": fat_side_quads,
        "cs_muscle_quads": cs_muscle_quads,
        "cs_fat_quads": cs_fat_quads,
        "imid": imid,
    }


def _draw_depth_sorted_quads(
    ax,
    coords_mm: np.ndarray,
    quad_groups: list[tuple[np.ndarray, str, str, float, float]],
    proj_axes: tuple[int, int],
    depth_axis: int,
    depth_sign: float,
) -> None:
    """Render 3D quads in exact back-to-front depth order onto 2D orthographic axes."""
    polys_2d = []
    face_cols = []
    edge_cols = []
    lws = []
    depths = []

    ax_h, ax_v = proj_axes
    for quads, fcol, ecol, alpha, lw in quad_groups:
        pts3 = coords_mm[quads]
        d_mean = depth_sign * np.mean(pts3[:, :, depth_axis], axis=1)
        rgba = matplotlib.colors.to_rgba(fcol, alpha=alpha)
        ergba = matplotlib.colors.to_rgba(ecol, alpha=min(1.0, alpha + 0.25))
        for q_i in range(pts3.shape[0]):
            polys_2d.append(pts3[q_i][:, [ax_h, ax_v]])
            face_cols.append(rgba)
            edge_cols.append(ergba)
            lws.append(lw)
            depths.append(d_mean[q_i])

    order = np.argsort(depths)
    pc = PolyCollection(
        [polys_2d[i] for i in order],
        facecolors=[face_cols[i] for i in order],
        edgecolors=[edge_cols[i] for i in order],
        linewidths=[lws[i] for i in order],
    )
    ax.add_collection(pc)


def _worker_render_video_frame_batch(args: tuple) -> list[int]:
    batch_items, qdata, mg, fg, t_hist, bulge_hist, uf_hist, slip_hist, fps, tmp_dir_str = args
    _configure_fonts()
    tmp_path = Path(tmp_dir_str)
    imid = qdata["imid"]
    legend_handles = [
        Patch(facecolor=LAYER_COLORS["support"], edgecolor="#0F172A", label="支持面 (骨盤・大腿骨 Support Surface)"),
        Patch(facecolor=LAYER_COLORS["muscle"], edgecolor="#991B1B", label="筋組織 (大臀筋 GMax Muscle)"),
        Patch(facecolor=LAYER_COLORS["fat"], edgecolor="#B45309", label="脂肪層 (純粋皮下脂肪 Fat Layer + 界面滑走)"),
        Patch(facecolor=LAYER_COLORS["skin"], edgecolor="#0369A1", alpha=0.65, label="皮膚 (表皮・真皮膜 Outer Skin Membrane)"),
        Line2D([0], [0], color="#64748B", ls="--", lw=1.6, label="1G静止基準輪郭 (Static 1G Reference)"),
    ]

    done_ids = []
    for f_idx, fm in batch_items:
        fig = plt.figure(figsize=(14.4, 10.0), dpi=100)  # Exact 1440 x 1000 even dimensions for H.264 yuv420p
        gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.36], hspace=0.28, wspace=0.18)

        x_world_mm = (fm["x_pelvis_frame"] + fm["pelvis_world_shift_m"][None, :]) * 1e3
        x_ref_world_mm = (fm["x_ref_1g"] + fm["pelvis_world_shift_m"][None, :]) * 1e3

        fig.suptitle(
            f"GluteStudy v0.1 Stage 2 (L3_Full) — {fm['phase_title']}  [t = {fm['t_video_s']:.2f} s]",
            fontsize=12.5, fontweight="bold", y=0.975,
        )

        # 1. 正面 (Front View / Anterior Coronal: looking from +X toward -X)
        ax_front = fig.add_subplot(gs[0, 0])
        _draw_depth_sorted_quads(
            ax_front, x_world_mm,
            [
                (qdata["skin_quads"], LAYER_COLORS["skin"], "#0369A1", 0.30, 0.4),
                (qdata["fat_side_quads"], LAYER_COLORS["fat"], "#B45309", 0.72, 0.5),
                (qdata["muscle_side_quads"], LAYER_COLORS["muscle"], "#991B1B", 0.82, 0.5),
                (qdata["support_quads"], LAYER_COLORS["support"], "#475569", 0.88, 0.6),
            ],
            proj_axes=(1, 2), depth_axis=0, depth_sign=1.0,
        )
        ax_front.set_xlim(-175, -5)
        ax_front.set_ylim(-145, 115)
        ax_front.set_aspect("equal")
        ax_front.set_title("1. 正面図 (Front View: $+X \\rightarrow -X$ 骨格支持面側視)", fontsize=10.5, fontweight="bold")
        ax_front.set_xlabel("内外側 $Y$ [mm]")
        ax_front.set_ylabel("上下 $Z$ [mm]")
        ax_front.grid(True, alpha=0.22)

        # 2. 側面 (Side View / Lateral Sagittal: looking from -Y lateral)
        ax_side = fig.add_subplot(gs[0, 1])
        _draw_depth_sorted_quads(
            ax_side, x_world_mm,
            [
                (qdata["support_quads"], LAYER_COLORS["support"], "#334155", 0.85, 0.5),
                (qdata["muscle_side_quads"], LAYER_COLORS["muscle"], "#991B1B", 0.75, 0.5),
                (qdata["fascia_quads"], LAYER_COLORS["muscle"], "#7F1D1D", 0.50, 0.35),
                (qdata["fat_side_quads"], LAYER_COLORS["fat"], "#B45309", 0.72, 0.5),
                (qdata["skin_quads"], LAYER_COLORS["skin"], "#0369A1", 0.36, 0.45),
            ],
            proj_axes=(0, 2), depth_axis=1, depth_sign=-1.0,
        )
        ref_skin_mid = x_ref_world_mm[fg[imid, :, -1]]
        ax_side.plot(ref_skin_mid[:, 0], ref_skin_mid[:, 2], color="#475569", ls="--", lw=1.5)
        ax_side.set_xlim(-110, 45)
        ax_side.set_ylim(-145, 115)
        ax_side.set_aspect("equal")
        ax_side.set_title("2. 側面図 (Side View: 外側矢状視 $X$–$Z$)", fontsize=10.5, fontweight="bold")
        ax_side.set_xlabel("前後 $X$ [mm] ($-X$: 後方臀部突出)")
        ax_side.set_ylabel("上下 $Z$ [mm]")
        ax_side.grid(True, alpha=0.22)

        # 3. 背面 (Rear View / Posterior Coronal: looking from -X posterior)
        ax_rear = fig.add_subplot(gs[1, 0])
        _draw_depth_sorted_quads(
            ax_rear, x_world_mm,
            [
                (qdata["support_quads"], LAYER_COLORS["support"], "#334155", 0.55, 0.3),
                (qdata["fascia_quads"], LAYER_COLORS["muscle"], "#991B1B", 0.72, 0.4),
                (qdata["fat_side_quads"], LAYER_COLORS["fat"], "#B45309", 0.72, 0.45),
                (qdata["skin_quads"], LAYER_COLORS["skin"], "#0284C7", 0.46, 0.55),
            ],
            proj_axes=(1, 2), depth_axis=0, depth_sign=-1.0,
        )
        ax_rear.set_xlim(-175, -5)
        ax_rear.set_ylim(-145, 115)
        ax_rear.set_aspect("equal")
        ax_rear.set_title("3. 背面図 (Rear View: 後方皮膚・筋膜透視 $Y$–$Z$)", fontsize=10.5, fontweight="bold")
        ax_rear.set_xlabel("内外側 $Y$ [mm] ($-Y$: 外側 / $+Y$: 仙骨内側)")
        ax_rear.set_ylabel("上下 $Z$ [mm]")
        ax_rear.grid(True, alpha=0.22)

        # 4. 断面 (Central Sagittal Cross-Section at u=0)
        ax_sec = fig.add_subplot(gs[1, 1])
        m_polys = [x_world_mm[q][:, [0, 2]] for q in qdata["cs_muscle_quads"]]
        f_polys = [x_world_mm[q][:, [0, 2]] for q in qdata["cs_fat_quads"]]
        ax_sec.add_collection(PolyCollection(m_polys, facecolors="#EF4444", edgecolors="#991B1B", linewidths=0.7, alpha=0.86))
        ax_sec.add_collection(PolyCollection(f_polys, facecolors="#FBBF24", edgecolors="#B45309", linewidths=0.7, alpha=0.86))

        sup_line = x_world_mm[mg[imid, :, 0]]
        fas_m_line = x_world_mm[mg[imid, :, -1]]
        fat_in_line = x_world_mm[fg[imid, :, 0]]
        skin_line = x_world_mm[fg[imid, :, -1]]

        ax_sec.plot(sup_line[:, 0], sup_line[:, 2], color=LAYER_COLORS["support"], lw=3.2)
        ax_sec.plot(fas_m_line[:, 0], fas_m_line[:, 2], color=LAYER_COLORS["fascia"], lw=1.8)
        ax_sec.plot(fat_in_line[:, 0], fat_in_line[:, 2], color="#D97706", lw=1.3, ls=":")
        ax_sec.plot(skin_line[:, 0], skin_line[:, 2], color=LAYER_COLORS["skin"], lw=2.8)
        ax_sec.plot(ref_skin_mid[:, 0], ref_skin_mid[:, 2], color="#475569", lw=1.5, ls="--")

        ax_sec.scatter(fas_m_line[::2, 0], fas_m_line[::2, 2], c="#7C3AED", s=16, zorder=5)
        ax_sec.scatter(fat_in_line[::2, 0], fat_in_line[::2, 2], c="#B45309", s=16, marker="^", zorder=5)

        ax_sec.set_xlim(-110, 45)
        ax_sec.set_ylim(-145, 115)
        ax_sec.set_aspect("equal")
        ax_sec.set_title("4. 中央矢状断面図 (Cross-Section: 4層色分け＋界面滑走対)", fontsize=10.5, fontweight="bold")
        ax_sec.set_xlabel("前後 $X$ [mm] ($-X$: 後方)")
        ax_sec.set_ylabel("上下 $Z$ [mm]")
        ax_sec.grid(True, alpha=0.22)

        ax_ts = fig.add_subplot(gs[2, :])
        ax_ts.plot(t_hist, bulge_hist, color="#DC2626", lw=1.8, label="中央法線隆起変化 $\\Delta\\bar{u}_{s,n}$ [mm]")
        ax_ts.plot(t_hist, uf_hist, color="#F59E0B", lw=1.8, label="中央脂肪層相対変位 $u_{f,\\mathrm{RMS}}$ [mm]")
        ax_ts.plot(t_hist, slip_hist, color="#7C3AED", lw=1.6, ls="--", label="中央界面滑走 $u_{\\mathrm{slip,mat}}$ [mm]")
        ax_ts.axvline(fm["t_video_s"], color="#0F172A", lw=2.0)
        ax_ts.axvline(36.0 / float(fps), color="#94A3B8", lw=1.1, ls=":")
        ax_ts.axvline(68.0 / float(fps), color="#94A3B8", lw=1.1, ls=":")
        ax_ts.set_xlim(0.0, t_hist[-1])
        ax_ts.set_xlabel("同期時刻 $t$ [s]  (0–2.25s: G2股関節運動 | 2.25–4.25s: G3能動筋収縮 | 4.25–7.50s: G4骨盤3.2Hz周期加振)")
        ax_ts.set_ylabel("変位 [mm]")
        ax_ts.grid(True, alpha=0.25)
        ax_ts.legend(loc="upper left", fontsize=8.0, ncol=3)

        fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=8.2, frameon=True, bbox_to_anchor=(0.5, 0.004))
        fig.subplots_adjust(top=0.92, bottom=0.085, left=0.055, right=0.975)

        frame_png = tmp_path / f"frame_{f_idx:04d}.png"
        fig.savefig(frame_png, dpi=100)
        plt.close(fig)
        done_ids.append(f_idx)
    return done_ids


def render_synchronized_4view_video(cfg: dict, results_dir: Path, fig_dir: Path) -> Path:
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.perf_counter()
    fps = 16
    mesh, frames_meta = _build_synchronized_fem_trajectory(cfg, results_dir, fps=fps)
    qdata = _extract_boundary_quads(mesh)
    mg = mesh.muscle_grid_node_ids
    fg = mesh.fat_grid_node_ids

    out_mp4 = fig_dir / "stage2_synchronized_4view_glute.mp4"
    out_preview_png = fig_dir / "stage2_fig5_4view_video_keyframes.png"

    t_hist = np.array([fm["t_video_s"] for fm in frames_meta])
    s_ids = mesh.skin_node_ids
    fm_ids = mesh.fascia_muscle_node_ids
    fi_ids = mesh.fat_inner_node_ids
    cmask = mesh.skin_region_id == 1
    cw = mesh.skin_patch_area[cmask]
    cws = float(np.sum(cw))

    bulge_hist, uf_hist, slip_hist = [], [], []
    for fm in frames_meta:
        xp = fm["x_pelvis_frame"]
        xr = fm["x_ref_1g"]
        du_s = xp[s_ids] - xr[s_ids]
        du_m = xp[fm_ids] - xr[fm_ids]
        du_f = du_s - du_m
        du_sl = (xp[fi_ids] - xp[fm_ids]) - (xr[fi_ids] - xr[fm_ids])
        b_mm = float(np.sum(cw * np.einsum("ij,ij->i", du_s[cmask], mesh.skin_normal_ref[cmask])) / cws) * 1e3
        uf_mm = float(np.sqrt(np.sum(cw * np.sum(du_f[cmask] ** 2, axis=1)) / cws)) * 1e3
        sl_mm = float(np.sqrt(np.sum(cw * np.sum(du_sl[cmask] ** 2, axis=1)) / cws)) * 1e3
        bulge_hist.append(b_mm)
        uf_hist.append(uf_mm)
        slip_hist.append(sl_mm)
    bulge_hist = np.array(bulge_hist)
    uf_hist = np.array(uf_hist)
    slip_hist = np.array(slip_hist)

    keyframe_indices = [25, 52, 85]
    saved_keyframes = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        indexed = list(enumerate(frames_meta))
        n_workers = 4
        batches = [indexed[w::n_workers] for w in range(n_workers)]
        worker_args = [
            (b, qdata, mg, fg, t_hist, bulge_hist, uf_hist, slip_hist, fps, str(tmp_path))
            for b in batches
        ]
        t_r = time.perf_counter()
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_worker_render_video_frame_batch, worker_args))
        print(f"  [Video 4-view frames] Rendered {len(frames_meta)} frames in {time.perf_counter()-t_r:.1f}s", flush=True)

        for k_id in keyframe_indices:
            saved_keyframes[k_id] = plt.imread(tmp_path / f"frame_{k_id:04d}.png")

        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", str(fps),
                "-i", str(tmp_path / "frame_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                "-movflags", "+faststart", str(out_mp4),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    fig_kf, k_axes = plt.subplots(1, 3, figsize=(19.5, 5.2))
    for ax_k, k_id in zip(k_axes, keyframe_indices):
        ax_k.imshow(saved_keyframes[k_id])
        ax_k.axis("off")
    fig_kf.tight_layout(pad=0.3)
    fig_kf.savefig(out_preview_png, dpi=140)
    plt.close(fig_kf)

    print(f"Synchronized 4-view MP4 rendered in {time.perf_counter()-t0:.2f}s -> {out_mp4} ({out_mp4.stat().st_size/1024:.1f} KB)", flush=True)
    return out_mp4


def generate_all_stage2_visuals(mode: str = "all") -> dict:
    _configure_fonts()
    v01_dir = Path(__file__).resolve().parents[1]
    results_dir = v01_dir / "results"
    fig_dir = v01_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(v01_dir / "config.yaml")

    info: dict = {}
    if mode in ("all", "figs"):
        f1 = plot_stage2_fig1_stiffness_ratio(results_dir, fig_dir)
        f2 = plot_stage2_fig2_g2_g3_factorial_and_ablation(results_dir, fig_dir) if False else plot_stage2_fig2_g2_g3_factorial(results_dir, fig_dir)
        f3 = plot_stage2_fig3_regional_3axis_decomposition(results_dir, fig_dir)
        f4 = plot_stage2_fig4_g4_2d_maps(results_dir, fig_dir)
        info.update({"fig1": f1.name, "fig2": f2.name, "fig3": f3.name, "fig4": f4.name})
    if mode in ("all", "video"):
        mp4 = render_synchronized_4view_video(cfg, results_dir, fig_dir)
        info.update({"video_mp4": mp4.name, "video_size_kb": round(mp4.stat().st_size / 1024.0, 1)})
    return info


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "figs", "video"], default="all")
    args = ap.parse_args()
    info = generate_all_stage2_visuals(mode=args.mode)
    print("Generated Stage 2 visuals:", json.dumps(info, indent=2, ensure_ascii=False), flush=True)
