"""Generate Stage 1 Publication-Quality Figures for GluteStudy v0.1.

Produces:
  1. figures/stage1_fig1_geometry_orthographic_and_sections.png (三面図・断面図・5領域分割)
  2. figures/stage1_fig2_p1_spectrum_and_sanity.png (P1スペクトル・§9数値健全性検査)
  3. figures/stage1_fig3_g0_static_equilibrium.png (G0 静的重力平衡・応力断面・5領域 u_m/u_f 分解)
  4. figures/stage1_fig4_g1_eigenmodes_and_freedecay.png (G1 固有振動モード・有効質量・自由減衰)
"""

from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def _configure_fonts() -> None:
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["savefig.dpi"] = 180


REGION_COLORS = {
    0: "#3B82F6",  # superior (上部) - blue
    1: "#EF4444",  # central (中央) - red
    2: "#F59E0B",  # inferior (下部) - amber
    3: "#10B981",  # medial (内側) - emerald
    4: "#8B5CF6",  # lateral (外側) - violet
}
REGION_LABELS_JA = [
    "上部 (Superior)",
    "中央 (Central)",
    "下部 (Inferior)",
    "内側 (Medial)",
    "外側 (Lateral)",
]


def plot_fig1_geometry(cache: dict, exp_sum: dict, fig_dir: Path) -> Path:
    nodes = cache["nodes_ref"] * 1e3  # [mm]
    nu1, nv1, nw1 = [int(v) for v in cache["grid_shape"]]
    nw_m = (nw1 - 1) // 2
    grid = nodes.reshape(nu1, nv1, nw1, 3)

    skin_pts = nodes[cache["skin_node_ids"]]
    base_pts = nodes[cache["base_node_ids"]]
    reg_id = cache["skin_region_id"]
    att_id = cache["base_attachment_id"]
    vol_m_cm3 = float(exp_sum["reference_muscle_volume_cm3"])
    vol_f_cm3 = float(exp_sum["reference_fat_volume_cm3"])

    fig = plt.figure(figsize=(16.5, 10.2))
    fig.suptitle(
        "GluteStudy v0.1 — 右側片側臀部 3次元簡略解剖モデル：三面図・断面図・5領域分割 (Medium Mesh: 1,008 Hex8-Fbar)",
        fontsize=14, fontweight="bold", y=0.975,
    )

    # --- Panel A: Sagittal Side View (X-Z,三面図: 側面図) ---
    ax1 = fig.add_subplot(2, 3, 1)
    for k_idx, lbl, col, ls in (
        (0, "骨格支持面 (Pelvis/Femur Base)", "#1F2937", "-"),
        (nw_m, "筋膜界面 (Fascia Interface)", "#DC2626", "--"),
        (nw1 - 1, "皮膚外表面 (Outer Skin)", "#2563EB", "-"),
    ):
        surf = grid[:, :, k_idx, :]
        for i in range(0, nu1, 2):
            ax1.plot(surf[i, :, 0], surf[i, :, 2], color=col, ls=ls, lw=1.1, alpha=0.65)
        ax1.plot(surf[nu1 // 2, :, 0], surf[nu1 // 2, :, 2], color=col, ls=ls, lw=2.3, label=lbl)

    pel_mask = att_id == 0
    ax1.scatter(base_pts[pel_mask, 0], base_pts[pel_mask, 2], s=14, c="#111827", label="骨盤付着節点 (Pelvis)")
    ax1.scatter(base_pts[~pel_mask, 0], base_pts[~pel_mask, 2], s=18, c="#D97706", marker="^", label="大腿骨付着節点 (Femur)")
    ax1.scatter([0.0], [-45.0], s=70, c="#EC4899", marker="*", zorder=6, label="股関節中心 $\\mathbf{x}_{\\mathrm{hip}}$")
    ax1.set_title("A. 側面図 (Sagittal View: $X$–$Z$)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("前後座標 $X$ [mm] ($-X$: 後方突出 / $+X$: 前方)")
    ax1.set_ylabel("上下座標 $Z$ [mm] ($+Z$: 頭側)")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # --- Panel B: Posterior Coronal View (Y-Z, 三面図: 背面図 & 5領域マップ) ---
    ax2 = fig.add_subplot(2, 3, 2)
    for r_i in range(5):
        m = reg_id == r_i
        ax2.scatter(
            skin_pts[m, 1], skin_pts[m, 2],
            s=36, c=REGION_COLORS[r_i], label=REGION_LABELS_JA[r_i], edgecolors="white", linewidths=0.4, zorder=3,
        )
    # Overlay structured wireframe & GMax 38-deg fascicle direction vectors
    skin_g = grid[:, :, nw1 - 1, :]
    for i in range(nu1):
        ax2.plot(skin_g[i, :, 1], skin_g[i, :, 2], color="#64748B", lw=0.6, alpha=0.45)
    for j in range(nv1):
        ax2.plot(skin_g[:, j, 1], skin_g[:, j, 2], color="#64748B", lw=0.6, alpha=0.45)

    # Subsample muscle elements to show 38-deg fascicle orientation
    elems = cache["elements"]
    is_m_el = cache["elem_layer"] == 0
    ecenters = np.mean(nodes[elems[is_m_el]], axis=1)
    efibs = cache["elem_fiber_dir"][is_m_el]
    sub = np.arange(0, ecenters.shape[0], 11)
    ax2.quiver(
        ecenters[sub, 1], ecenters[sub, 2],
        efibs[sub, 1], efibs[sub, 2],
        color="#1E293B", alpha=0.55, scale=13.0, width=0.004,
    )
    ax2.invert_xaxis()
    ax2.set_title("B. 背面図・5領域分割と大臀筋線維方向 ($Y$–$Z$)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("左右座標 $Y$ [mm] (右: 外側 $-Y$ / 左: 仙骨正中側)")
    ax2.set_ylabel("上下座標 $Z$ [mm]")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # --- Panel C: Superior Transverse View (X-Y, 三面図: 上面図) ---
    ax3 = fig.add_subplot(2, 3, 3)
    for j in range(0, nv1, 2):
        ax3.plot(grid[:, j, 0, 1], grid[:, j, 0, 0], color="#1F2937", lw=1.0, alpha=0.6)
        ax3.plot(grid[:, j, nw_m, 1], grid[:, j, nw_m, 0], color="#DC2626", ls="--", lw=1.0, alpha=0.65)
        ax3.plot(grid[:, j, nw1 - 1, 1], grid[:, j, nw1 - 1, 0], color="#2563EB", lw=1.1, alpha=0.7)
    j_mid = nv1 // 2
    ax3.plot(grid[:, j_mid, 0, 1], grid[:, j_mid, 0, 0], color="#1F2937", lw=2.4, label="骨格基底 ($v=0$)")
    ax3.plot(grid[:, j_mid, nw_m, 1], grid[:, j_mid, nw_m, 0], color="#DC2626", ls="--", lw=2.2, label="筋膜面 ($v=0$)")
    ax3.plot(grid[:, j_mid, nw1 - 1, 1], grid[:, j_mid, nw1 - 1, 0], color="#2563EB", lw=2.4, label="皮膚表面 ($v=0$)")
    ax3.invert_xaxis()
    ax3.invert_yaxis()
    ax3.set_title("C. 上面図 (Superior Transverse View: $Y$–$X$)", fontsize=11.5, fontweight="bold")
    ax3.set_xlabel("左右座標 $Y$ [mm] (外側 $-Y$ 方向へ大転子回り込み)")
    ax3.set_ylabel("前後座標 $X$ [mm] (下側が後方突出 $-X$)")
    ax3.set_aspect("equal", adjustable="datalim")
    ax3.grid(True, alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8.0)

    # --- Panel D: Mid-Sagittal Anatomical Cross-Section (u = 0, i = nu1//2) ---
    ax4 = fig.add_subplot(2, 3, 4)
    i_sec = nu1 // 2
    polys_m, polys_f = [], []
    for j in range(nv1 - 1):
        for k in range(nw1 - 1):
            quad = np.array([
                [grid[i_sec, j, k, 0], grid[i_sec, j, k, 2]],
                [grid[i_sec, j + 1, k, 0], grid[i_sec, j + 1, k, 2]],
                [grid[i_sec, j + 1, k + 1, 0], grid[i_sec, j + 1, k + 1, 2]],
                [grid[i_sec, j, k + 1, 0], grid[i_sec, j, k + 1, 2]],
            ])
            if k < nw_m:
                polys_m.append(quad)
            else:
                polys_f.append(quad)
    ax4.add_collection(PolyCollection(polys_m, facecolors="#FCA5A5", edgecolors="#991B1B", linewidths=0.7, alpha=0.88))
    ax4.add_collection(PolyCollection(polys_f, facecolors="#FDE68A", edgecolors="#92400E", linewidths=0.7, alpha=0.88))
    ax4.plot(grid[i_sec, :, 0, 0], grid[i_sec, :, 0, 2], color="#111827", lw=2.8, label="剛体骨格境界 ($w=0$)")
    ax4.plot(grid[i_sec, :, nw_m, 0], grid[i_sec, :, nw_m, 2], color="#DC2626", lw=2.2, ls="--", label="深筋膜界面 $\\Gamma_{\\mathrm{fascia}}$")
    ax4.plot(grid[i_sec, :, nw1 - 1, 0], grid[i_sec, :, nw1 - 1, 2], color="#1D4ED8", lw=2.2, label="皮膚外表面 $\\Gamma_{\\mathrm{skin}}$")
    ax4.autoscale_view()
    ax4.set_aspect("equal", adjustable="datalim")
    ax4.set_title("D. 中央矢状断面図 ($u=0$ 断面：筋層・脂肪層メッシュ)", fontsize=11.5, fontweight="bold")
    ax4.set_xlabel("前後座標 $X$ [mm]")
    ax4.set_ylabel("上下座標 $Z$ [mm]")
    ax4.grid(True, alpha=0.25)
    legend_patches = [
        Patch(facecolor="#FCA5A5", edgecolor="#991B1B", label="大臀筋層 $\\Omega_m$ (ピーク厚 38 mm)"),
        Patch(facecolor="#FDE68A", edgecolor="#92400E", label="皮下脂肪層 $\\Omega_f$ (厚 24–29 mm)"),
    ]
    ax4.legend(handles=legend_patches, loc="lower right", fontsize=8.0)

    # --- Panel E: Mid-Transverse Anatomical Cross-Section (v = 0, j = nv1//2) ---
    ax5 = fig.add_subplot(2, 3, 5)
    j_sec = nv1 // 2
    t_polys_m, t_polys_f = [], []
    for i in range(nu1 - 1):
        for k in range(nw1 - 1):
            quad = np.array([
                [grid[i, j_sec, k, 1], grid[i, j_sec, k, 0]],
                [grid[i + 1, j_sec, k, 1], grid[i + 1, j_sec, k, 0]],
                [grid[i + 1, j_sec, k + 1, 1], grid[i + 1, j_sec, k + 1, 0]],
                [grid[i, j_sec, k + 1, 1], grid[i, j_sec, k + 1, 0]],
            ])
            if k < nw_m:
                t_polys_m.append(quad)
            else:
                t_polys_f.append(quad)
    ax5.add_collection(PolyCollection(t_polys_m, facecolors="#FCA5A5", edgecolors="#991B1B", linewidths=0.7, alpha=0.88))
    ax5.add_collection(PolyCollection(t_polys_f, facecolors="#FDE68A", edgecolors="#92400E", linewidths=0.7, alpha=0.88))
    ax5.plot(grid[:, j_sec, 0, 1], grid[:, j_sec, 0, 0], color="#111827", lw=2.8)
    ax5.plot(grid[:, j_sec, nw_m, 1], grid[:, j_sec, nw_m, 0], color="#DC2626", lw=2.0, ls="--")
    ax5.plot(grid[:, j_sec, nw1 - 1, 1], grid[:, j_sec, nw1 - 1, 0], color="#1D4ED8", lw=2.0)
    ax5.autoscale_view()
    ax5.invert_xaxis()
    ax5.invert_yaxis()
    ax5.set_aspect("equal", adjustable="datalim")
    ax5.set_title("E. 中央水平断面図 ($v=0$ 断面：仙骨側〜大転子外側)", fontsize=11.5, fontweight="bold")
    ax5.set_xlabel("左右座標 $Y$ [mm] (右: 外側 $-Y$)")
    ax5.set_ylabel("前後座標 $X$ [mm] (下: 後方 $-X$)")
    ax5.grid(True, alpha=0.25)

    # --- Panel F: Total Soft-Tissue Thickness Map (h_muscle + h_fat) ---
    ax6 = fig.add_subplot(2, 3, 6)
    tot_thick = np.linalg.norm(skin_pts - base_pts, axis=1).reshape(nu1, nv1)
    y_skin = skin_pts[:, 1].reshape(nu1, nv1)
    z_skin = skin_pts[:, 2].reshape(nu1, nv1)
    cf = ax6.contourf(y_skin, z_skin, tot_thick, levels=14, cmap="YlOrRd")
    cs = ax6.contour(y_skin, z_skin, tot_thick, levels=[25, 35, 45, 55, 60], colors="#1E293B", linewidths=0.8)
    ax6.clabel(cs, fmt="%d mm", fontsize=8)
    cb = fig.colorbar(cf, ax=ax6, pad=0.02)
    cb.set_label("全軟部組織厚 $h_m + h_f$ [mm]")
    ax6.invert_xaxis()
    ax6.set_aspect("equal", adjustable="datalim")
    ax6.set_title(
        f"F. 全軟部組織厚分布 (筋肉 {vol_m_cm3:.0f} $\\mathrm{{cm^3}}$ + 脂肪 {vol_f_cm3:.0f} $\\mathrm{{cm^3}}$)",
        fontsize=11.5, fontweight="bold",
    )
    ax6.set_xlabel("左右座標 $Y$ [mm]")
    ax6.set_ylabel("上下座標 $Z$ [mm]")
    ax6.grid(True, alpha=0.2)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_p = fig_dir / "stage1_fig1_geometry_orthographic_and_sections.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig2_spectrum_and_sanity(results_dir: Path, fig_dir: Path) -> Path:
    df_psd = pd.read_csv(results_dir / "p1_motion_psd_curves.csv")
    with open(results_dir / "p1_motion_spectrum_summary.json", "r", encoding="utf-8") as f:
        p1_sum = json.load(f)
    df_lock = pd.read_csv(results_dir / "sanity_volumetric_locking.csv")
    df_mesh = pd.read_csv(results_dir / "sanity_mesh_convergence.csv")
    df_eb = pd.read_csv(results_dir / "sanity_energy_budget_timeseries.csv")
    with open(results_dir / "sanity_checks_summary.json", "r", encoding="utf-8") as f:
        san_sum = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8))
    fig.suptitle(
        f"GluteStudy v0.1 — P1運動スペクトル帯域検証および§9 数値健全性検査 ({san_sum['n_passed']}/{san_sum['n_total']} PASS)",
        fontsize=14, fontweight="bold", y=0.975,
    )

    # Panel A: P1 1 ms Acceleration PSD & G4 Band Selection
    ax = axes[0, 0]
    ax.axvspan(0.5, 15.0, color="#DBEAFE", alpha=0.65, label="G4 主周波数帯域 (0.5–15 Hz)")
    ax.axvspan(15.0, 30.0, color="#FEF3C7", alpha=0.65, label="G4 P1衝撃拡張帯域 (15–30 Hz)")
    ax.semilogy(df_psd["freq_hz"], df_psd["torso_acc_psd_M1"], color="#1F2937", lw=1.8, label="P1 M1 (剛体固定) 1 ms 加速度PSD")
    ax.semilogy(df_psd["freq_hz"], df_psd["torso_acc_psd_M4"], color="#DC2626", lw=1.8, alpha=0.88, label="P1 M4 (胸臀可動) 1 ms 加速度PSD")
    ts = p1_sum["torso_steady_1ms_acceleration"]
    ax.axvline(ts["dominant_step_fundamental_hz"], color="#2563EB", ls="--", lw=1.2)
    ax.axvline(ts["second_impact_harmonic_hz"], color="#D97706", ls="--", lw=1.2)
    ax.text(
        ts["dominant_step_fundamental_hz"] + 0.6, df_psd["torso_acc_psd_M4"].max() * 0.45,
        f"基本衝撃波\n{ts['dominant_step_fundamental_hz']:.1f} Hz", fontsize=8.5, color="#1E40AF", fontweight="bold",
    )
    ax.text(
        ts["second_impact_harmonic_hz"] + 0.6, df_psd["torso_acc_psd_M4"].max() * 0.12,
        f"第2高調波\n{ts['second_impact_harmonic_hz']:.1f} Hz", fontsize=8.5, color="#B45309", fontweight="bold",
    )
    ax.set_xlim(0, 45)
    ax.set_title("A. P1 (1000 Hz) 定常移動加速度PSDとG4加振帯域設計", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("周波数 $f$ [Hz]")
    ax.set_ylabel("並進加速度PSD [$(\\mathrm{m/s^2})^2 / \\mathrm{Hz}$]")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel B: Volumetric Locking Avoidance (Hex8-Fbar vs Hex8-Full vs Tet4)
    ax = axes[0, 1]
    ax.axhline(1.0, color="#111827", ls=":", lw=1.4, label="3D Timoshenko 梁理論解 ($w / w_{\\mathrm{theo}} = 1$)")
    ax.plot(df_lock["nu"], df_lock["ratio_hex8_fbar"], "o-", color="#16A34A", lw=2.4, ms=7, label="採用: Hex8-Fbar ($\\bar{\\mathbf{F}}$ 選択低減)")
    ax.plot(df_lock["nu"], df_lock["ratio_hex8_full"], "s--", color="#2563EB", lw=1.9, ms=6, label="比較: Hex8-Full (完全積分)")
    ax.plot(df_lock["nu"], df_lock["ratio_tet4"], "^-.", color="#DC2626", lw=1.9, ms=6, label="比較: Tet4 (1次四面体)")
    ax.axvline(0.495, color="#6B7280", ls="--", lw=1.1, label="本研究軟部組織設定 ($\\nu = 0.495$)")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("B. §9 非圧縮性体積ロッキング検証 (3D片持梁曲げ)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("ポアソン比 $\\nu$ [-]")
    ax.set_ylabel("正規化先端たわみ $w_{\\mathrm{FEM}} / w_{\\mathrm{Timoshenko}}$")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.2)

    # Panel C: 3D Mesh Convergence (Coarse / Medium / Fine)
    ax = axes[1, 0]
    dofs = df_mesh["n_free_dofs"].to_numpy()
    ax_r = ax.twinx()
    l1 = ax.plot(dofs, df_mesh["u_s_rms_mm"], "o-", color="#2563EB", lw=2.2, ms=7, label="G0 表面変位RMS $\\|\\mathbf{u}_s\\|$ [mm]")
    l2 = ax.plot(dofs, df_mesh["u_m_rms_mm"], "s--", color="#DC2626", lw=1.8, ms=6, label="G0 筋膜変位RMS $\\|\\mathbf{u}_m\\|$ [mm]")
    l3 = ax_r.plot(dofs, df_mesh["f1_hz"], "^-", color="#059669", lw=2.2, ms=7, label="G1 1次固有振動数 $f_1$ [Hz]")
    for idx, row in df_mesh.iterrows():
        ax.annotate(
            f"{row['level']}\n({int(row['n_elems'])} el)",
            (row["n_free_dofs"], row["u_s_rms_mm"]),
            textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.2,
        )
    ax.set_title("C. §9 3D臀部メッシュ収束性 (Coarse / Medium / Fine)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("自由度数 $N_{\\mathrm{free}}$ [DOFs]")
    ax.set_ylabel("G0 静的変位RMS [mm]", color="#1E40AF")
    ax_r.set_ylabel("G1 1次固有振動数 $f_1$ [Hz]", color="#065F46")
    ax.set_ylim(0, df_mesh["u_s_rms_mm"].max() * 1.32)
    ax_r.set_ylim(df_mesh["f1_hz"].min() * 0.85, df_mesh["f1_hz"].max() * 1.15)
    ax.grid(True, alpha=0.25)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=8.2)

    # Panel D: Dynamic Viscoelastic Energy Budget & Non-Negative Dissipation
    ax = axes[1, 1]
    e_pot = df_eb["e_strain_mj"] + df_eb["e_grav_mj"]
    e_pot_rel = e_pot - e_pot.min()
    e_tot_rel = df_eb["e_kin_mj"] + e_pot_rel + df_eb["w_diss_mj"]
    ax.plot(df_eb["t_ms"], e_tot_rel, color="#111827", lw=2.3, label="全エネルギー収支 $E_{\\mathrm{kin}} + \\Delta E_{\\mathrm{pot}} + W_{\\mathrm{diss}}$")
    ax.plot(df_eb["t_ms"], e_pot_rel, color="#2563EB", lw=1.7, label="弾性＋重力ポテンシャル増分 $\\Delta E_{\\mathrm{pot}}$")
    ax.plot(df_eb["t_ms"], df_eb["e_kin_mj"], color="#F59E0B", lw=1.7, label="運動エネルギー $E_{\\mathrm{kin}}$")
    ax.plot(df_eb["t_ms"], df_eb["w_diss_mj"], color="#DC2626", lw=2.0, ls="--", label="累積粘弾性散逸 $W_{\\mathrm{diss}}$ ($P_{\\mathrm{diss}} \\geq 0$)")
    err_pct = san_sum["checks"]["8_energy_budget"]["damped_medium_rel_energy_err_1ms"] * 100.0
    ax.set_title(f"D. §9 自由減衰エネルギー収支・非負散逸 (収支誤差 {err_pct:.3f}%)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("時間 $t$ [ms]")
    ax.set_ylabel("エネルギー [mJ]")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center right", fontsize=8.0)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_p = fig_dir / "stage1_fig2_p1_spectrum_and_sanity.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig3_g0_static(cache: dict, results_dir: Path, fig_dir: Path) -> Path:
    df_sum = pd.read_csv(results_dir / "stage1_g0_g1_model_summary.csv")
    df_reg = pd.read_csv(results_dir / "stage1_regional_decomposition.csv")

    nu1, nv1, nw1 = [int(v) for v in cache["grid_shape"]]
    nw_m = (nw1 - 1) // 2
    i_sec = nu1 // 2

    grid_ref = (cache["nodes_ref"] * 1e3).reshape(nu1, nv1, nw1, 3)
    grid_eq_a = (cache["L1_SetA_Then2012_x_eq"] * 1e3).reshape(nu1, nv1, nw1, 3)
    vm_a = cache["L1_SetA_Then2012_vm_pa"].reshape(nu1 - 1, nv1 - 1, nw1 - 1)

    fig = plt.figure(figsize=(16.0, 9.8))
    fig.suptitle(
        "GluteStudy v0.1 — G0 静的1G重力平衡：自重変形・ミーゼス応力断面・5領域 $\\mathbf{u}_m / \\mathbf{u}_f$ 分解",
        fontsize=14, fontweight="bold", y=0.975,
    )

    # Panel A: Mid-sagittal deformed cross-section colored by von Mises stress (L1_SetA)
    ax1 = fig.add_subplot(2, 2, 1)
    quads_eq = []
    vals_vm = []
    for j in range(nv1 - 1):
        for k in range(nw1 - 1):
            quads_eq.append(np.array([
                [grid_eq_a[i_sec, j, k, 0], grid_eq_a[i_sec, j, k, 2]],
                [grid_eq_a[i_sec, j + 1, k, 0], grid_eq_a[i_sec, j + 1, k, 2]],
                [grid_eq_a[i_sec, j + 1, k + 1, 0], grid_eq_a[i_sec, j + 1, k + 1, 2]],
                [grid_eq_a[i_sec, j, k + 1, 0], grid_eq_a[i_sec, j, k + 1, 2]],
            ]))
            vals_vm.append(0.5 * (vm_a[i_sec - 1, j, k] + vm_a[i_sec, j, k]))

    pc = PolyCollection(quads_eq, array=np.array(vals_vm), cmap="plasma", edgecolors="#334155", linewidths=0.45)
    ax1.add_collection(pc)
    # Plot undeformed reference outline vs 1G deformed outline
    ax1.plot(grid_ref[i_sec, :, nw1 - 1, 0], grid_ref[i_sec, :, nw1 - 1, 2], "k--", lw=1.6, label="0G 基準皮膚輪郭")
    ax1.plot(grid_eq_a[i_sec, :, nw1 - 1, 0], grid_eq_a[i_sec, :, nw1 - 1, 2], color="#2563EB", lw=2.2, label="1G 変形皮膚輪郭 (L1_SetA)")
    ax1.plot(grid_eq_a[i_sec, :, nw_m, 0], grid_eq_a[i_sec, :, nw_m, 2], color="#10B981", lw=1.9, ls="-.", label="1G 筋膜界面 $\\Gamma_{\\mathrm{fascia}}$")
    cb = fig.colorbar(pc, ax=ax1, pad=0.02)
    cb.set_label("ミーゼス相当応力 $\\sigma_{\\mathrm{vM}}$ [Pa]")
    ax1.autoscale_view()
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title("A. G0 中央矢状断面：1G自重沈下と応力分布 (L1_SetA)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("前後座標 $X$ [mm]")
    ax1.set_ylabel("上下座標 $Z$ [mm]")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel B: 5-Region u_s, u_m, u_f comparison (L1_SetA vs L1_SetB)
    ax2 = fig.add_subplot(2, 2, 2)
    zones = ["superior", "central", "inferior", "medial", "lateral"]
    z_labels = ["上部\nSuperior", "中央\nCentral", "下部\nInferior", "内側\nMedial", "外側\nLateral"]
    x_pos = np.arange(len(zones))
    w_bar = 0.18

    sub_a = df_reg[df_reg["model_id"] == "L1_SetA_Then2012"].set_index("region").loc[zones]
    sub_b = df_reg[df_reg["model_id"] == "L1_SetB_SWE_Adipose"].set_index("region").loc[zones]

    ax2.bar(x_pos - 1.5 * w_bar, sub_a["g0_u_s_rms_mm"], w_bar, color="#1D4ED8", label="SetA 表面 $\\|\\mathbf{u}_s\\|$")
    ax2.bar(x_pos - 0.5 * w_bar, sub_a["g0_u_m_rms_mm"], w_bar, color="#60A5FA", label="SetA 筋膜 $\\|\\mathbf{u}_m\\|$")
    ax2.bar(x_pos + 0.5 * w_bar, sub_a["g0_u_f_rms_mm"], w_bar, color="#93C5FD", hatch="//", edgecolor="#1E3A8A", label="SetA 脂肪相対 $\\|\\mathbf{u}_f\\|$")
    ax2.bar(x_pos + 1.5 * w_bar, sub_b["g0_u_f_rms_mm"], w_bar, color="#F59E0B", hatch="..", edgecolor="#78350F", label="SetB 脂肪相対 $\\|\\mathbf{u}_f\\|$")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(z_labels)
    ax2.set_title("B. 臀部5領域別のG0静的変位RMS分解 ($\\mathbf{u}_s = \\mathbf{u}_m + \\mathbf{u}_f$)", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("変位RMS [mm]")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.2)

    # Panel C: Relative displacement ratio ||u_f|| / ||u_s|| across all 5 models (H2 static test!)
    ax3 = fig.add_subplot(2, 2, 3)
    m_colors = {
        "L0_Homogeneous_SetA": ("#64748B", "s--", "L0 均質単層 (SetA平均)"),
        "L1_SetA_Then2012": ("#2563EB", "o-", "L1 二層 SetA (生体臀部: 表層硬)"),
        "L1_SetB_SWE_Adipose": ("#DC2626", "^-", "L1 二層 SetB (SWE筋+純脂肪: 表層軟)"),
        "L1_IsoMass_P1_0p50kg": ("#059669", "d-.", "L1 二層 P1質量対照 (0.50 kg)"),
    }
    ax3.axhline(1.0, color="#111827", ls=":", lw=1.2)
    for mid, (col, sty, lbl) in m_colors.items():
        s_df = df_reg[df_reg["model_id"] == mid].set_index("region").loc[zones]
        ax3.plot(x_pos, s_df["g0_rel_ratio_uf_us"], sty, color=col, lw=2.1, ms=6.5, label=lbl)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(z_labels)
    ax3.set_ylim(0.0, 1.05)
    ax3.set_title("C. 表面変位に対する脂肪層相対変位比 $\\|\\mathbf{u}_f\\|_{\\mathrm{RMS}} / \\|\\mathbf{u}_s\\|_{\\mathrm{RMS}}$ (仮説H2基礎)", fontsize=11.5, fontweight="bold")
    ax3.set_ylabel("相対変位比 $\\mathcal{R}_{f/s}$ [-]")
    ax3.grid(True, alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8.0)

    # Panel D: Skeletal Load Partition (Pelvis vs Proximal Femur vertical support load)
    ax4 = fig.add_subplot(2, 2, 4)
    disp_models = ["L0_Homogeneous_SetA", "L1_SetA_Then2012", "L0_Homogeneous_SetB", "L1_SetB_SWE_Adipose", "L1_IsoMass_P1_0p50kg"]
    short_names = ["L0\n(SetA)", "L1\nSetA", "L0\n(SetB)", "L1\nSetB", "L1\n0.50kg"]
    sub_s = df_sum.set_index("model_id").loc[disp_models]
    xp = np.arange(len(disp_models))
    pel_load = -sub_s["f_pelvis_z_n"].to_numpy()
    fem_load = -sub_s["f_femur_z_n"].to_numpy()
    ax4.bar(xp, pel_load, width=0.52, color="#334155", label="骨盤伝達鉛直荷重 $-F_{\\mathrm{pelvis},z}$ [N]")
    ax4.bar(xp, fem_load, width=0.52, bottom=pel_load, color="#D97706", label="大腿骨近位伝達鉛直荷重 $-F_{\\mathrm{femur},z}$ [N]")
    for idx_m in range(len(disp_models)):
        tot_f = pel_load[idx_m] + fem_load[idx_m]
        fem_pct = 100.0 * fem_load[idx_m] / max(tot_f, 1e-9)
        ax4.text(xp[idx_m], tot_f + 0.18, f"{tot_f:.2f} N\n(大腿 {fem_pct:.1f}%)", ha="center", fontsize=8.0)
    ax4.set_xticks(xp)
    ax4.set_xticklabels(short_names)
    ax4.set_ylim(0, (pel_load + fem_load).max() * 1.36)
    ax4.set_title("D. G0 骨盤・大腿骨への静的重力伝達反力分担", fontsize=11.5, fontweight="bold")
    ax4.set_ylabel("下向き伝達荷重 $-F_z$ [N]")
    ax4.grid(True, axis="y", alpha=0.25)
    ax4.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_p = fig_dir / "stage1_fig3_g0_static_equilibrium.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig4_g1_modal_and_decay(cache: dict, results_dir: Path, fig_dir: Path) -> Path:
    df_harm = pd.read_csv(results_dir / "stage1_g1_harmonic_eff_mass.csv")
    df_dec = pd.read_csv(results_dir / "stage1_g1_freedecay_timeseries.csv")
    df_sum = pd.read_csv(results_dir / "stage1_g0_g1_model_summary.csv").set_index("model_id")

    nu1, nv1, nw1 = [int(v) for v in cache["grid_shape"]]
    x_eq = (cache["L1_SetA_Then2012_x_eq"] * 1e3).reshape(nu1, nv1, nw1, 3)
    modes = cache["L1_SetA_Then2012_modes"]  # (4, N, 3)
    freqs = cache["L1_SetA_Then2012_freqs"]

    fig = plt.figure(figsize=(16.5, 10.2))
    fig.suptitle(
        "GluteStudy v0.1 — G1 1G平衡点周りの3次元固有振動モード・方向別動的有効質量・自由減衰応答",
        fontsize=14, fontweight="bold", y=0.975,
    )

    # Top row: 3D surface mode shapes for Mode 1, Mode 2, Mode 3 of L1_SetA_Then2012
    mode_titles = [
        "A1. Mode 1 (内外側スウェイモード: ML-$Y$)",
        "A2. Mode 2 (上下剪断・振子モード: SI-$Z$)",
        "A3. Mode 3 (面内捩り回転モード: Torsion)",
    ]
    for m_idx in range(3):
        ax3d = fig.add_subplot(2, 3, m_idx + 1, projection="3d")
        phi = modes[m_idx].reshape(nu1, nv1, nw1, 3)
        phi_skin = phi[:, :, nw1 - 1, :]
        amp_skin = np.linalg.norm(phi_skin, axis=-1)
        scale_mm = 20.0 / max(float(np.max(amp_skin)), 1e-12)
        x_def = x_eq[:, :, nw1 - 1, :] + scale_mm * phi_skin

        # Undeformed skin wireframe
        xs0, ys0, zs0 = x_eq[:, :, nw1 - 1, 0], x_eq[:, :, nw1 - 1, 1], x_eq[:, :, nw1 - 1, 2]
        ax3d.plot_wireframe(xs0, ys0, zs0, color="#94A3B8", linewidth=0.55, alpha=0.45)

        # Deformed mode surface colored by normalized modal amplitude
        norm_amp = amp_skin / max(float(np.max(amp_skin)), 1e-12)
        ax3d.plot_surface(
            x_def[:, :, 0], x_def[:, :, 1], x_def[:, :, 2],
            facecolors=plt.cm.coolwarm(norm_amp),
            rstride=1, cstride=1, linewidth=0.35, edgecolor="#1E293B", alpha=0.90, shade=False,
        )
        ax3d.view_init(elev=18, azim=142)
        ax3d.set_title(f"{mode_titles[m_idx]}\n$f_{m_idx+1} = {freqs[m_idx]:.2f}\\ \\mathrm{{Hz}}$ (L1_SetA)", fontsize=10.8, fontweight="bold")
        ax3d.set_xlabel("$X$ [mm]", fontsize=8.5, labelpad=-2)
        ax3d.set_ylabel("$Y$ [mm]", fontsize=8.5, labelpad=-2)
        ax3d.set_zlabel("$Z$ [mm]", fontsize=8.5, labelpad=-2)
        ax3d.tick_params(labelsize=7.5)

    # Bottom Left (Panel B): Directional Harmonic Dynamic Effective Mass |M_dyn(f)| (H5 baseline!)
    ax_b = fig.add_subplot(2, 3, 4)
    ha = df_harm[df_harm["model_id"] == "L1_SetA_Then2012"]
    hb = df_harm[df_harm["model_id"] == "L1_SetB_SWE_Adipose"]
    tot_m = float(df_sum.loc["L1_SetA_Then2012", "total_mass_kg"])
    ax_b.axhline(tot_m, color="#111827", ls=":", lw=1.3, label=f"静的総質量 $M_{{\\mathrm{{tot}}}} = {tot_m:.3f}\\ \\mathrm{{kg}}$")
    ax_b.axhline(0.50, color="#6B7280", ls="--", lw=1.1, label="P1人工比較基準 (0.500 kg)")
    ax_b.plot(ha["freq_hz"], ha["dyn_eff_mass_z_kg"], color="#DC2626", lw=2.2, label="SetA 上下 $Z$ 動的有効質量")
    ax_b.plot(ha["freq_hz"], ha["dyn_eff_mass_y_kg"], color="#2563EB", lw=2.0, label="SetA 左右 $Y$ 動的有効質量")
    ax_b.plot(ha["freq_hz"], ha["dyn_eff_mass_x_kg"], color="#059669", lw=2.0, label="SetA 前後 $X$ 動的有効質量")
    ax_b.plot(hb["freq_hz"], hb["dyn_eff_mass_z_kg"], color="#F59E0B", ls="-.", lw=1.9, label="SetB 上下 $Z$ 動的有効質量")
    ax_b.set_xlim(0.5, 35.0)
    ax_b.set_title("B. 方向・周波数依存の動的有効質量 $|M_{\\mathrm{dyn}}(f)|$ (仮説H5基礎)", fontsize=11.0, fontweight="bold")
    ax_b.set_xlabel("加振周波数 $f$ [Hz]")
    ax_b.set_ylabel("動的有効質量 $|M_{\\mathrm{dyn}}|$ [kg]")
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(loc="upper right", fontsize=7.6)

    # Bottom Middle (Panel C): Free-Decay Central Vertical Waveform Decomposition u_s = u_m + u_f
    ax_c = fig.add_subplot(2, 3, 5)
    da = df_dec[df_dec["model_id"] == "L1_SetA_Then2012"]
    db = df_dec[df_dec["model_id"] == "L1_SetB_SWE_Adipose"]
    ax_c.plot(da["t_ms"], da["u_central_s_z_mm"], color="#1D4ED8", lw=2.2, label="SetA 中央表面 $\\Delta u_{s,z}(t)$")
    ax_c.plot(da["t_ms"], da["u_central_m_z_mm"], color="#60A5FA", ls="--", lw=1.8, label="SetA 筋膜面 $\\Delta u_{m,z}(t)$")
    ax_c.plot(da["t_ms"], da["u_central_f_z_mm"], color="#10B981", lw=1.8, label="SetA 脂肪相対 $\\Delta u_{f,z}(t)$")
    ax_c.plot(db["t_ms"], db["u_central_f_z_mm"], color="#DC2626", ls="-.", lw=1.9, label="SetB 脂肪相対 $\\Delta u_{f,z}(t)$")
    ax_c.axhline(0.0, color="#64748B", lw=0.8)
    ax_c.set_xlim(0, 350)
    ax_c.set_title("C. G1 自由減衰 (1.5G→1G解放) 変位分解波形", fontsize=11.0, fontweight="bold")
    ax_c.set_xlabel("時間 $t$ [ms]")
    ax_c.set_ylabel("1G平衡点からの鉛直変位 [mm]")
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(loc="lower right", fontsize=7.8)

    # Bottom Right (Panel D): Skeletal Dynamic Reaction Force L0 vs L1 at Identical Total Mass & Contour (H4 baseline!)
    ax_d = fig.add_subplot(2, 3, 6)
    d_l0a = df_dec[df_dec["model_id"] == "L0_Homogeneous_SetA"]
    d_l0b = df_dec[df_dec["model_id"] == "L0_Homogeneous_SetB"]
    f_1g_static = -tot_m * 9.81
    ax_d.plot(d_l0a["t_ms"], d_l0a["f_total_z_n"] - f_1g_static, color="#64748B", ls="--", lw=1.8, label=f"L0 均質単層 (SetA平均, {tot_m:.2f} kg)")
    ax_d.plot(da["t_ms"], da["f_total_z_n"] - f_1g_static, color="#2563EB", lw=2.0, label=f"L1 二層 SetA ({tot_m:.2f} kg)")
    ax_d.plot(d_l0b["t_ms"], d_l0b["f_total_z_n"] - f_1g_static, color="#9CA3AF", ls=":", lw=1.8, label=f"L0 均質単層 (SetB平均, {tot_m:.2f} kg)")
    ax_d.plot(db["t_ms"], db["f_total_z_n"] - f_1g_static, color="#DC2626", lw=2.0, label=f"L1 二層 SetB ({tot_m:.2f} kg)")
    ax_d.axhline(0.0, color="#64748B", lw=0.8)
    ax_d.set_xlim(0, 350)
    ax_d.set_title("D. 同一外形・同一総質量での骨格動的伝達反力比較 (仮説H4基礎)", fontsize=11.0, fontweight="bold")
    ax_d.set_xlabel("時間 $t$ [ms]")
    ax_d.set_ylabel("骨格動的鉛直反力変動 $\\Delta F_z(t)$ [N]")
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_p = fig_dir / "stage1_fig4_g1_eigenmodes_and_freedecay.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def generate_all_stage1_figures() -> list[Path]:
    _configure_fonts()
    v01_dir = Path(__file__).resolve().parents[1]
    results_dir = v01_dir / "results"
    fig_dir = v01_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "stage1_experiments_summary.json", "r", encoding="utf-8") as f:
        exp_sum = json.load(f)
    with np.load(results_dir / "_stage1_fields_cache.npz") as data:
        cache = {k: data[k] for k in data.files}

    p1 = plot_fig1_geometry(cache, exp_sum, fig_dir)
    p2 = plot_fig2_spectrum_and_sanity(results_dir, fig_dir)
    p3 = plot_fig3_g0_static(cache, results_dir, fig_dir)
    p4 = plot_fig4_g1_modal_and_decay(cache, results_dir, fig_dir)
    return [p1, p2, p3, p4]


if __name__ == "__main__":
    paths = generate_all_stage1_figures()
    for p in paths:
        print(f"Generated figure: {p.name}")
