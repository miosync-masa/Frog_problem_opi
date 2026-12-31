"""Publication-quality Figure Generator for Gait Study v0.1 P1 (5-Seed M1 Training & M0..M5 Frozen Transfer).

Generates 3 diagnostic figures under gait/v01/figures/:
  1. p1_training_5seeds_curves.png          — 5-seed M1 training curves, reward decomposition, slip vs center translation, and val-selected checkpoints
  2. p1_cross_condition_transfer.png        — M0..M5 gait establishment rate, speed/survival, step width (歩隔) & angles, and true contact slip vs CoT
  3. p1_moments_openloop_and_natupy.png     — CoM reaction moments, load displacements, synchronized 1 ms open-loop M4-M2-M3+M1 interaction, and NatuPy 1 ms thorax excitation
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from generate_models import V01_DIR

plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 10.2,
        "axes.edgecolor": "#bac6cf",
        "text.color": "#142e40",
        "ytick.color": "#455c6a",
        "xtick.color": "#455c6a",
    }
)

SEED_COLORS = ("#00796c", "#3758ab", "#bd5029", "#7b5ea7", "#c48a17")
COND_ORDER = ["M0", "M1", "M2", "M3", "M4", "M5"]
COND_COLORS = {
    "M0": "#8a99a4",
    "M1": "#142e40",
    "M2": "#00796c",
    "M3": "#3758ab",
    "M4": "#bd5029",
    "M5": "#7b5ea7",
}


def plot_p1_training_curves(results_root: Path = V01_DIR / "results", seeds: tuple[int, ...] = (0, 1, 2, 3, 4)) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6))
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.09, top=0.82, wspace=0.22, hspace=0.35)

    fig.text(
        0.07,
        0.945,
        "Gait Study   /   v0.1   P1 Training (seed=0..4)         素体 B0   •   M1 学習   •   各 1,221 更新 (10,002,432 制御ステップ)",
        color="#007b75",
        weight="bold",
        fontsize=12.5,
    )
    fig.text(
        0.07,
        0.885,
        "P1 本学習 5 シード推移：生存時間・前進速度・報酬分解・実滑り距離と検証選出点",
        weight="bold",
        fontsize=17.5,
    )

    dfs = []
    sel_updates: dict[int, int] = {}
    for s in seeds:
        s_dir = results_root / f"p1_M1_seed{s}"
        df = pd.read_csv(s_dir / "training_log.csv")
        df["seed"] = s
        dfs.append(df)
        s_json = json.loads((s_dir / "summary.json").read_text(encoding="utf-8"))
        sel_updates[s] = int(s_json["checkpoint_selection"]["selected_update_idx"])

    df_all = pd.concat(dfs, ignore_index=True)
    grp = df_all.groupby("update")
    x_m = grp["control_steps"].mean().to_numpy() / 1.0e6

    # Panel A: Survival time per seed + mean + selected checkpoints
    ax1 = axes[0, 0]
    for idx, (s, df) in enumerate(zip(seeds, dfs)):
        xm_s = df["control_steps"].to_numpy() / 1.0e6
        ax1.plot(xm_s, df["mean_survival_s"], color=SEED_COLORS[idx % len(SEED_COLORS)], lw=1.2, alpha=0.55, label=f"seed={s} (選出 u={sel_updates[s]})")
        su = sel_updates[s]
        sub_u = df[df["update"] == su]
        if not sub_u.empty:
            ax1.scatter(sub_u["control_steps"] / 1.0e6, sub_u["mean_survival_s"], color=SEED_COLORS[idx % len(SEED_COLORS)], s=34, zorder=5, edgecolor="white", lw=0.7)
    surv_mean = grp["mean_survival_s"].mean().to_numpy()
    ax1.plot(x_m, surv_mean, color="#142e40", lw=2.3, label="5シード平均")
    ax1.axhline(10.005, color="#8a99a4", lw=1.0, ls=":")
    ax1.set_xlabel(r"制御ステップ数  ($\times 10^6$)")
    ax1.set_ylabel("平均生存時間  (s)")
    ax1.set_title("エピソード平均生存時間と検証シード(50..54)選出点", loc="left", fontsize=11.5, weight="bold")
    ax1.grid(True, color="#e6edf1")
    ax1.legend(loc="best", fontsize=8.0, ncol=2, frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Step forward velocity vx (mean ± SD across seeds)
    ax2 = axes[0, 1]
    for idx, (s, df) in enumerate(zip(seeds, dfs)):
        ax2.plot(df["control_steps"] / 1.0e6, df["step_mean_vx_mps"], color=SEED_COLORS[idx % len(SEED_COLORS)], lw=1.1, alpha=0.45)
    vx_mean = grp["step_mean_vx_mps"].mean().to_numpy()
    vx_sd = grp["step_mean_vx_mps"].std(ddof=0).fillna(0.0).to_numpy()
    ax2.plot(x_m, vx_mean, color="#3758ab", lw=2.3, label="ロールアウト平均 vx (5シード平均)")
    ax2.fill_between(x_m, vx_mean - vx_sd, vx_mean + vx_sd, color="#3758ab", alpha=0.16, label="±1 SD")
    ax2.axhline(1.0, color="#00796c", lw=1.3, ls="--", label="目標速度 v* = 1.0 m/s")
    ax2.axhspan(0.8, 1.2, color="#00796c", alpha=0.07, label="歩行候補速度帯 [0.8, 1.2] m/s")
    ax2.set_xlabel(r"制御ステップ数  ($\times 10^6$)")
    ax2.set_ylabel("前進速度  vx  (m/s)")
    ax2.set_title("前進速度の学習推移（立位停滞監視閾値 0.15 m/s）", loc="left", fontsize=11.5, weight="bold")
    ax2.grid(True, color="#e6edf1")
    ax2.legend(loc="best", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.9)

    # Panel C: Decomposed reward items (5-seed mean)
    ax3 = axes[1, 0]
    ax3.plot(x_m, grp["step_mean_rew_total"].mean(), color="#142e40", lw=2.2, label="合計報酬 r_total")
    ax3.plot(x_m, grp["step_mean_rew_vel"].mean(), color="#3758ab", lw=2.0, label="速度項 w_vel·r_vel")
    ax3.plot(x_m, grp["step_mean_rew_alive"].mean(), color="#00796c", lw=1.8, label="生存項 w_alive·r_alive")
    ax3.plot(x_m, -grp["step_mean_cost_ctrl"].mean(), color="#bd5029", lw=1.5, ls="--", label="駆動罰 −w_ctrl·c_ctrl")
    ax3.plot(x_m, -grp["step_mean_cost_rate"].mean(), color="#7b5ea7", lw=1.5, ls=":", label="変化率罰 −w_rate·c_rate")
    ax3.set_xlabel(r"制御ステップ数  ($\times 10^6$)")
    ax3.set_ylabel("1制御ステップあたり平均値")
    ax3.set_title("報酬項目別推移（5シード平均）", loc="left", fontsize=11.5, weight="bold")
    ax3.grid(True, color="#e6edf1")
    ax3.legend(loc="best", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.9)

    # Panel D: True contact-point tangential slip vs spherical foot-center horizontal translation
    ax4 = axes[1, 1]
    slip_m = grp["mean_foot_slip_m"].mean().to_numpy()
    ctr_m = grp["mean_foot_center_trans_m"].mean().to_numpy()
    alt_td = grp["mean_alt_td"].mean().to_numpy()
    ax4_r = ax4.twinx()
    l1 = ax4.plot(x_m, slip_m, color="#bd5029", lw=2.2, label="接触点実滑り距離 (m)")
    l2 = ax4.plot(x_m, ctr_m, color="#c48a17", lw=1.8, ls="--", label="足中心水平移動量 [転がり含む] (m)")
    l3 = ax4_r.plot(x_m, alt_td, color="#00796c", lw=1.8, ls="-.", label="交互接地遷移回数 (右軸)")
    ax4.set_xlabel(r"制御ステップ数  ($\times 10^6$)")
    ax4.set_ylabel("接地中の積算移動距離  (m)")
    ax4_r.set_ylabel("1エピソードあたり交互接地回数", color="#00796c")
    ax4.set_title("球形足の実滑り距離 vs 足中心移動量・交互接地回数", loc="left", fontsize=11.5, weight="bold")
    ax4.grid(True, color="#e6edf1")
    lns = l1 + l2 + l3
    ax4.legend(lns, [l.get_label() for l in lns], loc="best", fontsize=8.2, frameon=True, facecolor="white")

    out_path = V01_DIR / "figures" / "p1_training_5seeds_curves.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=165)
    plt.close(fig)
    return out_path


def plot_p1_cross_condition_transfer(eval_dir: Path = V01_DIR / "results" / "p1_eval") -> Path:
    df_sc = pd.read_csv(eval_dir / "p1_seed_level_aggregates.csv")
    df_cs = pd.read_csv(eval_dir / "p1_condition_summary_table.csv").set_index("eval_condition").loc[COND_ORDER].reset_index()
    df_ep = pd.read_csv(eval_dir / "p1_all_episodes_300.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6))
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.09, top=0.82, wspace=0.22, hspace=0.35)

    fig.text(
        0.07,
        0.945,
        "Gait Study   /   v0.1   P1 Frozen-Controller Transfer         素体 B0   •   M1凍結方策 → M0..M5 ゼロショット対評価 (300 試行)",
        color="#007b75",
        weight="bold",
        fontsize=12.5,
    )
    fig.text(
        0.07,
        0.885,
        "同じ制御器で何が変わるか：歩行成立率・定常速度・歩隔と外旋・実滑りと機械仕事",
        weight="bold",
        fontsize=17.5,
    )

    x_idx = np.arange(len(COND_ORDER))

    # Panel A: Gait establishment rate vs SPEC §4 separated steady running/hopping completion rate
    ax1 = axes[0, 0]
    rates = df_cs["gait_pass_rate_mean"].to_numpy() * 100.0
    steady_rates = (
        df_sc.assign(steady_rate=df_sc["n_steady_reached"] / df_sc["n_eval_episodes"])
        .groupby("eval_condition")["steady_rate"]
        .mean()
        .reindex(COND_ORDER)
        .to_numpy()
        * 100.0
    )
    ax1.bar(
        x_idx - 0.18,
        rates,
        color="#142e40",
        alpha=0.82,
        width=0.34,
        label="厳密歩行成立率 [30ms非接地なし]",
    )
    bars_run = ax1.bar(
        x_idx + 0.18,
        steady_rates,
        color=[COND_COLORS[c] for c in COND_ORDER],
        alpha=0.68,
        width=0.34,
        edgecolor="#142e40",
        lw=0.8,
        ls="--",
        label="分離集計：走行・跳躍系 定常到達率",
    )
    for xi, val in zip(x_idx - 0.18, rates):
        ax1.text(xi, val + 2.0, f"{val:.0f}%", ha="center", va="bottom", fontsize=8.0, color="#142e40", weight="bold")
    for b, val in zip(bars_run, steady_rates):
        ax1.text(b.get_x() + b.get_width() / 2.0, min(104.0, val + 2.0), f"{val:.0f}%", ha="center", va="bottom", fontsize=8.0, color="#00796c", weight="bold")
    ax1.set_xticks(x_idx, COND_ORDER)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("比率  (%)")
    ax1.set_title("主指標①：厳密歩行成立率と分離集計（走行・跳躍系）到達率", loc="left", fontsize=11.5, weight="bold")
    ax1.grid(axis="y", color="#e6edf1")
    ax1.legend(loc="center right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Survival time & steady-state forward velocity (NaN-excluded steady episodes)
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    w_bar = 0.34
    surv_m = df_cs["survival_s_mean"].to_numpy()
    surv_sd = df_cs["survival_s_sd"].fillna(0.0).to_numpy()
    vx_m = df_cs["vx_steady_mps_mean"].to_numpy()
    vx_sd = df_cs["vx_steady_mps_sd"].fillna(0.0).to_numpy()
    b1 = ax2.bar(x_idx - w_bar / 2, surv_m, width=w_bar, yerr=surv_sd, capsize=3, color="#00796c", alpha=0.82, label="平均生存時間 (s)")
    vx_plot = np.where(np.isfinite(vx_m), vx_m, 0.0)
    b2 = ax2_r.bar(x_idx + w_bar / 2, vx_plot, width=w_bar, yerr=np.where(np.isfinite(vx_m), vx_sd, 0.0), capsize=3, color="#3758ab", alpha=0.82, label="定常前進速度 vx_steady (m/s)")
    ax2_r.axhline(1.0, color="#3758ab", lw=1.1, ls="--", alpha=0.7)
    ax2.set_xticks(x_idx, COND_ORDER)
    ax2.set_ylabel("平均生存時間  (s)", color="#00796c")
    ax2_r.set_ylabel("定常前進速度  (m/s)  [未到達はNaN除外]", color="#3758ab")
    ax2.set_title("条件別の平均生存時間と定常区間前進速度", loc="left", fontsize=11.5, weight="bold")
    ax2.grid(axis="y", color="#e6edf1")
    ax2.legend([b1, b2], ["平均生存時間 (s)", "定常前進速度 vx_steady (m/s)"], loc="lower right", fontsize=8.3, frameon=True, facecolor="white")

    # Panel C: Step width (歩隔, primary shape metric) and Toe-out / Hip external rotation
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    sw_cm = df_cs["step_width_gait_m_mean"].to_numpy() * 100.0
    sw_sd_cm = df_cs["step_width_gait_m_sd"].fillna(0.0).to_numpy() * 100.0
    sw_all_grp = df_sc.groupby("eval_condition")["step_width_all_steady_m"]
    sw_all_cm = sw_all_grp.mean().reindex(COND_ORDER).to_numpy() * 100.0
    sw_all_sd_cm = sw_all_grp.std(ddof=1).fillna(0.0).reindex(COND_ORDER).to_numpy() * 100.0
    use_gait_sw = np.any(np.isfinite(sw_cm))
    use_sw = sw_cm if use_gait_sw else sw_all_cm
    use_sw_sd = sw_sd_cm if use_gait_sw else sw_all_sd_cm
    sw_lbl = "歩隔 step width (cm)" if use_gait_sw else "歩隔 step width [定常分離集計] (cm)"
    ax3.bar(x_idx, use_sw, width=0.46, yerr=use_sw_sd, capsize=3, color="#142e40", alpha=0.76, label=sw_lbl)

    toe_deg = df_cs["toe_out_gait_deg_mean"].to_numpy()
    hip_deg = df_cs["hip_ext_rot_gait_deg_mean"].to_numpy()
    if not np.any(np.isfinite(toe_deg)):
        # Aggregate within train_seed first across steady-window episodes
        ep_st = df_ep[df_ep["steady_window_reached"].astype(bool)]
        toe_by_sc = ep_st.groupby(["train_seed", "eval_condition"])["toe_out_mean_rad"].mean() * (180.0 / math.pi)
        hip_by_sc = ep_st.groupby(["train_seed", "eval_condition"])["hip_ext_rot_mean_rad"].mean() * (180.0 / math.pi)
        toe_deg = toe_by_sc.groupby("eval_condition").mean().reindex(COND_ORDER).to_numpy()
        hip_deg = hip_by_sc.groupby("eval_condition").mean().reindex(COND_ORDER).to_numpy()

    if np.any(np.isfinite(toe_deg)):
        ax3_r.plot(x_idx, toe_deg, color="#bd5029", marker="s", lw=1.9, label="足先角 toe-out [定常] (°)")
    if np.any(np.isfinite(hip_deg)):
        ax3_r.plot(x_idx, hip_deg, color="#7b5ea7", marker="^", lw=1.9, ls="--", label="股関節外旋 [定常] (°)")
    ax3.set_xticks(x_idx, COND_ORDER)
    ax3.set_ylabel("歩隔  (cm)")
    ax3_r.set_ylabel("外向き角度  (°)", color="#bd5029")
    ax3.set_title("主指標②：歩隔と足先角・股関節外旋（定常交互接地試行）", loc="left", fontsize=11.5, weight="bold")
    ax3.grid(axis="y", color="#e6edf1")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.92)

    # Panel D: True contact-point slip vs Foot-center translation & Mechanical Cost of Transport
    ax4 = axes[1, 1]
    ax4_r = ax4.twinx()
    slip_m = df_cs["true_foot_slip_m_mean"].to_numpy()
    ctr_m = df_cs["foot_center_trans_m_mean"].to_numpy()
    cot_m = df_cs["cot_mech_mean"].to_numpy()
    ax4.bar(x_idx - w_bar / 2, slip_m, width=w_bar, color="#bd5029", alpha=0.85, label="接触点実滑り距離 (m)")
    ax4.bar(x_idx + w_bar / 2, ctr_m, width=w_bar, color="#c48a17", alpha=0.72, label="足中心移動量 [転がり含む] (m)")
    if np.any(np.isfinite(cot_m)):
        ax4_r.plot(x_idx, cot_m, color="#142e40", marker="o", lw=2.0, label="無次元機械仕事 CoT_mech (右軸)")
    ax4.set_xticks(x_idx, COND_ORDER)
    ax4.set_ylabel("1エピソードあたり距離  (m)")
    ax4_r.set_ylabel(r"無次元正機械仕事  $W_+ / (Mg \cdot \Delta x)$")
    ax4.set_title("実滑り距離 vs 足中心移動量・無次元正機械仕事", loc="left", fontsize=11.5, weight="bold")
    ax4.grid(axis="y", color="#e6edf1")
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="best", fontsize=8.0, frameon=True, facecolor="white")

    out_path = V01_DIR / "figures" / "p1_cross_condition_transfer.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=165)
    plt.close(fig)
    return out_path


def plot_p1_moments_openloop_and_natupy(eval_dir: Path = V01_DIR / "results" / "p1_eval") -> Path:
    df_cs = pd.read_csv(eval_dir / "p1_condition_summary_table.csv").set_index("eval_condition").loc[COND_ORDER].reset_index()
    df_oli = pd.read_csv(eval_dir / "p1_openloop_interaction_by_seed.csv")

    # Pick representative seed with longest common 4-cond prefall window for 1ms open-loop plot
    rep_seed = int(df_oli.sort_values("common_4cond_prefall_duration_s", ascending=False).iloc[0]["train_seed"])
    df_pel = pd.read_csv(eval_dir / f"openloop_pelvis_1ms_seed{rep_seed}.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6))
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.09, top=0.82, wspace=0.22, hspace=0.35)

    fig.text(
        0.07,
        0.945,
        "Gait Study   /   v0.1   P1 Reaction Mechanics & NatuPy 1ms         素体 B0   •   重心まわり反力モーメント・同一トルク再生・NatuPy接続波形",
        color="#007b75",
        weight="bold",
        fontsize=12.5,
    )
    fig.text(
        0.07,
        0.885,
        "取付反力モーメントの相殺検証・同時刻骨盤ベクトル交互作用・胸郭 1 ms 加速度出力",
        weight="bold",
        fontsize=17.5,
    )

    # Panel A: Whole-body CoM-referenced dynamic reaction moments (M1..M5)
    ax1 = axes[0, 0]
    load_conds = ["M1", "M2", "M3", "M4", "M5"]
    sub_m = df_cs[df_cs["eval_condition"].isin(load_conds)].set_index("eval_condition").loc[load_conds]
    xm = np.arange(len(load_conds))
    wb = 0.25
    mc = np.nan_to_num(sub_m["chest_mom_3d_rms_nm_mean"].to_numpy(), nan=0.0)
    mg = np.nan_to_num(sub_m["glute_mom_3d_rms_nm_mean"].to_numpy(), nan=0.0)
    mt = np.nan_to_num(sub_m["total_mom_3d_rms_nm_mean"].to_numpy(), nan=0.0)
    ax1.bar(xm - wb, mc, width=wb, color="#00796c", alpha=0.85, label="胸部反力モーメント RMS (N·m)")
    ax1.bar(xm, mg, width=wb, color="#3758ab", alpha=0.85, label="臀部反力モーメント RMS (N·m)")
    ax1.bar(xm + wb, mt, width=wb, color="#bd5029", alpha=0.85, label="合成モーメント RMS (N·m)")
    ax1.set_xticks(xm, load_conds)
    ax1.set_ylabel("全身重心まわり動的モーメント RMS  (N·m)")
    ax1.set_title("全身重心まわりの取付反力モーメント（胸部・臀部・合成）", loc="left", fontsize=11.5, weight="bold")
    ax1.grid(axis="y", color="#e6edf1")
    ax1.legend(loc="best", fontsize=8.2, frameon=True, facecolor="white")

    # Panel B: Movable load relative displacements (mm) across M2..M5
    ax2 = axes[0, 1]
    mov_conds = ["M2", "M3", "M4", "M5"]
    sub_d = df_cs[df_cs["eval_condition"].isin(mov_conds)].set_index("eval_condition").loc[mov_conds]
    xd = np.arange(len(mov_conds))
    cd_mm = np.nan_to_num(sub_d["chest_disp_rms_mm_mean"].to_numpy(), nan=0.0)
    gd_mm = np.nan_to_num(sub_d["glute_disp_rms_mm_mean"].to_numpy(), nan=0.0)
    ax2.bar(xd - 0.18, cd_mm, width=0.34, color="#00796c", alpha=0.85, label="胸部相対変位 RMS (mm)")
    ax2.bar(xd + 0.18, gd_mm, width=0.34, color="#3758ab", alpha=0.85, label="臀部相対変位 RMS (mm)")
    ax2.set_xticks(xd, mov_conds)
    ax2.set_ylabel("親局所フレームからの変位 RMS  (mm)")
    ax2.set_title("定常歩行中の胸部・臀部 3軸相対変位振幅", loc="left", fontsize=11.5, weight="bold")
    ax2.grid(axis="y", color="#e6edf1")
    ax2.legend(loc="best", fontsize=8.5, frameon=True, facecolor="white")

    # Panel C: Open-loop 134-step (2.010 s) identical-torque replay synchronized pelvis divergence & interaction
    ax3 = axes[1, 0]
    t_ol = df_pel["time_rel_s"].to_numpy()
    p_m1 = df_pel[["p_M1_x_m", "p_M1_y_m", "p_M1_z_m"]].to_numpy()
    for cid, col, ls in (("M2", "#00796c", "-"), ("M3", "#3758ab", "-"), ("M4", "#bd5029", "-"), ("M5", "#7b5ea7", "--")):
        p_c = df_pel[[f"p_{cid}_x_m", f"p_{cid}_y_m", f"p_{cid}_z_m"]].to_numpy()
        dev_mm = np.linalg.norm(p_c - p_m1, axis=1) * 1000.0
        ax3.plot(t_ol, dev_mm, color=col, lw=1.6, ls=ls, label=f"‖p_{cid}(t) − p_M1(t)‖")
    ax3.plot(
        t_ol,
        df_pel["interaction_norm_mm"].to_numpy(),
        color="#142e40",
        lw=2.3,
        label="同時刻交互作用 ‖p_M4−p_M2−p_M3+p_M1‖",
    )
    c4_mask = df_pel["in_common_4cond_prefall"].to_numpy(dtype=bool)
    if np.any(c4_mask):
        t_c4_end = float(t_ol[c4_mask][-1])
        ax3.axvspan(0.0, t_c4_end, color="#00796c", alpha=0.08, label=f"4条件共通非転倒区間 (0..{t_c4_end:.2f}s)")
    ax3.set_xlabel("同一トルク再生 経過時間  (s)")
    ax3.set_ylabel("骨盤位置ベクトル差ノルム  (mm)")
    ax3.set_title(f"同一トルク再生 (134 step = 2.010 s, 代表 seed={rep_seed})", loc="left", fontsize=11.5, weight="bold")
    ax3.grid(True, color="#e6edf1")
    ax3.legend(loc="best", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9)

    # Panel D: NatuPy 1 ms thorax local proper acceleration & angular acceleration sample
    ax4 = axes[1, 1]
    sample_m4 = eval_dir / "natupy_sample_1ms_M4_steady_1s.csv"
    sample_fb = eval_dir / "natupy_sample_1ms_fallback.csv"
    if sample_m4.exists():
        df_np = pd.read_csv(sample_m4)
        t_np = df_np["time_s"].to_numpy()
        ax4_r = ax4.twinx()
        l1 = ax4.plot(t_np, df_np["torso_proper_acc_local_mps2_z"], color="#00796c", lw=1.5, label="胸郭固有加速度 a_proper,z (m/s²)")
        l2 = ax4.plot(t_np, df_np["torso_linacc_local_mps2_x"], color="#3758ab", lw=1.3, alpha=0.85, label="胸郭並進加速度 a_local,x (m/s²)")
        al_norm = np.sqrt(
            df_np["torso_angacc_local_rads2_x"] ** 2
            + df_np["torso_angacc_local_rads2_y"] ** 2
            + df_np["torso_angacc_local_rads2_z"] ** 2
        )
        l3 = ax4_r.plot(t_np, al_norm, color="#bd5029", lw=1.2, alpha=0.75, label="胸郭角加速度ノルム ‖α_local‖ (rad/s²)")
        ax4.set_xlabel("定常区間 時刻  (s)   [1 ms = 1000 Hz サンプリング]")
        ax4.set_ylabel("胸郭局所並進加速度  (m/s²)")
        ax4_r.set_ylabel("胸郭局所角加速度  (rad/s²)", color="#bd5029")
        lns = l1 + l2 + l3
        ax4.legend(lns, [l.get_label() for l in lns], loc="upper right", fontsize=7.9, frameon=True, facecolor="white")
    elif sample_fb.exists():
        df_np = pd.read_csv(sample_fb)
        ax4.plot(df_np["time_s"], df_np["torso_linacc_local_z_mps2"], color="#00796c", lw=1.5, label="a_local,z (m/s²)")
        ax4.set_xlabel("時刻 (s) [1 ms]")
        ax4.set_ylabel("胸郭並進加速度 (m/s²)")
        ax4.legend(loc="best", fontsize=8.2)
    ax4.set_title("NatuPy 接続用 1 ms 胸郭局所加速度・角加速度波形（M4 定常1秒抜粋）", loc="left", fontsize=11.5, weight="bold")
    ax4.grid(True, color="#e6edf1")

    out_path = V01_DIR / "figures" / "p1_moments_openloop_and_natupy.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=165)
    plt.close(fig)
    return out_path


def generate_all_p1_figures() -> list[Path]:
    return [
        plot_p1_training_curves(),
        plot_p1_cross_condition_transfer(),
        plot_p1_moments_openloop_and_natupy(),
    ]


if __name__ == "__main__":
    for p in generate_all_p1_figures():
        print(f"[gait-v01 P1 plot] saved {p.relative_to(V01_DIR)}", flush=True)
