"""Plot P1 seed=0 smoke test diagnostics (reward breakdown, survival/speed, slip/touchdowns, open-loop replay)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from generate_models import V01_DIR

plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 10.5,
        "axes.edgecolor": "#bac6cf",
        "text.color": "#142e40",
        "ytick.color": "#455c6a",
        "xtick.color": "#455c6a",
    }
)


def plot_smoke_diagnostics(smoke_dir: Path | None = None) -> Path:
    if smoke_dir is None:
        smoke_dir = V01_DIR / "results" / "p1_smoke_seed0"
    df_tr = pd.read_csv(smoke_dir / "training_log.csv")
    df_rp = pd.read_csv(smoke_dir / "openloop_replay_134steps.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.4))
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.09, top=0.82, wspace=0.22, hspace=0.34)

    fig.text(
        0.07,
        0.945,
        "Gait Study   /   v0.1   P1 Smoke (seed=0)         素体 B0   •   M1   •   25 更新 (204,800 制御ステップ)",
        color="#007b75",
        weight="bold",
        fontsize=13,
    )
    fig.text(
        0.07,
        0.885,
        "P1 スモーク試験：報酬項目別推移・生存時間と前進速度・接地と足滑り・同一トルク再生",
        weight="bold",
        fontsize=18,
    )

    x_k = df_tr["control_steps"] / 1000.0

    # Panel 1: Reward components per control step
    ax1 = axes[0, 0]
    ax1.plot(x_k, df_tr["step_mean_rew_total"], color="#142e40", lw=2.2, label="合計報酬 r_total")
    ax1.plot(x_k, df_tr["step_mean_rew_alive"], color="#00796c", lw=1.8, label="生存項 w_alive·r_alive")
    ax1.plot(x_k, df_tr["step_mean_rew_vel"], color="#3758ab", lw=1.8, label="速度項 w_vel·r_vel")
    ax1.plot(x_k, -df_tr["step_mean_cost_ctrl"], color="#bd5029", lw=1.5, ls="--", label="駆動罰 −w_ctrl·c_ctrl")
    ax1.plot(x_k, -df_tr["step_mean_cost_rate"], color="#7b5ea7", lw=1.5, ls=":", label="変化率罰 −w_rate·c_rate")
    ax1.set_xlabel("制御ステップ数  (×10³)")
    ax1.set_ylabel("1制御ステップあたり平均値")
    ax1.set_title("報酬項目別推移（立位局所収束・速度勾配監視）", loc="left", fontsize=11.5, weight="bold")
    ax1.grid(True, color="#e6edf1")
    ax1.legend(loc="best", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)

    # Panel 2: Mean episode survival time & forward velocity
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    l1 = ax2.plot(x_k, df_tr["mean_survival_s"], color="#00796c", lw=2.2, label="平均生存時間 (s)")
    l2 = ax2_r.plot(x_k, df_tr["step_mean_vx_mps"], color="#3758ab", lw=2.0, label="平均前進速度 vx (m/s)")
    l3 = ax2_r.plot(x_k, df_tr["step_max_vx_mps"], color="#3758ab", lw=1.2, ls="--", alpha=0.65, label="最大瞬間 vx (m/s)")
    ax2_r.axhline(0.0, color="#89979e", lw=0.9)
    ax2.set_xlabel("制御ステップ数  (×10³)")
    ax2.set_ylabel("平均生存時間  (s)", color="#00796c")
    ax2_r.set_ylabel("前進速度  vx  (m/s)", color="#3758ab")
    ax2.set_title("エピソード生存時間と前進速度の推移", loc="left", fontsize=11.5, weight="bold")
    ax2.grid(True, color="#e6edf1")
    lines = l1 + l2 + l3
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    # Panel 3: Touchdown counts & foot slip distance
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    p1 = ax3.plot(x_k, df_tr["mean_left_td"] + df_tr["mean_right_td"], color="#142e40", lw=2.0, label="左右合計接地回数")
    p2 = ax3.plot(x_k, df_tr["mean_alt_td"], color="#00796c", lw=1.8, ls="--", label="交互接地遷移回数")
    p3 = ax3_r.plot(x_k, df_tr["mean_foot_slip_m"], color="#bd5029", lw=2.0, label="接地中合計足滑り距離 (m)")
    ax3.set_xlabel("制御ステップ数  (×10³)")
    ax3.set_ylabel("1エピソードあたり接地回数")
    ax3_r.set_ylabel("足滑り積算距離  (m)", color="#bd5029")
    ax3.set_title("接地回数・交互遷移と足滑り距離（1 ms 単位積算）", loc="left", fontsize=11.5, weight="bold")
    ax3.grid(True, color="#e6edf1")
    plines = p1 + p2 + p3
    ax3.legend(plines, [ln.get_label() for ln in plines], loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    # Panel 4: 134-step (2.010 s) Open-loop identical-torque replay pelvic divergence vs M1
    ax4 = axes[1, 1]
    conds = df_rp["condition_id"].tolist()
    devs = df_rp["max_pelvis_pos_diff_vs_M1_mm"].to_numpy()
    colors = ["#8a99a4" if c == "M0" else ("#142e40" if c == "M1" else "#3758ab") for c in conds]
    bars = ax4.bar(conds, devs, color=colors, alpha=0.82, width=0.56)
    for bar, val in zip(bars, devs):
        ax4.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(devs.max() * 0.02, 0.2),
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=9.0,
        )
    ax4.set_xlabel("身体条件  (M1 の 134 制御ステップ = 2.010 s トルク列を再生)")
    ax4.set_ylabel("M1 に対する骨盤位置最大乖離  (mm)")
    ax4.set_title("同一トルク再生（ctrl差=0, 実駆動トルク差=0 確認済）", loc="left", fontsize=11.5, weight="bold")
    ax4.grid(axis="y", color="#e6edf1")

    out_fig = V01_DIR / "figures" / "p1_smoke_seed0_diagnostics.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=165)
    plt.close(fig)
    return out_fig


if __name__ == "__main__":
    out = plot_smoke_diagnostics()
    print(f"[gait-v01] saved smoke diagnostics plot: {out.relative_to(V01_DIR)}")
