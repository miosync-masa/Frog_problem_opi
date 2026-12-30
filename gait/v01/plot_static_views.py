"""Generate orthographic static geometry views (top, front, side) and P0 dynamics summary plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import mujoco
import numpy as np
import pandas as pd

from generate_models import V01_DIR, load_config
from observables import compute_whole_body_com_and_locked_inertia

plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 11,
        "axes.edgecolor": "#bac6cf",
        "text.color": "#142e40",
        "ytick.color": "#455c6a",
        "xtick.color": "#455c6a",
    }
)


def _capsule_world_endpoints(model: mujoco.MjModel, data: mujoco.MjData, gid: int) -> tuple[np.ndarray, np.ndarray, float]:
    radius = float(model.geom_size[gid, 0])
    half_len = float(model.geom_size[gid, 1])
    center = data.geom_xpos[gid].copy()
    rot = data.geom_xmat[gid].reshape(3, 3)
    axis_z = rot[:, 2]
    p1 = center - half_len * axis_z
    p2 = center + half_len * axis_z
    return p1, p2, radius


def _draw_capsule_2d(
    ax: plt.Axes,
    p1_2d: np.ndarray,
    p2_2d: np.ndarray,
    radius: float,
    color: str = "#8a99a4",
    alpha: float = 0.28,
    edge_color: str = "#5b6d7a",
) -> None:
    vec = p2_2d - p1_2d
    length = float(np.linalg.norm(vec))
    if length < 1.0e-9:
        circ = Circle(tuple(p1_2d), radius, facecolor=color, edgecolor=edge_color, alpha=alpha, lw=1.0)
        ax.add_patch(circ)
        return
    u = vec / length
    n = np.array([-u[1], u[0]])
    theta = np.linspace(0.0, np.pi, 25)
    # Semicircle around p2 (+u side) and semicircle around p1 (-u side)
    arc2 = p2_2d[None, :] + radius * (np.outer(np.cos(theta), n) + np.outer(np.sin(theta), u))
    arc1 = p1_2d[None, :] + radius * (np.outer(-np.cos(theta), n) - np.outer(np.sin(theta), u))
    poly = np.vstack([arc2, arc1, arc2[:1]])
    ax.fill(poly[:, 0], poly[:, 1], facecolor=color, alpha=alpha, edgecolor=edge_color, lw=1.0)


def _draw_orthographic_panel(
    ax: plt.Axes,
    model_m0: mujoco.MjModel,
    data_m0: mujoco.MjData,
    model_m4: mujoco.MjModel,
    data_m4: mujoco.MjData,
    cfg: dict[str, Any],
    plane: str,  # "front" (y,z), "side" (x,z), "top" (x,y)
) -> None:
    idx_map = {
        "front": (1, 2, "左右  y  (m)   [左 +y]", "高さ  z  (m)   [上 +z]"),
        "side": (0, 2, "前後  x  (m)   [前 +x]", "高さ  z  (m)   [上 +z]"),
        "top": (0, 1, "前後  x  (m)   [前 +x]", "左右  y  (m)   [左 +y]"),
    }
    ix, iy, xlabel, ylabel = idx_map[plane]

    added_names = {
        "left_chest_geom": ("胸部 L", "#00796c"),
        "right_chest_geom": ("胸部 R", "#00796c"),
        "left_glute_geom": ("臀部 L", "#3758ab"),
        "right_glute_geom": ("臀部 R", "#3758ab"),
    }

    # Draw base humanoid geoms first
    for gid in range(model_m4.ngeom):
        gname = mujoco.mj_id2name(model_m4, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname == "floor" or gname in added_names:
            continue
        gtype = int(model_m4.geom_type[gid])
        if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            p1, p2, r = _capsule_world_endpoints(model_m4, data_m4, gid)
            _draw_capsule_2d(ax, np.array([p1[ix], p1[iy]]), np.array([p2[ix], p2[iy]]), r)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            c = data_m4.geom_xpos[gid]
            r = float(model_m4.geom_size[gid, 0])
            circ = Circle((c[ix], c[iy]), r, facecolor="#8a99a4", edgecolor="#5b6d7a", alpha=0.28, lw=1.0)
            ax.add_patch(circ)

    # Floor line on front/side views
    if plane in ("front", "side"):
        ax.axhline(0.0, color="#6d7d88", lw=1.2, ls="--", zorder=1)

    # Draw added chest and glute spheres + mass centers
    for gname, (label_ja, color) in added_names.items():
        gid = mujoco.mj_name2id(model_m4, mujoco.mjtObj.mjOBJ_GEOM, gname)
        c = data_m4.geom_xpos[gid]
        r = float(model_m4.geom_size[gid, 0])
        circ = Circle(
            (c[ix], c[iy]),
            r,
            facecolor=color,
            edgecolor=color,
            alpha=0.30,
            lw=1.8,
            zorder=4,
        )
        ax.add_patch(circ)
        ax.plot(c[ix], c[iy], "o", color=color, ms=5.5, mec="white", mew=0.8, zorder=6)

    # Draw parent body frames (torso and pelvis origins + local axes)
    axis_colors = {"x": "#d1492f", "y": "#1b8a5a", "z": "#2958a8"}
    axis_len = 0.085
    for bname, ja_tag in (("torso", "胸郭 (torso)"), ("pelvis", "骨盤 (pelvis)")):
        bid = mujoco.mj_name2id(model_m4, mujoco.mjtObj.mjOBJ_BODY, bname)
        orig = data_m4.xpos[bid]
        rot = data_m4.xmat[bid].reshape(3, 3)
        ax.plot(orig[ix], orig[iy], "s", color="#142e40", ms=5.5, zorder=7)
        for col_idx, ax_key in enumerate(("x", "y", "z")):
            tip = orig + axis_len * rot[:, col_idx]
            dx = float(tip[ix] - orig[ix])
            dy = float(tip[iy] - orig[iy])
            if math.hypot(dx, dy) > 1.0e-3:
                ax.annotate(
                    "",
                    xy=(tip[ix], tip[iy]),
                    xytext=(orig[ix], orig[iy]),
                    arrowprops=dict(arrowstyle="->", color=axis_colors[ax_key], lw=1.6, shrinkA=0, shrinkB=0),
                    zorder=7,
                )
        if plane == "side":
            ax.text(orig[ix] + 0.02, orig[iy] + 0.025, ja_tag, fontsize=9.5, weight="bold", color="#142e40")

    # Whole-body CoM markers (M0 vs M1..M5)
    _, com0, _ = compute_whole_body_com_and_locked_inertia(model_m0, data_m0)
    _, com4, _ = compute_whole_body_com_and_locked_inertia(model_m4, data_m4)
    ax.plot(com0[ix], com0[iy], "x", color="#5b6d7a", ms=7, mew=1.8, label="全身重心 M0", zorder=8)
    ax.plot(com4[ix], com4[iy], "*", color="#bd5029", ms=9.5, mec="white", mew=0.5, label="全身重心 M1〜M5", zorder=8)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#e6edf1", lw=0.8)
    ax.set_xlabel(xlabel, labelpad=6)
    ax.set_ylabel(ylabel, labelpad=6)

    if plane == "front":
        ax.set_xlim(0.55, -0.55)  # Anatomical front view: left (+y) on viewer's right, right (-y) on viewer's left
        ax.set_ylim(-0.05, 1.75)
        ax.set_title("正面図 (y–z)  ｜  進行方向 +x から観察", loc="left", fontsize=12, weight="bold", pad=8)
    elif plane == "side":
        ax.set_xlim(-0.45, 0.55)
        ax.set_ylim(-0.05, 1.75)
        ax.set_title("側面図 (x–z)  ｜  左側面 (+y) から観察", loc="left", fontsize=12, weight="bold", pad=8)
    elif plane == "top":
        ax.set_xlim(-0.35, 0.48)
        ax.set_ylim(-0.50, 0.50)
        ax.set_title("上面図 (x–y)  ｜  上方 (+z) から観察", loc="left", fontsize=12, weight="bold", pad=8)


import math


def generate_all_figures() -> list[Path]:
    cfg = load_config()
    models_dir = V01_DIR / "models"
    figures_dir = V01_DIR / "figures"
    results_dir = V01_DIR / "results"
    figures_dir.mkdir(parents=True, exist_ok=True)

    m0 = mujoco.MjModel.from_xml_path(str(models_dir / "M0.xml"))
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)

    m4 = mujoco.MjModel.from_xml_path(str(models_dir / "M4.xml"))
    d4 = mujoco.MjData(m4)
    mujoco.mj_forward(m4, d4)

    saved: list[Path] = []

    # 1. Combined 3-panel orthographic static view
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 6.8))
    fig.subplots_adjust(left=0.055, right=0.975, bottom=0.14, top=0.77, wspace=0.25)
    fig.text(
        0.055,
        0.935,
        "Gait Study   /   v0.1   P0                  MIOSYNC   •   Humanoid-v5   •   M1–M5 基準姿勢配置",
        color="#007b75",
        weight="bold",
        fontsize=13,
    )
    fig.text(
        0.055,
        0.865,
        "親座標（胸郭・骨盤）と左右可動質量（胸部・臀部）の直立静止配置",
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.055,
        0.815,
        "緑球: 胸部 (+0.13, ±0.105, 0) m / 青球: 臀部 (−0.10, ±0.095, 0) m, 半径 0.078 m, 片側 0.50 kg。矢印は親局所軸 (赤+x, 緑+y, 青+z)。",
        fontsize=11,
        color="#455c6a",
    )

    for ax, plane in zip(axes, ("front", "side", "top")):
        _draw_orthographic_panel(ax, m0, d0, m4, d4, cfg, plane)
    axes[2].legend(loc="lower right", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.9)

    out_combo = figures_dir / "static_orthographic.png"
    fig.savefig(out_combo, dpi=165)
    plt.close(fig)
    saved.append(out_combo)

    # 2. Individual Front, Side, Top views
    for plane, fname in (("front", "view_front.png"), ("side", "view_side.png"), ("top", "view_top.png")):
        fig_s, ax_s = plt.subplots(1, 1, figsize=(6.2, 6.6))
        fig_s.subplots_adjust(left=0.15, right=0.95, bottom=0.12, top=0.88)
        _draw_orthographic_panel(ax_s, m0, d0, m4, d4, cfg, plane)
        ax_s.legend(loc="best", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.9)
        p_out = figures_dir / fname
        fig_s.savefig(p_out, dpi=165)
        plt.close(fig_s)
        saved.append(p_out)

    # 3. P0 Dynamics Verification Plot (Free-Decay Time Series & Floating-Base Action-Reaction)
    traces_csv = results_dir / "p0_sample_traces.csv"
    if traces_csv.exists():
        df_tr = pd.read_csv(traces_csv)
        fig_d, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.2, 5.8))
        fig_d.subplots_adjust(left=0.07, right=0.96, bottom=0.16, top=0.77, wspace=0.24)
        fig_d.text(
            0.07,
            0.925,
            "Gait Study   /   v0.1   P0                  MuJoCo 時系列検証（自由減衰・刻み幅一致・浮遊反作用）",
            color="#007b75",
            weight="bold",
            fontsize=13,
        )
        fig_d.text(
            0.07,
            0.845,
            "親固定の自由減衰応答と、無重力浮遊試験における親ボディへの反作用伝達",
            weight="bold",
            fontsize=18,
        )

        # Left panel: Free decay M4 vs M5 & 1ms vs 0.5ms
        sub_m4_1 = df_tr.query(
            "trace_type == 'free_decay' and condition_id == 'M4' and joint_name == 'left_chest_z' and abs(dt_s - 0.001) < 1e-9"
        )
        sub_m4_05 = df_tr.query(
            "trace_type == 'free_decay' and condition_id == 'M4' and joint_name == 'left_chest_z' and abs(dt_s - 0.0005) < 1e-9"
        )
        sub_m5_1 = df_tr.query(
            "trace_type == 'free_decay' and condition_id == 'M5' and joint_name == 'left_chest_z' and abs(dt_s - 0.001) < 1e-9"
        )
        ax_a.axhline(0.0, color="#89979e", lw=1.0)
        ax_a.plot(sub_m4_1["time_s"], sub_m4_1["q_mm"], color="#00796c", lw=2.2, label="M4 胸部 z (3.60 Hz, dt=1 ms)")
        ax_a.plot(
            sub_m4_05["time_s"],
            sub_m4_05["q_mm"],
            "--",
            color="#142e40",
            lw=1.3,
            label="M4 胸部 z (dt=0.5 ms 重ね描き)",
        )
        ax_a.plot(
            sub_m5_1["time_s"],
            sub_m5_1["q_mm"],
            color="#bd5029",
            lw=1.8,
            alpha=0.88,
            label="M5 支持強化 z (k×2 → 5.09 Hz, dt=1 ms)",
        )
        ax_a.set_xlim(0.0, 1.2)
        ax_a.set_xlabel("時間  (s)")
        ax_a.set_ylabel("平衡位置からの変位  q  (mm)")
        ax_a.set_title("親固定・1 mm 初期変位からの自由減衰 (ζ = 0.15)", loc="left", fontsize=12, weight="bold")
        ax_a.grid(True, color="#e6edf1")
        ax_a.legend(loc="upper right", fontsize=9.5, frameon=False)

        # Right panel: Floating-base reaction parent velocity response
        sub_rc = df_tr.query(
            "trace_type == 'floating_reaction' and condition_id == 'M4' and joint_name == 'left_chest_x'"
        )
        sub_rg = df_tr.query(
            "trace_type == 'floating_reaction' and condition_id == 'M4' and joint_name == 'left_glute_x'"
        )
        ax_b.axhline(0.0, color="#89979e", lw=1.0)
        ax_b.plot(
            sub_rc["time_s"],
            sub_rc["aux_value"],
            color="#00796c",
            lw=2.1,
            label="左胸部 +10 mm 解放 → 胸郭(torso) 前後速度 (mm/s)",
        )
        ax_b.plot(
            sub_rg["time_s"],
            sub_rg["aux_value"],
            color="#3758ab",
            lw=2.1,
            label="左臀部 +10 mm 解放 → 骨盤(pelvis) 前後速度 (mm/s)",
        )
        ax_b.set_xlim(0.0, 1.0)
        ax_b.set_xlabel("時間  (s)")
        ax_b.set_ylabel("親ボディ重心速度の軸方向成分  (mm/s)")
        ax_b.set_title("無重力・浮遊基部での反作用応答（全運動量保存）", loc="left", fontsize=12, weight="bold")
        ax_b.grid(True, color="#e6edf1")
        ax_b.legend(loc="upper right", fontsize=9.5, frameon=False)

        p_dyn = figures_dir / "p0_dynamics_verification.png"
        fig_d.savefig(p_dyn, dpi=165)
        plt.close(fig_d)
        saved.append(p_dyn)

    return saved


if __name__ == "__main__":
    paths = generate_all_figures()
    for p in paths:
        print(f"[gait-v01] saved figure: {p.relative_to(V01_DIR)}")
