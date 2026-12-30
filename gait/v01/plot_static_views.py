"""Generate orthographic static geometry views (top, front, side), P0 dynamics plots, and P0.1 Option C clearance plots."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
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


def _capsule_world_endpoints(
    model: mujoco.MjModel, data: mujoco.MjData, gid: int
) -> tuple[np.ndarray, np.ndarray, float]:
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
    lw: float = 1.0,
    ls: str = "-",
) -> None:
    vec = p2_2d - p1_2d
    length = float(np.linalg.norm(vec))
    if length < 1.0e-9:
        circ = Circle(
            tuple(p1_2d),
            radius,
            facecolor=color,
            edgecolor=edge_color,
            alpha=alpha,
            lw=lw,
            ls=ls,
        )
        ax.add_patch(circ)
        return
    u = vec / length
    n = np.array([-u[1], u[0]])
    theta = np.linspace(0.0, np.pi, 31)
    arc2 = p2_2d[None, :] + radius * (np.outer(np.cos(theta), n) + np.outer(np.sin(theta), u))
    arc1 = p1_2d[None, :] + radius * (np.outer(-np.cos(theta), n) - np.outer(np.sin(theta), u))
    poly = np.vstack([arc2, arc1, arc2[:1]])
    ax.fill(poly[:, 0], poly[:, 1], facecolor=color, alpha=alpha, edgecolor="none")
    ax.plot(poly[:, 0], poly[:, 1], color=edge_color, lw=lw, ls=ls)


def _draw_ellipsoid_or_sphere_2d(
    ax: plt.Axes,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    gid: int,
    ix: int,
    iy: int,
    *,
    facecolor: str,
    edgecolor: str,
    alpha: float,
    lw: float = 1.8,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    gtype = int(model.geom_type[gid])
    c = data.geom_xpos[gid]
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(model.geom_size[gid, 0])
        patch = Circle(
            (c[ix], c[iy]),
            r,
            facecolor=facecolor,
            edgecolor=edgecolor,
            alpha=alpha,
            lw=lw,
            ls=ls,
            zorder=zorder,
        )
        ax.add_patch(patch)
        return

    # Project 3D ellipsoid boundary onto 2D plane (ix, iy) via parametric angle
    rot = data.geom_xmat[gid].reshape(3, 3)
    radii = model.geom_size[gid, :3]
    a_mat = rot @ np.diag(radii)
    proj_2x3 = a_mat[[ix, iy], :]
    # 2x2 shape covariance M = P P^T; boundary is {c_2d + M^{1/2} u : ||u||=1}
    cov = proj_2x3 @ proj_2x3.T
    eigvals, eigvecs = np.linalg.eigh(cov)
    semi = np.sqrt(np.maximum(eigvals, 0.0))
    angle_deg = math.degrees(math.atan2(float(eigvecs[1, 1]), float(eigvecs[0, 1])))
    ell = Ellipse(
        (c[ix], c[iy]),
        width=2.0 * float(semi[1]),
        height=2.0 * float(semi[0]),
        angle=angle_deg,
        facecolor=facecolor,
        edgecolor=edgecolor,
        alpha=alpha,
        lw=lw,
        ls=ls,
        zorder=zorder,
    )
    ax.add_patch(ell)


def _draw_orthographic_panel(
    ax: plt.Axes,
    model_m0: mujoco.MjModel,
    data_m0: mujoco.MjData,
    model_m4: mujoco.MjModel,
    data_m4: mujoco.MjData,
    cfg: dict[str, Any],
    plane: str,
) -> None:
    idx_map = {
        "front": (1, 2, "左右  y  (m)   [左 +y]", "高さ  z  (m)   [上 +z]"),
        "side": (0, 2, "前後  x  (m)   [前 +x]", "高さ  z  (m)   [上 +z]"),
        "top": (0, 1, "前後  x  (m)   [前 +x]", "左右  y  (m)   [左 +y]"),
    }
    ix, iy, xlabel, ylabel = idx_map[plane]

    col_names = {
        "left_chest_geom": "#00796c",
        "right_chest_geom": "#00796c",
        "left_glute_geom": "#3758ab",
        "right_glute_geom": "#3758ab",
    }
    vis_names = {
        "left_chest_vis": "#00796c",
        "right_chest_vis": "#00796c",
        "left_glute_vis": "#3758ab",
        "right_glute_vis": "#3758ab",
    }

    for gid in range(model_m4.ngeom):
        gname = mujoco.mj_id2name(model_m4, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname == "floor" or gname in col_names or gname in vis_names:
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

    if plane in ("front", "side"):
        ax.axhline(0.0, color="#6d7d88", lw=1.2, ls="--", zorder=1)

    # Reference r=78mm visual envelope (dashed thin outline for glutes)
    for gname in ("left_glute_vis", "right_glute_vis"):
        gid = mujoco.mj_name2id(model_m4, mujoco.mjtObj.mjOBJ_GEOM, gname)
        _draw_ellipsoid_or_sphere_2d(
            ax,
            model_m4,
            data_m4,
            gid,
            ix,
            iy,
            facecolor="none",
            edgecolor="#7a90c4",
            alpha=0.85,
            lw=1.1,
            ls="--",
            zorder=3,
        )

    # Active Option C collision shapes + CoM markers
    for gname, color in col_names.items():
        gid = mujoco.mj_name2id(model_m4, mujoco.mjtObj.mjOBJ_GEOM, gname)
        _draw_ellipsoid_or_sphere_2d(
            ax,
            model_m4,
            data_m4,
            gid,
            ix,
            iy,
            facecolor=color,
            edgecolor=color,
            alpha=0.30,
            lw=1.8,
            zorder=4,
        )
        bid = int(model_m4.geom_bodyid[gid])
        com_b = data_m4.xipos[bid]
        ax.plot(com_b[ix], com_b[iy], "o", color=color, ms=5.5, mec="white", mew=0.8, zorder=6)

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

    _, com0, _ = compute_whole_body_com_and_locked_inertia(model_m0, data_m0)
    _, com4, _ = compute_whole_body_com_and_locked_inertia(model_m4, data_m4)
    ax.plot(com0[ix], com0[iy], "x", color="#5b6d7a", ms=7, mew=1.8, label="全身重心 M0", zorder=8)
    ax.plot(com4[ix], com4[iy], "*", color="#bd5029", ms=9.5, mec="white", mew=0.5, label="全身重心 M1〜M5", zorder=8)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#e6edf1", lw=0.8)
    ax.set_xlabel(xlabel, labelpad=6)
    ax.set_ylabel(ylabel, labelpad=6)

    if plane == "front":
        ax.set_xlim(0.55, -0.55)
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


def _generate_option_c_clearance_figure(
    m4: mujoco.MjModel,
    d4: mujoco.MjData,
    results_dir: Path,
    figures_dir: Path,
) -> Path:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.6, 6.1))
    fig.subplots_adjust(left=0.065, right=0.965, bottom=0.15, top=0.76, wspace=0.23)

    fig.text(
        0.065,
        0.93,
        "Gait Study   /   v0.1   P0.1                  素体 B0   •   案C（慣性・可視化・衝突の3層分離）検証",
        color="#007b75",
        weight="bold",
        fontsize=13,
    )
    fig.text(
        0.065,
        0.85,
        "質量中心・慣性テンソルを維持した臀部扁平楕円体による初期貫通の解消",
        weight="bold",
        fontsize=18.5,
    )
    fig.text(
        0.065,
        0.80,
        "左図: 左骨盤・大腿矢状面拡大（破線=P0半径78mm参照球, 実線=案C同心楕円体 39×78×95mm）。右図: 股関節屈伸角に対する大腿表面との最短隙間。",
        fontsize=10.8,
        color="#455c6a",
    )

    # Left panel: Zoomed sagittal (x-z) cross-section around pelvis & left_thigh
    mujoco.mj_resetData(m4, d4)
    mujoco.mj_forward(m4, d4)

    for gname in ("lwaist", "butt", "left_thigh1"):
        gid = mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_GEOM, gname)
        p1, p2, r = _capsule_world_endpoints(m4, d4, gid)
        col = "#9fb0bc" if gname != "left_thigh1" else "#7d8f9c"
        _draw_capsule_2d(ax_l, np.array([p1[0], p1[2]]), np.array([p2[0], p2[2]]), r, color=col, alpha=0.28)

    # Also draw extended thigh (+20 deg) as dashed orange outline to illustrate push-off contact
    d_ext = mujoco.MjData(m4)
    mujoco.mj_resetData(m4, d_ext)
    jid_hy = mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_JOINT, "left_hip_y")
    d_ext.qpos[m4.jnt_qposadr[jid_hy]] = math.radians(20.0)
    mujoco.mj_forward(m4, d_ext)
    gid_lt = mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_GEOM, "left_thigh1")
    p1e, p2e, re = _capsule_world_endpoints(m4, d_ext, gid_lt)
    _draw_capsule_2d(
        ax_l,
        np.array([p1e[0], p1e[2]]),
        np.array([p2e[0], p2e[2]]),
        re,
        color="none",
        alpha=0.0,
        edge_color="#bd5029",
        lw=1.6,
        ls="--",
    )

    gid_vis = mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_GEOM, "left_glute_vis")
    gid_col = mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_GEOM, "left_glute_geom")
    _draw_ellipsoid_or_sphere_2d(
        ax_l,
        m4,
        d4,
        gid_vis,
        0,
        2,
        facecolor="none",
        edgecolor="#c94a38",
        alpha=0.9,
        lw=1.5,
        ls=":",
        zorder=5,
    )
    _draw_ellipsoid_or_sphere_2d(
        ax_l,
        m4,
        d4,
        gid_col,
        0,
        2,
        facecolor="#3758ab",
        edgecolor="#3758ab",
        alpha=0.32,
        lw=2.2,
        zorder=6,
    )

    bid_gl = mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_BODY, "left_glute")
    gl_com = d4.xipos[bid_gl]
    ax_l.plot(gl_com[0], gl_com[2], "o", color="#3758ab", ms=7, mec="white", mew=1.0, zorder=8)
    ax_l.text(gl_com[0] - 0.125, gl_com[2] + 0.105, "臀部重心 (-0.10, +0.095, 0)\n[不変: 0.50 kg, I=0.0012168]", fontsize=9.2, color="#142e40", weight="bold")

    # Legend proxies
    ax_l.plot([], [], ":", color="#c94a38", lw=1.6, label="P0 半径78mm球 (直立 -30.18 mm 貫通)")
    ax_l.plot([], [], "-", color="#3758ab", lw=2.2, label="案C 衝突楕円体 39×78×95mm (直立 +3.83 mm)")
    ax_l.plot([], [], "--", color="#bd5029", lw=1.6, label="大腿カプセル (股伸展 +20° 時)")

    ax_l.set_aspect("equal", adjustable="box")
    ax_l.set_xlim(-0.24, 0.15)
    ax_l.set_ylim(0.70, 1.13)
    ax_l.set_xlabel("前後  x  (m)   [前 +x]")
    ax_l.set_ylabel("高さ  z  (m)   [上 +z]")
    ax_l.set_title("骨盤・臀部・大腿の矢状面幾何比較 (x–z)", loc="left", fontsize=12, weight="bold")
    ax_l.grid(True, color="#e6edf1")
    ax_l.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.92)

    # Right panel: Clearance vs hip flexion/extension angle
    curve_csv = results_dir / "p01_glute_clearance_curve.csv"
    if curve_csv.exists():
        df_c = pd.read_csv(curve_csv)
        styles = [
            ("P0_reference_sphere_r78", "P0 参照球 (r=78 mm)", "#c94a38", ":"),
            ("C1_adopted_oblate_39_78_95", "案C 採用: 同心楕円体 (39×78×95 mm)", "#3758ab", "-"),
            ("C1_alt_short_40_78_78", "案C 比較: 短縮楕円体 (40×78×78 mm)", "#00796c", "-."),
            ("C3_posterior_offset_x-20_58_78_78", "案C 比較: 後方-20mm殻オフセット", "#7b5ea7", "--"),
        ]
        ax_r.axhline(0.0, color="#c94a38", lw=1.1, alpha=0.7)
        ax_r.axhline(2.0, color="#89979e", lw=0.9, ls="--", label="接触マージン境界 (+2.0 mm)")
        ax_r.axvline(0.0, color="#bac6cf", lw=1.0)
        for cid, label, col, ls in styles:
            sub = df_c[df_c["candidate_id"] == cid]
            if len(sub) > 0:
                lw = 2.4 if cid == "C1_adopted_oblate_39_78_95" else 1.7
                ax_r.plot(sub["hip_y_deg"], sub["clearance_mm"], color=col, ls=ls, lw=lw, label=label)

    ax_r.set_xlim(-45.0, 20.5)
    ax_r.set_ylim(-34.0, 12.0)
    ax_r.set_xlabel("股関節矢状面角  hip_y  (°)   [屈曲 − / 直立 0 / 伸展 +]")
    ax_r.set_ylabel("臀部衝突形状と大腿の表面間距離  (mm)")
    ax_r.set_title("股関節角度に対する表面間クリアランス（負値＝幾何貫通）", loc="left", fontsize=12, weight="bold")
    ax_r.grid(True, color="#e6edf1")
    ax_r.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.92)

    out_path = figures_dir / "p01_option_c_clearance.png"
    fig.savefig(out_path, dpi=165)
    plt.close(fig)
    return out_path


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

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 6.8))
    fig.subplots_adjust(left=0.055, right=0.975, bottom=0.14, top=0.77, wspace=0.25)
    fig.text(
        0.055,
        0.935,
        "Gait Study   /   v0.1   P0.1                MIOSYNC   •   B0 (Humanoid-v5)   •   案C 3層分離配置",
        color="#007b75",
        weight="bold",
        fontsize=13,
    )
    fig.text(
        0.055,
        0.865,
        "親座標（胸郭・骨盤）と左右可動質量（胸部球・臀部同心楕円体）の直立静止配置",
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.055,
        0.815,
        "緑: 胸部 (+0.13, ±0.105, 0) m 半径78mm / 青実線: 臀部衝突楕円体 (−0.10, ±0.095, 0) m 39×78×95mm (破線: P0参照78mm球)。慣性・重心は不変。",
        fontsize=10.8,
        color="#455c6a",
    )

    for ax, plane in zip(axes, ("front", "side", "top")):
        _draw_orthographic_panel(ax, m0, d0, m4, d4, cfg, plane)
    axes[2].legend(loc="lower right", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.9)

    out_combo = figures_dir / "static_orthographic.png"
    fig.savefig(out_combo, dpi=165)
    plt.close(fig)
    saved.append(out_combo)

    for plane, fname in (("front", "view_front.png"), ("side", "view_side.png"), ("top", "view_top.png")):
        fig_s, ax_s = plt.subplots(1, 1, figsize=(6.2, 6.6))
        fig_s.subplots_adjust(left=0.15, right=0.95, bottom=0.12, top=0.88)
        _draw_orthographic_panel(ax_s, m0, d0, m4, d4, cfg, plane)
        ax_s.legend(loc="best", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.9)
        p_out = figures_dir / fname
        fig_s.savefig(p_out, dpi=165)
        plt.close(fig_s)
        saved.append(p_out)

    traces_csv = results_dir / "p0_sample_traces.csv"
    if traces_csv.exists():
        df_tr = pd.read_csv(traces_csv)
        fig_d, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.2, 5.8))
        fig_d.subplots_adjust(left=0.07, right=0.96, bottom=0.16, top=0.77, wspace=0.24)
        fig_d.text(
            0.07,
            0.925,
            "Gait Study   /   v0.1   P0.1                MuJoCo 時系列回帰検証（自由減衰・刻み幅一致・浮遊反作用）",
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

    saved.append(_generate_option_c_clearance_figure(m4, d4, results_dir, figures_dir))
    return saved


if __name__ == "__main__":
    paths = generate_all_figures()
    for p in paths:
        print(f"[gait-v01 P0.1] saved figure: {p.relative_to(V01_DIR)}")
