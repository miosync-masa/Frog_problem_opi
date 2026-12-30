"""Automated P0 & P0.1 (Option C + B0 + per-physics-step impulse) mechanics verification suite."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from generate_models import (
    AXIS_VECTORS,
    V01_DIR,
    build_condition_xml,
    compute_axis_parameters,
    compute_upright_parent_gravity_local,
    load_config,
    read_and_verify_base_xml,
    write_all_models_and_metadata,
)
from observables import (
    BASE_ACTUATOR_NAMES,
    ConditionInvariantInterface,
    PhysicsStepContactRecorder,
    compute_foot_toe_out_rad,
    compute_foot_vertical_grf_n,
    compute_hip_external_rotation_rad,
    compute_shoulder_abduction_rad,
    compute_torso_tilt_rad,
    compute_whole_body_com_and_locked_inertia,
    step_control_with_physics_recording,
)


@dataclass
class CheckRecord:
    series_id: str
    base_id: str
    check_group: str
    check_name: str
    condition_id: str
    side: str
    axis: str
    dt_s: float
    expected: float | str
    observed: float | str
    error: float
    unit: str
    threshold: float | str
    status: str  # PASS, FAIL, SKIP
    note: str = ""


def _estimate_free_decay_from_timeseries(
    ts: np.ndarray,
    qs: np.ndarray,
    dt_s: float,
    f_guess_hz: float,
) -> dict[str, float]:
    """Estimate undamped natural frequency and damping ratio directly from MuJoCo q(t) time series."""
    abs_q = np.abs(qs)
    peak_times: list[float] = []
    peak_amps: list[float] = []
    noise_floor = 1.0e-6

    for i in range(1, len(qs) - 1):
        if abs_q[i] > abs_q[i - 1] and abs_q[i] >= abs_q[i + 1] and abs_q[i] > noise_floor:
            y1, y2, y3 = float(abs_q[i - 1]), float(abs_q[i]), float(abs_q[i + 1])
            denom = 2.0 * (y1 - 2.0 * y2 + y3)
            delta = (y1 - y3) / denom if abs(denom) > 1.0e-18 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
            peak_times.append(float(ts[i]) + delta * dt_s)
            peak_amps.append(y2 - 0.25 * (y1 - y3) * delta)

    if len(peak_times) < 4:
        raise RuntimeError(f"Insufficient oscillation extrema ({len(peak_times)}) for free-decay estimation.")

    pt = np.asarray(peak_times, dtype=np.float64)
    pa = np.asarray(peak_amps, dtype=np.float64)

    idx = np.arange(len(pt), dtype=np.float64)
    half_period_s, _ = np.polyfit(idx, pt, 1)
    omega_d_pk = math.pi / float(half_period_s)

    slope_ln_a, _ = np.polyfit(pt, np.log(pa), 1)
    sigma_pk = -float(slope_ln_a)
    omega_n_pk = math.sqrt(omega_d_pk**2 + sigma_pk**2)
    f_n_pk = omega_n_pk / (2.0 * math.pi)
    zeta_pk = sigma_pk / omega_n_pk

    def _damped_waveform(t: np.ndarray, amp: float, z: float, wn: float, c0: float) -> np.ndarray:
        wd = wn * np.sqrt(np.maximum(1.0 - z * z, 1.0e-12))
        return c0 + amp * np.exp(-z * wn * t) * (
            np.cos(wd * t) + (z / np.sqrt(np.maximum(1.0 - z * z, 1.0e-12))) * np.sin(wd * t)
        )

    popt, _ = curve_fit(
        _damped_waveform,
        ts,
        qs,
        p0=[float(qs[0]), 0.15, 2.0 * math.pi * f_guess_hz, 0.0],
        bounds=([0.0, 1.0e-5, 0.5, -1.0e-3], [1.0, 0.95, 200.0, 1.0e-3]),
        maxfev=10000,
    )
    f_n_lsq = float(popt[2]) / (2.0 * math.pi)
    zeta_lsq = float(popt[1])

    return {
        "n_extrema": float(len(pt)),
        "freq_hz": f_n_pk,
        "zeta": zeta_pk,
        "freq_lsq_hz": f_n_lsq,
        "zeta_lsq": zeta_lsq,
    }


def _movable_axes_for_condition(cfg: dict[str, Any], cond_id: str) -> list[dict[str, Any]]:
    cond = cfg["conditions"][cond_id]
    stiff_scale = float(cond["stiffness_scale"])
    base_xml_str, _ = read_and_verify_base_xml(cfg)
    g_local_map = compute_upright_parent_gravity_local(base_xml_str)

    items: list[dict[str, Any]] = []
    for part_key, mode_key in (("chest", "chest_mode"), ("glute", "glute_mode")):
        if cond[mode_key] != "movable":
            continue
        p_cfg = cfg["loads"][part_key]
        parent_name = p_cfg["parent_body"]
        g_local = g_local_map[parent_name]
        mass_kg = float(p_cfg["mass_per_side_kg"])
        zeta = float(p_cfg["damping_ratio"])
        for side in ("left", "right"):
            s_cfg = p_cfg["sides"][side]
            for axis_name, axis_vec in AXIS_VECTORS.items():
                g_axis = float(np.dot(g_local, np.array(axis_vec, dtype=np.float64)))
                params = compute_axis_parameters(
                    mass_kg=mass_kg,
                    base_freq_hz=float(p_cfg["freq_hz"][axis_name]),
                    zeta=zeta,
                    stiffness_scale=stiff_scale,
                    g_local_axis_mps2=g_axis,
                )
                items.append(
                    {
                        "part": part_key,
                        "parent_body": parent_name,
                        "side": side,
                        "body_name": s_cfg["body_name"],
                        "vis_geom_name": s_cfg["vis_geom_name"],
                        "col_geom_name": s_cfg["col_geom_name"],
                        "joint_name": f"{s_cfg['body_name']}_{axis_name}",
                        "axis": axis_name,
                        "axis_vec": np.array(axis_vec, dtype=np.float64),
                        "mass_kg": mass_kg,
                        "zeta_expected": zeta,
                        **params,
                    }
                )
    return items


def evaluate_option_c_glute_candidates(cfg: dict[str, Any], results_dir: Path) -> pd.DataFrame:
    """Compare P0 reference sphere against Option C ellipsoid collision candidates."""
    r0 = float(cfg["loads"]["reference_sphere_radius_m"])
    vol_sphere_cm3 = (4.0 / 3.0) * math.pi * (r0**3) * 1.0e6

    candidates = [
        {
            "candidate_id": "P0_reference_sphere_r78",
            "adopted": False,
            "type": "sphere",
            "size_m": [0.078],
            "pos_local_m": [0.0, 0.0, 0.0],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "description": "P0初案：半径78 mm球（大腿上端と初期貫通 -30.18 mm）",
        },
        {
            "candidate_id": "C1_adopted_oblate_39_78_95",
            "adopted": True,
            "type": "ellipsoid",
            "size_m": [0.039, 0.078, 0.095],
            "pos_local_m": [0.0, 0.0, 0.0],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "description": "案C採用：重心同心・前後扁平楕円体 (39×78×95 mm)。初期貫通解消かつ股伸展+18.3°(マージン+15.0°)で接触",
        },
        {
            "candidate_id": "C1_alt_oblate_40_78_92",
            "adopted": False,
            "type": "ellipsoid",
            "size_m": [0.040, 0.078, 0.092],
            "pos_local_m": [0.0, 0.0, 0.0],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "description": "案C比較1：重心同心・扁平楕円体 (40×78×92 mm)。直立隙間+3.04 mm",
        },
        {
            "candidate_id": "C1_alt_short_40_78_78",
            "adopted": False,
            "type": "ellipsoid",
            "size_m": [0.040, 0.078, 0.078],
            "pos_local_m": [0.0, 0.0, 0.0],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "description": "案C比較2：重心同心・上下短縮楕円体 (40×78×78 mm)。固定M1では股伸展+20°でも非接触",
        },
        {
            "candidate_id": "C2_pitched_pos15deg_44_78_90",
            "adopted": False,
            "type": "ellipsoid",
            "size_m": [0.044, 0.078, 0.090],
            "pos_local_m": [0.0, 0.0, 0.0],
            "quat_wxyz": [
                math.cos(math.radians(7.5)),
                0.0,
                math.sin(math.radians(7.5)),
                0.0,
            ],
            "description": "案C比較3：重心同心・+15°ピッチ傾斜楕円体。下部が後方へ逃げるため伸展接触しにくい",
        },
        {
            "candidate_id": "C3_posterior_offset_x-20_58_78_78",
            "adopted": False,
            "type": "ellipsoid",
            "size_m": [0.058, 0.078, 0.078],
            "pos_local_m": [-0.020, 0.0, 0.0],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "description": "案C比較4：重心固定のまま衝突殻のみ後方-20 mmオフセット。形状変更は小さいが重心と殻中心が非同心",
        },
    ]

    ref_xml = build_condition_xml("M1", cfg)
    m_ref = mujoco.MjModel.from_xml_string(ref_xml)
    d_ref = mujoco.MjData(m_ref)
    mujoco.mj_forward(m_ref, d_ref)
    ref_mass, ref_com, ref_iner = compute_whole_body_com_and_locked_inertia(m_ref, d_ref)

    rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    for cand in candidates:
        override = {
            "type": cand["type"],
            "size_m": cand["size_m"],
            "pos_local_m": cand["pos_local_m"],
            "quat_wxyz": cand["quat_wxyz"],
            "group": 2,
        }
        xml_c = build_condition_xml(
            "M4",
            cfg,
            glute_thigh_contact=True,
            glute_collision_override=override,
        )
        mc = mujoco.MjModel.from_xml_string(xml_c)
        dc = mujoco.MjData(mc)
        mujoco.mj_forward(mc, dc)

        c_mass, c_com, c_iner = compute_whole_body_com_and_locked_inertia(mc, dc, ref_com=ref_com)
        gid_l = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_GEOM, "left_glute_geom")
        gid_r = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_GEOM, "right_glute_geom")
        gid_lt = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_GEOM, "left_thigh1")
        jid_hy = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_JOINT, "left_hip_y")

        ft = np.zeros(6, dtype=np.float64)
        d_q0_mm = float(mujoco.mj_geomDistance(mc, dc, gid_l, gid_lt, 5.0, ft) * 1000.0)
        d_lr_mm = float(mujoco.mj_geomDistance(mc, dc, gid_l, gid_r, 5.0, ft) * 1000.0)
        ncon_q0 = int(dc.ncon)

        # Sweep hip_y from -45 deg (flexion) to +20 deg (max extension)
        margin_onset_deg: float | None = None
        geom_onset_deg: float | None = None
        d_ext15_mm = 0.0
        d_ext20_mm = 0.0

        for deg10 in range(-450, 205, 5):
            deg = deg10 / 10.0
            mujoco.mj_resetData(mc, dc)
            dc.qpos[mc.jnt_qposadr[jid_hy]] = math.radians(deg)
            mujoco.mj_forward(mc, dc)
            dist_mm = float(mujoco.mj_geomDistance(mc, dc, gid_l, gid_lt, 5.0, ft) * 1000.0)
            if deg >= 0.0 and margin_onset_deg is None and dc.ncon > 0:
                margin_onset_deg = deg
            if deg >= 0.0 and geom_onset_deg is None and dist_mm <= 0.0:
                geom_onset_deg = deg
            if abs(deg - 15.0) < 1e-6:
                d_ext15_mm = dist_mm
            if abs(deg - 20.0) < 1e-6:
                d_ext20_mm = dist_mm
            if cand["candidate_id"] in (
                "P0_reference_sphere_r78",
                "C1_adopted_oblate_39_78_95",
                "C1_alt_short_40_78_78",
                "C3_posterior_offset_x-20_58_78_78",
            ):
                curve_rows.append(
                    {
                        "candidate_id": cand["candidate_id"],
                        "hip_y_deg": deg,
                        "clearance_mm": dist_mm,
                    }
                )

        sz = cand["size_m"]
        rx, ry, rz = (sz[0], sz[0], sz[0]) if len(sz) == 1 else (sz[0], sz[1], sz[2])
        vol_cm3 = (4.0 / 3.0) * math.pi * rx * ry * rz * 1.0e6

        rows.append(
            {
                "candidate_id": cand["candidate_id"],
                "adopted": cand["adopted"],
                "geom_type": cand["type"],
                "semi_axes_mm": f"{rx*1000:.1f} x {ry*1000:.1f} x {rz*1000:.1f}",
                "delta_axes_vs_r78_mm": f"{(rx-r0)*1000:+.1f}, {(ry-r0)*1000:+.1f}, {(rz-r0)*1000:+.1f}",
                "offset_x_mm": cand["pos_local_m"][0] * 1000.0,
                "volume_cm3": vol_cm3,
                "volume_ratio_vs_r78": vol_cm3 / vol_sphere_cm3,
                "upright_clearance_mm": d_q0_mm,
                "upright_active_contacts": ncon_q0,
                "inter_glute_clearance_mm": d_lr_mm,
                "margin_contact_onset_hip_ext_deg": margin_onset_deg,
                "surface_contact_onset_hip_ext_deg": geom_onset_deg,
                "clearance_at_ext15deg_mm": d_ext15_mm,
                "clearance_at_ext20deg_mm": d_ext20_mm,
                "mass_diff_kg": abs(c_mass - ref_mass),
                "com_diff_m": float(np.linalg.norm(c_com - ref_com)),
                "max_inertia_diff_kgm2": float(np.max(np.abs(c_iner - ref_iner))),
                "description": cand["description"],
            }
        )

    df_cand = pd.DataFrame(rows)
    df_cand.to_csv(results_dir / "p01_option_c_candidates.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(results_dir / "p01_glute_clearance_curve.csv", index=False)
    return df_cand


def run_p0_verification() -> dict[str, Any]:
    t_start = time.perf_counter()
    cfg = load_config()
    series_id = cfg["series_id"]
    base_id = cfg["body_series"]["active_base_id"]
    th = cfg["p0_verification"]["thresholds"]
    timesteps = [float(dt) for dt in cfg["p0_verification"]["timesteps_s"]]
    seed = int(cfg["seed"])

    written = write_all_models_and_metadata()
    results_dir = V01_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    df_candidates = evaluate_option_c_glute_candidates(cfg, results_dir)

    records: list[CheckRecord] = []

    def add_check(
        group: str,
        name: str,
        cond_id: str,
        side: str,
        axis: str,
        dt_s: float,
        expected: float | str,
        observed: float | str,
        error: float,
        unit: str,
        threshold: float | str,
        passed: bool,
        note: str = "",
    ) -> None:
        records.append(
            CheckRecord(
                series_id=series_id,
                base_id=base_id,
                check_group=group,
                check_name=name,
                condition_id=cond_id,
                side=side,
                axis=axis,
                dt_s=dt_s,
                expected=expected,
                observed=observed,
                error=float(error),
                unit=unit,
                threshold=threshold,
                status="PASS" if passed else "FAIL",
                note=note,
            )
        )

    models: dict[str, mujoco.MjModel] = {}
    datas: dict[str, mujoco.MjData] = {}
    for cond_id in cfg["conditions"]:
        xml_path = written[cond_id]
        m = mujoco.MjModel.from_xml_path(str(xml_path))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        models[cond_id] = m
        datas[cond_id] = d

    m0 = models["M0"]
    d0 = datas["M0"]
    base_mass = float(mujoco.mj_getTotalmass(m0))
    dt_default = float(cfg["base_model"]["default_timestep_s"])

    # =========================================================================
    # 1. Structure checks (SPEC §5 Row 1 + Option C 3-layer separation audit)
    # =========================================================================
    expected_sphere_m = 0.50
    expected_sphere_I = np.array(cfg["loads"]["reference_principal_inertia_kgm2"], dtype=np.float64)

    for cond_id, cond_cfg in cfg["conditions"].items():
        m = models[cond_id]
        root_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "root")
        is_free = root_jid == 0 and int(m.jnt_type[root_jid]) == int(mujoco.mjtJoint.mjJNT_FREE)
        add_check(
            "structure",
            "xml_load_and_floating_root",
            cond_id,
            "all",
            "all",
            dt_default,
            "free_root",
            "free_root" if is_free else "invalid_root",
            0.0 if is_free else 1.0,
            "bool",
            "exact",
            is_free,
            f"base={base_id}, root=free",
        )

        exp_dof = int(cond_cfg["expected_added_dof"])
        obs_dof_nv = int(m.nv - m0.nv)
        obs_dof_nq = int(m.nq - m0.nq)
        dof_ok = (obs_dof_nv == exp_dof) and (obs_dof_nq == exp_dof)
        add_check(
            "structure",
            "added_dof",
            cond_id,
            "all",
            "all",
            dt_default,
            exp_dof,
            obs_dof_nv,
            abs(obs_dof_nv - exp_dof),
            "dof",
            0.0,
            dof_ok,
            f"nq={m.nq}, nv={m.nv}",
        )

        exp_add_mass = float(cond_cfg["expected_added_mass_kg"])
        obs_add_mass = float(mujoco.mj_getTotalmass(m) - base_mass)
        mass_err = abs(obs_add_mass - exp_add_mass)
        add_check(
            "structure",
            "added_mass",
            cond_id,
            "all",
            "all",
            dt_default,
            exp_add_mass,
            obs_add_mass,
            mass_err,
            "kg",
            float(th["mass_diff_vs_m1_kg"]),
            mass_err <= float(th["mass_diff_vs_m1_kg"]),
            f"total_mass={mujoco.mj_getTotalmass(m):.8f} kg",
        )

        if cond_id != "M0":
            for part_key in ("chest", "glute"):
                p_cfg = cfg["loads"][part_key]
                exp_parent = p_cfg["parent_body"]
                exp_col_type = (
                    int(mujoco.mjtGeom.mjGEOM_SPHERE)
                    if p_cfg["collision_geom"]["type"] == "sphere"
                    else int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)
                )
                exp_col_size = np.array(p_cfg["collision_geom"]["size_m"], dtype=np.float64)

                for side in ("left", "right"):
                    s_cfg = p_cfg["sides"][side]
                    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, s_cfg["body_name"])
                    pid = int(m.body_parentid[bid])
                    obs_parent = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, pid)
                    add_check(
                        "structure",
                        f"parent_body_{part_key}",
                        cond_id,
                        side,
                        "all",
                        dt_default,
                        exp_parent,
                        obs_parent,
                        0.0 if obs_parent == exp_parent else 1.0,
                        "name",
                        "exact",
                        obs_parent == exp_parent,
                    )

                    # Verify Option C 3-layer separation: inertial exact + vis group=1 + col group=2
                    vis_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, s_cfg["vis_geom_name"])
                    col_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, s_cfg["col_geom_name"])
                    m_obs = float(m.body_mass[bid])
                    ipos_err = float(np.max(np.abs(m.body_ipos[bid])))
                    i_err = float(np.max(np.abs(m.body_inertia[bid] - expected_sphere_I)))
                    vis_ok = (
                        vis_gid >= 0
                        and int(m.geom_group[vis_gid]) == 1
                        and int(m.geom_contype[vis_gid]) == 0
                        and int(m.geom_conaffinity[vis_gid]) == 0
                    )
                    col_size_err = float(
                        np.max(np.abs(m.geom_size[col_gid, : len(exp_col_size)] - exp_col_size))
                    )
                    col_ok = (
                        col_gid >= 0
                        and int(m.geom_group[col_gid]) == 2
                        and int(m.geom_type[col_gid]) == exp_col_type
                        and int(m.geom_contype[col_gid]) == 0
                        and int(m.geom_conaffinity[col_gid]) == 0
                        and col_size_err <= 1.0e-12
                    )
                    layer_err = max(
                        abs(m_obs - expected_sphere_m),
                        ipos_err,
                        i_err,
                        col_size_err,
                        0.0 if (vis_ok and col_ok) else 1.0,
                    )
                    add_check(
                        "structure",
                        f"option_c_3layer_separation_{part_key}",
                        cond_id,
                        side,
                        "all",
                        dt_default,
                        "inertial+vis(g1)+col(g2)",
                        f"m={m_obs:.2f},I={m.body_inertia[bid,0]:.7f},vis_ok={vis_ok},col_ok={col_ok}",
                        layer_err,
                        "SI",
                        1.0e-12,
                        layer_err <= 1.0e-12,
                        "慣性定義・可視化形状(group=1)・衝突形状(group=2)の分離と質量/重心/慣性の厳密保持",
                    )

            for item in _movable_axes_for_condition(cfg, cond_id):
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, item["joint_name"])
                qadr = int(m.jnt_qposadr[jid])
                dof = int(m.jnt_dofadr[jid])
                arm = float(m.dof_armature[dof])
                fric = float(m.dof_frictionloss[dof])
                lim = int(m.jnt_limited[jid])
                k_err = abs(float(m.jnt_stiffness[jid]) - item["stiffness_n_m"])
                c_err = abs(float(m.dof_damping[dof]) - item["damping_ns_m"])
                qref_err = abs(float(m.qpos_spring[qadr]) - item["springref_m"])
                leak_err = max(abs(arm), abs(fric), float(lim), k_err, c_err, qref_err)
                add_check(
                    "structure",
                    f"joint_no_default_leakage_{item['part']}",
                    cond_id,
                    item["side"],
                    item["axis"],
                    dt_default,
                    0.0,
                    leak_err,
                    leak_err,
                    "SI",
                    1.0e-12,
                    leak_err <= 1.0e-12,
                    f"arm={arm}, fric={fric}, lim={lim}, k={m.jnt_stiffness[jid]:.3f}, c={m.dof_damping[dof]:.4f}",
                )

    # =========================================================================
    # 2. Static comparison checks (SPEC §5 Row 2 + P0 baseline exact invariance)
    # =========================================================================
    m1_mass, m1_com, m1_inertia = compute_whole_body_com_and_locked_inertia(models["M1"], datas["M1"])
    static_rows: list[dict[str, Any]] = []

    p0_base_static_path = results_dir / "p0_baseline" / "p0_static_properties.csv"
    df_p0_base = pd.read_csv(p0_base_static_path).set_index("condition_id") if p0_base_static_path.exists() else None

    for cond_id in cfg["conditions"]:
        mi_mass, mi_com, mi_inertia_own = compute_whole_body_com_and_locked_inertia(
            models[cond_id], datas[cond_id]
        )
        _, _, mi_inertia_ref_m1 = compute_whole_body_com_and_locked_inertia(
            models[cond_id], datas[cond_id], ref_com=m1_com
        )
        static_rows.append(
            {
                "series_id": series_id,
                "base_id": base_id,
                "condition_id": cond_id,
                "total_mass_kg": mi_mass,
                "com_x_m": float(mi_com[0]),
                "com_y_m": float(mi_com[1]),
                "com_z_m": float(mi_com[2]),
                "Ixx_com_kgm2": float(mi_inertia_own[0, 0]),
                "Iyy_com_kgm2": float(mi_inertia_own[1, 1]),
                "Izz_com_kgm2": float(mi_inertia_own[2, 2]),
                "Ixy_com_kgm2": float(mi_inertia_own[0, 1]),
                "Ixz_com_kgm2": float(mi_inertia_own[0, 2]),
                "Iyz_com_kgm2": float(mi_inertia_own[1, 2]),
                "mass_diff_vs_M1_kg": abs(mi_mass - m1_mass),
                "com_diff_norm_vs_M1_m": float(np.linalg.norm(mi_com - m1_com)),
                "inertia_max_diff_vs_M1_kgm2": float(np.max(np.abs(mi_inertia_ref_m1 - m1_inertia))),
            }
        )

        # Regression check against archived P0 baseline static properties
        if df_p0_base is not None and cond_id in df_p0_base.index:
            b_row = df_p0_base.loc[cond_id]
            p0_m_diff = abs(mi_mass - float(b_row["total_mass_kg"]))
            p0_c_diff = float(
                np.linalg.norm(
                    mi_com - np.array([b_row["com_x_m"], b_row["com_y_m"], b_row["com_z_m"]], dtype=np.float64)
                )
            )
            p0_i_diff = max(
                abs(float(mi_inertia_own[0, 0]) - float(b_row["Ixx_com_kgm2"])),
                abs(float(mi_inertia_own[1, 1]) - float(b_row["Iyy_com_kgm2"])),
                abs(float(mi_inertia_own[2, 2]) - float(b_row["Izz_com_kgm2"])),
                abs(float(mi_inertia_own[0, 2]) - float(b_row["Ixz_com_kgm2"])),
            )
            max_p0_diff = max(p0_m_diff, p0_c_diff, p0_i_diff)
            add_check(
                "p01_option_c",
                "invariance_vs_p0_baseline_mass_com_inertia",
                cond_id,
                "all",
                "all",
                dt_default,
                0.0,
                max_p0_diff,
                max_p0_diff,
                "SI",
                1.0e-12,
                max_p0_diff <= 1.0e-12,
                "保存済みP0基準値と質量・重心・重力モーメント・慣性テンソルが完全一致",
            )

        if cond_id in ("M2", "M3", "M4", "M5"):
            mass_diff = abs(mi_mass - m1_mass)
            com_diff = float(np.linalg.norm(mi_com - m1_com))
            iner_diff = float(np.max(np.abs(mi_inertia_ref_m1 - m1_inertia)))

            add_check(
                "static_comparison",
                "mass_diff_vs_M1",
                cond_id,
                "all",
                "all",
                dt_default,
                m1_mass,
                mi_mass,
                mass_diff,
                "kg",
                float(th["mass_diff_vs_m1_kg"]),
                mass_diff <= float(th["mass_diff_vs_m1_kg"]),
            )
            add_check(
                "static_comparison",
                "com_diff_norm_vs_M1",
                cond_id,
                "all",
                "all",
                dt_default,
                0.0,
                com_diff,
                com_diff,
                "m",
                float(th["com_diff_norm_vs_m1_m"]),
                com_diff <= float(th["com_diff_norm_vs_m1_m"]),
            )
            add_check(
                "static_comparison",
                "locked_inertia_max_diff_vs_M1",
                cond_id,
                "all",
                "all",
                dt_default,
                0.0,
                iner_diff,
                iner_diff,
                "kg*m^2",
                float(th["inertia_component_diff_vs_m1_kgm2"]),
                iner_diff <= float(th["inertia_component_diff_vs_m1_kgm2"]),
                "共通重心(M1重心)まわりの剛体化全身慣性テンソル全9成分の最大差",
            )

            for part_key in ("chest", "glute"):
                for side in ("left", "right"):
                    bname = cfg["loads"][part_key]["sides"][side]["body_name"]
                    b1 = mujoco.mj_name2id(models["M1"], mujoco.mjtObj.mjOBJ_BODY, bname)
                    bi = mujoco.mj_name2id(models[cond_id], mujoco.mjtObj.mjOBJ_BODY, bname)
                    p_diff = float(np.linalg.norm(datas[cond_id].xipos[bi] - datas["M1"].xipos[b1]))
                    add_check(
                        "static_comparison",
                        f"load_pos_diff_vs_M1_{part_key}",
                        cond_id,
                        side,
                        "all",
                        dt_default,
                        0.0,
                        p_diff,
                        p_diff,
                        "m",
                        float(th["com_diff_norm_vs_m1_m"]),
                        p_diff <= float(th["com_diff_norm_vs_m1_m"]),
                    )

    pd.DataFrame(static_rows).to_csv(results_dir / "p0_static_properties.csv", index=False)

    # =========================================================================
    # 3, 4, 5. Parent-fixed Preload, Free-Decay, & Timestep Sensitivity
    # =========================================================================
    freq_by_dt: dict[tuple[str, str], dict[float, float]] = {}
    pass_by_dt: dict[tuple[str, str], dict[float, bool]] = {}
    sample_trace_rows: list[dict[str, Any]] = []

    init_disp_m = float(cfg["p0_verification"]["free_decay"]["initial_displacement_m"])
    decay_dur_s = float(cfg["p0_verification"]["free_decay"]["duration_s"])

    for dt_s in timesteps:
        n_steps_decay = int(round(decay_dur_s / dt_s))
        for cond_id in ("M2", "M3", "M4", "M5"):
            xml_fixed = build_condition_xml(
                cond_id,
                cfg,
                timestep_s=dt_s,
                fix_parent_for_unit_test=True,
            )
            mf = mujoco.MjModel.from_xml_string(xml_fixed)
            df = mujoco.MjData(mf)
            mujoco.mj_forward(mf, df)

            movable_items = _movable_axes_for_condition(cfg, cond_id)

            for item in movable_items:
                jid = mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_JOINT, item["joint_name"])
                dof = int(mf.jnt_dofadr[jid])
                f_res = abs(float(df.qfrc_passive[dof] - df.qfrc_bias[dof]))
                ma_res = abs(item["mass_kg"] * float(df.qacc[dof]))
                res_err = max(f_res, ma_res)
                pre_ok = res_err <= float(th["preload_residual_n"])
                add_check(
                    "preload",
                    f"upright_residual_{item['part']}",
                    cond_id,
                    item["side"],
                    item["axis"],
                    dt_s,
                    0.0,
                    res_err,
                    res_err,
                    "N",
                    float(th["preload_residual_n"]),
                    pre_ok,
                    f"springref={item['springref_m']*1000:+.4f} mm",
                )

                mujoco.mj_resetData(mf, df)
                qadr = int(mf.jnt_qposadr[jid])
                df.qpos[qadr] = init_disp_m
                mujoco.mj_forward(mf, df)

                ts = np.empty(n_steps_decay + 1, dtype=np.float64)
                qs = np.empty(n_steps_decay + 1, dtype=np.float64)
                ts[0] = 0.0
                qs[0] = float(df.qpos[qadr])

                for step_idx in range(1, n_steps_decay + 1):
                    mujoco.mj_step(mf, df)
                    ts[step_idx] = float(df.time)
                    qs[step_idx] = float(df.qpos[qadr])

                est = _estimate_free_decay_from_timeseries(ts, qs, dt_s, item["freq_hz"])
                f_exp = item["freq_hz"]
                z_exp = item["zeta_expected"]
                f_obs = est["freq_hz"]
                z_obs = est["zeta"]
                f_rel_err = abs(f_obs - f_exp) / f_exp
                z_abs_err = abs(z_obs - z_exp)

                f_ok = f_rel_err <= float(th["freq_rel_error"])
                z_ok = z_abs_err <= float(th["damping_ratio_abs_error"])

                add_check(
                    "free_decay",
                    f"undamped_freq_{item['part']}",
                    cond_id,
                    item["side"],
                    item["axis"],
                    dt_s,
                    f_exp,
                    f_obs,
                    f_rel_err,
                    "Hz (err=rel)",
                    float(th["freq_rel_error"]),
                    f_ok,
                    f"n_extrema={int(est['n_extrema'])}, lsq={est['freq_lsq_hz']:.6f}Hz",
                )
                add_check(
                    "free_decay",
                    f"damping_ratio_{item['part']}",
                    cond_id,
                    item["side"],
                    item["axis"],
                    dt_s,
                    z_exp,
                    z_obs,
                    z_abs_err,
                    "ratio (err=abs)",
                    float(th["damping_ratio_abs_error"]),
                    z_ok,
                    f"lsq={est['zeta_lsq']:.6f}",
                )

                key = (cond_id, item["joint_name"])
                freq_by_dt.setdefault(key, {})[dt_s] = f_obs
                pass_by_dt.setdefault(key, {})[dt_s] = bool(pre_ok and f_ok and z_ok)

                if cond_id in ("M4", "M5") and item["joint_name"] in ("left_chest_z", "left_glute_x"):
                    stride = max(1, int(round(0.002 / dt_s)))
                    for tidx in range(0, len(ts), stride):
                        sample_trace_rows.append(
                            {
                                "trace_type": "free_decay",
                                "condition_id": cond_id,
                                "joint_name": item["joint_name"],
                                "dt_s": dt_s,
                                "time_s": float(ts[tidx]),
                                "q_mm": float(qs[tidx] * 1000.0),
                                "aux_value": 0.0,
                            }
                        )

    dt_coarse, dt_fine = timesteps[0], timesteps[1]
    for cond_id in ("M2", "M3", "M4", "M5"):
        for item in _movable_axes_for_condition(cfg, cond_id):
            key = (cond_id, item["joint_name"])
            f_c = freq_by_dt[key][dt_coarse]
            f_f = freq_by_dt[key][dt_fine]
            both_passed = pass_by_dt[key][dt_coarse] and pass_by_dt[key][dt_fine]
            rel_diff = abs(f_c - f_f) / f_f
            ts_ok = both_passed and (rel_diff <= float(th["timestep_freq_rel_diff"]))
            add_check(
                "timestep_sensitivity",
                f"freq_diff_1ms_vs_0p5ms_{item['part']}",
                cond_id,
                item["side"],
                item["axis"],
                dt_fine,
                f_f,
                f_c,
                rel_diff,
                "rel_diff",
                float(th["timestep_freq_rel_diff"]),
                ts_ok,
                f"both_dt_pass={both_passed}",
            )

    # =========================================================================
    # 6. Floating-base Action-Reaction & Momentum Conservation (SPEC §5 Row 6)
    # =========================================================================
    reac_disp_m = float(cfg["p0_verification"]["reaction"]["initial_displacement_m"])
    reac_dur_s = float(cfg["p0_verification"]["reaction"]["duration_s"])

    for dt_s in timesteps:
        n_steps_reac = int(round(reac_dur_s / dt_s))
        for cond_id in ("M2", "M3", "M4", "M5"):
            xml_zg = build_condition_xml(
                cond_id,
                cfg,
                timestep_s=dt_s,
                zero_gravity_floating_test=True,
            )
            mz = mujoco.MjModel.from_xml_string(xml_zg)
            dz = mujoco.MjData(mz)
            total_m_zg = float(mujoco.mj_getTotalmass(mz))
            jacp = np.zeros((3, mz.nv), dtype=np.float64)
            jacp_parent = np.zeros((3, mz.nv), dtype=np.float64)
            rk_jid = mujoco.mj_name2id(mz, mujoco.mjtObj.mjOBJ_JOINT, "right_knee")
            lk_jid = mujoco.mj_name2id(mz, mujoco.mjtObj.mjOBJ_JOINT, "left_knee")

            for item in _movable_axes_for_condition(cfg, cond_id):
                mujoco.mj_resetData(mz, dz)
                dz.qpos[mz.jnt_qposadr[rk_jid]] = math.radians(-2.0)
                dz.qpos[mz.jnt_qposadr[lk_jid]] = math.radians(-2.0)

                jid = mujoco.mj_name2id(mz, mujoco.mjtObj.mjOBJ_JOINT, item["joint_name"])
                qadr = int(mz.jnt_qposadr[jid])
                dadr = int(mz.jnt_dofadr[jid])
                parent_bid = mujoco.mj_name2id(mz, mujoco.mjtObj.mjOBJ_BODY, item["parent_body"])
                load_bid = mujoco.mj_name2id(mz, mujoco.mjtObj.mjOBJ_BODY, item["body_name"])

                dz.qpos[qadr] = reac_disp_m
                mujoco.mj_forward(mz, dz)

                r_parent0 = dz.xmat[parent_bid].reshape(3, 3)
                axis_world0 = r_parent0 @ item["axis_vec"]
                load_qacc0 = float(dz.qacc[dadr])
                mujoco.mj_jacBodyCom(mz, dz, jacp_parent, None, parent_bid)
                parent_com_acc0 = jacp_parent @ dz.qacc
                parent_lin_acc_proj0 = float(np.dot(parent_com_acc0, axis_world0))

                mujoco.mj_jacSubtreeCom(mz, dz, jacp, 1)
                p0 = total_m_zg * (jacp @ dz.qvel)
                com0 = dz.subtree_com[1].copy()

                max_p_drift = 0.0
                max_parent_speed = 0.0

                save_reac_trace = (
                    abs(dt_s - 0.001) < 1e-9
                    and cond_id == "M4"
                    and item["joint_name"] in ("left_chest_x", "left_glute_x")
                )

                for step_idx in range(1, n_steps_reac + 1):
                    mujoco.mj_step(mz, dz)
                    mujoco.mj_forward(mz, dz)
                    mujoco.mj_jacSubtreeCom(mz, dz, jacp, 1)
                    p_now = total_m_zg * (jacp @ dz.qvel)
                    drift = float(np.linalg.norm(p_now - p0))
                    if drift > max_p_drift:
                        max_p_drift = drift

                    mujoco.mj_jacBodyCom(mz, dz, jacp_parent, None, parent_bid)
                    v_parent_com = jacp_parent @ dz.qvel
                    p_spd = float(np.linalg.norm(v_parent_com))
                    if p_spd > max_parent_speed:
                        max_parent_speed = p_spd

                    if save_reac_trace and (step_idx % 2 == 0):
                        sample_trace_rows.append(
                            {
                                "trace_type": "floating_reaction",
                                "condition_id": cond_id,
                                "joint_name": item["joint_name"],
                                "dt_s": dt_s,
                                "time_s": float(dz.time),
                                "q_mm": float(dz.qpos[qadr] * 1000.0),
                                "aux_value": float(np.dot(v_parent_com, axis_world0) * 1000.0),
                            }
                        )

                com_drift = float(np.linalg.norm(dz.subtree_com[1] - com0))
                counter_ok = (load_qacc0 < -1.0e-3) and (parent_lin_acc_proj0 > 1.0e-3) and (max_parent_speed > 1.0e-4)

                add_check(
                    "reaction",
                    f"parent_counter_response_{item['part']}",
                    cond_id,
                    item["side"],
                    item["axis"],
                    dt_s,
                    ">0 (opposite to load)",
                    parent_lin_acc_proj0,
                    0.0 if counter_ok else 1.0,
                    "m/s^2",
                    ">1e-3",
                    counter_ok,
                    f"load_qacc0={load_qacc0:.3f}m/s^2, max_parent_com_speed={max_parent_speed:.5f}m/s",
                )
                add_check(
                    "reaction",
                    f"momentum_drift_1s_{item['part']}",
                    cond_id,
                    item["side"],
                    item["axis"],
                    dt_s,
                    0.0,
                    max_p_drift,
                    max_p_drift,
                    "kg*m/s",
                    float(th["momentum_drift_1s_kgms"]),
                    max_p_drift <= float(th["momentum_drift_1s_kgms"]),
                    f"com_drift_1s={com_drift:.2e}m, load_body_id={load_bid}",
                )

    pd.DataFrame(sample_trace_rows).to_csv(results_dir / "p0_sample_traces.csv", index=False)

    # =========================================================================
    # 7. Contact & Option C Zero-Penetration Checks (SPEC §5 Row 7 + P0.1)
    # =========================================================================
    added_col_names = {
        "left_chest_geom",
        "right_chest_geom",
        "left_glute_geom",
        "right_glute_geom",
    }
    added_vis_names = {
        "left_chest_vis",
        "right_chest_vis",
        "left_glute_vis",
        "right_glute_vis",
    }
    all_added_geoms = added_col_names | added_vis_names
    arm_geom_names = set(cfg["contacts"]["arm_geoms"])
    thigh_geom_names = set(cfg["contacts"]["thigh_geoms"])

    # 7a. Upright surface-to-surface clearance audit on M4 collision geoms
    clearance_rows: list[dict[str, Any]] = []
    m4, d4 = models["M4"], datas["M4"]
    for aname in sorted(added_col_names):
        aid = mujoco.mj_name2id(m4, mujoco.mjtObj.mjOBJ_GEOM, aname)
        for gid in range(m4.ngeom):
            if gid == aid:
                continue
            gname = mujoco.mj_id2name(m4, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname in added_vis_names:
                continue
            fromto = np.zeros(6, dtype=np.float64)
            dist_m = float(mujoco.mj_geomDistance(m4, d4, aid, gid, 5.0, fromto))
            is_target = ("chest" in aname and gname in arm_geom_names) or (
                "glute" in aname and gname in thigh_geom_names
            )
            clearance_rows.append(
                {
                    "added_collision_geom": aname,
                    "other_geom": gname,
                    "is_target_contact_pair": is_target,
                    "surface_distance_m": dist_m,
                    "surface_distance_mm": dist_m * 1000.0,
                    "penetrates_at_qpos0": dist_m < 0.0,
                }
            )
    df_cl = pd.DataFrame(clearance_rows).sort_values(["added_collision_geom", "surface_distance_m"])
    df_cl.to_csv(results_dir / "p0_geometry_clearance.csv", index=False)

    # P0.1 Option C check: ALL target contact pairs (chest-arm AND glute-thigh) have > +2.0 mm clearance at qpos0!
    min_target_cl_m = float(df_cl[df_cl["is_target_contact_pair"]]["surface_distance_m"].min())
    min_cl_thresh_m = float(th["min_upright_contact_clearance_m"])
    add_check(
        "p01_option_c",
        "min_upright_target_pair_clearance",
        "M4",
        "both",
        "all",
        dt_default,
        f">={min_cl_thresh_m:.4f}",
        min_target_cl_m,
        max(0.0, min_cl_thresh_m - min_target_cl_m),
        "m",
        min_cl_thresh_m,
        min_target_cl_m >= min_cl_thresh_m,
        f"min_clearance={min_target_cl_m*1000:+.2f} mm (臀部-大腿初期貫通 -30.18 mm が +3.83 mm へ解消)",
    )

    def _set_forced_overlap_pose(m: mujoco.MjModel, d: mujoco.MjData) -> None:
        mujoco.mj_resetData(m, d)
        # Arms adducted forward across chest; hips at natural max extension (+20 deg within [-110, +20] deg limit)
        pose_deg = {
            "right_shoulder1": 45.0,
            "right_shoulder2": 35.0,
            "left_shoulder1": -45.0,
            "left_shoulder2": -35.0,
            "right_hip_y": 20.0,
            "left_hip_y": 20.0,
        }
        for jname, deg in pose_deg.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            d.qpos[m.jnt_qposadr[jid]] = math.radians(deg)
        mujoco.mj_forward(m, d)

    def _classify_contacts(m: mujoco.MjModel, d: mujoco.MjData) -> dict[str, int]:
        counts = {
            "foot_floor": 0,
            "chest_arm": 0,
            "glute_thigh": 0,
            "added_any": 0,
            "added_leakage": 0,
            "vis_leakage": 0,
        }
        for cid in range(d.ncon):
            con = d.contact[cid]
            g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom1)) or ""
            g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom2)) or ""
            pair = {g1, g2}
            if "floor" in pair and ("left_foot" in pair or "right_foot" in pair):
                counts["foot_floor"] += 1
            if bool(pair & added_vis_names):
                counts["vis_leakage"] += 1
            if bool(pair & all_added_geoms):
                counts["added_any"] += 1
                is_ca = bool(pair & {"left_chest_geom", "right_chest_geom"}) and bool(pair & arm_geom_names)
                is_gt = bool(pair & {"left_glute_geom", "right_glute_geom"}) and bool(pair & thigh_geom_names)
                if is_ca and not bool(pair & added_vis_names):
                    counts["chest_arm"] += 1
                elif is_gt and not bool(pair & added_vis_names):
                    counts["glute_thigh"] += 1
                else:
                    counts["added_leakage"] += 1
        return counts

    for cond_id in cfg["conditions"]:
        m = models[cond_id]
        d_test = mujoco.MjData(m)
        mujoco.mj_resetData(m, d_test)
        d_test.qpos[2] = 1.290
        mujoco.mj_forward(m, d_test)
        c_floor = _classify_contacts(m, d_test)
        add_check(
            "contact",
            "base_foot_floor_contact",
            cond_id,
            "both",
            "z",
            dt_default,
            2,
            c_floor["foot_floor"],
            abs(c_floor["foot_floor"] - 2),
            "contacts",
            "==2",
            c_floor["foot_floor"] == 2,
            "B0両足球と床の接触成立",
        )

        _set_forced_overlap_pose(m, d_test)
        c_forced_main = _classify_contacts(m, d_test)
        add_check(
            "contact",
            "main_zero_added_contacts_under_overlap",
            cond_id,
            "all",
            "all",
            dt_default,
            0,
            c_forced_main["added_any"],
            c_forced_main["added_any"],
            "contacts",
            0,
            c_forced_main["added_any"] == 0,
            "主比較モデルでは強制重なり姿勢でも追加形状(可視・衝突とも)の接触ゼロ",
        )

        # P0.1 Option C upright zero-penetration check WITH BOTH contact switches turned ON!
        if cond_id != "M0":
            xml_on = build_condition_xml(
                cond_id,
                cfg,
                chest_arm_contact=True,
                glute_thigh_contact=True,
            )
            m_on = mujoco.MjModel.from_xml_string(xml_on)
            d_on = mujoco.MjData(m_on)
            mujoco.mj_forward(m_on, d_on)
            c_up_on = _classify_contacts(m_on, d_on)
            add_check(
                "p01_option_c",
                "upright_zero_initial_contacts_when_switches_ON",
                cond_id,
                "both",
                "all",
                dt_default,
                0,
                c_up_on["added_any"],
                c_up_on["added_any"],
                "contacts",
                0,
                c_up_on["added_any"] == 0,
                "胸部-腕および臀部-大腿接触ON時でも直立基準姿勢qpos0での初期接触・初期貫通ゼロ",
            )

    for cond_id in ("M1", "M4"):
        for chest_on, glute_on in ((False, False), (True, False), (False, True), (True, True)):
            xml_c = build_condition_xml(
                cond_id,
                cfg,
                chest_arm_contact=chest_on,
                glute_thigh_contact=glute_on,
            )
            mc = mujoco.MjModel.from_xml_string(xml_c)
            dc = mujoco.MjData(mc)
            _set_forced_overlap_pose(mc, dc)
            cc = _classify_contacts(mc, dc)

            ca_ok = (cc["chest_arm"] >= 2) if chest_on else (cc["chest_arm"] == 0)
            gt_ok = (cc["glute_thigh"] >= 2) if glute_on else (cc["glute_thigh"] == 0)
            leak_ok = (cc["added_leakage"] == 0) and (cc["vis_leakage"] == 0)
            label = f"switch_chest_{'ON' if chest_on else 'OFF'}_glute_{'ON' if glute_on else 'OFF'}"
            add_check(
                "contact",
                label,
                cond_id,
                "both",
                "all",
                dt_default,
                f"ca={'>=2' if chest_on else '0'},gt={'>=2' if glute_on else '0'},leak=0",
                f"ca={cc['chest_arm']},gt={cc['glute_thigh']},leak={cc['added_leakage']+cc['vis_leakage']}",
                0.0 if (ca_ok and gt_ok and leak_ok) else 1.0,
                "contacts",
                "exact_routing",
                bool(ca_ok and gt_ok and leak_ok),
                "股伸展+20°・腕内転での陽性/陰性対照および可視形状・非対象ペア漏れゼロ",
            )

    # =========================================================================
    # 8. Sanity, Zero-Input, & Per-Physics-Step Contact Impulse (1 ms x 15)
    # =========================================================================
    ctrl_cfg = cfg["control_and_logging"]
    approved_dt = float(ctrl_cfg["physics_timestep_s"])
    approved_fskip = int(ctrl_cfg["frame_skip"])
    approved_ctrl_dt = float(ctrl_cfg["control_period_s"])
    approved_cc_w = float(ctrl_cfg["contact_cost_weight"])

    cfg_timing_ok = (
        abs(approved_dt - 0.001) <= 1.0e-12
        and approved_fskip == 15
        and abs(approved_dt * approved_fskip - approved_ctrl_dt) <= 1.0e-12
        and abs(approved_cc_w) <= 1.0e-15
    )
    add_check(
        "p01_option_c",
        "approved_control_timing_and_zero_contact_penalty",
        "ALL",
        "all",
        "all",
        approved_dt,
        "dt=0.001,skip=15,ctrl=0.015,cc_w=0.0",
        f"dt={approved_dt},skip={approved_fskip},ctrl={approved_ctrl_dt},cc_w={approved_cc_w}",
        0.0 if cfg_timing_ok else 1.0,
        "config",
        "exact",
        cfg_timing_ok,
        "承認設定(timestep=1ms, frame_skip=15, 制御周期=15ms, contact_cost_weight=0.0)",
    )

    ref_iface_core = ConditionInvariantInterface.from_model(
        m0, exclude_root_xy=True, include_cinert_cvel_act_ext=False
    )
    ref_iface_full = ConditionInvariantInterface.from_model(
        m0, exclude_root_xy=True, include_cinert_cvel_act_ext=True
    )

    zi_cfg = cfg["p0_verification"]["zero_input"]
    zi_dur_s = float(zi_cfg["duration_s"])
    pelvis_bid0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    ref_pelvis_z0 = float(d0.xpos[pelvis_bid0, 2])
    fall_z_thresh = float(zi_cfg["fall_pelvis_height_ratio"]) * ref_pelvis_z0
    fall_tilt_rad = math.radians(float(zi_cfg["fall_torso_tilt_deg"]))
    td_bw_ratio = float(zi_cfg["touchdown_force_bw_ratio"])
    hold_s = float(zi_cfg["contact_hold_s"])

    zero_input_rows: list[dict[str, Any]] = []

    for cond_id in cfg["conditions"]:
        m = models[cond_id]
        iface_core = ConditionInvariantInterface.from_model(
            m, exclude_root_xy=True, include_cinert_cvel_act_ext=False
        )
        iface_full = ConditionInvariantInterface.from_model(
            m, exclude_root_xy=True, include_cinert_cvel_act_ext=True
        )

        obs_match = (
            (iface_core.obs_names == ref_iface_core.obs_names)
            and (iface_core.proprio_with_prev_act_names == ref_iface_core.proprio_with_prev_act_names)
            and (iface_full.obs_names == ref_iface_full.obs_names)
        )
        act_match = (iface_core.actuator_names == BASE_ACTUATOR_NAMES) and (
            iface_core.actuator_names == ref_iface_core.actuator_names
        )

        add_check(
            "sanity",
            "obs_and_actuator_names_order_match",
            cond_id,
            "all",
            "all",
            dt_default,
            f"proprio={len(ref_iface_core.obs_names)}/{len(ref_iface_core.proprio_with_prev_act_names)},act={len(BASE_ACTUATOR_NAMES)}",
            f"proprio={len(iface_core.obs_names)}/{len(iface_core.proprio_with_prev_act_names)},act={len(iface_core.actuator_names)}",
            0.0 if (obs_match and act_match) else 1.0,
            "schema",
            "exact",
            bool(obs_match and act_match),
            "B0素体名で統一した固有受容観測(45/62次元)および駆動(17次元)順序の完全一致",
        )

        # Verify PhysicsStepContactRecorder across 40 control steps (40 x 15 = 600 physics steps = 0.60 s)
        mr_ctrl = mujoco.MjModel.from_xml_string(build_condition_xml(cond_id, cfg, timestep_s=approved_dt))
        dr_ctrl = mujoco.MjData(mr_ctrl)
        rec = PhysicsStepContactRecorder.for_model(mr_ctrl)
        zero_ctrl = np.zeros(mr_ctrl.nu, dtype=np.float64)
        sum_step_imp_l = 0.0
        sum_step_imp_r = 0.0
        for _ in range(40):
            c_imp = step_control_with_physics_recording(
                mr_ctrl, dr_ctrl, zero_ctrl, rec, frame_skip=approved_fskip
            )
            sum_step_imp_l += c_imp["left_foot_floor"]
            sum_step_imp_r += c_imp["right_foot_floor"]
        imp_err = max(
            abs(sum_step_imp_l - rec.cumulative_impulse_mag_ns["left_foot_floor"]),
            abs(sum_step_imp_r - rec.cumulative_impulse_mag_ns["right_foot_floor"]),
        )
        rec_ok = (
            rec.physics_steps == 40 * approved_fskip
            and imp_err <= 1.0e-12
            and rec.cumulative_impulse_mag_ns["left_foot_floor"] > 10.0
            and rec.cumulative_impulse_mag_ns["right_foot_floor"] > 10.0
            and rec.cumulative_impulse_mag_ns["added_leakage"] == 0.0
        )
        add_check(
            "p01_option_c",
            "per_physics_step_contact_impulse_recorder",
            cond_id,
            "both",
            "all",
            approved_dt,
            40 * approved_fskip,
            rec.physics_steps,
            imp_err if rec_ok else 1.0,
            "N*s",
            1.0e-12,
            rec_ok,
            f"J_L={rec.cumulative_impulse_mag_ns['left_foot_floor']:.2f}N*s, J_R={rec.cumulative_impulse_mag_ns['right_foot_floor']:.2f}N*s (1ms単位積算)",
        )

        for dt_s in timesteps:
            xml_run = build_condition_xml(cond_id, cfg, timestep_s=dt_s)
            mr = mujoco.MjModel.from_xml_string(xml_run)
            dr = mujoco.MjData(mr)
            iface_r = ConditionInvariantInterface.from_model(
                mr, exclude_root_xy=True, include_cinert_cvel_act_ext=True
            )

            rng = np.random.default_rng(seed)
            mujoco.mj_resetData(mr, dr)
            noise_q = rng.uniform(-1.0e-3, 1.0e-3, size=len(iface_r.hinge_dof_indices))
            for jname, dq in zip(
                (
                    name.split(":")[1]
                    for name in iface_r.obs_names
                    if name.startswith("qpos:") and not name.startswith("qpos:root_")
                ),
                noise_q,
            ):
                jid = mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_JOINT, jname)
                dr.qpos[mr.jnt_qposadr[jid]] += float(dq)
            dr.ctrl[:] = 0.0
            mujoco.mj_forward(mr, dr)

            total_weight_n = float(mujoco.mj_getTotalmass(mr) * abs(mr.opt.gravity[2]))
            td_thresh_n = td_bw_ratio * total_weight_n
            hold_steps = max(1, int(round(hold_s / dt_s)))
            n_steps_zi = int(round(zi_dur_s / dt_s))

            pelvis_bid = mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

            has_nan_inf = False
            warning_sum = 0
            added_contacts_total = 0
            left_hold_cnt = 0
            right_hold_cnt = 0
            left_td_time: float | None = None
            right_td_time: float | None = None
            fall_time: float | None = None
            fall_reason = "none"
            max_abs_qvel = 0.0
            max_foot_fz_n = 0.0
            foot_impulse_z_ns = 0.0
            max_load_disp_mm = 0.0

            movable_jids = [
                mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_JOINT, it["joint_name"])
                for it in _movable_axes_for_condition(cfg, cond_id)
            ]

            steps_executed = 0
            for _ in range(1, n_steps_zi + 1):
                mujoco.mj_step(mr, dr)
                steps_executed += 1
                obs_vec = iface_r.extract_obs(dr, include_cinert_cvel_act_ext=True)

                if not (
                    np.all(np.isfinite(dr.qpos))
                    and np.all(np.isfinite(dr.qvel))
                    and np.all(np.isfinite(dr.qacc))
                    and np.all(np.isfinite(obs_vec))
                ):
                    has_nan_inf = True
                    break

                warning_sum = int(np.sum(dr.warning.number))
                if warning_sum > 0:
                    break

                max_abs_qvel = max(max_abs_qvel, float(np.max(np.abs(dr.qvel))))
                cc = _classify_contacts(mr, dr)
                added_contacts_total += cc["added_any"]

                grf = compute_foot_vertical_grf_n(mr, dr)
                max_foot_fz_n = max(max_foot_fz_n, grf["left"], grf["right"])
                foot_impulse_z_ns += (grf["left"] + grf["right"]) * dt_s

                left_hold_cnt = (left_hold_cnt + 1) if grf["left"] > td_thresh_n else 0
                right_hold_cnt = (right_hold_cnt + 1) if grf["right"] > td_thresh_n else 0
                if left_td_time is None and left_hold_cnt >= hold_steps:
                    left_td_time = float(dr.time - (hold_steps - 1) * dt_s)
                if right_td_time is None and right_hold_cnt >= hold_steps:
                    right_td_time = float(dr.time - (hold_steps - 1) * dt_s)

                for mjid in movable_jids:
                    q_mm = abs(float(dr.qpos[mr.jnt_qposadr[mjid]]) * 1000.0)
                    if q_mm > max_load_disp_mm:
                        max_load_disp_mm = q_mm

                if fall_time is None:
                    pz = float(dr.xpos[pelvis_bid, 2])
                    tilt = compute_torso_tilt_rad(mr, dr)
                    if pz < fall_z_thresh:
                        fall_time = float(dr.time)
                        fall_reason = "pelvis_height_below_60pct"
                    elif tilt > fall_tilt_rad:
                        fall_time = float(dr.time)
                        fall_reason = "torso_tilt_above_60deg"

            no_unintended_reset = (steps_executed == n_steps_zi) and abs(float(dr.time) - zi_dur_s) <= dt_s
            bounded_natural_motion = max_abs_qvel < 200.0
            touchdown_confirmed = (left_td_time is not None) and (right_td_time is not None)
            sanity_ok = (
                (not has_nan_inf)
                and (warning_sum == 0)
                and no_unintended_reset
                and bounded_natural_motion
                and touchdown_confirmed
                and (added_contacts_total == 0)
            )

            _ = compute_hip_external_rotation_rad(mr, dr)
            _ = compute_shoulder_abduction_rad(mr, dr)
            _ = compute_foot_toe_out_rad(mr, dr)

            add_check(
                "sanity",
                "zero_input_no_nan_warn_reset_and_touchdown",
                cond_id,
                "all",
                "all",
                dt_s,
                "finite,warn=0,full_horizon,touchdown=both,added_con=0",
                f"nan={has_nan_inf},warn={warning_sum},steps={steps_executed}/{n_steps_zi},td=({left_td_time is not None},{right_td_time is not None}),add_con={added_contacts_total}",
                0.0 if sanity_ok else 1.0,
                "status",
                "all_clean",
                sanity_ok,
                f"natural_fall_t={fall_time if fall_time is not None else 'none'}s ({fall_reason}), foot_Jz={foot_impulse_z_ns:.1f}N*s",
            )

            zero_input_rows.append(
                {
                    "series_id": series_id,
                    "base_id": base_id,
                    "trial_category": "p0_zero_input_sanity_not_gait",
                    "condition_id": cond_id,
                    "seed": seed,
                    "dt_s": dt_s,
                    "duration_s": zi_dur_s,
                    "steps_executed": steps_executed,
                    "left_touchdown_s": left_td_time,
                    "right_touchdown_s": right_td_time,
                    "peak_foot_grf_n": max_foot_fz_n,
                    "total_foot_vertical_impulse_ns": foot_impulse_z_ns,
                    "natural_fall_detected_s": fall_time,
                    "natural_fall_reason": fall_reason,
                    "max_abs_qvel": max_abs_qvel,
                    "max_load_disp_mm": max_load_disp_mm,
                    "added_geom_contacts": added_contacts_total,
                    "nan_or_inf": has_nan_inf,
                    "mujoco_warnings": warning_sum,
                }
            )

    pd.DataFrame(zero_input_rows).to_csv(results_dir / "p0_zero_input.csv", index=False)

    df_checks = pd.DataFrame([asdict(r) for r in records])
    df_checks.to_csv(results_dir / "p0_checks.csv", index=False)

    group_order = [
        "structure",
        "static_comparison",
        "preload",
        "free_decay",
        "timestep_sensitivity",
        "reaction",
        "contact",
        "sanity",
        "p01_option_c",
    ]
    summary_rows: list[dict[str, Any]] = []
    for grp in group_order:
        sub = df_checks[df_checks["check_group"] == grp]
        if len(sub) == 0:
            summary_rows.append(
                {
                    "series_id": series_id,
                    "base_id": base_id,
                    "check_group": grp,
                    "total_checks": 0,
                    "pass_count": 0,
                    "fail_count": 0,
                    "skip_count": 1,
                    "max_error": np.nan,
                    "group_status": "SKIP",
                }
            )
            continue
        n_pass = int((sub["status"] == "PASS").sum())
        n_fail = int((sub["status"] == "FAIL").sum())
        n_skip = int((sub["status"] == "SKIP").sum())
        grp_status = (
            "PASS"
            if (n_fail == 0 and n_skip == 0 and n_pass == len(sub))
            else ("FAIL" if n_fail > 0 else "SKIP")
        )
        summary_rows.append(
            {
                "series_id": series_id,
                "base_id": base_id,
                "check_group": grp,
                "total_checks": int(len(sub)),
                "pass_count": n_pass,
                "fail_count": n_fail,
                "skip_count": n_skip,
                "max_error": float(sub["error"].max()),
                "group_status": grp_status,
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(results_dir / "p0_summary.csv", index=False)

    elapsed_s = time.perf_counter() - t_start
    overall_pass = bool(
        (df_summary["group_status"] == "PASS").all()
        and int((df_checks["status"] == "FAIL").sum()) == 0
        and int((df_checks["status"] == "SKIP").sum()) == 0
    )

    run_info = {
        "series_id": series_id,
        "spec_revision": cfg.get("spec_revision", "P0.1"),
        "base_id": base_id,
        "overall_status": "PASS" if overall_pass else "HOLD",
        "seed": seed,
        "elapsed_seconds": elapsed_s,
        "total_checks": int(len(df_checks)),
        "pass_count": int((df_checks["status"] == "PASS").sum()),
        "fail_count": int((df_checks["status"] == "FAIL").sum()),
        "skip_count": int((df_checks["status"] == "SKIP").sum()),
        "option_c_candidates_evaluated": int(len(df_candidates)),
        "summary_by_group": summary_rows,
    }
    (results_dir / "p0_run_info.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return run_info


if __name__ == "__main__":
    info = run_p0_verification()
    print(
        f"[gait-v01 {info['spec_revision']} / {info['base_id']}] overall={info['overall_status']} "
        f"({info['pass_count']}/{info['total_checks']} PASS, "
        f"FAIL={info['fail_count']}, SKIP={info['skip_count']}) "
        f"in {info['elapsed_seconds']:.2f}s"
    )
    for row in info["summary_by_group"]:
        print(
            f"  - {row['check_group']:22s}: {row['group_status']:4s} "
            f"({row['pass_count']:3d}/{row['total_checks']:3d}) max_error={row['max_error']:.3e}"
        )
