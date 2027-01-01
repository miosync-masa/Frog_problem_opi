"""Full P1 Cross-Condition Biomechanical Evaluator (B0 / Option C, M0..M5, 5 Training Seeds).

Evaluates frozen M1-trained representative checkpoints (selected solely on validation seeds 50..54)
across M0..M5 on paired evaluation seeds 100..109, executes steady-window 134-step open-loop
identical-torque replay with synchronized M4-M2-M3+M1 pelvis interaction, exports 1 ms NatuPy
thorax & upper-arm coupling archives, and aggregates paired within-seed contrasts per SPEC §4.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pandas as pd
import torch

from gait_env import (
    ACTION_SCALE,
    MAX_EPISODE_CTRL_STEPS,
    SingleGaitEnv,
    TRANSIENT_CTRL_STEPS,
    render_policy_video_mp4,
    run_open_loop_torque_replay_detailed,
)
from generate_models import V01_DIR, load_config
from natupy_export import NATUPY_SCHEMA_METADATA, NatuPyRecorder
from observables import (
    compute_foot_toe_out_rad,
    compute_hip_external_rotation_rad,
    compute_load_reaction_moments_about_com,
    compute_shoulder_abduction_rad,
    compute_torso_tilt_rad,
)
from ppo_train import (
    FINAL_EVAL_SEEDS,
    VALIDATION_SEEDS,
    ActorCritic,
    RunningMeanStd,
    evaluate_frozen_policy_and_extract_openloop,
    load_atomic_checkpoint,
    resolve_eval_body_context,
)

CONDITION_IDS: tuple[str, ...] = ("M0", "M1", "M2", "M3", "M4", "M5")
MOMENT_PHASE_MIN_AMP_NM: float = 0.05


def _nanmean(vals: list[float] | np.ndarray | pd.Series) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    return float(np.mean(fin)) if fin.size > 0 else math.nan


def _nanstd(vals: list[float] | np.ndarray | pd.Series, ddof: int = 1) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size <= ddof:
        return math.nan
    return float(np.std(fin, ddof=ddof))


def _circular_mean_rad(angles: list[float]) -> float:
    fin = [a for a in angles if math.isfinite(a)]
    if not fin:
        return math.nan
    s = float(np.mean([math.sin(a) for a in fin]))
    c = float(np.mean([math.cos(a) for a in fin]))
    if math.hypot(s, c) < 1.0e-9:
        return math.nan
    return math.atan2(s, c)


def _wrap_pi(angle_rad: float) -> float:
    if not math.isfinite(angle_rad):
        return math.nan
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


class EpisodeBiomechanicsTracker:
    """Read-only 1 ms physics-step biomechanical observer for SPEC §4 primary & secondary metrics."""

    def __init__(self, env: SingleGaitEnv, record_natupy: bool = False) -> None:
        self.env = env
        self.model = env.model
        self._scratch = mujoco.MjData(self.model)
        self.natupy = NatuPyRecorder(self.model) if record_natupy else None

        self.abdomen_z_qadr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "abdomen_z")]
        )
        self.abdomen_y_qadr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "abdomen_y")]
        )
        self.abdomen_x_qadr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "abdomen_x")]
        )
        self.r_sh2_qadr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_shoulder2")]
        )
        self.l_sh2_qadr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "left_shoulder2")]
        )

        # Optional movable load slide qpos addresses
        self.load_slide_qadrs: dict[str, list[int]] = {}
        for bname in ("left_chest", "right_chest", "left_glute", "right_glute"):
            adrs: list[int] = []
            for ax in ("x", "y", "z"):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{bname}_{ax}")
                if jid >= 0:
                    adrs.append(int(self.model.jnt_qposadr[jid]))
            if len(adrs) == 3:
                self.load_slide_qadrs[bname] = adrs

        # 30-step ring buffer of foot center XY to capture exact position at touchdown onset (t_confirm - 29 ms)
        hold_steps = max(1, int(round(env.contact_rec.hold_duration_s / env.dt_phys)))
        self._foot_xy_ring: deque[dict[str, np.ndarray]] = deque(maxlen=hold_steps + 2)
        self._recorded_td_count = 0
        self.touchdown_foot_events: list[tuple[str, float, np.ndarray]] = []

        # Steady-state (t > 2.010 s) time-series buffers
        self.steady_t: list[float] = []
        self.steady_pelvis_xy: list[np.ndarray] = []
        self.steady_pelvis_quat: list[np.ndarray] = []
        self.steady_foot_fwd_xy_left: list[np.ndarray] = []
        self.steady_foot_fwd_xy_right: list[np.ndarray] = []
        self.steady_in_stance_left: list[bool] = []
        self.steady_in_stance_right: list[bool] = []
        self.steady_hip_ext_rad: list[float] = []
        self.steady_sh_abd_joint_rad: list[float] = []
        self.steady_sh_abd_geom_rad: list[float] = []
        self.steady_l_sh2_rad: list[float] = []
        self.steady_r_sh2_rad: list[float] = []
        self.steady_abdomen_z_rad: list[float] = []
        self.steady_abdomen_x_rad: list[float] = []
        self.steady_torso_tilt_rad: list[float] = []
        self.steady_chest_disp_m: list[float] = []
        self.steady_glute_disp_m: list[float] = []
        self.steady_chest_z_m: list[float] = []
        self.steady_glute_z_m: list[float] = []
        self.steady_m_chest_world: list[np.ndarray] = []
        self.steady_m_glute_world: list[np.ndarray] = []
        self.steady_m_total_world: list[np.ndarray] = []

        self.l_foot_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_foot")
        self.r_foot_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_foot")
        self._com_xy_at_steady: np.ndarray | None = None

    def observe_substep(self, model: mujoco.MjModel, data: mujoco.MjData, ctrl_step_idx: int) -> None:
        if self.natupy is not None:
            self.natupy.record_substep(data, ctrl_step_idx)

        l_xy = data.site_xpos[self.env.left_foot_sid, :2].copy()
        r_xy = data.site_xpos[self.env.right_foot_sid, :2].copy()
        self._foot_xy_ring.append({"left": l_xy, "right": r_xy})

        # Capture newly confirmed touchdown events using the foot center from onset (oldest ring entry)
        tds = self.env.contact_rec.touchdown_events_s
        while self._recorded_td_count < len(tds):
            side, t_onset = tds[self._recorded_td_count]
            onset_xy = self._foot_xy_ring[0][side].copy()
            self.touchdown_foot_events.append((side, t_onset, onset_xy))
            self._recorded_td_count += 1

        t_now = float(data.time)
        t_steady_start = TRANSIENT_CTRL_STEPS * self.env.dt_ctrl
        if abs(t_now - t_steady_start) < 0.5 * self.env.dt_phys:
            self._com_xy_at_steady = data.subtree_com[1, :2].copy()

        if t_now <= t_steady_start + 0.5 * self.env.dt_phys:
            return

        if self._com_xy_at_steady is None:
            self._com_xy_at_steady = data.subtree_com[1, :2].copy()

        self.steady_t.append(t_now)
        self.steady_pelvis_xy.append(data.xpos[self.env.pelvis_bid, :2].copy())
        self.steady_pelvis_quat.append(data.xquat[self.env.pelvis_bid].copy())

        r_lf = data.xmat[self.l_foot_bid].reshape(3, 3)
        r_rf = data.xmat[self.r_foot_bid].reshape(3, 3)
        self.steady_foot_fwd_xy_left.append(r_lf[:2, 0].copy())
        self.steady_foot_fwd_xy_right.append(r_rf[:2, 0].copy())
        self.steady_in_stance_left.append(bool(self.env.contact_rec.foot_in_stance["left"]))
        self.steady_in_stance_right.append(bool(self.env.contact_rec.foot_in_stance["right"]))

        hip_ext = compute_hip_external_rotation_rad(model, data)
        self.steady_hip_ext_rad.append(0.5 * (hip_ext["left"] + hip_ext["right"]))

        sh_abd = compute_shoulder_abduction_rad(model, data)
        self.steady_sh_abd_joint_rad.append(
            0.5 * (sh_abd["left"]["primary_joint_rad"] + sh_abd["right"]["primary_joint_rad"])
        )
        self.steady_sh_abd_geom_rad.append(
            0.5 * (sh_abd["left"]["frontal_geometric_rad"] + sh_abd["right"]["frontal_geometric_rad"])
        )
        self.steady_l_sh2_rad.append(float(data.qpos[self.l_sh2_qadr]))
        self.steady_r_sh2_rad.append(float(data.qpos[self.r_sh2_qadr]))
        self.steady_abdomen_z_rad.append(float(data.qpos[self.abdomen_z_qadr]))
        self.steady_abdomen_x_rad.append(float(data.qpos[self.abdomen_x_qadr]))
        self.steady_torso_tilt_rad.append(compute_torso_tilt_rad(model, data))

        # Load displacements (m)
        chest_norms = []
        chest_zs = []
        for bn in ("left_chest", "right_chest"):
            if bn in self.load_slide_qadrs:
                q_xyz = data.qpos[self.load_slide_qadrs[bn]]
                chest_norms.append(float(np.linalg.norm(q_xyz)))
                chest_zs.append(float(q_xyz[2]))
        if chest_norms:
            self.steady_chest_disp_m.append(0.5 * sum(chest_norms))
            self.steady_chest_z_m.append(0.5 * sum(chest_zs))

        glute_norms = []
        glute_zs = []
        for bn in ("left_glute", "right_glute"):
            if bn in self.load_slide_qadrs:
                q_xyz = data.qpos[self.load_slide_qadrs[bn]]
                glute_norms.append(float(np.linalg.norm(q_xyz)))
                glute_zs.append(float(q_xyz[2]))
        if glute_norms:
            self.steady_glute_disp_m.append(0.5 * sum(glute_norms))
            self.steady_glute_z_m.append(0.5 * sum(glute_zs))

        moms = compute_load_reaction_moments_about_com(model, self._scratch, data)
        self.steady_m_chest_world.append(moms["chest_world_nm"])
        self.steady_m_glute_world.append(moms["glute_world_nm"])
        self.steady_m_total_world.append(moms["total_world_nm"])

    def summarize(self) -> dict[str, float]:
        """Compute steady-state biomechanical metrics (strictly NaN whenever unobserved)."""
        nan_keys = [
            "step_width_m",
            "step_length_m",
            "n_steady_steps",
            "toe_out_left_rad",
            "toe_out_right_rad",
            "toe_out_mean_rad",
            "hip_ext_rot_mean_rad",
            "shoulder_abd_joint_mean_rad",
            "shoulder_abd_geom_mean_rad",
            "arm_swing_p2p_rad",
            "pelvis_lat_osc_p2p_m",
            "pelvis_roll_p2p_rad",
            "pelvis_yaw_p2p_rad",
            "thorax_pelvis_rel_yaw_p2p_rad",
            "thorax_pelvis_rel_roll_p2p_rad",
            "torso_tilt_steady_mean_rad",
            "chest_disp_rms_mm",
            "chest_disp_max_mm",
            "chest_z_p2p_mm",
            "glute_disp_rms_mm",
            "glute_disp_max_mm",
            "glute_z_p2p_mm",
            "chest_mom_roll_rms_nm",
            "chest_mom_pitch_rms_nm",
            "chest_mom_yaw_rms_nm",
            "chest_mom_3d_rms_nm",
            "glute_mom_roll_rms_nm",
            "glute_mom_pitch_rms_nm",
            "glute_mom_yaw_rms_nm",
            "glute_mom_3d_rms_nm",
            "total_mom_roll_rms_nm",
            "total_mom_pitch_rms_nm",
            "total_mom_yaw_rms_nm",
            "total_mom_3d_rms_nm",
            "moment_3d_cancellation_ratio",
            "chest_yaw_phase_rad",
            "glute_yaw_phase_rad",
            "chest_glute_yaw_phase_diff_rad",
            "chest_roll_phase_rad",
            "glute_roll_phase_rad",
            "chest_glute_roll_phase_diff_rad",
        ]
        if len(self.steady_t) == 0:
            out = {k: math.nan for k in nan_keys}
            out["n_steady_steps"] = 0.0
            if self.natupy is not None:
                out.update(self.natupy.summarize_steady_window())
            return out

        # Progression unit vector in steady state
        com_end = self.env.data.subtree_com[1, :2]
        com_start = self._com_xy_at_steady if self._com_xy_at_steady is not None else self.env._com_xy_start
        d_xy = com_end - com_start
        d_norm = float(np.linalg.norm(d_xy))
        if d_norm >= 0.10:
            e_prog = d_xy / d_norm
        else:
            e_prog = np.array([1.0, 0.0], dtype=np.float64)
        e_lat = np.array([-e_prog[1], e_prog[0]], dtype=np.float64)

        # 1. Step width (歩隔) and step length (歩幅) from consecutive alternating touchdowns in steady window
        t_steady_min = TRANSIENT_CTRL_STEPS * self.env.dt_ctrl - 1.0e-6
        steady_tds = [(s, t, xy) for (s, t, xy) in self.touchdown_foot_events if t >= t_steady_min]
        step_widths: list[float] = []
        step_lengths: list[float] = []
        for k in range(len(steady_tds) - 1):
            s0, _, xy0 = steady_tds[k]
            s1, _, xy1 = steady_tds[k + 1]
            if s0 != s1:
                delta_xy = xy1 - xy0
                step_widths.append(abs(float(np.dot(delta_xy, e_lat))))
                step_lengths.append(float(np.dot(delta_xy, e_prog)))

        step_width_m = float(np.mean(step_widths)) if step_widths else math.nan
        step_length_m = float(np.mean(step_lengths)) if step_lengths else math.nan

        # 2. Stance toe-out angle (outward positive for both feet, relative to progression direction e_prog)
        def _toe_out_series(fwd_list: list[np.ndarray], stance_mask: list[bool], sign_out: float) -> float:
            vals = []
            for fwd_xy, in_st in zip(fwd_list, stance_mask):
                if in_st:
                    ang = sign_out * math.atan2(float(np.dot(fwd_xy, e_lat)), float(np.dot(fwd_xy, e_prog)))
                    vals.append(ang)
            return float(np.mean(vals)) if vals else math.nan

        toe_l = _toe_out_series(self.steady_foot_fwd_xy_left, self.steady_in_stance_left, +1.0)
        toe_r = _toe_out_series(self.steady_foot_fwd_xy_right, self.steady_in_stance_right, -1.0)
        toe_mean = _nanmean([toe_l, toe_r])

        # 3. Joint & pelvis kinematics
        l_sh2 = np.asarray(self.steady_l_sh2_rad, dtype=np.float64)
        r_sh2 = np.asarray(self.steady_r_sh2_rad, dtype=np.float64)
        arm_swing_p2p = 0.5 * float((np.percentile(l_sh2, 97.5) - np.percentile(l_sh2, 2.5)) + (np.percentile(r_sh2, 97.5) - np.percentile(r_sh2, 2.5)))

        t_arr = np.asarray(self.steady_t, dtype=np.float64)
        pel_xy = np.asarray(self.steady_pelvis_xy, dtype=np.float64)
        pel_lat = pel_xy @ e_lat
        if t_arr.size >= 10:
            slope, intercept = np.polyfit(t_arr - t_arr[0], pel_lat, 1)
            pel_lat_detrend = pel_lat - (slope * (t_arr - t_arr[0]) + intercept)
        else:
            pel_lat_detrend = pel_lat - np.mean(pel_lat)
        pel_lat_p2p = float(np.percentile(pel_lat_detrend, 97.5) - np.percentile(pel_lat_detrend, 2.5))

        # Extract pelvis roll and yaw wrt progression heading
        prog_heading = math.atan2(float(e_prog[1]), float(e_prog[0]))
        pel_rolls = []
        pel_yaws = []
        for q in self.steady_pelvis_quat:
            qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
            pel_yaws.append(_wrap_pi(yaw - prog_heading))
            pel_rolls.append(roll)
        pel_roll_arr = np.asarray(pel_rolls, dtype=np.float64)
        pel_yaw_arr = np.unwrap(np.asarray(pel_yaws, dtype=np.float64))
        pel_roll_p2p = float(np.percentile(pel_roll_arr, 97.5) - np.percentile(pel_roll_arr, 2.5))
        pel_yaw_p2p = float(np.percentile(pel_yaw_arr, 97.5) - np.percentile(pel_yaw_arr, 2.5))

        abd_z = np.asarray(self.steady_abdomen_z_rad, dtype=np.float64)
        abd_x = np.asarray(self.steady_abdomen_x_rad, dtype=np.float64)
        tp_yaw_p2p = float(np.percentile(abd_z, 97.5) - np.percentile(abd_z, 2.5))
        tp_roll_p2p = float(np.percentile(abd_x, 97.5) - np.percentile(abd_x, 2.5))

        # 4. Load relative displacements (mm; NaN when part is absent/fixed -> 0.0 for fixed M1, NaN for M0)
        cond_id = self.env.condition_id
        if self.steady_chest_disp_m:
            cd_mm = np.asarray(self.steady_chest_disp_m, dtype=np.float64) * 1000.0
            cz_mm = np.asarray(self.steady_chest_z_m, dtype=np.float64) * 1000.0
            chest_rms_mm = float(np.sqrt(np.mean(cd_mm**2)))
            chest_max_mm = float(np.max(cd_mm))
            chest_z_p2p_mm = float(np.percentile(cz_mm, 97.5) - np.percentile(cz_mm, 2.5))
        elif cond_id == "M0":
            chest_rms_mm, chest_max_mm, chest_z_p2p_mm = math.nan, math.nan, math.nan
        else:
            chest_rms_mm, chest_max_mm, chest_z_p2p_mm = 0.0, 0.0, 0.0

        if self.steady_glute_disp_m:
            gd_mm = np.asarray(self.steady_glute_disp_m, dtype=np.float64) * 1000.0
            gz_mm = np.asarray(self.steady_glute_z_m, dtype=np.float64) * 1000.0
            glute_rms_mm = float(np.sqrt(np.mean(gd_mm**2)))
            glute_max_mm = float(np.max(gd_mm))
            glute_z_p2p_mm = float(np.percentile(gz_mm, 97.5) - np.percentile(gz_mm, 2.5))
        elif cond_id == "M0":
            glute_rms_mm, glute_max_mm, glute_z_p2p_mm = math.nan, math.nan, math.nan
        else:
            glute_rms_mm, glute_max_mm, glute_z_p2p_mm = 0.0, 0.0, 0.0

        # 5. CoM-referenced attachment reaction moments in progression frame & gait-cycle phase
        e_roll3 = np.array([e_prog[0], e_prog[1], 0.0], dtype=np.float64)
        e_pitch3 = np.array([e_lat[0], e_lat[1], 0.0], dtype=np.float64)

        mc_w = np.asarray(self.steady_m_chest_world, dtype=np.float64)
        mg_w = np.asarray(self.steady_m_glute_world, dtype=np.float64)
        mt_w = np.asarray(self.steady_m_total_world, dtype=np.float64)

        def _proj_moms(mw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            m_roll = mw @ e_roll3
            m_pitch = mw @ e_pitch3
            m_yaw = mw[:, 2]
            m_3d = np.linalg.norm(mw, axis=1)
            return m_roll, m_pitch, m_yaw, m_3d

        mc_r, mc_p, mc_y, mc_3d = _proj_moms(mc_w)
        mg_r, mg_p, mg_y, mg_3d = _proj_moms(mg_w)
        mt_r, mt_p, mt_y, mt_3d = _proj_moms(mt_w)

        def _rms_demean(x: np.ndarray, keep_dc: bool = False) -> float:
            if cond_id == "M0":
                return math.nan
            y = x if keep_dc else (x - np.mean(x))
            return float(np.sqrt(np.mean(y**2)))

        mc_3d_dyn = float(np.sqrt(np.mean(np.sum((mc_w - np.mean(mc_w, axis=0)) ** 2, axis=1)))) if cond_id != "M0" else math.nan
        mg_3d_dyn = float(np.sqrt(np.mean(np.sum((mg_w - np.mean(mg_w, axis=0)) ** 2, axis=1)))) if cond_id != "M0" else math.nan
        mt_3d_dyn = float(np.sqrt(np.mean(np.sum((mt_w - np.mean(mt_w, axis=0)) ** 2, axis=1)))) if cond_id != "M0" else math.nan
        denom = (mc_3d_dyn + mg_3d_dyn) if (math.isfinite(mc_3d_dyn) and math.isfinite(mg_3d_dyn)) else 0.0
        cancel_ratio = (mt_3d_dyn / denom) if denom > 0.05 else math.nan

        # Gait-cycle fundamental harmonic phase anchored to steady right-foot (or left-foot) touchdowns
        r_steady_tds = [t for (s, t, _) in steady_tds if s == "right"]
        anchor_tds = r_steady_tds if len(r_steady_tds) >= 2 else [t for (s, t, _) in steady_tds if s == "left"]

        def _cycle_phase_rad(sig: np.ndarray) -> float:
            if cond_id == "M0" or len(anchor_tds) < 2:
                return math.nan
            phasors: list[complex] = []
            for k in range(len(anchor_tds) - 1):
                t0_c, t1_c = anchor_tds[k], anchor_tds[k + 1]
                dur_c = t1_c - t0_c
                if not (0.25 <= dur_c <= 2.50):
                    continue
                mask_c = (t_arr >= t0_c) & (t_arr < t1_c)
                if np.sum(mask_c) < 20:
                    continue
                tc = t_arr[mask_c]
                sc = sig[mask_c] - np.mean(sig[mask_c])
                phi_grid = 2.0 * math.pi * (tc - t0_c) / dur_c
                c1 = 2.0 * complex(float(np.mean(sc * np.cos(phi_grid))), -float(np.mean(sc * np.sin(phi_grid))))
                phasors.append(c1)
            if not phasors:
                return math.nan
            mean_c1 = sum(phasors) / len(phasors)
            if abs(mean_c1) < MOMENT_PHASE_MIN_AMP_NM:
                return math.nan
            return math.atan2(mean_c1.imag, mean_c1.real)

        cy_ph = _cycle_phase_rad(mc_y)
        gy_ph = _cycle_phase_rad(mg_y)
        dy_ph = _wrap_pi(cy_ph - gy_ph) if (math.isfinite(cy_ph) and math.isfinite(gy_ph)) else math.nan

        cr_ph = _cycle_phase_rad(mc_r)
        gr_ph = _cycle_phase_rad(mg_r)
        dr_ph = _wrap_pi(cr_ph - gr_ph) if (math.isfinite(cr_ph) and math.isfinite(gr_ph)) else math.nan

        out = {
            "step_width_m": step_width_m,
            "step_length_m": step_length_m,
            "n_steady_steps": float(len(step_widths)),
            "toe_out_left_rad": toe_l,
            "toe_out_right_rad": toe_r,
            "toe_out_mean_rad": toe_mean,
            "hip_ext_rot_mean_rad": float(np.mean(self.steady_hip_ext_rad)),
            "shoulder_abd_joint_mean_rad": float(np.mean(self.steady_sh_abd_joint_rad)),
            "shoulder_abd_geom_mean_rad": float(np.mean(self.steady_sh_abd_geom_rad)),
            "arm_swing_p2p_rad": arm_swing_p2p,
            "pelvis_lat_osc_p2p_m": pel_lat_p2p,
            "pelvis_roll_p2p_rad": pel_roll_p2p,
            "pelvis_yaw_p2p_rad": pel_yaw_p2p,
            "thorax_pelvis_rel_yaw_p2p_rad": tp_yaw_p2p,
            "thorax_pelvis_rel_roll_p2p_rad": tp_roll_p2p,
            "torso_tilt_steady_mean_rad": float(np.mean(self.steady_torso_tilt_rad)),
            "chest_disp_rms_mm": chest_rms_mm,
            "chest_disp_max_mm": chest_max_mm,
            "chest_z_p2p_mm": chest_z_p2p_mm,
            "glute_disp_rms_mm": glute_rms_mm,
            "glute_disp_max_mm": glute_max_mm,
            "glute_z_p2p_mm": glute_z_p2p_mm,
            "chest_mom_roll_rms_nm": _rms_demean(mc_r),
            "chest_mom_pitch_rms_nm": _rms_demean(mc_p),
            "chest_mom_yaw_rms_nm": _rms_demean(mc_y),
            "chest_mom_3d_rms_nm": mc_3d_dyn,
            "glute_mom_roll_rms_nm": _rms_demean(mg_r),
            "glute_mom_pitch_rms_nm": _rms_demean(mg_p),
            "glute_mom_yaw_rms_nm": _rms_demean(mg_y),
            "glute_mom_3d_rms_nm": mg_3d_dyn,
            "total_mom_roll_rms_nm": _rms_demean(mt_r),
            "total_mom_pitch_rms_nm": _rms_demean(mt_p),
            "total_mom_yaw_rms_nm": _rms_demean(mt_y),
            "total_mom_3d_rms_nm": mt_3d_dyn,
            "moment_3d_cancellation_ratio": cancel_ratio,
            "chest_yaw_phase_rad": cy_ph,
            "glute_yaw_phase_rad": gy_ph,
            "chest_glute_yaw_phase_diff_rad": dy_ph,
            "chest_roll_phase_rad": cr_ph,
            "glute_roll_phase_rad": gr_ph,
            "chest_glute_roll_phase_diff_rad": dr_ph,
        }
        if self.natupy is not None:
            out.update(self.natupy.summarize_steady_window())
        return out


def run_full_p1_evaluation(
    *,
    train_seeds: list[int] | tuple[int, ...] = (0, 1, 2, 3, 4),
    eval_seeds: list[int] | tuple[int, ...] = FINAL_EVAL_SEEDS,
    results_root: Path = V01_DIR / "results",
    out_dir: Path = V01_DIR / "results" / "p1_eval",
    render_videos: bool = True,
    checkpoint_dir_pattern: str = "p1_M1_seed{seed}",
    body_spec: dict[str, Any] | None = None,
    body_variant_id: str | None = None,
    foot_variant_id: str | None = None,
    allow_body_transfer: bool = False,
) -> dict[str, Any]:
    """Run complete P1 cross-condition evaluation across all trained seeds and M0..M5.

    Enforces Strict body and foot matching by default (auto-restoring the checkpoint's body/foot
    variant and rejecting explicit mismatches; cross-dimension 17<->21 zero-padding is always rejected).
    """
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    natupy_npz_dir = out_dir / "natupy_1ms"
    natupy_npz_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config()

    all_ep_rows: list[dict[str, Any]] = []
    all_openloop_rows: list[dict[str, Any]] = []
    openloop_interactions: list[dict[str, Any]] = []
    natupy_manifest_entries: list[dict[str, Any]] = []
    selected_ckpt_records: list[dict[str, Any]] = []
    sample_natupy_csv_written = False

    best_video_seed: int | None = None
    best_video_rate = -1.0
    loaded_policies: dict[int, tuple[ActorCritic, RunningMeanStd, dict[str, Any], dict[str, Any]]] = {}

    for s_train in train_seeds:
        seed_dir = results_root / checkpoint_dir_pattern.format(seed=s_train)
        ckpt_path = seed_dir / "selected_checkpoint.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Missing selected checkpoint {ckpt_path} for training seed {s_train}."
            )
        model, obs_rms, ckpt_meta = load_atomic_checkpoint(ckpt_path, device, allow_smoke=False)
        body_ctx = resolve_eval_body_context(
            ckpt_meta,
            requested_body_spec=body_spec,
            requested_body_variant_id=body_variant_id,
            requested_foot_variant_id=foot_variant_id,
            allow_body_transfer=allow_body_transfer,
            cfg=cfg,
        )
        loaded_policies[int(s_train)] = (model, obs_rms, ckpt_meta, body_ctx)

        eval_vid = body_ctx["eval_body_variant_id"]
        eval_spec = body_ctx["eval_body_spec"]
        eval_spec_json = body_ctx["eval_body_spec_json"]
        eval_fid = body_ctx["eval_foot_variant_id"]
        train_rid = body_ctx["train_reward_id"]
        train_lam = body_ctx["train_flight_penalty_lambda"] if train_rid == "R1" else None
        eval_xml_hashes_by_cond: dict[str, str] = {}

        # 1. Closed-loop frozen-controller evaluation across M0..M5 with paired eval_seeds 100..109
        for cond_id in CONDITION_IDS:
            env = SingleGaitEnv(
                condition_id=cond_id,
                cfg=cfg,
                body_spec=eval_spec,
                body_variant_id=eval_vid,
                foot_variant_id=eval_fid,
                reward_id=train_rid,
                flight_penalty_lambda=train_lam,
            )
            eval_xml_hashes_by_cond[cond_id] = env.xml_sha256
            for s_eval in eval_seeds:
                rec_natupy = int(s_eval) == int(eval_seeds[0])
                tracker = EpisodeBiomechanicsTracker(env, record_natupy=rec_natupy)
                obs = env.reset(rng=np.random.default_rng(int(s_eval)))
                ep_m = None
                for _ in range(MAX_EPISODE_CTRL_STEPS):
                    act = model.act_deterministic(obs_rms.normalize(obs), device)
                    obs, _, term, trunc, info = env.step(act, substep_observer=tracker.observe_substep)
                    if term or trunc:
                        ep_m = info["episode_metrics"]
                        break
                assert ep_m is not None
                bio_summary = tracker.summarize()

                if rec_natupy and tracker.natupy is not None:
                    npz_path = natupy_npz_dir / f"natupy_1ms_seed{s_train}_{cond_id}_eval{s_eval}.npz"
                    manifest_entry = tracker.natupy.save_compressed_npz(
                        npz_path,
                        extra_meta={
                            "series_id": "gait-v01",
                            "base_id": eval_fid,
                            "body_eval_mode": body_ctx["body_eval_mode"],
                            "train_seed": int(s_train),
                            "selected_update_idx": int(ckpt_meta["update_idx"]),
                            "train_condition": body_ctx["train_condition"],
                            "train_body_variant_id": body_ctx["train_body_variant_id"],
                            "train_body_spec_json": body_ctx["train_body_spec_json"],
                            "train_body_provenance": body_ctx["train_body_provenance"],
                            "train_foot_variant_id": body_ctx["train_foot_variant_id"],
                            "train_reward_id": train_rid,
                            "train_xml_sha256": body_ctx["train_xml_sha256"],
                            "eval_condition": cond_id,
                            "eval_body_variant_id": eval_vid,
                            "eval_body_spec_json": eval_spec_json,
                            "eval_foot_variant_id": eval_fid,
                            "eval_xml_sha256": env.xml_sha256,
                            "eval_seed": int(s_eval),
                            "is_gait_candidate": bool(ep_m.is_gait_candidate),
                            "survival_time_s": float(ep_m.survival_time_s),
                        },
                    )
                    natupy_manifest_entries.append(manifest_entry)

                    if (not sample_natupy_csv_written) and cond_id == "M4" and ep_m.steady_window_reached:
                        df_slice = tracker.natupy.to_dataframe_slice(2.010, 3.010)
                        if len(df_slice) > 0:
                            df_slice.insert(0, "eval_seed", int(s_eval))
                            df_slice.insert(0, "condition_id", cond_id)
                            df_slice.insert(0, "train_seed", int(s_train))
                            df_slice.to_csv(out_dir / "natupy_sample_1ms_M4_steady_1s.csv", index=False)
                            sample_natupy_csv_written = True

                ep_row = {
                    "series_id": "gait-v01",
                    "base_id": eval_fid,
                    "body_eval_mode": body_ctx["body_eval_mode"],
                    "train_condition": body_ctx["train_condition"],
                    "train_body_variant_id": body_ctx["train_body_variant_id"],
                    "train_body_spec_json": body_ctx["train_body_spec_json"],
                    "train_body_provenance": body_ctx["train_body_provenance"],
                    "train_foot_variant_id": body_ctx["train_foot_variant_id"],
                    "train_reward_id": train_rid,
                    "train_xml_sha256": body_ctx["train_xml_sha256"],
                    "train_seed": int(s_train),
                    "selected_update_idx": int(ckpt_meta["update_idx"]),
                    "eval_condition": cond_id,
                    "eval_body_variant_id": eval_vid,
                    "eval_body_spec_json": eval_spec_json,
                    "eval_foot_variant_id": eval_fid,
                    "eval_xml_sha256": env.xml_sha256,
                    "eval_seed": int(s_eval),
                    **dataclasses.asdict(ep_m),
                    **bio_summary,
                }
                all_ep_rows.append(ep_row)

        selected_ckpt_records.append(
            {
                "train_seed": int(s_train),
                "selected_update_idx": int(ckpt_meta["update_idx"]),
                "selected_control_steps": int(ckpt_meta["control_steps"]),
                "body_eval_mode": body_ctx["body_eval_mode"],
                "allow_body_transfer": body_ctx["allow_body_transfer"],
                "is_cross_body_transfer": body_ctx["is_cross_body_transfer"],
                "trained_condition": body_ctx["train_condition"],
                "train_body_variant_id": body_ctx["train_body_variant_id"],
                "train_body_spec": body_ctx["train_body_spec"],
                "train_body_provenance": body_ctx["train_body_provenance"],
                "train_foot_variant_id": body_ctx["train_foot_variant_id"],
                "train_reward_id": train_rid,
                "train_xml_sha256": body_ctx["train_xml_sha256"],
                "eval_body_variant_id": eval_vid,
                "eval_body_spec": eval_spec,
                "eval_foot_variant_id": eval_fid,
                "eval_xml_sha256_by_condition": eval_xml_hashes_by_cond,
            }
        )

        m1_pass_rate = float(
            np.mean([r["is_gait_candidate"] for r in all_ep_rows if r["train_seed"] == s_train and r["eval_condition"] == "M1"])
        )
        if m1_pass_rate > best_video_rate:
            best_video_rate = m1_pass_rate
            best_video_seed = int(s_train)

        # 2. Steady-window 134-step (2.010 s) open-loop identical-torque replay across M0..M5
        _, seg = evaluate_frozen_policy_and_extract_openloop(
            model,
            obs_rms,
            device,
            "M1",
            eval_seeds,
            prefer_steady_window=True,
            body_spec=eval_spec,
            body_variant_id=eval_vid,
            foot_variant_id=eval_fid,
            reward_id=train_rid,
            flight_penalty_lambda=train_lam,
        )
        rep = run_open_loop_torque_replay_detailed(
            seg["base_init_qpos_24"],
            seg["base_init_qvel_23"],
            seg["ctrl_sequence_134x17"],
            condition_ids=CONDITION_IDS,
            source_eval_seed=seg["source_eval_seed"],
            source_window_type=seg["source_window_type"],
            source_t0_s=seg["source_t0_s"],
            recorded_nonzero_ctrl_steps=seg["recorded_nonzero_ctrl_steps"],
            zero_pad_used=seg["zero_pad_used"],
            zero_pad_start_rel_s=seg["zero_pad_start_rel_s"],
            zero_pad_start_abs_s=seg["zero_pad_start_abs_s"],
            body_spec=eval_spec,
            body_variant_id=eval_vid,
            foot_variant_id=eval_fid,
        )
        for r in rep["condition_rows"]:
            all_openloop_rows.append(
                {
                    "train_seed": int(s_train),
                    "body_eval_mode": body_ctx["body_eval_mode"],
                    "train_condition": body_ctx["train_condition"],
                    "train_body_variant_id": body_ctx["train_body_variant_id"],
                    "train_body_spec_json": body_ctx["train_body_spec_json"],
                    "train_body_provenance": body_ctx["train_body_provenance"],
                    "train_foot_variant_id": body_ctx["train_foot_variant_id"],
                    "train_xml_sha256": body_ctx["train_xml_sha256"],
                    **r,
                }
            )
        openloop_interactions.append(
            {
                "train_seed": int(s_train),
                "body_eval_mode": body_ctx["body_eval_mode"],
                "train_body_variant_id": body_ctx["train_body_variant_id"],
                "train_foot_variant_id": body_ctx["train_foot_variant_id"],
                "train_xml_sha256": body_ctx["train_xml_sha256"],
                **rep["interaction_summary"],
            }
        )
        rep["pelvis_timeseries_df"].to_csv(
            out_dir / f"openloop_pelvis_1ms_seed{s_train}.csv", index=False
        )

    # Fallback sample CSV if no M4 trial reached steady window
    if not sample_natupy_csv_written and natupy_manifest_entries:
        first_npz = natupy_npz_dir / natupy_manifest_entries[0]["filename"]
        with np.load(first_npz, allow_pickle=False) as z:
            t_arr = z["time_s"]
            n_take = min(1000, len(t_arr))
            pd.DataFrame(
                {
                    "time_s": np.round(t_arr[:n_take], 6),
                    "torso_pos_world_x_m": np.round(z["torso_pos_world_m"][:n_take, 0], 6),
                    "torso_pos_world_y_m": np.round(z["torso_pos_world_m"][:n_take, 1], 6),
                    "torso_pos_world_z_m": np.round(z["torso_pos_world_m"][:n_take, 2], 6),
                    "torso_linacc_local_x_mps2": np.round(z["torso_linacc_local_mps2"][:n_take, 0], 6),
                    "torso_linacc_local_y_mps2": np.round(z["torso_linacc_local_mps2"][:n_take, 1], 6),
                    "torso_linacc_local_z_mps2": np.round(z["torso_linacc_local_mps2"][:n_take, 2], 6),
                }
            ).to_csv(out_dir / "natupy_sample_1ms_fallback.csv", index=False)

    df_ep = pd.DataFrame(all_ep_rows)
    df_ep.to_csv(out_dir / "p1_all_episodes_300.csv", index=False)

    df_openloop = pd.DataFrame(all_openloop_rows)
    df_openloop.to_csv(out_dir / "p1_openloop_replay_by_seed_cond.csv", index=False)

    df_ol_int = pd.DataFrame(openloop_interactions)
    df_ol_int.to_csv(out_dir / "p1_openloop_interaction_by_seed.csv", index=False)

    # 3. Aggregate WITHIN training seed first (SPEC §4: 評価試行を学習シード内で集約してから対応差を示す)
    seed_cond_rows: list[dict[str, Any]] = []
    for s_train in train_seeds:
        df_s_m1 = df_ep[(df_ep["train_seed"] == s_train) & (df_ep["eval_condition"] == "M1")].set_index("eval_seed")
        for cond_id in CONDITION_IDS:
            sub = df_ep[(df_ep["train_seed"] == s_train) & (df_ep["eval_condition"] == cond_id)].sort_values("eval_seed")
            sub_idx = sub.set_index("eval_seed")
            sub_gait = sub[sub["is_gait_candidate"]]

            # Paired pass/fail counts vs M1 on identical eval_seeds 100..109
            m1_pass = df_s_m1["is_gait_candidate"].astype(bool)
            c_pass = sub_idx["is_gait_candidate"].astype(bool)
            both_pass = int((m1_pass & c_pass).sum())
            m1_only = int((m1_pass & (~c_pass)).sum())
            cond_only = int(((~m1_pass) & c_pass).sum())
            neither_pass = int(((~m1_pass) & (~c_pass)).sum())

            seed_cond_rows.append(
                {
                    "train_seed": int(s_train),
                    "eval_condition": cond_id,
                    "n_eval_episodes": len(sub),
                    "n_gait_pass": int(c_pass.sum()),
                    "gait_pass_rate": float(c_pass.mean()),
                    "paired_vs_M1_both_pass": both_pass,
                    "paired_vs_M1_M1_only_pass": m1_only,
                    "paired_vs_M1_cond_only_pass": cond_only,
                    "paired_vs_M1_neither_pass": neither_pass,
                    "n_steady_reached": int(sub["steady_window_reached"].sum()),
                    "survival_time_mean_s": float(sub["survival_time_s"].mean()),
                    "forward_distance_mean_m": float(sub["forward_distance_m"].mean()),
                    "mean_vx_all_mps": float(sub["mean_vx_all_mps"].mean()),
                    "mean_vx_steady_mps": _nanmean(sub["mean_vx_steady_mps"]),
                    "gait_only_vx_steady_mps": _nanmean(sub_gait["mean_vx_steady_mps"]),
                    # SPEC §4: Primary gait-shape metric (step width) aggregated on established gait trials
                    "step_width_gait_m": _nanmean(sub_gait["step_width_m"]),
                    "step_width_all_steady_m": _nanmean(sub["step_width_m"]),
                    "step_length_gait_m": _nanmean(sub_gait["step_length_m"]),
                    "toe_out_gait_rad": _nanmean(sub_gait["toe_out_mean_rad"]),
                    "toe_out_gait_deg": math.degrees(_nanmean(sub_gait["toe_out_mean_rad"]))
                    if math.isfinite(_nanmean(sub_gait["toe_out_mean_rad"]))
                    else math.nan,
                    "hip_ext_rot_gait_rad": _nanmean(sub_gait["hip_ext_rot_mean_rad"]),
                    "hip_ext_rot_gait_deg": math.degrees(_nanmean(sub_gait["hip_ext_rot_mean_rad"]))
                    if math.isfinite(_nanmean(sub_gait["hip_ext_rot_mean_rad"]))
                    else math.nan,
                    "shoulder_abd_joint_rad": _nanmean(sub["shoulder_abd_joint_mean_rad"]),
                    "shoulder_abd_geom_rad": _nanmean(sub["shoulder_abd_geom_mean_rad"]),
                    "arm_swing_p2p_rad": _nanmean(sub["arm_swing_p2p_rad"]),
                    "pelvis_lat_osc_p2p_m": _nanmean(sub["pelvis_lat_osc_p2p_m"]),
                    "pelvis_roll_p2p_rad": _nanmean(sub["pelvis_roll_p2p_rad"]),
                    "pelvis_yaw_p2p_rad": _nanmean(sub["pelvis_yaw_p2p_rad"]),
                    "thorax_pelvis_rel_yaw_p2p_rad": _nanmean(sub["thorax_pelvis_rel_yaw_p2p_rad"]),
                    "torso_tilt_steady_rad": _nanmean(sub["torso_tilt_steady_mean_rad"]),
                    "chest_disp_rms_mm": _nanmean(sub["chest_disp_rms_mm"]),
                    "chest_disp_max_mm": _nanmean(sub["chest_disp_max_mm"]),
                    "glute_disp_rms_mm": _nanmean(sub["glute_disp_rms_mm"]),
                    "glute_disp_max_mm": _nanmean(sub["glute_disp_max_mm"]),
                    "chest_mom_3d_rms_nm": _nanmean(sub["chest_mom_3d_rms_nm"]),
                    "glute_mom_3d_rms_nm": _nanmean(sub["glute_mom_3d_rms_nm"]),
                    "total_mom_3d_rms_nm": _nanmean(sub["total_mom_3d_rms_nm"]),
                    "chest_mom_yaw_rms_nm": _nanmean(sub["chest_mom_yaw_rms_nm"]),
                    "glute_mom_yaw_rms_nm": _nanmean(sub["glute_mom_yaw_rms_nm"]),
                    "total_mom_yaw_rms_nm": _nanmean(sub["total_mom_yaw_rms_nm"]),
                    "chest_mom_roll_rms_nm": _nanmean(sub["chest_mom_roll_rms_nm"]),
                    "glute_mom_roll_rms_nm": _nanmean(sub["glute_mom_roll_rms_nm"]),
                    "total_mom_roll_rms_nm": _nanmean(sub["total_mom_roll_rms_nm"]),
                    "moment_3d_cancellation_ratio": _nanmean(sub["moment_3d_cancellation_ratio"]),
                    "chest_glute_yaw_phase_diff_rad": _circular_mean_rad(sub["chest_glute_yaw_phase_diff_rad"].tolist()),
                    "chest_glute_roll_phase_diff_rad": _circular_mean_rad(sub["chest_glute_roll_phase_diff_rad"].tolist()),
                    "mean_gait_cycle_s": _nanmean(sub["mean_gait_cycle_s"]),
                    "mean_stance_duration_s": _nanmean(sub["mean_stance_duration_s"]),
                    "alternating_touchdowns_mean": float(sub["alternating_touchdowns"].mean()),
                    "total_foot_center_trans_m": float(sub["total_foot_center_trans_m"].mean()),
                    "total_foot_slip_m": float(sub["total_foot_slip_m"].mean()),
                    "slip_to_forward_ratio": float(sub["slip_to_forward_ratio"].mean()),
                    "total_foot_impulse_ns": float((sub["left_foot_impulse_ns"] + sub["right_foot_impulse_ns"]).mean()),
                    "positive_mechanical_work_j": float(sub["positive_mechanical_work_j"].mean()),
                    "cost_of_transport_mech": _nanmean(sub["cost_of_transport_mech"]),
                    "torso_linacc_local_rms_mps2": _nanmean(sub["torso_linacc_local_rms_mps2"]),
                    "torso_angacc_local_rms_rads2": _nanmean(sub["torso_angacc_local_rms_rads2"]),
                }
            )

    df_seed_cond = pd.DataFrame(seed_cond_rows)
    df_seed_cond.to_csv(out_dir / "p1_seed_level_aggregates.csv", index=False)

    # 4. Condition-level summary across n=5 training seeds + paired differences & 2x2 factorial interaction
    cond_summary_rows: list[dict[str, Any]] = []
    for cond_id in CONDITION_IDS:
        sc = df_seed_cond[df_seed_cond["eval_condition"] == cond_id]
        ep_c = df_ep[df_ep["eval_condition"] == cond_id]
        cond_summary_rows.append(
            {
                "eval_condition": cond_id,
                "n_train_seeds": len(sc),
                "total_episodes": len(ep_c),
                "total_gait_pass": int(ep_c["is_gait_candidate"].sum()),
                "gait_pass_rate_mean": float(sc["gait_pass_rate"].mean()),
                "gait_pass_rate_sd": _nanstd(sc["gait_pass_rate"]),
                "paired_vs_M1_both_pass_total": int(sc["paired_vs_M1_both_pass"].sum()),
                "paired_vs_M1_M1_only_total": int(sc["paired_vs_M1_M1_only_pass"].sum()),
                "paired_vs_M1_cond_only_total": int(sc["paired_vs_M1_cond_only_pass"].sum()),
                "survival_s_mean": float(sc["survival_time_mean_s"].mean()),
                "survival_s_sd": _nanstd(sc["survival_time_mean_s"]),
                "vx_steady_mps_mean": _nanmean(sc["mean_vx_steady_mps"]),
                "vx_steady_mps_sd": _nanstd(sc["mean_vx_steady_mps"]),
                "step_width_gait_m_mean": _nanmean(sc["step_width_gait_m"]),
                "step_width_gait_m_sd": _nanstd(sc["step_width_gait_m"]),
                "step_length_gait_m_mean": _nanmean(sc["step_length_gait_m"]),
                "toe_out_gait_deg_mean": _nanmean(sc["toe_out_gait_deg"]),
                "hip_ext_rot_gait_deg_mean": _nanmean(sc["hip_ext_rot_gait_deg"]),
                "shoulder_abd_geom_deg_mean": math.degrees(_nanmean(sc["shoulder_abd_geom_rad"]))
                if math.isfinite(_nanmean(sc["shoulder_abd_geom_rad"]))
                else math.nan,
                "arm_swing_p2p_deg_mean": math.degrees(_nanmean(sc["arm_swing_p2p_rad"]))
                if math.isfinite(_nanmean(sc["arm_swing_p2p_rad"]))
                else math.nan,
                "pelvis_yaw_p2p_deg_mean": math.degrees(_nanmean(sc["pelvis_yaw_p2p_rad"]))
                if math.isfinite(_nanmean(sc["pelvis_yaw_p2p_rad"]))
                else math.nan,
                "chest_disp_rms_mm_mean": _nanmean(sc["chest_disp_rms_mm"]),
                "glute_disp_rms_mm_mean": _nanmean(sc["glute_disp_rms_mm"]),
                "chest_mom_3d_rms_nm_mean": _nanmean(sc["chest_mom_3d_rms_nm"]),
                "glute_mom_3d_rms_nm_mean": _nanmean(sc["glute_mom_3d_rms_nm"]),
                "total_mom_3d_rms_nm_mean": _nanmean(sc["total_mom_3d_rms_nm"]),
                "moment_cancel_ratio_mean": _nanmean(sc["moment_3d_cancellation_ratio"]),
                "foot_center_trans_m_mean": float(sc["total_foot_center_trans_m"].mean()),
                "true_foot_slip_m_mean": float(sc["total_foot_slip_m"].mean()),
                "true_foot_slip_m_sd": _nanstd(sc["total_foot_slip_m"]),
                "gait_cycle_s_mean": _nanmean(sc["mean_gait_cycle_s"]),
                "stance_dur_s_mean": _nanmean(sc["mean_stance_duration_s"]),
                "cot_mech_mean": _nanmean(sc["cost_of_transport_mech"]),
                "foot_impulse_ns_mean": float(sc["total_foot_impulse_ns"].mean()),
                "torso_linacc_rms_mps2_mean": _nanmean(sc["torso_linacc_local_rms_mps2"]),
                "torso_angacc_rms_rads2_mean": _nanmean(sc["torso_angacc_local_rms_rads2"]),
            }
        )
    df_cond_summary = pd.DataFrame(cond_summary_rows)
    df_cond_summary.to_csv(out_dir / "p1_condition_summary_table.csv", index=False)

    # 5. Paired contrasts & SPEC §4 4-condition step-width interaction (only on quads where M1,M2,M3,M4 all pass)
    piv_rate = df_seed_cond.pivot(index="train_seed", columns="eval_condition", values="gait_pass_rate")
    piv_surv = df_seed_cond.pivot(index="train_seed", columns="eval_condition", values="survival_time_mean_s")
    piv_slip = df_seed_cond.pivot(index="train_seed", columns="eval_condition", values="total_foot_slip_m")
    piv_cot = df_seed_cond.pivot(index="train_seed", columns="eval_condition", values="cost_of_transport_mech")

    # Episode-level all-4-established pairs (train_seed, eval_seed) for step_width interaction per SPEC §4
    ep_quad = df_ep[df_ep["eval_condition"].isin(["M1", "M2", "M3", "M4"])]
    quad_pass_piv = ep_quad.pivot(index=["train_seed", "eval_seed"], columns="eval_condition", values="is_gait_candidate")
    quad_sw_piv = ep_quad.pivot(index=["train_seed", "eval_seed"], columns="eval_condition", values="step_width_m")
    all4_mask = quad_pass_piv[["M1", "M2", "M3", "M4"]].all(axis=1)
    n_all4_episode_quads = int(all4_mask.sum())

    if n_all4_episode_quads > 0:
        valid_sw = quad_sw_piv[all4_mask]
        sw_int_ep = valid_sw["M4"] - valid_sw["M2"] - valid_sw["M3"] + valid_sw["M1"]
        # Aggregate within train_seed first
        sw_int_by_seed = sw_int_ep.groupby("train_seed").mean()
        step_width_interaction_summary = {
            "estimable": True,
            "n_all4_passing_episode_quads": n_all4_episode_quads,
            "n_contributing_train_seeds": int(len(sw_int_by_seed)),
            "interaction_M4_minus_M2_minus_M3_plus_M1_mean_m": float(sw_int_by_seed.mean()),
            "interaction_M4_minus_M2_minus_M3_plus_M1_sd_m": _nanstd(sw_int_by_seed.values),
            "per_train_seed_m": {str(k): float(v) for k, v in sw_int_by_seed.items()},
        }
    else:
        step_width_interaction_summary = {
            "estimable": False,
            "n_all4_passing_episode_quads": 0,
            "n_contributing_train_seeds": 0,
            "interaction_M4_minus_M2_minus_M3_plus_M1_mean_m": math.nan,
            "reason": "Zero paired episodes passed gait establishment simultaneously across all 4 conditions {M1, M2, M3, M4} (SPEC §4: unestimable).",
        }

    def _contrast_dict(series_diff: pd.Series) -> dict[str, Any]:
        vals = series_diff.dropna().values.astype(np.float64)
        return {
            "n_seeds": int(vals.size),
            "mean": float(np.mean(vals)) if vals.size > 0 else math.nan,
            "sd": _nanstd(vals) if vals.size > 1 else math.nan,
            "per_seed": [float(x) for x in vals],
        }

    paired_contrasts = {
        "gait_pass_rate": {
            "M1_minus_M0_added_rigid_mass": _contrast_dict(piv_rate["M1"] - piv_rate["M0"]),
            "M2_minus_M1_chest_mobility": _contrast_dict(piv_rate["M2"] - piv_rate["M1"]),
            "M3_minus_M1_glute_mobility": _contrast_dict(piv_rate["M3"] - piv_rate["M1"]),
            "M4_minus_M1_combined_mobility": _contrast_dict(piv_rate["M4"] - piv_rate["M1"]),
            "M5_minus_M4_stiff_support": _contrast_dict(piv_rate["M5"] - piv_rate["M4"]),
            "interaction_M4_minus_M2_minus_M3_plus_M1": _contrast_dict(
                piv_rate["M4"] - piv_rate["M2"] - piv_rate["M3"] + piv_rate["M1"]
            ),
        },
        "survival_time_s": {
            "M1_minus_M0": _contrast_dict(piv_surv["M1"] - piv_surv["M0"]),
            "M2_minus_M1": _contrast_dict(piv_surv["M2"] - piv_surv["M1"]),
            "M3_minus_M1": _contrast_dict(piv_surv["M3"] - piv_surv["M1"]),
            "M4_minus_M1": _contrast_dict(piv_surv["M4"] - piv_surv["M1"]),
            "M5_minus_M4": _contrast_dict(piv_surv["M5"] - piv_surv["M4"]),
            "interaction_M4_minus_M2_minus_M3_plus_M1": _contrast_dict(
                piv_surv["M4"] - piv_surv["M2"] - piv_surv["M3"] + piv_surv["M1"]
            ),
        },
        "true_foot_slip_m": {
            "M2_minus_M1": _contrast_dict(piv_slip["M2"] - piv_slip["M1"]),
            "M3_minus_M1": _contrast_dict(piv_slip["M3"] - piv_slip["M1"]),
            "M4_minus_M1": _contrast_dict(piv_slip["M4"] - piv_slip["M1"]),
            "M5_minus_M4": _contrast_dict(piv_slip["M5"] - piv_slip["M4"]),
            "interaction_M4_minus_M2_minus_M3_plus_M1": _contrast_dict(
                piv_slip["M4"] - piv_slip["M2"] - piv_slip["M3"] + piv_slip["M1"]
            ),
        },
        "cost_of_transport_mech": {
            "M2_minus_M1": _contrast_dict(piv_cot["M2"] - piv_cot["M1"]),
            "M3_minus_M1": _contrast_dict(piv_cot["M3"] - piv_cot["M1"]),
            "M4_minus_M1": _contrast_dict(piv_cot["M4"] - piv_cot["M1"]),
            "M5_minus_M4": _contrast_dict(piv_cot["M5"] - piv_cot["M4"]),
        },
        "step_width_gait_m_interaction": step_width_interaction_summary,
        "openloop_synchronized_pelvis_interaction": {
            "mean_common_4cond_prefall_duration_s": _nanmean(df_ol_int["common_4cond_prefall_duration_s"]),
            "n_zero_padded_seeds": int(df_ol_int["zero_pad_used"].sum()),
            "sync_rms_norm_mm_mean": _nanmean(df_ol_int["sync_rms_norm_mm"]),
            "sync_rms_norm_mm_sd": _nanstd(df_ol_int["sync_rms_norm_mm"]),
            "sync_peak_norm_mm_mean": _nanmean(df_ol_int["sync_peak_norm_mm"]),
            "sync_end_common_norm_mm_mean": _nanmean(df_ol_int["sync_end_common_norm_mm"]),
        },
    }

    # 6. Render representative MP4 videos for M1 and M4 on best_video_seed (gitignored unless explicitly tracked)
    rendered_videos: list[dict[str, Any]] = []
    if render_videos and best_video_seed is not None:
        v_model, v_rms, _, v_bctx = loaded_policies[best_video_seed]
        for v_cond in ("M1", "M4"):
            mp4_p = out_dir / f"p1_rep_seed{best_video_seed}_{v_cond}_eval100.mp4"
            v_info = render_policy_video_mp4(
                v_cond,
                lambda ob, m=v_model, r=v_rms: m.act_deterministic(r.normalize(ob), device),
                mp4_p,
                seed_eval=int(eval_seeds[0]),
                body_spec=v_bctx["eval_body_spec"],
                body_variant_id=v_bctx["eval_body_variant_id"],
                foot_variant_id=v_bctx["eval_foot_variant_id"],
            )
            v_info["video_file"] = mp4_p.name
            v_info.pop("video_path", None)
            rendered_videos.append(
                {
                    "train_seed": best_video_seed,
                    "condition_id": v_cond,
                    "train_body_variant_id": v_bctx["train_body_variant_id"],
                    "train_foot_variant_id": v_bctx["train_foot_variant_id"],
                    "train_xml_sha256": v_bctx["train_xml_sha256"],
                    **v_info,
                }
            )

    # 7. Write NatuPy schema & manifest JSON (strictly relative filenames, zero host paths)
    natupy_doc = {
        "schema": NATUPY_SCHEMA_METADATA,
        "regeneration_command": "python3 gait/v01/p1_evaluate.py",
        "git_tracked_sample_1ms_csv": "results/p1_eval/natupy_sample_1ms_M4_steady_1s.csv"
        if sample_natupy_csv_written
        else "results/p1_eval/natupy_sample_1ms_fallback.csv",
        "local_1ms_npz_archives": natupy_manifest_entries,
    }
    (out_dir / "natupy_schema_and_manifest.json").write_text(
        json.dumps(natupy_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    eval_summary = {
        "series_id": "gait-v01",
        "base_id": selected_ckpt_records[0]["eval_foot_variant_id"] if selected_ckpt_records else "B0",
        "experiment_phase": "P1_frozen_M1_controller_cross_condition_transfer",
        "allow_body_transfer": bool(allow_body_transfer),
        "train_seeds": [int(s) for s in train_seeds],
        "validation_seeds_used_for_selection": list(VALIDATION_SEEDS),
        "final_eval_seeds": [int(s) for s in eval_seeds],
        "eval_seeds_used_in_checkpoint_selection": False,
        "selected_checkpoints": selected_ckpt_records,
        "total_closed_loop_episodes": len(df_ep),
        "total_open_loop_runs": len(df_openloop),
        "wall_time_s": time.perf_counter() - t0,
        "paired_contrasts_and_interactions": paired_contrasts,
        "representative_videos": rendered_videos,
    }
    (out_dir / "p1_eval_summary.json").write_text(
        json.dumps(eval_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return eval_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Full P1 cross-condition evaluator (M0..M5)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(FINAL_EVAL_SEEDS))
    parser.add_argument("--results-root", type=Path, default=V01_DIR / "results")
    parser.add_argument("--out-dir", type=Path, default=V01_DIR / "results" / "p1_eval")
    parser.add_argument("--checkpoint-dir-pattern", type=str, default="p1_M1_seed{seed}")
    parser.add_argument("--body-variant-id", type=str, default=None)
    parser.add_argument("--body-spec", type=json.loads, default=None)
    parser.add_argument("--foot-variant-id", type=str, default=None)
    parser.add_argument("--allow-body-transfer", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    res = run_full_p1_evaluation(
        train_seeds=args.seeds,
        eval_seeds=args.eval_seeds,
        results_root=args.results_root,
        out_dir=args.out_dir,
        render_videos=(not args.no_video),
        checkpoint_dir_pattern=args.checkpoint_dir_pattern,
        body_spec=args.body_spec,
        body_variant_id=args.body_variant_id,
        foot_variant_id=args.foot_variant_id,
        allow_body_transfer=args.allow_body_transfer,
    )
    print(
        f"[gait-v01 P1 eval] Completed {res['total_closed_loop_episodes']} closed-loop episodes + "
        f"{res['total_open_loop_runs']} open-loop runs in {res['wall_time_s']:.2f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()

