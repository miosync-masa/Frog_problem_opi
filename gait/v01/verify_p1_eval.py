"""Unit Tests & Training-Invariance Regression Suite for P1 Evaluation Refinements (gait-v01 / B0).

Verifies:
  1. Spherical foot true contact-point tangential slip vs foot-center horizontal translation
     under (a) pure no-slip rolling, (b) pure sliding/gliding, and (c) articulated M1 kinematics.
  2. Unobserved steady-state metrics (mean_vx_steady_mps, steady_forward_distance_m, mean_gait_cycle_s,
     step_width_m, etc.) strictly recorded as NaN when t_surv <= 2.010 s, distinguished from 0.0 m/s standing.
  3. 134-step (2.010 s) open-loop identical-torque replay: common pre-fall window vs full window separation,
     zero-input padding flags/timestamps, ctrl & qfrc_actuator identity, and time-synchronized 3D pelvis
     interaction vector Delta(t_k) = p_M4(t_k) - p_M2(t_k) - p_M3(t_k) + p_M1(t_k).
  4. Validation checkpoint selection strictly on seed_val = 50..54 (lexicographic rule + runtime guard
     rejecting seed_eval = 100..109).
  5. NatuPy 1 ms thorax & upper-arm kinematics/dynamics export: coordinate frame identities, static gravity
     proper acceleration, and finite-difference consistency of linear & angular accelerations.
  6. Bit-exact (0.000e+00 diff) invariance of training trajectories, observations, rewards, and terminations
     with respect to all evaluation/instrumentation additions.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from gait_env import (
    ACTION_SCALE,
    MAX_EPISODE_CTRL_STEPS,
    ParallelGaitVecEnv,
    SingleGaitEnv,
    TRANSIENT_CTRL_STEPS,
    run_open_loop_torque_replay_detailed,
    verify_parallel_bit_exactness,
)
from generate_models import V01_DIR
from natupy_export import NatuPyRecorder
from observables import compute_foot_contact_tangential_slip_mps, compute_torso_tilt_rad
from p1_evaluate import EpisodeBiomechanicsTracker
from ppo_train import (
    ActorCritic,
    RunningMeanStd,
    VALIDATION_SEEDS,
    evaluate_frozen_policy_and_extract_openloop,
    save_atomic_checkpoint,
    select_representative_checkpoint,
)


def test_1_spherical_foot_pure_rolling_vs_sliding() -> dict[str, Any]:
    """Unit test separating pure rolling (true_slip ~ 0, center_trans > 0) vs pure sliding (true_slip == center_trans)."""
    # Build minimal spherical foot (r = 0.075 m, matching B0 foot radius) on horizontal floor
    roll_xml = """
    <mujoco model="unit_sphere_foot_roll">
      <option timestep="0.001" integrator="RK4" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 0.1" friction="1.5 0.005 0.0001"/>
        <body name="left_foot" pos="0 0 0.075">
          <freejoint name="root"/>
          <geom name="left_foot" type="sphere" size="0.075" mass="2.0" friction="1.5 0.005 0.0001"/>
          <site name="left_foot_center" pos="0 0 0"/>
        </body>
        <body name="right_foot" pos="0 -0.3 0.50">
          <geom name="right_foot" type="sphere" size="0.075" mass="0.1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    # Pure sliding XML: translational slide joints only (rotation locked so omega == 0) + frictionless contact
    slide_xml = """
    <mujoco model="unit_sphere_foot_slide">
      <option timestep="0.001" integrator="RK4" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 0.1" friction="0.0 0.0 0.0"/>
        <body name="left_foot" pos="0 0 0.075">
          <joint name="tx" type="slide" axis="1 0 0" damping="0" armature="0"/>
          <joint name="ty" type="slide" axis="0 1 0" damping="0" armature="0"/>
          <joint name="tz" type="slide" axis="0 0 1" damping="0" armature="0"/>
          <geom name="left_foot" type="sphere" size="0.075" mass="2.0" friction="0.0 0.0 0.0"/>
          <site name="left_foot_center" pos="0 0 0"/>
        </body>
        <body name="right_foot" pos="0 -0.3 0.50">
          <geom name="right_foot" type="sphere" size="0.075" mass="0.1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    r_m = 0.075
    vx_0 = 0.75  # m/s
    n_substeps = 200  # 0.200 s

    # Case A: Pure no-slip rolling (vx = +0.75 m/s, wy = +vx / r = +10.0 rad/s)
    m_roll = mujoco.MjModel.from_xml_string(roll_xml)
    d_roll = mujoco.MjData(m_roll)
    d_roll.qvel[0] = vx_0
    d_roll.qvel[4] = vx_0 / r_m
    mujoco.mj_forward(m_roll, d_roll)
    sid_r = mujoco.mj_name2id(m_roll, mujoco.mjtObj.mjOBJ_SITE, "left_foot_center")
    prev_xy = d_roll.site_xpos[sid_r, :2].copy()
    roll_center_trans_m = 0.0
    roll_true_slip_m = 0.0
    for _ in range(n_substeps):
        mujoco.mj_step(m_roll, d_roll)
        mujoco.mj_kinematics(m_roll, d_roll)
        mujoco.mj_comPos(m_roll, d_roll)
        cur_xy = d_roll.site_xpos[sid_r, :2].copy()
        roll_center_trans_m += float(np.linalg.norm(cur_xy - prev_xy))
        prev_xy = cur_xy
        v_tang, has_c = compute_foot_contact_tangential_slip_mps(m_roll, d_roll)["left"]
        if has_c:
            roll_true_slip_m += v_tang * 0.001

    # Case B: Pure horizontal sliding without rotation (vx = +0.75 m/s, omega = 0)
    m_sl = mujoco.MjModel.from_xml_string(slide_xml)
    d_sl = mujoco.MjData(m_sl)
    d_sl.qvel[0] = vx_0
    mujoco.mj_forward(m_sl, d_sl)
    sid_s = mujoco.mj_name2id(m_sl, mujoco.mjtObj.mjOBJ_SITE, "left_foot_center")
    prev_xy = d_sl.site_xpos[sid_s, :2].copy()
    slide_center_trans_m = 0.0
    slide_true_slip_m = 0.0
    for _ in range(n_substeps):
        mujoco.mj_step(m_sl, d_sl)
        mujoco.mj_kinematics(m_sl, d_sl)
        mujoco.mj_comPos(m_sl, d_sl)
        cur_xy = d_sl.site_xpos[sid_s, :2].copy()
        slide_center_trans_m += float(np.linalg.norm(cur_xy - prev_xy))
        prev_xy = cur_xy
        v_tang, has_c = compute_foot_contact_tangential_slip_mps(m_sl, d_sl)["left"]
        if has_c:
            slide_true_slip_m += v_tang * 0.001

    # Case C: Articulated full M1 model exact kinematic contact-point check
    env_m1 = SingleGaitEnv("M1")
    mujoco.mj_resetData(env_m1.model, env_m1.data)
    env_m1.data.qpos[2] = 1.2815  # firm bilateral foot-floor contact
    env_m1.data.qvel[:] = 0.0
    env_m1.data.qvel[0] = 0.60  # pure whole-body horizontal glide at 0.60 m/s
    mujoco.mj_forward(env_m1.model, env_m1.data)
    m1_glide_speeds = compute_foot_contact_tangential_slip_mps(env_m1.model, env_m1.data)

    # Pure pitch rotation of whole body about contact point z = 0, x = contact_x -> zero slip at contact point!
    con_l = next(
        env_m1.data.contact[i]
        for i in range(env_m1.data.ncon)
        if {
            mujoco.mj_id2name(env_m1.model, mujoco.mjtObj.mjOBJ_GEOM, int(env_m1.data.contact[i].geom1)),
            mujoco.mj_id2name(env_m1.model, mujoco.mjtObj.mjOBJ_GEOM, int(env_m1.data.contact[i].geom2)),
        }
        == {"floor", "left_foot"}
    )
    wy = 4.0  # rad/s about world y passing through con_l.pos
    r_root = env_m1.data.xpos[env_m1.torso_bid] - con_l.pos
    v_root_roll = np.cross(np.array([0.0, wy, 0.0]), r_root)
    env_m1.data.qvel[:] = 0.0
    env_m1.data.qvel[0:3] = v_root_roll
    r_torso = env_m1.data.xmat[env_m1.torso_bid].reshape(3, 3)
    env_m1.data.qvel[3:6] = r_torso.T @ np.array([0.0, wy, 0.0])
    mujoco.mj_forward(env_m1.model, env_m1.data)
    m1_pivot_speeds = compute_foot_contact_tangential_slip_mps(env_m1.model, env_m1.data)
    v_center_l = abs(wy) * float(env_m1.data.site_xpos[env_m1.left_foot_sid, 2] - con_l.pos[2])

    passed = (
        roll_center_trans_m > 0.14
        and roll_true_slip_m < 1.0e-4
        and slide_center_trans_m > 0.14
        and abs(slide_true_slip_m - slide_center_trans_m) < 1.0e-5
        and m1_glide_speeds["left"][1]
        and abs(m1_glide_speeds["left"][0] - 0.60) < 1.0e-12
        and m1_pivot_speeds["left"][1]
        and m1_pivot_speeds["left"][0] < 1.0e-12
        and v_center_l > 0.25
    )
    return {
        "test": "spherical_foot_pure_rolling_vs_sliding",
        "passed": bool(passed),
        "pure_rolling_200ms": {
            "foot_center_trans_m": roll_center_trans_m,
            "true_contact_slip_m": roll_true_slip_m,
            "slip_to_center_ratio": roll_true_slip_m / max(roll_center_trans_m, 1e-12),
        },
        "pure_sliding_200ms": {
            "foot_center_trans_m": slide_center_trans_m,
            "true_contact_slip_m": slide_true_slip_m,
            "abs_diff_m": abs(slide_true_slip_m - slide_center_trans_m),
        },
        "m1_articulated_check": {
            "glide_0p60_tangential_speed_mps": m1_glide_speeds["left"][0],
            "pivot_roll_foot_center_speed_mps": v_center_l,
            "pivot_roll_contact_tangential_speed_mps": m1_pivot_speeds["left"][0],
        },
    }


def test_2_unreached_steady_window_nan_vs_zero_speed() -> dict[str, Any]:
    """Verify episodes ending at t <= 2.010 s report NaN for steady-state metrics, while standing > 2.010 s reports ~0.0."""
    env = SingleGaitEnv("M1")
    tracker = EpisodeBiomechanicsTracker(env)
    env.reset(seed=100)

    # Zero control on B0 Humanoid-v5 falls around ~0.9-1.3 s (< 2.010 s steady window)
    ep_fell = None
    for _ in range(MAX_EPISODE_CTRL_STEPS):
        _, _, term, trunc, info = env.step(np.zeros(17), substep_observer=tracker.observe_substep)
        if term or trunc:
            ep_fell = info["episode_metrics"]
            break
    assert ep_fell is not None
    bio_fell = tracker.summarize()

    # Now verify a synthetic stationary episode that survives past 134 steps (> 2.010 s) at exact zero speed
    env_stand = SingleGaitEnv("M1")
    env_stand.model.opt.gravity[:] = np.array([0.0, 0.0, 0.0])
    env_stand.model.jnt_stiffness[:] = 0.0
    env_stand.reset(perturbation=(np.zeros(17, dtype=np.float64), np.zeros(23, dtype=np.float64)))
    env_stand.data.qpos[2] = 2.0
    env_stand.data.qvel[:] = 0.0
    mujoco.mj_forward(env_stand.model, env_stand.data)
    env_stand._com_xy_start = env_stand.data.subtree_com[1, :2].copy()
    for _ in range(150):
        env_stand.step(np.zeros(17))
    ep_stand = env_stand.build_episode_summary("time_limit", False, 0)

    passed = (
        ep_fell.survival_time_s <= 2.010
        and (not ep_fell.steady_window_reached)
        and math.isnan(ep_fell.mean_vx_steady_mps)
        and math.isnan(ep_fell.steady_forward_distance_m)
        and math.isnan(ep_fell.mean_gait_cycle_s)
        and math.isnan(bio_fell["step_width_m"])
        and ep_stand.steady_window_reached
        and math.isfinite(ep_stand.mean_vx_steady_mps)
        and abs(ep_stand.mean_vx_steady_mps) < 1.0e-6
    )
    return {
        "test": "unreached_steady_window_nan_vs_zero_speed",
        "passed": bool(passed),
        "early_fall_survival_s": ep_fell.survival_time_s,
        "early_fall_mean_vx_steady_is_nan": math.isnan(ep_fell.mean_vx_steady_mps),
        "early_fall_step_width_is_nan": math.isnan(bio_fell["step_width_m"]),
        "standing_150steps_mean_vx_steady_mps": ep_stand.mean_vx_steady_mps,
    }


def test_3_openloop_torque_replay_and_synchronized_interaction() -> dict[str, Any]:
    """Verify pre-fall vs full replay separation, zero-pad tracking, torque identity, and synchronized M4-M2-M3+M1 vector."""
    model = ActorCritic()
    obs_rms = RunningMeanStd((62,))
    device = torch.device("cpu")

    # Untrained policy falls before 2.010 s -> triggers zero_pad_used=True with exact start timestamp
    _, seg = evaluate_frozen_policy_and_extract_openloop(
        model, obs_rms, device, "M1", [100], prefer_steady_window=True
    )
    rep = run_open_loop_torque_replay_detailed(
        seg["base_init_qpos_24"],
        seg["base_init_qvel_23"],
        seg["ctrl_sequence_134x17"],
        source_eval_seed=seg["source_eval_seed"],
        source_window_type=seg["source_window_type"],
        source_t0_s=seg["source_t0_s"],
        recorded_nonzero_ctrl_steps=seg["recorded_nonzero_ctrl_steps"],
        zero_pad_used=seg["zero_pad_used"],
        zero_pad_start_rel_s=seg["zero_pad_start_rel_s"],
        zero_pad_start_abs_s=seg["zero_pad_start_abs_s"],
    )
    rows = rep["condition_rows"]
    ts_df = rep["pelvis_timeseries_df"]
    int_sum = rep["interaction_summary"]

    max_ctrl_diff = max(r["max_ctrl_diff_vs_M1"] for r in rows)
    max_tau_diff = max(r["max_actual_torque_diff_nm_vs_M1"] for r in rows)

    # Verify synchronized interaction vector in ts_df matches p_M4 - p_M2 - p_M3 + p_M1 at every timestamp t_k
    p_m1 = ts_df[["p_M1_x_m", "p_M1_y_m", "p_M1_z_m"]].to_numpy()
    p_m2 = ts_df[["p_M2_x_m", "p_M2_y_m", "p_M2_z_m"]].to_numpy()
    p_m3 = ts_df[["p_M3_x_m", "p_M3_y_m", "p_M3_z_m"]].to_numpy()
    p_m4 = ts_df[["p_M4_x_m", "p_M4_y_m", "p_M4_z_m"]].to_numpy()
    expected_vec_mm = (p_m4 - p_m2 - p_m3 + p_m1) * 1000.0
    actual_vec_mm = ts_df[["interaction_dx_mm", "interaction_dy_mm", "interaction_dz_mm"]].to_numpy()
    max_vec_err_mm = float(np.max(np.abs(expected_vec_mm - actual_vec_mm)))

    k_c4 = int(int_sum["common_4cond_prefall_steps_1ms"])
    expected_peak_mm = float(np.max(np.linalg.norm(actual_vec_mm[:k_c4], axis=1))) if k_c4 > 0 else math.nan

    passed = (
        len(ts_df) == 2010
        and max_ctrl_diff == 0.0
        and max_tau_diff == 0.0
        and seg["zero_pad_used"] is True
        and math.isfinite(seg["zero_pad_start_rel_s"])
        and max_vec_err_mm < 2.0e-3
        and k_c4 > 0
        and abs(int_sum["sync_peak_norm_mm"] - expected_peak_mm) < 2.0e-3
    )
    return {
        "test": "openloop_torque_replay_and_synchronized_interaction",
        "passed": bool(passed),
        "max_ctrl_diff": max_ctrl_diff,
        "max_torque_diff_nm": max_tau_diff,
        "zero_pad_used": seg["zero_pad_used"],
        "zero_pad_start_rel_s": seg["zero_pad_start_rel_s"],
        "common_4cond_prefall_duration_s": int_sum["common_4cond_prefall_duration_s"],
        "sync_peak_norm_mm": int_sum["sync_peak_norm_mm"],
        "max_timeseries_formula_diff_mm": max_vec_err_mm,
    }


def test_4_validation_checkpoint_selector_and_eval_seed_guard() -> dict[str, Any]:
    """Verify checkpoint selection runs on validation seeds 50..54 and strictly rejects eval seeds 100..109."""
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmpd:
        tp = Path(tmpd)
        ckpts: list[Path] = []
        for idx, upd in enumerate((60, 120, 180)):
            torch.manual_seed(idx + 10)
            m = ActorCritic()
            rms = RunningMeanStd((62,))
            p = tp / f"ckpt_update_{upd:04d}.pt"
            save_atomic_checkpoint(
                p,
                m,
                rms,
                update_idx=upd,
                control_steps=upd * 8192,
                seed=0,
                condition_id="M1",
                is_smoke_only=False,
            )
            ckpts.append(p)

        best_p, df_sel, best_row = select_representative_checkpoint(
            ckpts, device, condition_id="M1", val_seeds=VALIDATION_SEEDS
        )

        # Verify passing any forbidden eval seed 100..109 raises ValueError
        eval_guard_blocked = False
        try:
            _ = select_representative_checkpoint(ckpts, device, condition_id="M1", val_seeds=[50, 100])
        except ValueError:
            eval_guard_blocked = True

    passed = (
        best_p.name == best_row["checkpoint_file"]
        and len(df_sel) == 3
        and int(df_sel["is_selected"].sum()) == 1
        and eval_guard_blocked
    )
    return {
        "test": "validation_checkpoint_selector_and_eval_seed_guard",
        "passed": bool(passed),
        "val_seeds_tested": list(VALIDATION_SEEDS),
        "selected_checkpoint": best_row["checkpoint_file"],
        "eval_seed_100_rejected": eval_guard_blocked,
    }


def test_5_natupy_1ms_kinematics_and_accelerations() -> dict[str, Any]:
    """Verify NatuPy 1 ms thorax & upper-arm export against static gravity and numerical dv/dt, d(omega)/dt."""
    # A. Static upright free-fall check: kinematic a_world = g = (0, 0, -9.81), so proper_acc_local = (0, 0, 0) in free fall,
    # whereas standing supported on floor in equilibrium has a_world ~ 0, proper_acc_local ~ (0, 0, +9.81) m/s^2!
    env = SingleGaitEnv("M1")
    env.reset(seed=7)
    rec = NatuPyRecorder(env.model)

    # Constant zero-order-hold control over 15 substeps (15 ms) -> smooth dynamics inside the control step
    act = np.linspace(-0.25, 0.25, 17)
    env.step(act, substep_observer=lambda m, d, c: rec.record_substep(d, c))
    arrs = rec.to_arrays()
    dt = env.dt_phys

    # Central finite difference on interior points 1..13 of the 15-substep smooth control window
    v_w = arrs["torso_linvel_world_mps"]
    a_w = arrs["torso_linacc_world_mps2"]
    a_fd = (v_w[2:] - v_w[:-2]) / (2.0 * dt)
    max_linacc_fd_diff = float(np.max(np.abs(a_w[1:-1] - a_fd)))

    w_w = arrs["torso_angvel_world_rads"]
    al_w = arrs["torso_angacc_world_rads2"]
    al_fd = (w_w[2:] - w_w[:-2]) / (2.0 * dt)
    max_angacc_fd_diff = float(np.max(np.abs(al_w[1:-1] - al_fd)))

    # Quaternion unit norm check for torso and both upper arms (world & torso-relative)
    q_norms = [
        np.linalg.norm(arrs["torso_quat_world_wxyz"], axis=1),
        np.linalg.norm(arrs["left_uarm_quat_world_wxyz"], axis=1),
        np.linalg.norm(arrs["right_uarm_quat_world_wxyz"], axis=1),
        np.linalg.norm(arrs["left_uarm_quat_torso_wxyz"], axis=1),
        np.linalg.norm(arrs["right_uarm_quat_torso_wxyz"], axis=1),
    ]
    max_quat_norm_err = max(float(np.max(np.abs(qn - 1.0))) for qn in q_norms)

    # Proper acceleration identity: R_torso @ (proper_acc_local - linacc_local) == -g_world = (0, 0, +9.81)
    diff_local = arrs["torso_proper_acc_local_mps2"] - arrs["torso_linacc_local_mps2"]
    proper_mag_err = float(np.max(np.abs(np.linalg.norm(diff_local, axis=1) - 9.81)))

    passed = (
        arrs["time_s"].shape == (15,)
        and max_linacc_fd_diff < 0.10
        and max_angacc_fd_diff < 0.50
        and max_quat_norm_err < 1.0e-12
        and proper_mag_err < 1.0e-12
    )
    return {
        "test": "natupy_1ms_kinematics_and_accelerations",
        "passed": bool(passed),
        "n_substeps_recorded": int(arrs["time_s"].shape[0]),
        "max_linacc_vs_central_fd_mps2": max_linacc_fd_diff,
        "max_angacc_vs_central_fd_rads2": max_angacc_fd_diff,
        "max_quaternion_unit_norm_err": max_quat_norm_err,
        "max_proper_gravity_mag_err_mps2": proper_mag_err,
    }


def test_6_training_rollout_and_reward_bit_invariance() -> dict[str, Any]:
    """Prove evaluation/instrumentation changes have 0.000e+00 effect on physics trajectories, obs, and rewards."""
    # 1. Compare SingleGaitEnv WITH vs WITHOUT EpisodeBiomechanicsTracker + NatuPyRecorder attached,
    #    AND against a bare minimal MuJoCo mj_step + reward reference loop!
    n_steps = 80
    act_rng = np.random.default_rng(20261230)
    actions = act_rng.uniform(-1.0, 1.0, size=(n_steps, 17))

    env_plain = SingleGaitEnv("M1")
    env_inst = SingleGaitEnv("M1")
    env_bare = SingleGaitEnv("M1")

    obs_p0 = env_plain.reset(seed=123)
    obs_i0 = env_inst.reset(seed=123)
    obs_b0 = env_bare.reset(seed=123)
    tracker = EpisodeBiomechanicsTracker(env_inst, record_natupy=True)

    max_obs_diff = float(np.max(np.abs(obs_p0 - obs_i0))) + float(np.max(np.abs(obs_p0 - obs_b0)))
    max_rew_diff = 0.0
    max_qpos_diff = 0.0
    max_qvel_diff = 0.0
    term_mismatch = 0

    bare_prev_act = np.zeros(17, dtype=np.float64)
    bare_steps = 0

    for k in range(n_steps):
        a = actions[k]
        op, rp, tp, trp, _ = env_plain.step(a)
        oi, ri, ti, tri, _ = env_inst.step(a, substep_observer=tracker.observe_substep)

        # Bare minimal reference step (zero slip/contact/NatuPy instrumentation)
        act_clip = np.clip(a, -1.0, 1.0)
        env_bare.data.ctrl[:] = ACTION_SCALE * act_clip
        com_before = env_bare.data.subtree_com[1, :2].copy()
        for _ in range(env_bare.frame_skip):
            mujoco.mj_step(env_bare.model, env_bare.data)
            mujoco.mj_kinematics(env_bare.model, env_bare.data)
            mujoco.mj_comPos(env_bare.model, env_bare.data)
        bare_steps += 1
        com_after = env_bare.data.subtree_com[1, :2]
        vx = float((com_after[0] - com_before[0]) / env_bare.dt_ctrl)
        vy = float((com_after[1] - com_before[1]) / env_bare.dt_ctrl)
        rew_vel = 2.0 * math.exp(-(((vx - 1.0) ** 2) + 0.5 * (vy**2)) / (0.25**2))
        pz = float(env_bare.data.xpos[env_bare.pelvis_bid, 2])
        tilt = compute_torso_tilt_rad(env_bare.model, env_bare.data)
        tb = (pz < env_bare.fall_pelvis_z_thresh) or (tilt > env_bare.fall_tilt_rad_thresh)
        trb = (not tb) and (bare_steps >= MAX_EPISODE_CTRL_STEPS)
        rew_alive = 0.0 if tb else 1.0
        c_ctrl = 0.05 * float(np.mean(act_clip**2))
        c_rate = 0.02 * float(np.mean((act_clip - bare_prev_act) ** 2))
        rb = rew_vel + rew_alive - c_ctrl - c_rate
        bare_prev_act = act_clip.copy()
        ob = env_bare.iface.extract_obs(env_bare.data, prev_action=bare_prev_act)

        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(op - oi))), float(np.max(np.abs(op - ob))))
        max_rew_diff = max(max_rew_diff, abs(rp - ri), abs(rp - rb))
        max_qpos_diff = max(
            max_qpos_diff,
            float(np.max(np.abs(env_plain.data.qpos - env_inst.data.qpos))),
            float(np.max(np.abs(env_plain.data.qpos - env_bare.data.qpos))),
        )
        max_qvel_diff = max(
            max_qvel_diff,
            float(np.max(np.abs(env_plain.data.qvel - env_inst.data.qvel))),
            float(np.max(np.abs(env_plain.data.qvel - env_bare.data.qvel))),
        )
        if (tp != ti) or (tp != tb) or (trp != tri) or (trp != trb):
            term_mismatch += 1

        if tp or trp:
            op = env_plain.reset(seed=500 + k)
            oi = env_inst.reset(seed=500 + k)
            ob = env_bare.reset(seed=500 + k)
            bare_prev_act.fill(0.0)
            bare_steps = 0

    # 2. Parallel VecEnv vs serial bit-exactness check
    par_check = verify_parallel_bit_exactness(condition_id="M1", num_envs=8, n_workers=2, n_ctrl_steps=50, base_seed=7)

    passed = (
        max_obs_diff == 0.0
        and max_rew_diff == 0.0
        and max_qpos_diff == 0.0
        and max_qvel_diff == 0.0
        and term_mismatch == 0
        and bool(par_check["bit_exact"])
    )
    return {
        "test": "training_rollout_and_reward_bit_invariance",
        "passed": bool(passed),
        "max_obs_diff": max_obs_diff,
        "max_rew_diff": max_rew_diff,
        "max_qpos_diff": max_qpos_diff,
        "max_qvel_diff": max_qvel_diff,
        "termination_mismatches": term_mismatch,
        "parallel_vecenv_bit_exact": bool(par_check["bit_exact"]),
    }


def run_all_p1_eval_verifications() -> dict[str, Any]:
    results = [
        test_1_spherical_foot_pure_rolling_vs_sliding(),
        test_2_unreached_steady_window_nan_vs_zero_speed(),
        test_3_openloop_torque_replay_and_synchronized_interaction(),
        test_4_validation_checkpoint_selector_and_eval_seed_guard(),
        test_5_natupy_1ms_kinematics_and_accelerations(),
        test_6_training_rollout_and_reward_bit_invariance(),
    ]
    all_passed = all(r["passed"] for r in results)
    report = {
        "series_id": "gait-v01",
        "base_id": "B0",
        "suite": "p1_eval_refinements_and_invariance_regression",
        "n_tests": len(results),
        "n_passed": sum(1 for r in results if r["passed"]),
        "all_passed": all_passed,
        "results": results,
    }
    out_path = V01_DIR / "results" / "p1_eval_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[verify_p1_eval] {status}: {r['test']}", flush=True)
    if not all_passed:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    run_all_p1_eval_verifications()
