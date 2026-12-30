"""Gait Study v0.1 (B0 / Option C) RL Environment, 1ms Slip/Gait Tracker, Bit-Exact Parallel VecEnv, Torque Replay, and Video Renderer."""

from __future__ import annotations

import math
import multiprocessing as mp
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from generate_models import V01_DIR, build_condition_xml, load_config
from observables import (
    BASE_ACTUATOR_NAMES,
    BASE_HINGE_JOINT_NAMES,
    ConditionInvariantInterface,
    PhysicsStepContactRecorder,
    compute_foot_toe_out_rad,
    compute_hip_external_rotation_rad,
    compute_shoulder_abduction_rad,
    compute_torso_tilt_rad,
)

UPRIGHT_TOUCHDOWN_ROOT_Z_M: float = 1.293
MAX_EPISODE_CTRL_STEPS: int = 667  # 667 * 0.015 s = 10.005 s
TRANSIENT_CTRL_STEPS: int = 134    # 134 * 0.015 s = 2.010 s
ACTION_SCALE: float = 0.4


@dataclass
class GaitEpisodeMetrics:
    """Per-episode metrics integrated at 1 ms physics-step resolution (no gait-shaping rewards)."""

    condition_id: str
    survival_time_s: float = 0.0
    ctrl_steps: int = 0
    physics_steps: int = 0
    termination_reason: str = "time_limit"
    numerical_anomaly: bool = False
    mujoco_warning_count: int = 0

    forward_distance_m: float = 0.0
    lateral_drift_m: float = 0.0
    mean_vx_all_mps: float = 0.0
    mean_vx_steady_mps: float = 0.0
    max_vx_mps: float = -math.inf

    rew_total_sum: float = 0.0
    rew_vel_sum: float = 0.0
    rew_alive_sum: float = 0.0
    cost_ctrl_sum: float = 0.0
    cost_rate_sum: float = 0.0

    left_touchdowns: int = 0
    right_touchdowns: int = 0
    alternating_touchdowns: int = 0
    left_stance_time_s: float = 0.0
    right_stance_time_s: float = 0.0
    mean_stance_duration_s: float = 0.0
    left_duty_factor: float = 0.0
    right_duty_factor: float = 0.0
    mean_gait_cycle_s: float = math.nan
    flight_30ms_detected: bool = False

    left_foot_slip_m: float = 0.0
    right_foot_slip_m: float = 0.0
    total_foot_slip_m: float = 0.0
    slip_to_forward_ratio: float = 0.0

    left_foot_impulse_ns: float = 0.0
    right_foot_impulse_ns: float = 0.0
    positive_mechanical_work_j: float = 0.0
    cost_of_transport_mech: float = math.nan

    is_gait_candidate: bool = False
    locomotion_mode: str = "unclassified"


class SingleGaitEnv:
    """Single B0 MuJoCo gait environment with 1 ms physics-step slip & contact tracking."""

    def __init__(
        self,
        condition_id: str = "M1",
        cfg: dict[str, Any] | None = None,
        *,
        chest_arm_contact: bool = False,
        glute_thigh_contact: bool = False,
    ) -> None:
        self.cfg = load_config() if cfg is None else cfg
        self.condition_id = condition_id
        self.dt_phys = float(self.cfg["control_and_logging"]["physics_timestep_s"])
        self.frame_skip = int(self.cfg["control_and_logging"]["frame_skip"])
        self.dt_ctrl = self.dt_phys * self.frame_skip
        assert abs(self.dt_ctrl - float(self.cfg["control_and_logging"]["control_period_s"])) < 1e-12

        xml_str = build_condition_xml(
            condition_id,
            self.cfg,
            timestep_s=self.dt_phys,
            chest_arm_contact=chest_arm_contact,
            glute_thigh_contact=glute_thigh_contact,
        )
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)
        self.iface = ConditionInvariantInterface.from_model(
            self.model, exclude_root_xy=True, include_cinert_cvel_act_ext=False
        )

        self.pelvis_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.left_foot_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_center")
        self.right_foot_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot_center")

        self.hinge_qpos_adrs = np.array(
            [
                int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
                for jn in BASE_HINGE_JOINT_NAMES
            ],
            dtype=np.int64,
        )
        self.knee_qpos_adrs = np.array(
            [
                int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_knee")]),
                int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "left_knee")]),
            ],
            dtype=np.int64,
        )

        # Measure exact reference pelvis height at z_root = UPRIGHT_TOUCHDOWN_ROOT_Z_M
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = UPRIGHT_TOUCHDOWN_ROOT_Z_M
        mujoco.mj_forward(self.model, self.data)
        self.ref_pelvis_z = float(self.data.xpos[self.pelvis_bid, 2])
        self.fall_pelvis_z_thresh = (
            float(self.cfg["p0_verification"]["zero_input"]["fall_pelvis_height_ratio"]) * self.ref_pelvis_z
        )
        self.fall_tilt_rad_thresh = math.radians(
            float(self.cfg["p0_verification"]["zero_input"]["fall_torso_tilt_deg"])
        )
        self.total_weight_n = float(mujoco.mj_getTotalmass(self.model) * abs(self.model.opt.gravity[2]))

        self.prev_action = np.zeros(self.model.nu, dtype=np.float64)
        self.contact_rec = PhysicsStepContactRecorder.for_model(self.model)
        self.ctrl_step_count = 0

        # Episode accumulators
        self._com_xy_start = np.zeros(2, dtype=np.float64)
        self._com_x_at_steady_start = 0.0
        self._prev_foot_xy = {"left": np.zeros(2), "right": np.zeros(2)}
        self._foot_slip_m = {"left": 0.0, "right": 0.0}
        self._stance_steps = {"left": 0, "right": 0}
        self._pos_mech_work_j = 0.0
        self._rew_sums = {"total": 0.0, "vel": 0.0, "alive": 0.0, "ctrl": 0.0, "rate": 0.0}
        self._max_vx = -math.inf
        self._vx_sum = 0.0

    @property
    def obs_dim(self) -> int:
        return 62

    @property
    def act_dim(self) -> int:
        return 17

    def sample_perturbation(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Generate condition-invariant B0 initial perturbation (dq_hinge[17], dqvel_base[23])."""
        dq_hinge = rng.uniform(-0.01, 0.01, size=len(BASE_HINGE_JOINT_NAMES))
        dqvel_base = rng.uniform(-0.01, 0.01, size=6 + len(BASE_HINGE_JOINT_NAMES))
        return dq_hinge, dqvel_base

    def reset(
        self,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        perturbation: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        if perturbation is None:
            if rng is None:
                rng = np.random.default_rng(seed)
            dq_hinge, dqvel_base = self.sample_perturbation(rng)
        else:
            dq_hinge, dqvel_base = perturbation

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = UPRIGHT_TOUCHDOWN_ROOT_Z_M
        # Keep knees slightly flexed inside [-160, -2] deg limit at [-2.6 deg, -2.0 deg] before noise
        for k_adr in self.knee_qpos_adrs:
            self.data.qpos[k_adr] = math.radians(-2.5)

        for adr, dq in zip(self.hinge_qpos_adrs, dq_hinge):
            self.data.qpos[adr] += float(dq)
        for k_adr in self.knee_qpos_adrs:
            self.data.qpos[k_adr] = min(float(self.data.qpos[k_adr]), math.radians(-2.0))

        self.data.qvel[self.iface.qvel_indices] = dqvel_base
        # Movable slide joints remain strictly at q_slide = 0, qvel_slide = 0 (upright preload equilibrium)
        mujoco.mj_forward(self.model, self.data)

        self.prev_action.fill(0.0)
        self.contact_rec = PhysicsStepContactRecorder.for_model(self.model)
        self.ctrl_step_count = 0

        self._com_xy_start = self.data.subtree_com[1, :2].copy()
        self._com_x_at_steady_start = float(self._com_xy_start[0])
        self._prev_foot_xy = {
            "left": self.data.site_xpos[self.left_foot_sid, :2].copy(),
            "right": self.data.site_xpos[self.right_foot_sid, :2].copy(),
        }
        self._foot_slip_m = {"left": 0.0, "right": 0.0}
        self._stance_steps = {"left": 0, "right": 0}
        self._pos_mech_work_j = 0.0
        self._rew_sums = {"total": 0.0, "vel": 0.0, "alive": 0.0, "ctrl": 0.0, "rate": 0.0}
        self._max_vx = -math.inf
        self._vx_sum = 0.0

        return self.iface.extract_obs(self.data, prev_action=self.prev_action)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        ctrl = ACTION_SCALE * act_clipped
        self.data.ctrl[:] = ctrl

        com_xy_before = self.data.subtree_com[1, :2].copy()
        numerical_anomaly = False
        warn_sum = 0

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
                numerical_anomaly = True
                break
            warn_sum = int(np.sum(self.data.warning.number))

            # Ensure site_xpos and subtree_com match end-of-substep qpos(t+dt)
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)

            self.contact_rec.record_current_physics_step(self.model, self.data)

            for side, sid in (("left", self.left_foot_sid), ("right", self.right_foot_sid)):
                cur_xy = self.data.site_xpos[sid, :2]
                if self.contact_rec.foot_in_stance[side]:
                    self._stance_steps[side] += 1
                    self._foot_slip_m[side] += float(np.linalg.norm(cur_xy - self._prev_foot_xy[side]))
                self._prev_foot_xy[side] = cur_xy.copy()

            # Positive mechanical work sum_j max(tau_j * qdot_j, 0) * dt_phys
            tau_base = self.data.qfrc_actuator[self.iface.hinge_dof_indices]
            qdot_base = self.data.qvel[self.iface.hinge_dof_indices]
            self._pos_mech_work_j += float(np.sum(np.maximum(tau_base * qdot_base, 0.0))) * self.dt_phys

        self.ctrl_step_count += 1
        if self.ctrl_step_count == TRANSIENT_CTRL_STEPS and not numerical_anomaly:
            self._com_x_at_steady_start = float(self.data.subtree_com[1, 0])

        if numerical_anomaly:
            vx, vy = 0.0, 0.0
            rew_vel, rew_alive = 0.0, 0.0
            cost_ctrl = 0.05 * float(np.mean(act_clipped**2))
            cost_rate = 0.02 * float(np.mean((act_clipped - self.prev_action) ** 2))
            rew_total = -cost_ctrl - cost_rate
            terminated = True
            truncated = False
            reason = "numerical_anomaly"
        else:
            com_xy_after = self.data.subtree_com[1, :2]
            vx = float((com_xy_after[0] - com_xy_before[0]) / self.dt_ctrl)
            vy = float((com_xy_after[1] - com_xy_before[1]) / self.dt_ctrl)

            # Approved P1 velocity reward (v* = 1.0 m/s, sigma_v = 0.25 m/s)
            r_vel_raw = math.exp(-(((vx - 1.0) ** 2) + 0.5 * (vy**2)) / (0.25**2))
            rew_vel = 2.0 * r_vel_raw

            pelvis_z = float(self.data.xpos[self.pelvis_bid, 2])
            tilt_rad = compute_torso_tilt_rad(self.model, self.data)

            terminated = False
            reason = "running"
            if pelvis_z < self.fall_pelvis_z_thresh:
                terminated = True
                reason = "fall_pelvis_height"
            elif tilt_rad > self.fall_tilt_rad_thresh:
                terminated = True
                reason = "fall_torso_tilt"

            rew_alive = 0.0 if terminated else 1.0
            cost_ctrl = 0.05 * float(np.mean(act_clipped**2))
            cost_rate = 0.02 * float(np.mean((act_clipped - self.prev_action) ** 2))
            rew_total = rew_vel + rew_alive - cost_ctrl - cost_rate

            truncated = (not terminated) and (self.ctrl_step_count >= MAX_EPISODE_CTRL_STEPS)
            if truncated:
                reason = "time_limit"

            self._max_vx = max(self._max_vx, vx)
            self._vx_sum += vx

        self._rew_sums["total"] += rew_total
        self._rew_sums["vel"] += rew_vel
        self._rew_sums["alive"] += rew_alive
        self._rew_sums["ctrl"] += cost_ctrl
        self._rew_sums["rate"] += cost_rate

        self.prev_action = act_clipped.copy()
        obs = (
            np.zeros(self.obs_dim, dtype=np.float64)
            if numerical_anomaly
            else self.iface.extract_obs(self.data, prev_action=self.prev_action)
        )
        if not np.all(np.isfinite(obs)):
            numerical_anomaly = True
            obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
            terminated = True
            truncated = False
            reason = "numerical_anomaly"

        info: dict[str, Any] = {
            "vx": vx,
            "vy": vy,
            "rew_vel": rew_vel,
            "rew_alive": rew_alive,
            "cost_ctrl": cost_ctrl,
            "cost_rate": cost_rate,
            "numerical_anomaly": numerical_anomaly,
            "mujoco_warnings": warn_sum,
        }

        if terminated or truncated:
            info["episode_metrics"] = self.build_episode_summary(reason, numerical_anomaly, warn_sum)

        return obs, float(rew_total), terminated, truncated, info

    def build_episode_summary(
        self, reason: str, numerical_anomaly: bool, warn_sum: int
    ) -> GaitEpisodeMetrics:
        surv_s = self.ctrl_step_count * self.dt_ctrl
        com_now = self.data.subtree_com[1, :2] if not numerical_anomaly else self._com_xy_start
        fwd_m = float(com_now[0] - self._com_xy_start[0])
        lat_m = float(com_now[1] - self._com_xy_start[1])
        mean_vx_all = self._vx_sum / max(1, self.ctrl_step_count)

        if self.ctrl_step_count > TRANSIENT_CTRL_STEPS and not numerical_anomaly:
            steady_dur = (self.ctrl_step_count - TRANSIENT_CTRL_STEPS) * self.dt_ctrl
            mean_vx_steady = float(com_now[0] - self._com_x_at_steady_start) / steady_dur
        else:
            mean_vx_steady = 0.0

        td_events = self.contact_rec.touchdown_events_s
        l_tds = [t for s, t in td_events if s == "left"]
        r_tds = [t for s, t in td_events if s == "right"]

        alt_tds = 0
        last_side: str | None = None
        for side, _ in td_events:
            if last_side is not None and side != last_side:
                alt_tds += 1
            last_side = side

        cycles: list[float] = []
        for tds in (l_tds, r_tds):
            for k in range(len(tds) - 1):
                if tds[k] >= TRANSIENT_CTRL_STEPS * self.dt_ctrl - 1e-6:
                    cycles.append(tds[k + 1] - tds[k])
        if not cycles:
            for tds in (l_tds, r_tds):
                for k in range(len(tds) - 1):
                    cycles.append(tds[k + 1] - tds[k])
        mean_cycle = float(np.mean(cycles)) if cycles else math.nan

        l_stance_s = self._stance_steps["left"] * self.dt_phys
        r_stance_s = self._stance_steps["right"] * self.dt_phys
        total_bouts = max(1, len(l_tds) + len(r_tds))
        mean_stance_dur = (l_stance_s + r_stance_s) / total_bouts

        l_slip = self._foot_slip_m["left"]
        r_slip = self._foot_slip_m["right"]
        tot_slip = l_slip + r_slip
        slip_ratio = tot_slip / (2.0 * max(abs(fwd_m), 0.01))

        completed_10s = (reason == "time_limit") and (self.ctrl_step_count >= MAX_EPISODE_CTRL_STEPS)
        speed_in_band = 0.8 <= mean_vx_steady <= 1.2
        is_flight = self.contact_rec.flight_steps_30ms_detected
        is_gait = bool(completed_10s and speed_in_band and (alt_tds >= 6) and (not is_flight) and (not numerical_anomaly))

        if numerical_anomaly:
            mode = "numerical_anomaly"
        elif not completed_10s:
            mode = "fell"
        elif abs(mean_vx_steady) < 0.15:
            mode = "standing_stagnation"
        elif is_flight and mean_vx_steady >= 0.5:
            mode = "running_or_hopping"
        elif alt_tds < 6 or slip_ratio > 0.60:
            mode = "sliding_or_shuffling"
        elif is_gait:
            mode = "alternating_gait_candidate"
        else:
            mode = "non_target_speed_walk"

        cot_mech = (
            self._pos_mech_work_j / (self.total_weight_n * fwd_m)
            if fwd_m > 0.05
            else math.nan
        )

        return GaitEpisodeMetrics(
            condition_id=self.condition_id,
            survival_time_s=surv_s,
            ctrl_steps=self.ctrl_step_count,
            physics_steps=self.contact_rec.physics_steps,
            termination_reason=reason,
            numerical_anomaly=numerical_anomaly,
            mujoco_warning_count=warn_sum,
            forward_distance_m=fwd_m,
            lateral_drift_m=lat_m,
            mean_vx_all_mps=mean_vx_all,
            mean_vx_steady_mps=mean_vx_steady,
            max_vx_mps=float(self._max_vx if math.isfinite(self._max_vx) else 0.0),
            rew_total_sum=self._rew_sums["total"],
            rew_vel_sum=self._rew_sums["vel"],
            rew_alive_sum=self._rew_sums["alive"],
            cost_ctrl_sum=self._rew_sums["ctrl"],
            cost_rate_sum=self._rew_sums["rate"],
            left_touchdowns=len(l_tds),
            right_touchdowns=len(r_tds),
            alternating_touchdowns=alt_tds,
            left_stance_time_s=l_stance_s,
            right_stance_time_s=r_stance_s,
            mean_stance_duration_s=mean_stance_dur,
            left_duty_factor=l_stance_s / max(surv_s, 1e-6),
            right_duty_factor=r_stance_s / max(surv_s, 1e-6),
            mean_gait_cycle_s=mean_cycle,
            flight_30ms_detected=is_flight,
            left_foot_slip_m=l_slip,
            right_foot_slip_m=r_slip,
            total_foot_slip_m=tot_slip,
            slip_to_forward_ratio=slip_ratio,
            left_foot_impulse_ns=self.contact_rec.cumulative_impulse_mag_ns["left_foot_floor"],
            right_foot_impulse_ns=self.contact_rec.cumulative_impulse_mag_ns["right_foot_floor"],
            positive_mechanical_work_j=self._pos_mech_work_j,
            cost_of_transport_mech=cot_mech,
            is_gait_candidate=is_gait,
            locomotion_mode=mode,
        )


def _vec_worker_loop(
    conn: Any,
    condition_id: str,
    env_indices: list[int],
    base_seed: int,
    auto_reset: bool,
) -> None:
    cfg = load_config()
    envs = [SingleGaitEnv(condition_id=condition_id, cfg=cfg) for _ in env_indices]
    rngs = [
        np.random.default_rng(np.random.SeedSequence([base_seed, env_idx]))
        for env_idx in env_indices
    ]

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs_batch = np.stack(
                    [env.reset(rng=rng) for env, rng in zip(envs, rngs)],
                    axis=0,
                )
                conn.send(obs_batch)
            elif cmd == "step":
                actions = payload
                n_local = len(envs)
                obs_out = np.empty((n_local, envs[0].obs_dim), dtype=np.float64)
                rew_out = np.empty(n_local, dtype=np.float64)
                done_out = np.empty(n_local, dtype=bool)
                trunc_out = np.empty(n_local, dtype=bool)
                infos_out: list[dict[str, Any]] = []

                for i, (env, rng) in enumerate(zip(envs, rngs)):
                    obs, rew, term, trunc, info = env.step(actions[i])
                    done = term or trunc
                    if done and auto_reset:
                        info["terminal_obs"] = obs
                        obs = env.reset(rng=rng)
                    obs_out[i] = obs
                    rew_out[i] = rew
                    done_out[i] = done
                    trunc_out[i] = trunc
                    infos_out.append(info)

                conn.send((obs_out, rew_out, done_out, trunc_out, infos_out))
            elif cmd == "get_qpos_qvel":
                conn.send(
                    (
                        [env.data.qpos.copy() for env in envs],
                        [env.data.qvel.copy() for env in envs],
                    )
                )
            elif cmd == "close":
                conn.close()
                break
    except EOFError:
        pass


class ParallelGaitVecEnv:
    """Bit-exact chunked subprocess vectorized environment holding persistent MjData instances."""

    def __init__(
        self,
        condition_id: str = "M1",
        num_envs: int = 64,
        n_workers: int = 8,
        base_seed: int = 0,
        auto_reset: bool = True,
    ) -> None:
        self.condition_id = condition_id
        self.num_envs = num_envs
        self.n_workers = min(max(1, n_workers), num_envs)
        self.obs_dim = 62
        self.act_dim = 17

        import sys
        main_file = getattr(sys.modules.get("__main__"), "__file__", None)
        has_real_main = bool(main_file and os.path.exists(main_file))
        cuda_init = False
        if "torch" in sys.modules:
            try:
                cuda_init = bool(sys.modules["torch"].cuda.is_initialized())
            except Exception:
                cuda_init = False
        mp_method = "spawn" if (has_real_main and (cuda_init or sys.platform != "linux")) else "fork"
        ctx = mp.get_context(mp_method)
        self._conns: list[Any] = []
        self._procs: list[mp.Process] = []
        self._slices: list[list[int]] = []

        all_indices = list(range(num_envs))
        chunks = [list(c) for c in np.array_split(all_indices, self.n_workers) if len(c) > 0]
        for chunk in chunks:
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_vec_worker_loop,
                args=(child_conn, condition_id, chunk, base_seed, auto_reset),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(proc)
            self._slices.append(chunk)

    def reset(self) -> np.ndarray:
        for conn in self._conns:
            conn.send(("reset", None))
        parts = [conn.recv() for conn in self._conns]
        return np.concatenate(parts, axis=0)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        offset = 0
        for conn, chunk in zip(self._conns, self._slices):
            k = len(chunk)
            conn.send(("step", actions[offset : offset + k]))
            offset += k

        obs_l, rew_l, done_l, trunc_l, infos_all = [], [], [], [], []
        for conn in self._conns:
            o, r, d, tr, inf = conn.recv()
            obs_l.append(o)
            rew_l.append(r)
            done_l.append(d)
            trunc_l.append(tr)
            infos_all.extend(inf)

        return (
            np.concatenate(obs_l, axis=0),
            np.concatenate(rew_l, axis=0),
            np.concatenate(done_l, axis=0),
            np.concatenate(trunc_l, axis=0),
            infos_all,
        )

    def get_all_qpos_qvel(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        for conn in self._conns:
            conn.send(("get_qpos_qvel", None))
        qpos_all: list[np.ndarray] = []
        qvel_all: list[np.ndarray] = []
        for conn in self._conns:
            qp, qv = conn.recv()
            qpos_all.extend(qp)
            qvel_all.extend(qv)
        return qpos_all, qvel_all

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("close", None))
                conn.close()
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()


def verify_parallel_bit_exactness(
    condition_id: str = "M1",
    num_envs: int = 16,
    n_workers: int = 4,
    n_ctrl_steps: int = 100,
    base_seed: int = 0,
) -> dict[str, float | int | bool]:
    """Empirically verify bit-exact agreement (0.0 diff) between parallel worker rollout and serial mj_step."""
    cfg = load_config()
    serial_envs = [SingleGaitEnv(condition_id=condition_id, cfg=cfg) for _ in range(num_envs)]
    serial_rngs = [
        np.random.default_rng(np.random.SeedSequence([base_seed, idx]))
        for idx in range(num_envs)
    ]

    vec_env = ParallelGaitVecEnv(
        condition_id=condition_id,
        num_envs=num_envs,
        n_workers=n_workers,
        base_seed=base_seed,
        auto_reset=True,
    )
    try:
        obs_vec = vec_env.reset()
        obs_ser = np.stack(
            [env.reset(rng=rng) for env, rng in zip(serial_envs, serial_rngs)],
            axis=0,
        )
        max_obs_diff = float(np.max(np.abs(obs_vec - obs_ser)))
        max_rew_diff = 0.0

        act_rng = np.random.default_rng(base_seed + 99991)
        for _ in range(n_ctrl_steps):
            acts = act_rng.uniform(-1.0, 1.0, size=(num_envs, 17))
            obs_vec, rew_vec, _, _, _ = vec_env.step(acts)

            obs_s_list = []
            rew_s_list = []
            for i, (env, rng) in enumerate(zip(serial_envs, serial_rngs)):
                o, r, term, trunc, _ = env.step(acts[i])
                if term or trunc:
                    o = env.reset(rng=rng)
                obs_s_list.append(o)
                rew_s_list.append(r)
            obs_ser = np.stack(obs_s_list, axis=0)
            rew_ser = np.asarray(rew_s_list, dtype=np.float64)

            max_obs_diff = max(max_obs_diff, float(np.max(np.abs(obs_vec - obs_ser))))
            max_rew_diff = max(max_rew_diff, float(np.max(np.abs(rew_vec - rew_ser))))

        qp_vec, qv_vec = vec_env.get_all_qpos_qvel()
        max_qpos_diff = max(
            float(np.max(np.abs(qp_v - env.data.qpos))) for qp_v, env in zip(qp_vec, serial_envs)
        )
        max_qvel_diff = max(
            float(np.max(np.abs(qv_v - env.data.qvel))) for qv_v, env in zip(qv_vec, serial_envs)
        )
    finally:
        vec_env.close()

    bit_exact = (
        max_obs_diff == 0.0
        and max_rew_diff == 0.0
        and max_qpos_diff == 0.0
        and max_qvel_diff == 0.0
    )
    return {
        "condition_id": condition_id,
        "num_envs": num_envs,
        "n_workers": n_workers,
        "n_ctrl_steps": n_ctrl_steps,
        "n_physics_steps_per_env": n_ctrl_steps * 15,
        "max_obs_diff": max_obs_diff,
        "max_rew_diff": max_rew_diff,
        "max_qpos_diff": max_qpos_diff,
        "max_qvel_diff": max_qvel_diff,
        "bit_exact": bit_exact,
    }


def run_open_loop_torque_replay(
    base_init_qpos_24: np.ndarray,
    base_init_qvel_23: np.ndarray,
    ctrl_sequence_134x17: np.ndarray,
    condition_ids: tuple[str, ...] = ("M0", "M1", "M2", "M3", "M4", "M5"),
) -> list[dict[str, Any]]:
    """Replay identical 134 control steps (2.010 s) across conditions and verify ctrl + actual qfrc_actuator."""
    cfg = load_config()
    n_steps = int(ctrl_sequence_134x17.shape[0])
    assert n_steps == TRANSIENT_CTRL_STEPS, f"Expected 134 control steps (2.010 s), got {n_steps}"

    # Reference M1 run to record actual generalized driving torques at every 1 ms physics step
    def _simulate_open_loop(cond_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        env = SingleGaitEnv(condition_id=cond_id, cfg=cfg)
        mujoco.mj_resetData(env.model, env.data)
        # Copy identical B0 base qpos (root 7 + 17 hinges) and qvel (root 6 + 17 hinges)
        env.data.qpos[:7] = base_init_qpos_24[:7]
        for idx_h, adr in enumerate(env.hinge_qpos_adrs):
            env.data.qpos[adr] = base_init_qpos_24[7 + idx_h]
        env.data.qvel[env.iface.qvel_indices] = base_init_qvel_23
        # Added movable slide DOFs explicitly initialized at q_slide = 0.0, qvel_slide = 0.0
        # (= exact M1 attachment world coordinates and co-moving parent world velocity)
        mujoco.mj_forward(env.model, env.data)

        total_sub = n_steps * env.frame_skip
        ctrl_hist = np.empty((total_sub, env.act_dim), dtype=np.float64)
        tau_hist = np.empty((total_sub, env.act_dim), dtype=np.float64)
        pelvis_traj = np.empty((total_sub, 3), dtype=np.float64)
        sub_idx = 0
        surv_s = n_steps * env.dt_ctrl
        fell = False

        for m_step in range(n_steps):
            u = ctrl_sequence_134x17[m_step]
            env.data.ctrl[:] = u
            for _ in range(env.frame_skip):
                mujoco.mj_step(env.model, env.data)
                mujoco.mj_kinematics(env.model, env.data)
                ctrl_hist[sub_idx] = env.data.ctrl.copy()
                tau_hist[sub_idx] = env.data.qfrc_actuator[env.iface.hinge_dof_indices].copy()
                pelvis_traj[sub_idx] = env.data.xpos[env.pelvis_bid].copy()
                if not fell:
                    pz = float(env.data.xpos[env.pelvis_bid, 2])
                    tilt = compute_torso_tilt_rad(env.model, env.data)
                    if pz < env.fall_pelvis_z_thresh or tilt > env.fall_tilt_rad_thresh:
                        fell = True
                        surv_s = (sub_idx + 1) * env.dt_phys
                sub_idx += 1

        return ctrl_hist, tau_hist, pelvis_traj, surv_s

    ref_ctrl, ref_tau, ref_pelvis, _ = _simulate_open_loop("M1")
    rows: list[dict[str, Any]] = []
    for cid in condition_ids:
        c_hist, t_hist, p_traj, surv_s = _simulate_open_loop(cid)
        max_ctrl_diff = float(np.max(np.abs(c_hist - ref_ctrl)))
        max_tau_diff = float(np.max(np.abs(t_hist - ref_tau)))
        max_pelvis_dev_mm = float(np.max(np.linalg.norm(p_traj - ref_pelvis, axis=1)) * 1000.0)
        end_pelvis_dev_mm = float(np.linalg.norm(p_traj[-1] - ref_pelvis[-1]) * 1000.0)
        rows.append(
            {
                "condition_id": cid,
                "replay_ctrl_steps": n_steps,
                "replay_duration_s": n_steps * 0.015,
                "added_dof_init": "q_slide=0,qvel_slide=0 (co-moving M1 pose)" if cid in ("M2", "M3", "M4", "M5") else "none",
                "max_ctrl_diff_vs_M1": max_ctrl_diff,
                "max_actual_torque_diff_nm_vs_M1": max_tau_diff,
                "openloop_unfallen_time_s": surv_s,
                "max_pelvis_pos_diff_vs_M1_mm": max_pelvis_dev_mm,
                "final_pelvis_pos_diff_vs_M1_mm": end_pelvis_dev_mm,
            }
        )
    return rows


def render_policy_video_mp4(
    condition_id: str,
    policy_fn: Callable[[np.ndarray], np.ndarray],
    out_mp4_path: Path,
    *,
    seed_eval: int = 100,
    max_ctrl_steps: int = MAX_EPISODE_CTRL_STEPS,
    render_every_n_ctrl: int = 2,
    width: int = 640,
    height: int = 480,
) -> dict[str, Any]:
    """Render deterministic evaluation rollout to H.264 MP4 via headless MuJoCo EGL + PyAV."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import shutil
    import subprocess

    env = SingleGaitEnv(condition_id=condition_id)
    rng = np.random.default_rng(seed_eval)
    obs = env.reset(rng=rng)

    fps = int(round(1.0 / (env.dt_ctrl * render_every_n_ctrl)))
    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    renderer = mujoco.Renderer(env.model, height=height, width=width)
    frames: list[np.ndarray] = []
    last_info: dict[str, Any] = {}

    try:
        renderer.update_scene(env.data, camera="track")
        frames.append(renderer.render().copy())

        for step_i in range(1, max_ctrl_steps + 1):
            act = policy_fn(obs)
            obs, _, term, trunc, info = env.step(act)
            last_info = info
            if step_i % render_every_n_ctrl == 0 or term or trunc:
                renderer.update_scene(env.data, camera="track")
                frames.append(renderer.render().copy())
            if term or trunc:
                for _ in range(max(1, fps // 3)):
                    frames.append(frames[-1].copy())
                break
    finally:
        renderer.close()

    try:
        import av

        container = av.open(str(out_mp4_path), mode="w")
        stream = container.add_stream("h264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for rgb in frames:
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    except ImportError:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("Neither PyAV ('av') nor 'ffmpeg' binary is available for MP4 encoding.")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{width}x{height}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for rgb in frames:
            proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err.decode('utf-8', errors='replace')}")

    ep_m: GaitEpisodeMetrics | None = last_info.get("episode_metrics")
    return {
        "video_path": str(out_mp4_path),
        "n_frames": len(frames),
        "fps": fps,
        "survival_time_s": ep_m.survival_time_s if ep_m else env.ctrl_step_count * env.dt_ctrl,
        "forward_distance_m": ep_m.forward_distance_m if ep_m else 0.0,
        "termination_reason": ep_m.termination_reason if ep_m else "unknown",
    }
