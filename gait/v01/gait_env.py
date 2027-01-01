"""Gait Study v0.1 (B0 / Option C) RL Environment, 1ms Slip/Gait Tracker, Bit-Exact Parallel VecEnv, Torque Replay, and Video Renderer."""

from __future__ import annotations

import hashlib
import math
import multiprocessing as mp
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np
import pandas as pd

from body_variants import (
    P1_RESET_KNEE_DEG,
    UPRIGHT_TOUCHDOWN_ROOT_Z_M,
    canonical_body_spec_json,
    check as check_body_variant_xml,
    is_pose_penetration_free,
    resolve_body_variant,
    variant as apply_body_variant,
)
from foot_variants import (
    GROUNDED_SOLE_TARGET_CLEARANCE_M,
    align_grounded_root_z,
    apply_foot_variant,
    canonical_foot_spec_json,
    check_foot_variant_xml,
    resolve_foot_variant,
    resolve_reward_config,
)
from generate_models import V01_DIR, build_condition_xml, load_config
from observables import (
    BASE_ACTUATOR_NAMES,
    BASE_HINGE_JOINT_NAMES,
    ConditionInvariantInterface,
    PhysicsStepContactRecorder,
    compute_foot_contact_tangential_slip_mps,
    compute_foot_toe_out_rad,
    compute_hip_external_rotation_rad,
    compute_shoulder_abduction_rad,
    compute_torso_tilt_rad,
)

MAX_EPISODE_CTRL_STEPS: int = 667  # 667 * 0.015 s = 10.005 s
TRANSIENT_CTRL_STEPS: int = 134    # 134 * 0.015 s = 2.010 s
ACTION_SCALE: float = 0.4


def build_body_condition_xml(
    condition_id: str,
    cfg: dict[str, Any] | None = None,
    *,
    timestep_s: float | None = None,
    chest_arm_contact: bool = False,
    glute_thigh_contact: bool = False,
    body_spec: dict[str, Any] | None = None,
    body_variant_id: str | None = None,
    foot_variant_id: str | None = None,
    run_initial_check: bool = True,
) -> tuple[str, str, dict[str, Any], str]:
    """Build condition XML and apply optional body_variants.variant() and foot_variants.apply_foot_variant().

    For unspecified/empty body_spec and foot_variant_id in (None, 'B0'), returns the exact unmodified
    build_condition_xml() string. Non-standard body or foot variants run contact-independent initial checks.
    """
    resolved_vid, norm_spec = resolve_body_variant(body_spec, body_variant_id)
    resolved_fid, _ = resolve_foot_variant(foot_variant_id)
    xml_str = build_condition_xml(
        condition_id,
        cfg,
        timestep_s=timestep_s,
        chest_arm_contact=chest_arm_contact,
        glute_thigh_contact=glute_thigh_contact,
    )
    if norm_spec:
        xml_str = apply_body_variant(xml_str, norm_spec)
    if resolved_fid != "B0":
        xml_str = apply_foot_variant(xml_str, resolved_fid)
        if run_initial_check:
            check_foot_variant_xml(
                xml_str,
                condition_id=condition_id,
                foot_variant_id=resolved_fid,
                body_spec=norm_spec,
            )
    elif norm_spec and run_initial_check:
        check_body_variant_xml(xml_str, condition_id=condition_id, spec=norm_spec)
    xml_sha256 = hashlib.sha256(xml_str.encode("utf-8")).hexdigest()
    return xml_str, resolved_vid, norm_spec, xml_sha256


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

    steady_window_reached: bool = False
    forward_distance_m: float = 0.0
    steady_forward_distance_m: float = math.nan
    lateral_drift_m: float = 0.0
    mean_vx_all_mps: float = 0.0
    mean_vx_steady_mps: float = math.nan
    max_vx_mps: float = -math.inf

    rew_total_sum: float = 0.0
    rew_vel_sum: float = 0.0
    rew_alive_sum: float = 0.0
    cost_ctrl_sum: float = 0.0
    cost_rate_sum: float = 0.0
    cost_ctrl_base17_sum: float = 0.0
    cost_ctrl_ankle4_sum: float = 0.0
    cost_rate_base17_sum: float = 0.0
    cost_rate_ankle4_sum: float = 0.0
    cost_flight_sum: float = 0.0
    mean_phi_low_load: float = 0.0

    left_touchdowns: int = 0
    right_touchdowns: int = 0
    alternating_touchdowns: int = 0
    left_stance_time_s: float = 0.0
    right_stance_time_s: float = 0.0
    mean_stance_duration_s: float = math.nan
    left_duty_factor: float = 0.0
    right_duty_factor: float = 0.0
    mean_gait_cycle_s: float = math.nan
    flight_30ms_detected: bool = False

    # Preserved horizontal translation of foot center during confirmed stance
    left_foot_center_trans_m: float = 0.0
    right_foot_center_trans_m: float = 0.0
    total_foot_center_trans_m: float = 0.0
    foot_center_trans_to_forward_ratio: float = 0.0

    # True contact-point tangential relative slip distance integrated at 1 ms resolution during stance
    left_foot_slip_m: float = 0.0
    right_foot_slip_m: float = 0.0
    total_foot_slip_m: float = 0.0
    slip_to_forward_ratio: float = 0.0

    left_foot_impulse_ns: float = 0.0
    right_foot_impulse_ns: float = 0.0
    positive_mechanical_work_j: float = 0.0
    ankle_positive_mechanical_work_j: float = 0.0
    tau_base17_rms_nm: float = 0.0
    tau_ankle4_rms_nm: float = 0.0
    cost_of_transport_mech: float = math.nan

    # Independent P1.5-A diagnostic indicators (never fed into reward)
    bilateral_low_load_frac: float = 0.0
    grazing_0p02_to_0p05_frac: float = 0.0
    bilateral_contact_frac: float = 0.0
    bilateral_simultaneous_slip_frac: float = 0.0
    diag_standing_stagnation: bool = False
    diag_shuffling_sliding: bool = False
    diag_bilateral_dragging: bool = False
    diag_micro_contact_evasion: bool = False

    is_gait_candidate: bool = False
    locomotion_mode: str = "unclassified"


class SingleGaitEnv:
    """Single MuJoCo gait environment supporting B0/B1-L/S-A/B1 foot variants and R0/R1 rewards."""

    def __init__(
        self,
        condition_id: str = "M1",
        cfg: dict[str, Any] | None = None,
        *,
        chest_arm_contact: bool = False,
        glute_thigh_contact: bool = False,
        body_spec: dict[str, Any] | None = None,
        body_variant_id: str | None = None,
        foot_variant_id: str | None = None,
        reward_id: str | None = None,
        flight_penalty_lambda: float | None = None,
        _skip_initial_variant_check: bool = False,
    ) -> None:
        self.cfg = load_config() if cfg is None else cfg
        self.condition_id = condition_id
        self.dt_phys = float(self.cfg["control_and_logging"]["physics_timestep_s"])
        self.frame_skip = int(self.cfg["control_and_logging"]["frame_skip"])
        self.dt_ctrl = self.dt_phys * self.frame_skip
        assert abs(self.dt_ctrl - float(self.cfg["control_and_logging"]["control_period_s"])) < 1e-12

        resolved_fid, resolved_fspec = resolve_foot_variant(foot_variant_id)
        resolved_rid, resolved_lam, resolved_rspec = resolve_reward_config(reward_id, flight_penalty_lambda)

        xml_str, resolved_vid, norm_spec, xml_sha256 = build_body_condition_xml(
            condition_id,
            self.cfg,
            timestep_s=self.dt_phys,
            chest_arm_contact=chest_arm_contact,
            glute_thigh_contact=glute_thigh_contact,
            body_spec=body_spec,
            body_variant_id=body_variant_id,
            foot_variant_id=resolved_fid,
            run_initial_check=(not _skip_initial_variant_check),
        )
        self.body_variant_id: str = resolved_vid
        self.body_spec: dict[str, Any] = norm_spec
        self.body_spec_json: str = canonical_body_spec_json(norm_spec)
        self.foot_variant_id: str = resolved_fid
        self.foot_spec: dict[str, Any] = resolved_fspec
        self.foot_spec_json: str = canonical_foot_spec_json(resolved_fid)
        self.reward_id: str = resolved_rid
        self.flight_penalty_lambda: float = resolved_lam
        self.reward_spec: dict[str, Any] = resolved_rspec
        self.xml_gen_settings: dict[str, Any] = {
            "timestep_s": float(self.dt_phys),
            "chest_arm_contact": bool(chest_arm_contact),
            "glute_thigh_contact": bool(glute_thigh_contact),
            "foot_variant_id": resolved_fid,
        }
        self.xml_sha256: str = xml_sha256
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)
        self._jacp_buf = np.zeros((3, self.model.nv), dtype=np.float64)
        self._wrench_buf = np.zeros(6, dtype=np.float64)
        self._foot_contact_ids = (
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")),
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot")),
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot")),
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_foot")),
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_foot")),
        )
        self.iface = ConditionInvariantInterface.from_model(
            self.model, exclude_root_xy=True, include_cinert_cvel_act_ext=False
        )
        self._obs_dim = len(self.iface.proprio_with_prev_act_names)
        self._act_dim = len(self.iface.actuator_names)
        assert self._act_dim == int(self.model.nu)
        ctrl_ranges = self.model.actuator_ctrlrange.copy()
        self._ctrl_max = np.maximum(np.abs(ctrl_ranges[:, 0]), np.abs(ctrl_ranges[:, 1]))
        self._ctrl_max[self._ctrl_max <= 0.0] = ACTION_SCALE

        self.pelvis_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.left_foot_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_center")
        self.right_foot_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot_center")

        self.hinge_joint_names: tuple[str, ...] = self.iface.hinge_joint_names
        self.hinge_qpos_adrs = np.array(
            [
                int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
                for jn in self.hinge_joint_names
            ],
            dtype=np.int64,
        )
        self.base17_hinge_qpos_adrs = self.hinge_qpos_adrs[: len(BASE_HINGE_JOINT_NAMES)]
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
        self._com_x_at_steady_start = math.nan
        self._prev_foot_xy = {"left": np.zeros(2), "right": np.zeros(2)}
        self._foot_center_trans_m = {"left": 0.0, "right": 0.0}
        self._foot_slip_m = {"left": 0.0, "right": 0.0}
        self._all_contact_center_trans_m = {"left": 0.0, "right": 0.0}
        self._all_contact_slip_m = {"left": 0.0, "right": 0.0}
        self._stance_steps = {"left": 0, "right": 0}
        self._pos_mech_work_j = 0.0
        self._ankle_pos_mech_work_j = 0.0
        self._tau_base17_sq_sum = 0.0
        self._tau_ankle4_sq_sum = 0.0
        self._bilat_sim_slip_steps = 0
        self._phi_sum = 0.0
        self._rew_sums = {
            "total": 0.0,
            "vel": 0.0,
            "alive": 0.0,
            "ctrl": 0.0,
            "rate": 0.0,
            "ctrl_base17": 0.0,
            "ctrl_ankle4": 0.0,
            "rate_base17": 0.0,
            "rate_ankle4": 0.0,
            "flight": 0.0,
        }
        self._max_vx = -math.inf
        self._vx_sum = 0.0

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def act_dim(self) -> int:
        return self._act_dim

    def sample_perturbation(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Generate condition-invariant initial perturbation (dq_hinge[n_hinge], dqvel[6+n_hinge])."""
        n_h = len(self.hinge_joint_names)
        dq_hinge = rng.uniform(-0.01, 0.01, size=n_h)
        dqvel_base = rng.uniform(-0.01, 0.01, size=6 + n_h)
        return dq_hinge, dqvel_base

    def _reset_episode_accumulators(self) -> np.ndarray:
        self.prev_action.fill(0.0)
        self.contact_rec = PhysicsStepContactRecorder.for_model(self.model)
        self.ctrl_step_count = 0

        self._com_xy_start = self.data.subtree_com[1, :2].copy()
        self._com_x_at_steady_start = math.nan
        self._prev_foot_xy = {
            "left": self.data.site_xpos[self.left_foot_sid, :2].copy(),
            "right": self.data.site_xpos[self.right_foot_sid, :2].copy(),
        }
        self._foot_center_trans_m = {"left": 0.0, "right": 0.0}
        self._foot_slip_m = {"left": 0.0, "right": 0.0}
        self._all_contact_center_trans_m = {"left": 0.0, "right": 0.0}
        self._all_contact_slip_m = {"left": 0.0, "right": 0.0}
        self._stance_steps = {"left": 0, "right": 0}
        self._pos_mech_work_j = 0.0
        self._ankle_pos_mech_work_j = 0.0
        self._tau_base17_sq_sum = 0.0
        self._tau_ankle4_sq_sum = 0.0
        self._bilat_sim_slip_steps = 0
        self._phi_sum = 0.0
        self._rew_sums = {
            "total": 0.0,
            "vel": 0.0,
            "alive": 0.0,
            "ctrl": 0.0,
            "rate": 0.0,
            "ctrl_base17": 0.0,
            "ctrl_ankle4": 0.0,
            "rate_base17": 0.0,
            "rate_ankle4": 0.0,
            "flight": 0.0,
        }
        self._max_vx = -math.inf
        self._vx_sum = 0.0

        return self.iface.extract_obs(self.data, prev_action=self.prev_action)

    def reset_direct_joint_pose(
        self,
        hinge_angles_rad: dict[str, float] | np.ndarray,
        *,
        root_z_m: float | None = None,
        dqvel_base: np.ndarray | None = None,
        expect_floor_contact: bool = True,
    ) -> np.ndarray:
        """Directly initialize hinge angles while strictly excluding penetrating poses."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = float(UPRIGHT_TOUCHDOWN_ROOT_Z_M if root_z_m is None else root_z_m)
        for k_adr in self.knee_qpos_adrs:
            self.data.qpos[k_adr] = math.radians(P1_RESET_KNEE_DEG)

        if isinstance(hinge_angles_rad, dict):
            unknown = set(hinge_angles_rad) - set(self.hinge_joint_names)
            if unknown:
                raise ValueError(f"Unknown hinge joint names for {self.foot_variant_id}: {sorted(unknown)}")
            for jn, adr in zip(self.hinge_joint_names, self.hinge_qpos_adrs):
                if jn in hinge_angles_rad:
                    self.data.qpos[adr] = float(hinge_angles_rad[jn])
        else:
            arr = np.asarray(hinge_angles_rad, dtype=np.float64)
            if arr.shape != (len(self.hinge_joint_names),):
                raise ValueError(f"Expected {len(self.hinge_joint_names)} hinge angles, got shape {arr.shape}")
            for adr, val in zip(self.hinge_qpos_adrs, arr):
                self.data.qpos[adr] = float(val)

        if dqvel_base is not None:
            self.data.qvel[self.iface.qvel_indices] = np.asarray(dqvel_base, dtype=np.float64)

        if root_z_m is None and expect_floor_contact and self.foot_variant_id != "B0":
            align_grounded_root_z(self.model, self.data, target_min_clearance_m=GROUNDED_SOLE_TARGET_CLEARANCE_M)
        else:
            mujoco.mj_forward(self.model, self.data)

        ok, scan = is_pose_penetration_free(
            self.model,
            self.data,
            pose_name="direct_joint_init",
            condition_id=self.condition_id,
            expect_floor_contact=expect_floor_contact,
        )
        if not ok:
            violations = scan["body_violations"] + scan["active_contact_violations"] + scan["floor_violations"]
            v = min(violations, key=lambda item: item["dist_m"])
            raise ValueError(
                f"Rejected penetrating direct initialization ({self.condition_id} / {self.body_variant_id} / {self.foot_variant_id}): "
                f"{v['pair']} {v['dist_m']:.6f} m"
            )
        return self._reset_episode_accumulators()

    def reset(
        self,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        perturbation: tuple[np.ndarray, np.ndarray] | None = None,
        reject_penetrating_pose: bool = True,
        max_resample_attempts: int = 32,
    ) -> np.ndarray:
        local_rng = rng
        if perturbation is None and local_rng is None:
            local_rng = np.random.default_rng(seed)

        needs_geom_guard = (perturbation is not None) or bool(self.body_spec) or (self.foot_variant_id != "B0")
        attempts = 1 if (perturbation is not None or not needs_geom_guard or not reject_penetrating_pose) else max_resample_attempts
        last_scan: dict[str, Any] | None = None

        for attempt in range(attempts):
            if perturbation is None:
                assert local_rng is not None
                dq_hinge, dqvel_base = self.sample_perturbation(local_rng)
            else:
                dq_hinge, dqvel_base = perturbation
                if len(dq_hinge) != len(self.hinge_qpos_adrs) or len(dqvel_base) != len(self.iface.qvel_indices):
                    raise ValueError(
                        f"Perturbation dimension mismatch for {self.foot_variant_id}: "
                        f"got ({len(dq_hinge)}, {len(dqvel_base)}), expected "
                        f"({len(self.hinge_qpos_adrs)}, {len(self.iface.qvel_indices)})"
                    )

            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[2] = UPRIGHT_TOUCHDOWN_ROOT_Z_M
            # Keep knees slightly flexed inside [-160, -2] deg limit at [-2.6 deg, -2.0 deg] before noise
            for k_adr in self.knee_qpos_adrs:
                self.data.qpos[k_adr] = math.radians(P1_RESET_KNEE_DEG)

            for adr, dq in zip(self.hinge_qpos_adrs, dq_hinge):
                self.data.qpos[adr] += float(dq)
            for k_adr in self.knee_qpos_adrs:
                self.data.qpos[k_adr] = min(float(self.data.qpos[k_adr]), math.radians(-2.0))

            self.data.qvel[self.iface.qvel_indices] = dqvel_base
            # Movable slide joints remain strictly at q_slide = 0, qvel_slide = 0 (upright preload equilibrium)
            if self.foot_variant_id != "B0":
                align_grounded_root_z(self.model, self.data, target_min_clearance_m=GROUNDED_SOLE_TARGET_CLEARANCE_M)
            else:
                mujoco.mj_forward(self.model, self.data)

            if reject_penetrating_pose and needs_geom_guard:
                ok, last_scan = is_pose_penetration_free(
                    self.model,
                    self.data,
                    pose_name="reset_init",
                    condition_id=self.condition_id,
                    expect_floor_contact=True,
                )
                if not ok:
                    if perturbation is not None or attempt == attempts - 1:
                        violations = (
                            last_scan["body_violations"]
                            + last_scan["active_contact_violations"]
                            + last_scan["floor_violations"]
                        )
                        v = min(violations, key=lambda item: item["dist_m"])
                        raise ValueError(
                            f"Rejected penetrating reset pose ({self.condition_id} / {self.body_variant_id} / {self.foot_variant_id}): "
                            f"{v['pair']} {v['dist_m']:.6f} m"
                        )
                    continue
            break

        return self._reset_episode_accumulators()

    def step(
        self,
        action: np.ndarray,
        *,
        substep_observer: Callable[[mujoco.MjModel, mujoco.MjData, int], None] | None = None,
        max_substeps_override: int | None = None,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_arr = np.asarray(action, dtype=np.float64)
        if act_arr.shape != (self._act_dim,):
            raise ValueError(
                f"Action dimension mismatch for foot_variant_id={self.foot_variant_id!r}: "
                f"got shape {act_arr.shape}, expected ({self._act_dim},). "
                f"Cross-dimension policies must never be silently zero-padded."
            )
        act_clipped = np.clip(act_arr, -1.0, 1.0)
        ctrl = ACTION_SCALE * act_clipped
        self.data.ctrl[:] = ctrl

        com_xy_before = self.data.subtree_com[1, :2].copy()
        numerical_anomaly = False
        warn_sum = 0
        cur_ctrl_idx = self.ctrl_step_count

        l_prev_x = float(self._prev_foot_xy["left"][0])
        l_prev_y = float(self._prev_foot_xy["left"][1])
        r_prev_x = float(self._prev_foot_xy["right"][0])
        r_prev_y = float(self._prev_foot_xy["right"][1])
        l_sid = self.left_foot_sid
        r_sid = self.right_foot_sid
        dt_phys = self.dt_phys
        h_idx = self.iface.hinge_dof_indices
        h_slice = slice(int(h_idx[0]), int(h_idx[-1]) + 1) if np.array_equal(h_idx, np.arange(h_idx[0], h_idx[-1] + 1)) else h_idx
        has_ankle = self._act_dim > 17
        work_acc = 0.0
        ankle_work_acc = 0.0
        tau_b17_sq_acc = 0.0
        tau_a4_sq_acc = 0.0
        executed_substeps = 0
        low_load_substeps = 0
        lo_thresh_n = self.contact_rec.liftoff_bw_ratio * self.contact_rec.body_weight_n

        n_sub_target = self.frame_skip if max_substeps_override is None else int(max_substeps_override)
        if n_sub_target <= 0 or n_sub_target > self.frame_skip:
            raise ValueError(f"max_substeps_override must be in 1..{self.frame_skip}, got {n_sub_target}")

        for _ in range(n_sub_target):
            mujoco.mj_step(self.model, self.data)
            if not (math.isfinite(float(self.data.qpos[0])) and math.isfinite(float(self.data.qvel[0]))):
                if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
                    numerical_anomaly = True
                    break

            executed_substeps += 1

            # Ensure site_xpos, subtree_com, and cdof match end-of-substep qpos(t+dt)
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)

            self.contact_rec.record_current_physics_step(self.model, self.data)
            if (self.contact_rec.last_left_fz_n < lo_thresh_n) and (self.contact_rec.last_right_fz_n < lo_thresh_n):
                low_load_substeps += 1

            slip_speeds = compute_foot_contact_tangential_slip_mps(
                self.model,
                self.data,
                self._jacp_buf,
                self._foot_contact_ids,
                self._wrench_buf,
            )

            site_xpos = self.data.site_xpos
            lx = float(site_xpos[l_sid, 0])
            ly = float(site_xpos[l_sid, 1])
            l_ctr_step = math.hypot(lx - l_prev_x, ly - l_prev_y)
            l_prev_x, l_prev_y = lx, ly
            l_vt, l_hc = slip_speeds["left"]
            if l_hc:
                l_sl_step = l_vt * dt_phys
                self._all_contact_center_trans_m["left"] += l_ctr_step
                self._all_contact_slip_m["left"] += l_sl_step
            else:
                l_sl_step = 0.0
            if self.contact_rec.foot_in_stance["left"]:
                self._stance_steps["left"] += 1
                self._foot_center_trans_m["left"] += l_ctr_step
                self._foot_slip_m["left"] += l_sl_step

            rx = float(site_xpos[r_sid, 0])
            ry = float(site_xpos[r_sid, 1])
            r_ctr_step = math.hypot(rx - r_prev_x, ry - r_prev_y)
            r_prev_x, r_prev_y = rx, ry
            r_vt, r_hc = slip_speeds["right"]
            if r_hc:
                r_sl_step = r_vt * dt_phys
                self._all_contact_center_trans_m["right"] += r_ctr_step
                self._all_contact_slip_m["right"] += r_sl_step
            else:
                r_sl_step = 0.0
            if self.contact_rec.foot_in_stance["right"]:
                self._stance_steps["right"] += 1
                self._foot_center_trans_m["right"] += r_ctr_step
                self._foot_slip_m["right"] += r_sl_step

            if l_hc and r_hc and (l_vt > 0.10) and (r_vt > 0.10):
                self._bilat_sim_slip_steps += 1

            # Positive mechanical work sum_j max(tau_j * qdot_j, 0) * dt_phys & actual torque logging
            tau_h = self.data.qfrc_actuator[h_slice]
            qv_h = self.data.qvel[h_slice]
            pwr = tau_h * qv_h
            work_acc += float(np.sum(pwr[pwr > 0.0])) * dt_phys
            tau_b17_sq_acc += float(np.mean(tau_h[:17] ** 2))
            if has_ankle:
                pwr_a = pwr[17:]
                ankle_work_acc += float(np.sum(pwr_a[pwr_a > 0.0])) * dt_phys
                tau_a4_sq_acc += float(np.mean(tau_h[17:] ** 2))

            if substep_observer is not None:
                substep_observer(self.model, self.data, cur_ctrl_idx)

        self._prev_foot_xy["left"][0] = l_prev_x
        self._prev_foot_xy["left"][1] = l_prev_y
        self._prev_foot_xy["right"][0] = r_prev_x
        self._prev_foot_xy["right"][1] = r_prev_y
        self._pos_mech_work_j += work_acc
        self._ankle_pos_mech_work_j += ankle_work_acc
        self._tau_base17_sq_sum += tau_b17_sq_acc
        self._tau_ankle4_sq_sum += tau_a4_sq_acc

        if not numerical_anomaly:
            if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
                numerical_anomaly = True
            else:
                warn_sum = int(np.sum(self.data.warning.number))

        self.ctrl_step_count += 1
        if self.ctrl_step_count == TRANSIENT_CTRL_STEPS and not numerical_anomaly:
            self._com_x_at_steady_start = float(self.data.subtree_com[1, 0])

        # Normalized per-axis control & rate penalties (maintaining exact 1/17 base-axis weight scale)
        if not has_ankle:
            cost_ctrl_base17 = 0.05 * float(np.mean(act_clipped**2))
            cost_rate_base17 = 0.02 * float(np.mean((act_clipped - self.prev_action) ** 2))
            cost_ctrl_ankle4 = 0.0
            cost_rate_ankle4 = 0.0
            cost_ctrl = cost_ctrl_base17
            cost_rate = cost_rate_base17
        else:
            cost_ctrl_base17 = 0.05 * float(np.mean(act_clipped[:17] ** 2))
            cost_rate_base17 = 0.02 * float(np.mean((act_clipped[:17] - self.prev_action[:17]) ** 2))
            a_ankle_norm = ctrl[17:] / self._ctrl_max[17:]
            a_ankle_prev_norm = (ACTION_SCALE * self.prev_action[17:]) / self._ctrl_max[17:]
            cost_ctrl_ankle4 = (0.05 / 17.0) * float(np.sum(a_ankle_norm**2))
            cost_rate_ankle4 = (0.02 / 17.0) * float(np.sum((a_ankle_norm - a_ankle_prev_norm) ** 2))
            cost_ctrl = cost_ctrl_base17 + cost_ctrl_ankle4
            cost_rate = cost_rate_base17 + cost_rate_ankle4

        phi_t = (float(low_load_substeps) / float(executed_substeps)) if executed_substeps > 0 else 0.0
        cost_flight = (self.flight_penalty_lambda * phi_t) if self.reward_id == "R1" else 0.0
        self._phi_sum += phi_t

        if numerical_anomaly:
            vx, vy = 0.0, 0.0
            rew_vel, rew_alive = 0.0, 0.0
            rew_total = (-cost_ctrl - cost_rate) if self.reward_id == "R0" else (-cost_ctrl - cost_rate - cost_flight)
            terminated = True
            truncated = False
            reason = "numerical_anomaly"
        else:
            dt_step = self.dt_ctrl if max_substeps_override is None else (executed_substeps * dt_phys)
            com_xy_after = self.data.subtree_com[1, :2]
            vx = float((com_xy_after[0] - com_xy_before[0]) / dt_step)
            vy = float((com_xy_after[1] - com_xy_before[1]) / dt_step)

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
            rew_total = (
                (rew_vel + rew_alive - cost_ctrl - cost_rate)
                if self.reward_id == "R0"
                else (rew_vel + rew_alive - cost_ctrl - cost_rate - cost_flight)
            )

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
        self._rew_sums["ctrl_base17"] += cost_ctrl_base17
        self._rew_sums["ctrl_ankle4"] += cost_ctrl_ankle4
        self._rew_sums["rate_base17"] += cost_rate_base17
        self._rew_sums["rate_ankle4"] += cost_rate_ankle4
        self._rew_sums["flight"] += cost_flight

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

        tau_b17_step_rms = math.sqrt(tau_b17_sq_acc / max(1, executed_substeps))
        tau_a4_step_rms = math.sqrt(tau_a4_sq_acc / max(1, executed_substeps)) if has_ankle else 0.0

        info: dict[str, Any] = {
            "vx": vx,
            "vy": vy,
            "rew_vel": rew_vel,
            "rew_alive": rew_alive,
            "cost_ctrl": cost_ctrl,
            "cost_rate": cost_rate,
            "cost_ctrl_base17": cost_ctrl_base17,
            "cost_ctrl_ankle4": cost_ctrl_ankle4,
            "cost_rate_base17": cost_rate_base17,
            "cost_rate_ankle4": cost_rate_ankle4,
            "phi_low_load": phi_t,
            "cost_flight": cost_flight,
            "executed_substeps": executed_substeps,
            "low_load_substeps": low_load_substeps,
            "tau_base17_rms_nm": tau_b17_step_rms,
            "tau_ankle4_rms_nm": tau_a4_step_rms,
            "numerical_anomaly": numerical_anomaly,
            "mujoco_warnings": warn_sum,
        }

        if terminated or truncated:
            info["episode_metrics"] = self.build_episode_summary(reason, numerical_anomaly, warn_sum)

        return obs, float(rew_total), terminated, truncated, info

    def build_episode_summary(
        self, reason: str, numerical_anomaly: bool, warn_sum: int
    ) -> GaitEpisodeMetrics:
        p_steps = max(1, self.contact_rec.physics_steps)
        is_exact_ctrl_grid = self.contact_rec.physics_steps == self.ctrl_step_count * self.frame_skip
        surv_s = (
            (self.ctrl_step_count * self.dt_ctrl)
            if is_exact_ctrl_grid
            else (self.contact_rec.physics_steps * self.dt_phys)
        )
        com_now = self.data.subtree_com[1, :2] if not numerical_anomaly else self._com_xy_start
        fwd_m = float(com_now[0] - self._com_xy_start[0])
        lat_m = float(com_now[1] - self._com_xy_start[1])
        mean_vx_all = self._vx_sum / max(1, self.ctrl_step_count)

        steady_reached = bool(
            (self.ctrl_step_count > TRANSIENT_CTRL_STEPS)
            and (not numerical_anomaly)
            and math.isfinite(self._com_x_at_steady_start)
        )
        if steady_reached:
            steady_dur = (
                ((self.ctrl_step_count - TRANSIENT_CTRL_STEPS) * self.dt_ctrl)
                if is_exact_ctrl_grid
                else max(self.dt_phys, surv_s - TRANSIENT_CTRL_STEPS * self.dt_ctrl)
            )
            steady_fwd_m = float(com_now[0] - self._com_x_at_steady_start)
            mean_vx_steady = steady_fwd_m / steady_dur
        else:
            steady_fwd_m = math.nan
            mean_vx_steady = math.nan

        td_events = self.contact_rec.touchdown_events_s
        l_tds = [t for s, t in td_events if s == "left"]
        r_tds = [t for s, t in td_events if s == "right"]

        alt_tds = 0
        last_side: str | None = None
        for side, _ in td_events:
            if last_side is not None and side != last_side:
                alt_tds += 1
            last_side = side

        # Steady-state gait cycle period strictly requires ipsilateral touchdowns in steady window (t >= 2.010 s);
        # unobserved steady gait cycles are recorded as NaN rather than falling back to transient events.
        steady_cycles: list[float] = []
        if steady_reached:
            t_steady_min = TRANSIENT_CTRL_STEPS * self.dt_ctrl - 1.0e-6
            for tds in (l_tds, r_tds):
                for k in range(len(tds) - 1):
                    if tds[k] >= t_steady_min:
                        steady_cycles.append(tds[k + 1] - tds[k])
        mean_cycle = float(np.mean(steady_cycles)) if steady_cycles else math.nan

        l_stance_s = self._stance_steps["left"] * self.dt_phys
        r_stance_s = self._stance_steps["right"] * self.dt_phys
        n_bouts = len(l_tds) + len(r_tds)
        mean_stance_dur = ((l_stance_s + r_stance_s) / n_bouts) if n_bouts > 0 else math.nan

        l_ctr = self._foot_center_trans_m["left"]
        r_ctr = self._foot_center_trans_m["right"]
        tot_ctr = l_ctr + r_ctr
        ctr_ratio = tot_ctr / (2.0 * max(abs(fwd_m), 0.01))

        l_slip = self._foot_slip_m["left"]
        r_slip = self._foot_slip_m["right"]
        tot_slip = l_slip + r_slip
        slip_ratio = tot_slip / (2.0 * max(abs(fwd_m), 0.01))

        completed_10s = (reason == "time_limit") and (self.ctrl_step_count >= MAX_EPISODE_CTRL_STEPS)
        speed_in_band = math.isfinite(mean_vx_steady) and (0.8 <= mean_vx_steady <= 1.2)
        is_flight = self.contact_rec.flight_steps_30ms_detected
        is_gait = bool(completed_10s and speed_in_band and (alt_tds >= 6) and (not is_flight) and (not numerical_anomaly))

        if numerical_anomaly:
            mode = "numerical_anomaly"
        elif not completed_10s:
            mode = "fell"
        elif math.isfinite(mean_vx_steady) and abs(mean_vx_steady) < 0.15:
            mode = "standing_stagnation"
        elif is_flight and math.isfinite(mean_vx_steady) and mean_vx_steady >= 0.5:
            mode = "running_or_hopping"
        elif alt_tds < 6 or slip_ratio > 0.60:
            mode = "sliding_or_shuffling"
        elif is_gait:
            mode = "alternating_gait_candidate"
        else:
            mode = "non_target_speed_walk"

        cot_mech = (
            self._pos_mech_work_j / (self.total_weight_n * fwd_m)
            if (not numerical_anomaly and fwd_m > 0.05)
            else math.nan
        )

        bilat_low_frac = self.contact_rec.bilateral_low_load_steps / float(p_steps)
        grazing_frac = self.contact_rec.grazing_0p02_to_0p05_steps / float(p_steps)
        bilat_con_frac = self.contact_rec.bilateral_active_contact_steps / float(p_steps)
        bilat_slip_frac = self._bilat_sim_slip_steps / float(p_steps)

        diag_stag = bool(completed_10s and math.isfinite(mean_vx_steady) and abs(mean_vx_steady) < 0.15)
        diag_shuf = bool(completed_10s and (alt_tds < 6 or slip_ratio > 0.60))
        diag_drag = bool(
            completed_10s
            and math.isfinite(mean_vx_steady)
            and mean_vx_steady >= 0.15
            and (bilat_con_frac > 0.65 or bilat_slip_frac > 0.25)
        )
        diag_evade = bool(completed_10s and grazing_frac > 0.15)

        return GaitEpisodeMetrics(
            condition_id=self.condition_id,
            survival_time_s=surv_s,
            ctrl_steps=self.ctrl_step_count,
            physics_steps=self.contact_rec.physics_steps,
            termination_reason=reason,
            numerical_anomaly=numerical_anomaly,
            mujoco_warning_count=warn_sum,
            steady_window_reached=steady_reached,
            forward_distance_m=fwd_m,
            steady_forward_distance_m=steady_fwd_m,
            lateral_drift_m=lat_m,
            mean_vx_all_mps=mean_vx_all,
            mean_vx_steady_mps=mean_vx_steady,
            max_vx_mps=float(self._max_vx if math.isfinite(self._max_vx) else math.nan),
            rew_total_sum=self._rew_sums["total"],
            rew_vel_sum=self._rew_sums["vel"],
            rew_alive_sum=self._rew_sums["alive"],
            cost_ctrl_sum=self._rew_sums["ctrl"],
            cost_rate_sum=self._rew_sums["rate"],
            cost_ctrl_base17_sum=self._rew_sums["ctrl_base17"],
            cost_ctrl_ankle4_sum=self._rew_sums["ctrl_ankle4"],
            cost_rate_base17_sum=self._rew_sums["rate_base17"],
            cost_rate_ankle4_sum=self._rew_sums["rate_ankle4"],
            cost_flight_sum=self._rew_sums["flight"],
            mean_phi_low_load=self._phi_sum / max(1, self.ctrl_step_count),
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
            left_foot_center_trans_m=l_ctr,
            right_foot_center_trans_m=r_ctr,
            total_foot_center_trans_m=tot_ctr,
            foot_center_trans_to_forward_ratio=ctr_ratio,
            left_foot_slip_m=l_slip,
            right_foot_slip_m=r_slip,
            total_foot_slip_m=tot_slip,
            slip_to_forward_ratio=slip_ratio,
            left_foot_impulse_ns=self.contact_rec.cumulative_impulse_mag_ns["left_foot_floor"],
            right_foot_impulse_ns=self.contact_rec.cumulative_impulse_mag_ns["right_foot_floor"],
            positive_mechanical_work_j=self._pos_mech_work_j,
            ankle_positive_mechanical_work_j=self._ankle_pos_mech_work_j,
            tau_base17_rms_nm=math.sqrt(self._tau_base17_sq_sum / float(p_steps)),
            tau_ankle4_rms_nm=math.sqrt(self._tau_ankle4_sq_sum / float(p_steps)) if self._act_dim > 17 else 0.0,
            cost_of_transport_mech=cot_mech,
            bilateral_low_load_frac=bilat_low_frac,
            grazing_0p02_to_0p05_frac=grazing_frac,
            bilateral_contact_frac=bilat_con_frac,
            bilateral_simultaneous_slip_frac=bilat_slip_frac,
            diag_standing_stagnation=diag_stag,
            diag_shuffling_sliding=diag_shuf,
            diag_bilateral_dragging=diag_drag,
            diag_micro_contact_evasion=diag_evade,
            is_gait_candidate=is_gait,
            locomotion_mode=mode,
        )


def _vec_worker_loop(
    conn: Any,
    condition_id: str,
    env_indices: list[int],
    base_seed: int,
    auto_reset: bool,
    body_spec: dict[str, Any] | None = None,
    body_variant_id: str | None = None,
    foot_variant_id: str | None = None,
    reward_id: str | None = None,
    flight_penalty_lambda: float | None = None,
    chest_arm_contact: bool = False,
    glute_thigh_contact: bool = False,
) -> None:
    cfg = load_config()
    envs = [
        SingleGaitEnv(
            condition_id=condition_id,
            cfg=cfg,
            chest_arm_contact=chest_arm_contact,
            glute_thigh_contact=glute_thigh_contact,
            body_spec=body_spec,
            body_variant_id=body_variant_id,
            foot_variant_id=foot_variant_id,
            reward_id=reward_id,
            flight_penalty_lambda=flight_penalty_lambda,
            _skip_initial_variant_check=True,
        )
        for _ in env_indices
    ]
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
        *,
        body_spec: dict[str, Any] | None = None,
        body_variant_id: str | None = None,
        foot_variant_id: str | None = None,
        reward_id: str | None = None,
        flight_penalty_lambda: float | None = None,
        chest_arm_contact: bool = False,
        glute_thigh_contact: bool = False,
    ) -> None:
        self.condition_id = condition_id
        self.num_envs = num_envs
        self.n_workers = min(max(1, n_workers), num_envs)

        resolved_fid, resolved_fspec = resolve_foot_variant(foot_variant_id)
        resolved_rid, resolved_lam, resolved_rspec = resolve_reward_config(reward_id, flight_penalty_lambda)
        self.foot_variant_id: str = resolved_fid
        self.foot_spec: dict[str, Any] = resolved_fspec
        self.reward_id: str = resolved_rid
        self.flight_penalty_lambda: float = resolved_lam
        self.reward_spec: dict[str, Any] = resolved_rspec
        self.obs_dim: int = int(resolved_fspec["obs_dim"])
        self.act_dim: int = int(resolved_fspec["act_dim"])

        # Validate & run initial penetration check once in parent before spawning worker processes
        cfg = load_config()
        dt_phys = float(cfg["control_and_logging"]["physics_timestep_s"])
        _, resolved_vid, norm_spec, xml_sha256 = build_body_condition_xml(
            condition_id,
            cfg,
            timestep_s=dt_phys,
            chest_arm_contact=chest_arm_contact,
            glute_thigh_contact=glute_thigh_contact,
            body_spec=body_spec,
            body_variant_id=body_variant_id,
            foot_variant_id=resolved_fid,
            run_initial_check=True,
        )
        self.body_variant_id: str = resolved_vid
        self.body_spec: dict[str, Any] = norm_spec
        self.body_spec_json: str = canonical_body_spec_json(norm_spec)
        self.xml_sha256: str = xml_sha256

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
                args=(
                    child_conn,
                    condition_id,
                    chunk,
                    base_seed,
                    auto_reset,
                    self.body_spec,
                    self.body_variant_id,
                    self.foot_variant_id,
                    self.reward_id,
                    self.flight_penalty_lambda,
                    chest_arm_contact,
                    glute_thigh_contact,
                ),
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
    *,
    body_spec: dict[str, Any] | None = None,
    body_variant_id: str | None = None,
    foot_variant_id: str | None = None,
    reward_id: str | None = None,
    flight_penalty_lambda: float | None = None,
) -> dict[str, Any]:
    """Empirically verify bit-exact agreement (0.0 diff) between parallel worker rollout and serial mj_step."""
    cfg = load_config()
    resolved_vid, norm_spec = resolve_body_variant(body_spec, body_variant_id)
    resolved_fid, _ = resolve_foot_variant(foot_variant_id)
    resolved_rid, resolved_lam, _ = resolve_reward_config(reward_id, flight_penalty_lambda)
    serial_envs = [
        SingleGaitEnv(
            condition_id=condition_id,
            cfg=cfg,
            body_spec=norm_spec,
            body_variant_id=resolved_vid,
            foot_variant_id=resolved_fid,
            reward_id=resolved_rid,
            flight_penalty_lambda=resolved_lam if resolved_rid == "R1" else None,
            _skip_initial_variant_check=(idx > 0),
        )
        for idx in range(num_envs)
    ]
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
        body_spec=norm_spec,
        body_variant_id=resolved_vid,
        foot_variant_id=resolved_fid,
        reward_id=resolved_rid,
        flight_penalty_lambda=resolved_lam if resolved_rid == "R1" else None,
    )
    act_dim = serial_envs[0].act_dim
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
            acts = act_rng.uniform(-1.0, 1.0, size=(num_envs, act_dim))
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
        "body_variant_id": resolved_vid,
        "body_spec": norm_spec,
        "foot_variant_id": resolved_fid,
        "reward_id": resolved_rid,
        "obs_dim": serial_envs[0].obs_dim,
        "act_dim": act_dim,
        "xml_sha256": serial_envs[0].xml_sha256,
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


def run_open_loop_torque_replay_detailed(
    base_init_qpos_24: np.ndarray,
    base_init_qvel_23: np.ndarray,
    ctrl_sequence_134x17: np.ndarray,
    condition_ids: tuple[str, ...] = ("M0", "M1", "M2", "M3", "M4", "M5"),
    *,
    source_eval_seed: int = 100,
    source_window_type: str = "steady_2.010_to_4.020s",
    source_t0_s: float = 2.010,
    recorded_nonzero_ctrl_steps: int = TRANSIENT_CTRL_STEPS,
    zero_pad_used: bool = False,
    zero_pad_start_rel_s: float = math.nan,
    zero_pad_start_abs_s: float = math.nan,
    body_spec: dict[str, Any] | None = None,
    body_variant_id: str | None = None,
    foot_variant_id: str | None = None,
) -> dict[str, Any]:
    """Replay identical 134 control steps (2.010 s = 2,010 physics steps) across conditions.

    Strictly separates:
      (1) Common pre-fall interval across compared conditions (t <= min_i t_unfallen(Mi)), and
      (2) Full replay interval (0 .. 2.010 s),
    records zero-input padding usage and start timestamp, saves 1 ms 3D pelvis position vectors
    p_Mi(t_k), and computes the synchronized 2x2 factorial interaction vector
      Delta_int(t_k) = p_M4(t_k) - p_M2(t_k) - p_M3(t_k) + p_M1(t_k)
    at identical timestamps t_k over the common unfallen window of {M1, M2, M3, M4}
    (never from differences of unsynchronized per-condition scalar maxima).
    """
    cfg = load_config()
    resolved_vid, norm_spec = resolve_body_variant(body_spec, body_variant_id)
    resolved_fid, _ = resolve_foot_variant(foot_variant_id)
    norm_spec_json = canonical_body_spec_json(norm_spec)
    n_steps = int(ctrl_sequence_134x17.shape[0])
    assert n_steps == TRANSIENT_CTRL_STEPS, f"Expected 134 control steps (2.010 s), got {n_steps}"

    def _simulate_open_loop(cond_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, str]:
        env = SingleGaitEnv(
            condition_id=cond_id,
            cfg=cfg,
            body_spec=norm_spec,
            body_variant_id=resolved_vid,
            foot_variant_id=resolved_fid,
        )
        mujoco.mj_resetData(env.model, env.data)
        # Copy identical skeletal qpos (root 7 + n_hinges) and qvel (root 6 + n_hinges)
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
        unfallen_steps = total_sub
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
                        unfallen_steps = sub_idx  # number of strictly pre-fall 1ms steps
                sub_idx += 1

        return ctrl_hist, tau_hist, pelvis_traj, unfallen_steps, float(env.dt_phys), env.xml_sha256

    all_cids = list(dict.fromkeys(["M1", *condition_ids]))
    sim_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, float, str]] = {
        cid: _simulate_open_loop(cid) for cid in all_cids
    }
    ref_ctrl, ref_tau, ref_pelvis, ref_unfallen_steps, dt_phys, _ = sim_cache["M1"]
    total_sub = int(ref_pelvis.shape[0])

    quad_cids = [c for c in ("M1", "M2", "M3", "M4") if c in sim_cache]
    common_4_steps = min(sim_cache[c][3] for c in quad_cids) if len(quad_cids) == 4 else 0
    common_all_steps = min(sim_cache[c][3] for c in condition_ids)
    common_4_dur_s = common_4_steps * dt_phys
    common_all_dur_s = common_all_steps * dt_phys

    def _window_diff_stats_mm(diff_norms_mm: np.ndarray, k_steps: int) -> tuple[float, float, float]:
        if k_steps <= 0:
            return math.nan, math.nan, math.nan
        seg = diff_norms_mm[:k_steps]
        rms_mm = float(np.sqrt(np.mean(seg**2)))
        max_mm = float(np.max(seg))
        end_mm = float(seg[k_steps - 1])
        return rms_mm, max_mm, end_mm

    rows: list[dict[str, Any]] = []
    for cid in condition_ids:
        c_hist, t_hist, p_traj, unfallen_steps, _, cond_xml_sha = sim_cache[cid]
        max_ctrl_diff = float(np.max(np.abs(c_hist - ref_ctrl)))
        max_tau_diff = float(np.max(np.abs(t_hist - ref_tau)))
        diff_norms_mm = np.linalg.norm(p_traj - ref_pelvis, axis=1) * 1000.0

        pair_steps = min(unfallen_steps, ref_unfallen_steps)
        c4_rms, c4_max, c4_end = _window_diff_stats_mm(diff_norms_mm, common_4_steps)
        _, c6_max, c6_end = _window_diff_stats_mm(diff_norms_mm, common_all_steps)
        p_rms, p_max, p_end = _window_diff_stats_mm(diff_norms_mm, pair_steps)
        f_rms, f_max, f_end = _window_diff_stats_mm(diff_norms_mm, total_sub)

        rows.append(
            {
                "condition_id": cid,
                "eval_body_variant_id": resolved_vid,
                "eval_body_spec_json": norm_spec_json,
                "eval_foot_variant_id": resolved_fid,
                "eval_xml_sha256": cond_xml_sha,
                "source_eval_seed": int(source_eval_seed),
                "source_window_type": source_window_type,
                "source_t0_s": float(source_t0_s),
                "replay_ctrl_steps": n_steps,
                "replay_duration_s": n_steps * 0.015,
                "recorded_nonzero_ctrl_steps": int(recorded_nonzero_ctrl_steps),
                "zero_pad_used": bool(zero_pad_used),
                "zero_pad_start_rel_s": float(zero_pad_start_rel_s),
                "zero_pad_start_abs_s": float(zero_pad_start_abs_s),
                "added_dof_init": (
                    "q_slide=0,qvel_slide=0 (co-moving M1 pose)"
                    if cid in ("M2", "M3", "M4", "M5")
                    else "none"
                ),
                "max_ctrl_diff_vs_M1": max_ctrl_diff,
                "max_actual_torque_diff_nm_vs_M1": max_tau_diff,
                "openloop_unfallen_steps_1ms": int(unfallen_steps),
                "openloop_unfallen_time_s": unfallen_steps * dt_phys,
                "openloop_fell": bool(unfallen_steps < total_sub),
                "common_4cond_prefall_duration_s": common_4_dur_s,
                "common4_rms_pelvis_diff_vs_M1_mm": c4_rms,
                "common4_max_pelvis_diff_vs_M1_mm": c4_max,
                "common4_end_pelvis_diff_vs_M1_mm": c4_end,
                "common_all6_prefall_duration_s": common_all_dur_s,
                "common6_max_pelvis_diff_vs_M1_mm": c6_max,
                "common6_end_pelvis_diff_vs_M1_mm": c6_end,
                "pair_prefall_duration_s": pair_steps * dt_phys,
                "pair_prefall_rms_pelvis_diff_vs_M1_mm": p_rms,
                "pair_prefall_max_pelvis_diff_vs_M1_mm": p_max,
                "pair_prefall_end_pelvis_diff_vs_M1_mm": p_end,
                "full_2010ms_rms_pelvis_diff_vs_M1_mm": f_rms,
                "full_2010ms_max_pelvis_diff_vs_M1_mm": f_max,
                "full_2010ms_final_pelvis_diff_vs_M1_mm": f_end,
                "max_pelvis_pos_diff_vs_M1_mm": f_max,
                "final_pelvis_pos_diff_vs_M1_mm": f_end,
            }
        )

    # Build 1 ms synchronized pelvis 3D position table & M4 - M2 - M3 + M1 interaction vector
    t_rel = (np.arange(1, total_sub + 1, dtype=np.float64)) * dt_phys
    ts_cols: dict[str, Any] = {
        "step_1ms": np.arange(1, total_sub + 1, dtype=np.int32),
        "time_rel_s": np.round(t_rel, 6),
        "in_common_4cond_prefall": np.arange(total_sub) < common_4_steps,
        "in_common_all6_prefall": np.arange(total_sub) < common_all_steps,
    }
    for cid in condition_ids:
        p_traj = sim_cache[cid][2]
        ts_cols[f"p_{cid}_x_m"] = np.round(p_traj[:, 0], 6)
        ts_cols[f"p_{cid}_y_m"] = np.round(p_traj[:, 1], 6)
        ts_cols[f"p_{cid}_z_m"] = np.round(p_traj[:, 2], 6)

    interaction_summary: dict[str, Any]
    if all(c in sim_cache for c in ("M1", "M2", "M3", "M4")):
        # Exact time-synchronized 3D vector: Delta_int(t_k) = p_M4(t_k) - p_M2(t_k) - p_M3(t_k) + p_M1(t_k)
        delta_int_mm = (
            sim_cache["M4"][2] - sim_cache["M2"][2] - sim_cache["M3"][2] + sim_cache["M1"][2]
        ) * 1000.0
        delta_norm_mm = np.linalg.norm(delta_int_mm, axis=1)
        ts_cols["interaction_dx_mm"] = np.round(delta_int_mm[:, 0], 6)
        ts_cols["interaction_dy_mm"] = np.round(delta_int_mm[:, 1], 6)
        ts_cols["interaction_dz_mm"] = np.round(delta_int_mm[:, 2], 6)
        ts_cols["interaction_norm_mm"] = np.round(delta_norm_mm, 6)

        if common_4_steps > 0:
            sub_vec = delta_int_mm[:common_4_steps]
            sub_norm = delta_norm_mm[:common_4_steps]
            pk_idx = int(np.argmax(sub_norm))
            interaction_summary = {
                "eval_body_variant_id": resolved_vid,
                "eval_body_spec_json": norm_spec_json,
                "eval_foot_variant_id": resolved_fid,
                "common_4cond_prefall_steps_1ms": int(common_4_steps),
                "common_4cond_prefall_duration_s": float(common_4_dur_s),
                "zero_pad_used": bool(zero_pad_used),
                "zero_pad_start_rel_s": float(zero_pad_start_rel_s),
                "source_window_type": source_window_type,
                "source_t0_s": float(source_t0_s),
                "sync_rms_norm_mm": float(np.sqrt(np.mean(sub_norm**2))),
                "sync_rms_xyz_mm": [float(x) for x in np.sqrt(np.mean(sub_vec**2, axis=0))],
                "sync_peak_norm_mm": float(sub_norm[pk_idx]),
                "sync_peak_time_rel_s": float(t_rel[pk_idx]),
                "sync_peak_vec_xyz_mm": [float(x) for x in sub_vec[pk_idx]],
                "sync_end_common_norm_mm": float(sub_norm[common_4_steps - 1]),
                "sync_end_common_vec_xyz_mm": [float(x) for x in sub_vec[common_4_steps - 1]],
            }
        else:
            interaction_summary = {
                "eval_body_variant_id": resolved_vid,
                "eval_body_spec_json": norm_spec_json,
                "eval_foot_variant_id": resolved_fid,
                "common_4cond_prefall_steps_1ms": 0,
                "common_4cond_prefall_duration_s": 0.0,
                "zero_pad_used": bool(zero_pad_used),
                "zero_pad_start_rel_s": float(zero_pad_start_rel_s),
                "source_window_type": source_window_type,
                "source_t0_s": float(source_t0_s),
                "sync_rms_norm_mm": math.nan,
                "sync_rms_xyz_mm": [math.nan, math.nan, math.nan],
                "sync_peak_norm_mm": math.nan,
                "sync_peak_time_rel_s": math.nan,
                "sync_peak_vec_xyz_mm": [math.nan, math.nan, math.nan],
                "sync_end_common_norm_mm": math.nan,
                "sync_end_common_vec_xyz_mm": [math.nan, math.nan, math.nan],
            }
    else:
        interaction_summary = {
            "eval_body_variant_id": resolved_vid,
            "eval_body_spec_json": norm_spec_json,
            "eval_foot_variant_id": resolved_fid,
            "common_4cond_prefall_steps_1ms": 0,
            "sync_rms_norm_mm": math.nan,
        }

    return {
        "condition_rows": rows,
        "pelvis_timeseries_df": pd.DataFrame(ts_cols),
        "interaction_summary": interaction_summary,
    }


def run_open_loop_torque_replay(
    base_init_qpos_24: np.ndarray,
    base_init_qvel_23: np.ndarray,
    ctrl_sequence_134x17: np.ndarray,
    condition_ids: tuple[str, ...] = ("M0", "M1", "M2", "M3", "M4", "M5"),
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper returning condition_rows from run_open_loop_torque_replay_detailed."""
    return run_open_loop_torque_replay_detailed(
        base_init_qpos_24,
        base_init_qvel_23,
        ctrl_sequence_134x17,
        condition_ids=condition_ids,
        **kwargs,
    )["condition_rows"]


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
    body_spec: dict[str, Any] | None = None,
    body_variant_id: str | None = None,
    foot_variant_id: str | None = None,
) -> dict[str, Any]:
    """Render deterministic evaluation rollout to H.264 MP4 via headless MuJoCo EGL + PyAV."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import shutil
    import subprocess

    env = SingleGaitEnv(
        condition_id=condition_id,
        body_spec=body_spec,
        body_variant_id=body_variant_id,
        foot_variant_id=foot_variant_id,
    )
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
        "body_variant_id": env.body_variant_id,
        "body_spec_json": env.body_spec_json,
        "eval_xml_sha256": env.xml_sha256,
        "n_frames": len(frames),
        "fps": fps,
        "survival_time_s": ep_m.survival_time_s if ep_m else env.ctrl_step_count * env.dt_ctrl,
        "forward_distance_m": ep_m.forward_distance_m if ep_m else 0.0,
        "termination_reason": ep_m.termination_reason if ep_m else "unknown",
    }

