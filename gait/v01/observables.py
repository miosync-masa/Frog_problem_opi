"""Condition-invariant observation/actuator interface, per-physics-step contact impulse recorder, and biomechanical observables."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

BASE_BODY_NAMES: tuple[str, ...] = (
    "torso",
    "lwaist",
    "pelvis",
    "right_thigh",
    "right_shin",
    "right_foot",
    "left_thigh",
    "left_shin",
    "left_foot",
    "right_upper_arm",
    "right_lower_arm",
    "left_upper_arm",
    "left_lower_arm",
)

BASE_HINGE_JOINT_NAMES: tuple[str, ...] = (
    "abdomen_z",
    "abdomen_y",
    "abdomen_x",
    "right_hip_x",
    "right_hip_z",
    "right_hip_y",
    "right_knee",
    "left_hip_x",
    "left_hip_z",
    "left_hip_y",
    "left_knee",
    "right_shoulder1",
    "right_shoulder2",
    "right_elbow",
    "left_shoulder1",
    "left_shoulder2",
    "left_elbow",
)

BASE_ACTUATOR_NAMES: tuple[str, ...] = (
    "abdomen_y",
    "abdomen_z",
    "abdomen_x",
    "right_hip_x",
    "right_hip_z",
    "right_hip_y",
    "right_knee",
    "left_hip_x",
    "left_hip_z",
    "left_hip_y",
    "left_knee",
    "right_shoulder1",
    "right_shoulder2",
    "right_elbow",
    "left_shoulder1",
    "left_shoulder2",
    "left_elbow",
)

ARM_GEOM_NAMES: frozenset[str] = frozenset(
    {"right_uarm1", "right_larm", "right_hand", "left_uarm1", "left_larm", "left_hand"}
)
THIGH_GEOM_NAMES: frozenset[str] = frozenset({"right_thigh1", "left_thigh1"})


@dataclass(frozen=True)
class ConditionInvariantInterface:
    """Maps any M0..M5 model onto identical B0 base-humanoid observation & actuator indices.

    Note on leakage prevention (P1/P2):
    - Core proprioceptive mode (`include_cinert_cvel_act_ext=False`, plus optional `prev_action`)
      reads ONLY base joint `qpos`/`qvel` (45 dims, or 62 dims with `prev_action`). This strictly
      prevents any indirect leakage of load displacements through MuJoCo's `data.cinert` / `data.cvel`
      (which are referenced to `data.subtree_com[1]`, the whole-system CoM).
    """

    obs_names: tuple[str, ...]
    proprio_with_prev_act_names: tuple[str, ...]
    actuator_names: tuple[str, ...]
    qpos_indices: np.ndarray
    qvel_indices: np.ndarray
    hinge_dof_indices: np.ndarray
    base_body_ids: np.ndarray

    @classmethod
    def from_model(
        cls,
        model: mujoco.MjModel,
        *,
        exclude_root_xy: bool = True,
        include_cinert_cvel_act_ext: bool = False,
    ) -> "ConditionInvariantInterface":
        root_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root")
        if root_jid < 0:
            raise ValueError("Model does not have a 'root' free joint.")
        root_qadr = int(model.jnt_qposadr[root_jid])
        root_dadr = int(model.jnt_dofadr[root_jid])

        qpos_idx: list[int] = []
        obs_names: list[str] = []

        root_q_labels = ("root_x", "root_y", "root_z", "root_qw", "root_qx", "root_qy", "root_qz")
        start_q = 2 if exclude_root_xy else 0
        for offset in range(start_q, 7):
            qpos_idx.append(root_qadr + offset)
            obs_names.append(f"qpos:{root_q_labels[offset]}")

        for jname in BASE_HINGE_JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"Missing base joint {jname!r}")
            qpos_idx.append(int(model.jnt_qposadr[jid]))
            obs_names.append(f"qpos:{jname}")

        qvel_idx: list[int] = []
        root_v_labels = ("root_vx", "root_vy", "root_vz", "root_wx", "root_wy", "root_wz")
        for offset in range(6):
            qvel_idx.append(root_dadr + offset)
            obs_names.append(f"qvel:{root_v_labels[offset]}")

        hinge_dofs: list[int] = []
        for jname in BASE_HINGE_JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            dadr = int(model.jnt_dofadr[jid])
            qvel_idx.append(dadr)
            hinge_dofs.append(dadr)
            obs_names.append(f"qvel:{jname}")

        proprio_prev_names = tuple(obs_names + [f"prev_act:{a}" for a in BASE_ACTUATOR_NAMES])

        body_ids: list[int] = []
        for bname in BASE_BODY_NAMES:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid < 0:
                raise ValueError(f"Missing base body {bname!r}")
            body_ids.append(bid)

        if include_cinert_cvel_act_ext:
            for bname in BASE_BODY_NAMES:
                for k in range(10):
                    obs_names.append(f"cinert:{bname}[{k}]")
            for bname in BASE_BODY_NAMES:
                for k in range(6):
                    obs_names.append(f"cvel:{bname}[{k}]")
            for jname in BASE_HINGE_JOINT_NAMES:
                obs_names.append(f"qfrc_actuator:{jname}")
            for bname in BASE_BODY_NAMES:
                for k in range(6):
                    obs_names.append(f"cfrc_ext:{bname}[{k}]")

        act_names: list[str] = []
        for aid in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            act_names.append(aname or f"act_{aid}")
        if tuple(act_names) != BASE_ACTUATOR_NAMES:
            raise ValueError(
                f"Actuator names/order mismatch: got {act_names}, expected {list(BASE_ACTUATOR_NAMES)}"
            )

        return cls(
            obs_names=tuple(obs_names),
            proprio_with_prev_act_names=proprio_prev_names,
            actuator_names=tuple(act_names),
            qpos_indices=np.array(qpos_idx, dtype=np.int64),
            qvel_indices=np.array(qvel_idx, dtype=np.int64),
            hinge_dof_indices=np.array(hinge_dofs, dtype=np.int64),
            base_body_ids=np.array(body_ids, dtype=np.int64),
        )

    def extract_obs(
        self,
        data: mujoco.MjData,
        *,
        include_cinert_cvel_act_ext: bool = False,
        prev_action: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return condition-invariant base-joint observation vector (hiding load states & condition ID)."""
        parts = [
            data.qpos[self.qpos_indices],
            data.qvel[self.qvel_indices],
        ]
        if prev_action is not None:
            parts.append(np.asarray(prev_action, dtype=np.float64).ravel())
        if include_cinert_cvel_act_ext:
            parts.extend(
                [
                    data.cinert[self.base_body_ids].ravel(),
                    data.cvel[self.base_body_ids].ravel(),
                    data.qfrc_actuator[self.hinge_dof_indices],
                    data.cfrc_ext[self.base_body_ids].ravel(),
                ]
            )
        return np.concatenate(parts, axis=0)


CONTACT_CHANNELS: tuple[str, ...] = (
    "left_foot_floor",
    "right_foot_floor",
    "left_chest_arm",
    "right_chest_arm",
    "left_glute_thigh",
    "right_glute_thigh",
    "added_leakage",
)


@dataclass
class PhysicsStepContactRecorder:
    """Integrates contact forces and contact impulses at EVERY physics step (dt = 0.001 s).

    Approved P0.1 specification:
    - contact_cost_weight = 0.0 (never penalizes contact in reward).
    - Contact force and contact impulse (N*s) are accumulated at physics-step resolution
      inside frame_skip = 15 so high-frequency impacts are never aliased by 0.015 s control steps.
    """

    dt_s: float
    body_weight_n: float
    touchdown_bw_ratio: float = 0.05
    liftoff_bw_ratio: float = 0.02
    hold_duration_s: float = 0.030

    physics_steps: int = 0
    cumulative_impulse_mag_ns: dict[str, float] = field(default_factory=dict)
    cumulative_vertical_impulse_ns: dict[str, float] = field(default_factory=dict)
    peak_force_mag_n: dict[str, float] = field(default_factory=dict)
    min_dist_m: dict[str, float] = field(default_factory=dict)
    active_contact_steps: dict[str, int] = field(default_factory=dict)

    # Foot contact state machine (SPEC §4: >5% BW for 30 ms -> touchdown; <2% BW for 30 ms -> liftoff)
    foot_in_stance: dict[str, bool] = field(default_factory=lambda: {"left": False, "right": False})
    _above_td_count: dict[str, int] = field(default_factory=lambda: {"left": 0, "right": 0})
    _below_lo_count: dict[str, int] = field(default_factory=lambda: {"left": 0, "right": 0})
    touchdown_events_s: list[tuple[str, float]] = field(default_factory=list)
    liftoff_events_s: list[tuple[str, float]] = field(default_factory=list)
    flight_steps_30ms_detected: bool = False
    _both_air_count: int = 0

    def __post_init__(self) -> None:
        for ch in CONTACT_CHANNELS:
            self.cumulative_impulse_mag_ns.setdefault(ch, 0.0)
            self.cumulative_vertical_impulse_ns.setdefault(ch, 0.0)
            self.peak_force_mag_n.setdefault(ch, 0.0)
            self.min_dist_m.setdefault(ch, math.inf)
            self.active_contact_steps.setdefault(ch, 0)

    @classmethod
    def for_model(cls, model: mujoco.MjModel) -> "PhysicsStepContactRecorder":
        dt_s = float(model.opt.timestep)
        bw_n = float(mujoco.mj_getTotalmass(model) * abs(model.opt.gravity[2]))
        return cls(dt_s=dt_s, body_weight_n=bw_n)

    def record_current_physics_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
        """Inspect all active contacts at the current physics step and update exact 1 ms integrals."""
        self.physics_steps += 1
        step_force_mag: dict[str, float] = {ch: 0.0 for ch in CONTACT_CHANNELS}
        step_force_z: dict[str, float] = {ch: 0.0 for ch in CONTACT_CHANNELS}
        step_has_contact: dict[str, bool] = {ch: False for ch in CONTACT_CHANNELS}
        wrench = np.zeros(6, dtype=np.float64)

        added_col_names = {
            "left_chest_geom",
            "right_chest_geom",
            "left_glute_geom",
            "right_glute_geom",
        }

        for cid in range(data.ncon):
            con = data.contact[cid]
            g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom1)) or ""
            g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom2)) or ""
            pair = {g1, g2}

            mujoco.mj_contactForce(model, data, cid, wrench)
            c_frame = con.frame.reshape(3, 3)
            # Force exerted by geom1 on geom2 in world frame
            f_on_g2 = c_frame.T @ wrench[:3]
            f_mag = float(np.linalg.norm(f_on_g2))
            dist = float(con.dist)

            channel: str | None = None
            target_geom: str | None = None

            if "floor" in pair and "left_foot" in pair:
                channel, target_geom = "left_foot_floor", "left_foot"
            elif "floor" in pair and "right_foot" in pair:
                channel, target_geom = "right_foot_floor", "right_foot"
            elif "left_chest_geom" in pair and bool(pair & ARM_GEOM_NAMES):
                channel, target_geom = "left_chest_arm", "left_chest_geom"
            elif "right_chest_geom" in pair and bool(pair & ARM_GEOM_NAMES):
                channel, target_geom = "right_chest_arm", "right_chest_geom"
            elif "left_glute_geom" in pair and bool(pair & THIGH_GEOM_NAMES):
                channel, target_geom = "left_glute_thigh", "left_glute_geom"
            elif "right_glute_geom" in pair and bool(pair & THIGH_GEOM_NAMES):
                channel, target_geom = "right_glute_thigh", "right_glute_geom"
            elif bool(pair & added_col_names):
                channel, target_geom = "added_leakage", g2

            if channel is None:
                continue

            sign = 1.0 if g2 == target_geom else -1.0
            f_on_target = sign * f_on_g2

            step_has_contact[channel] = True
            step_force_mag[channel] += f_mag
            step_force_z[channel] += max(0.0, float(f_on_target[2])) if "foot_floor" in channel else float(f_on_target[2])
            if dist < self.min_dist_m[channel]:
                self.min_dist_m[channel] = dist

        for ch in CONTACT_CHANNELS:
            if step_has_contact[ch]:
                self.active_contact_steps[ch] += 1
            self.cumulative_impulse_mag_ns[ch] += step_force_mag[ch] * self.dt_s
            self.cumulative_vertical_impulse_ns[ch] += step_force_z[ch] * self.dt_s
            if step_force_mag[ch] > self.peak_force_mag_n[ch]:
                self.peak_force_mag_n[ch] = step_force_mag[ch]

        # Update 30 ms touchdown / liftoff / flight state machine at physics-step resolution
        hold_steps = max(1, int(round(self.hold_duration_s / self.dt_s)))
        td_thresh = self.touchdown_bw_ratio * self.body_weight_n
        lo_thresh = self.liftoff_bw_ratio * self.body_weight_n

        for side, ch in (("left", "left_foot_floor"), ("right", "right_foot_floor")):
            fz = step_force_z[ch]
            if not self.foot_in_stance[side]:
                self._above_td_count[side] = (self._above_td_count[side] + 1) if (fz > td_thresh) else 0
                if self._above_td_count[side] >= hold_steps:
                    self.foot_in_stance[side] = True
                    self._below_lo_count[side] = 0
                    t_onset = float(data.time - (hold_steps - 1) * self.dt_s)
                    self.touchdown_events_s.append((side, t_onset))
            else:
                self._below_lo_count[side] = (self._below_lo_count[side] + 1) if (fz < lo_thresh) else 0
                if self._below_lo_count[side] >= hold_steps:
                    self.foot_in_stance[side] = False
                    self._above_td_count[side] = 0
                    t_onset = float(data.time - (hold_steps - 1) * self.dt_s)
                    self.liftoff_events_s.append((side, t_onset))

        both_air = (step_force_z["left_foot_floor"] < lo_thresh) and (step_force_z["right_foot_floor"] < lo_thresh)
        self._both_air_count = (self._both_air_count + 1) if both_air else 0
        if self._both_air_count >= hold_steps:
            self.flight_steps_30ms_detected = True

        return step_force_mag


def step_control_with_physics_recording(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctrl: np.ndarray,
    recorder: PhysicsStepContactRecorder,
    frame_skip: int = 15,
) -> dict[str, float]:
    """Execute one control step (frame_skip=15 x dt=0.001 s = 0.015 s) recording every physics substep."""
    data.ctrl[:] = ctrl
    control_step_impulse_ns: dict[str, float] = {ch: 0.0 for ch in CONTACT_CHANNELS}
    for _ in range(frame_skip):
        mujoco.mj_step(model, data)
        step_f = recorder.record_current_physics_step(model, data)
        for ch, f_val in step_f.items():
            control_step_impulse_ns[ch] += f_val * recorder.dt_s
    return control_step_impulse_ns


def compute_whole_body_com_and_locked_inertia(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ref_com: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute total mass, whole-body CoM, and locked rigid-body 3x3 inertia tensor about ref_com (or own CoM)."""
    masses = model.body_mass[1:]
    total_mass = float(np.sum(masses))
    com = np.sum(masses[:, None] * data.xipos[1:], axis=0) / total_mass
    center = com if ref_com is None else np.asarray(ref_com, dtype=np.float64)

    inertia_total = np.zeros((3, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for bid in range(1, model.nbody):
        m_b = float(model.body_mass[bid])
        if m_b <= 0.0:
            continue
        r_mat = data.ximat[bid].reshape(3, 3)
        i_body = r_mat @ np.diag(model.body_inertia[bid]) @ r_mat.T
        rel = data.xipos[bid] - center
        i_parallel = m_b * (float(np.dot(rel, rel)) * eye3 - np.outer(rel, rel))
        inertia_total += i_body + i_parallel

    return total_mass, com, inertia_total


def compute_hip_external_rotation_rad(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    """Return hip external rotation (rad, positive = outward/external) for left and right hips."""
    out: dict[str, float] = {}
    for side in ("left", "right"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_hip_z")
        q = float(data.qpos[model.jnt_qposadr[jid]])
        out[side] = -q
    return out


def compute_shoulder_abduction_rad(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, dict[str, float]]:
    """Return both joint-space primary abduction angle and torso-frame frontal geometric abduction angle (rad)."""
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    r_torso = data.xmat[torso_id].reshape(3, 3)

    out: dict[str, dict[str, float]] = {}
    for side in ("left", "right"):
        j1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_shoulder1")
        q1 = float(data.qpos[model.jnt_qposadr[j1_id]])
        joint_abd = q1 if side == "left" else -q1

        uarm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_upper_arm")
        larm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_lower_arm")
        vec_local = r_torso.T @ (data.xpos[larm_id] - data.xpos[uarm_id])
        sign_y = 1.0 if side == "left" else -1.0
        frontal_geom_abd = math.atan2(sign_y * float(vec_local[1]), -float(vec_local[2]))
        out[side] = {
            "primary_joint_rad": joint_abd,
            "frontal_geometric_rad": frontal_geom_abd,
        }
    return out


def compute_foot_toe_out_rad(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    progression_xy: tuple[float, float] = (1.0, 0.0),
    foot_forward_local: tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> dict[str, float]:
    """Compute foot toe-out angle in rad (positive = outward for both left and right feet)."""
    prog = np.array(progression_xy, dtype=np.float64)
    norm = float(np.linalg.norm(prog))
    if norm < 1e-12:
        prog = np.array([1.0, 0.0], dtype=np.float64)
    else:
        prog = prog / norm
    u_left = np.array([-prog[1], prog[0]], dtype=np.float64)
    e_local = np.array(foot_forward_local, dtype=np.float64)

    out: dict[str, float] = {}
    for side in ("left", "right"):
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_foot")
        r_foot = data.xmat[fid].reshape(3, 3)
        fwd_world = r_foot @ e_local
        fwd_xy = fwd_world[:2]
        sign_out = 1.0 if side == "left" else -1.0
        out[side] = sign_out * math.atan2(float(np.dot(fwd_xy, u_left)), float(np.dot(fwd_xy, prog)))
    return out


def compute_torso_tilt_rad(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Angle (rad) between torso local +z axis and world vertical +z."""
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    r_torso = data.xmat[torso_id].reshape(3, 3)
    cos_theta = float(np.clip(r_torso[2, 2], -1.0, 1.0))
    return math.acos(cos_theta)


def compute_foot_vertical_grf_n(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    """Sum world +z vertical floor contact force on left_foot and right_foot geoms (N)."""
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    foot_gids = {
        "left": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"),
        "right": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"),
    }
    fz = {"left": 0.0, "right": 0.0}
    wrench = np.zeros(6, dtype=np.float64)

    for cid in range(data.ncon):
        con = data.contact[cid]
        g1, g2 = int(con.geom1), int(con.geom2)
        side_hit = None
        sign_on_foot = 0.0
        for side, fgid in foot_gids.items():
            if g1 == floor_gid and g2 == fgid:
                side_hit = side
                sign_on_foot = 1.0
            elif g2 == floor_gid and g1 == fgid:
                side_hit = side
                sign_on_foot = -1.0
        if side_hit is None:
            continue

        mujoco.mj_contactForce(model, data, cid, wrench)
        c_frame = con.frame.reshape(3, 3)
        f_world_on_geom2 = c_frame.T @ wrench[:3]
        f_world_on_foot = sign_on_foot * f_world_on_geom2
        fz[side_hit] += max(0.0, float(f_world_on_foot[2]))

    return fz
