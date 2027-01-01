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

ANKLE_HINGE_JOINT_NAMES: tuple[str, ...] = (
    "right_ankle_y",
    "right_ankle_x",
    "left_ankle_y",
    "left_ankle_x",
)

ANKLE_ACTUATOR_NAMES: tuple[str, ...] = (
    "right_ankle_y",
    "right_ankle_x",
    "left_ankle_y",
    "left_ankle_x",
)

ARM_GEOM_NAMES: frozenset[str] = frozenset(
    {"right_uarm1", "right_larm", "right_hand", "left_uarm1", "left_larm", "left_hand"}
)
THIGH_GEOM_NAMES: frozenset[str] = frozenset({"right_thigh1", "left_thigh1"})


@dataclass(frozen=True)
class ConditionInvariantInterface:
    """Maps any M0..M5 model onto identical base-humanoid (+ optional 4-DOF ankle) observation & actuator indices.

    Note on leakage prevention (P1/P2):
    - Core proprioceptive mode (`include_cinert_cvel_act_ext=False`, plus optional `prev_action`)
      reads ONLY skeletal joint `qpos`/`qvel` (45/62 dims on 17-DOF B0/B1-L; 53/74 dims on 21-DOF S-A/B1).
      This strictly prevents any indirect leakage of chest/glute load displacements through MuJoCo's
      `data.cinert` / `data.cvel` (which are referenced to `data.subtree_com[1]`, the whole-system CoM).
    """

    obs_names: tuple[str, ...]
    proprio_with_prev_act_names: tuple[str, ...]
    actuator_names: tuple[str, ...]
    qpos_indices: np.ndarray
    qvel_indices: np.ndarray
    hinge_dof_indices: np.ndarray
    base_body_ids: np.ndarray
    hinge_joint_names: tuple[str, ...] = BASE_HINGE_JOINT_NAMES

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

        ankle_present = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn) >= 0 for jn in ANKLE_HINGE_JOINT_NAMES
        ]
        if any(ankle_present) and not all(ankle_present):
            raise ValueError(f"Partial ankle joint configuration detected: {dict(zip(ANKLE_HINGE_JOINT_NAMES, ankle_present))}")
        has_ankle = all(ankle_present)
        active_hinges = BASE_HINGE_JOINT_NAMES + ANKLE_HINGE_JOINT_NAMES if has_ankle else BASE_HINGE_JOINT_NAMES
        expected_actuators = BASE_ACTUATOR_NAMES + ANKLE_ACTUATOR_NAMES if has_ankle else BASE_ACTUATOR_NAMES

        qpos_idx: list[int] = []
        obs_names: list[str] = []

        root_q_labels = ("root_x", "root_y", "root_z", "root_qw", "root_qx", "root_qy", "root_qz")
        start_q = 2 if exclude_root_xy else 0
        for offset in range(start_q, 7):
            qpos_idx.append(root_qadr + offset)
            obs_names.append(f"qpos:{root_q_labels[offset]}")

        for jname in active_hinges:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"Missing joint {jname!r}")
            qpos_idx.append(int(model.jnt_qposadr[jid]))
            obs_names.append(f"qpos:{jname}")

        qvel_idx: list[int] = []
        root_v_labels = ("root_vx", "root_vy", "root_vz", "root_wx", "root_wy", "root_wz")
        for offset in range(6):
            qvel_idx.append(root_dadr + offset)
            obs_names.append(f"qvel:{root_v_labels[offset]}")

        hinge_dofs: list[int] = []
        for jname in active_hinges:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            dadr = int(model.jnt_dofadr[jid])
            qvel_idx.append(dadr)
            hinge_dofs.append(dadr)
            obs_names.append(f"qvel:{jname}")

        proprio_prev_names = tuple(obs_names + [f"prev_act:{a}" for a in expected_actuators])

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
            for jname in active_hinges:
                obs_names.append(f"qfrc_actuator:{jname}")
            for bname in BASE_BODY_NAMES:
                for k in range(6):
                    obs_names.append(f"cfrc_ext:{bname}[{k}]")

        act_names: list[str] = []
        for aid in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            act_names.append(aname or f"act_{aid}")
        if tuple(act_names) != expected_actuators:
            raise ValueError(
                f"Actuator names/order mismatch: got {act_names}, expected {list(expected_actuators)}"
            )

        return cls(
            obs_names=tuple(obs_names),
            proprio_with_prev_act_names=proprio_prev_names,
            actuator_names=tuple(act_names),
            qpos_indices=np.array(qpos_idx, dtype=np.int64),
            qvel_indices=np.array(qvel_idx, dtype=np.int64),
            hinge_dof_indices=np.array(hinge_dofs, dtype=np.int64),
            base_body_ids=np.array(body_ids, dtype=np.int64),
            hinge_joint_names=active_hinges,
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
    last_left_fz_n: float = 0.0
    last_right_fz_n: float = 0.0
    bilateral_low_load_steps: int = 0
    grazing_0p02_to_0p05_steps: int = 0
    bilateral_active_contact_steps: int = 0
    _geom_channel_lookup: dict[tuple[int, int], tuple[str, float]] | None = field(default=None, repr=False)
    _added_col_gids: frozenset[int] = field(default_factory=frozenset, repr=False)
    _wrench_buf: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64), repr=False)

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
        inst = cls(dt_s=dt_s, body_weight_n=bw_n)
        inst._bind_model_ids(model)
        return inst

    def _bind_model_ids(self, model: mujoco.MjModel) -> None:
        def _gid(name: str) -> int:
            return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))

        lookup: dict[tuple[int, int], tuple[str, float]] = {}

        def _reg(g_other: int, g_target: int, ch: str) -> None:
            if g_other >= 0 and g_target >= 0:
                lookup[(g_other, g_target)] = (ch, 1.0)   # g2 == g_target -> +f_on_g2
                lookup[(g_target, g_other)] = (ch, -1.0)  # g1 == g_target -> -f_on_g2

        floor_id = _gid("floor")
        _reg(floor_id, _gid("left_foot"), "left_foot_floor")
        _reg(floor_id, _gid("right_foot"), "right_foot_floor")

        # Also bind all non-visual collision geoms attached to body 'left_foot' or 'right_foot'
        l_fbid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_foot"))
        r_fbid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_foot"))
        for g_idx in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g_idx) or ""
            if gname.endswith("_vis"):
                continue
            b_idx = int(model.geom_bodyid[g_idx])
            if l_fbid >= 0 and b_idx == l_fbid:
                _reg(floor_id, g_idx, "left_foot_floor")
            elif r_fbid >= 0 and b_idx == r_fbid:
                _reg(floor_id, g_idx, "right_foot_floor")

        lc_id, rc_id = _gid("left_chest_geom"), _gid("right_chest_geom")
        for ag_name in ARM_GEOM_NAMES:
            ag_id = _gid(ag_name)
            _reg(ag_id, lc_id, "left_chest_arm")
            _reg(ag_id, rc_id, "right_chest_arm")

        lg_id, rg_id = _gid("left_glute_geom"), _gid("right_glute_geom")
        for tg_name in THIGH_GEOM_NAMES:
            tg_id = _gid(tg_name)
            _reg(tg_id, lg_id, "left_glute_thigh")
            _reg(tg_id, rg_id, "right_glute_thigh")

        self._geom_channel_lookup = lookup
        self._added_col_gids = frozenset(x for x in (lc_id, rc_id, lg_id, rg_id) if x >= 0)

    def record_current_physics_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
        """Inspect all active contacts at the current physics step and update exact 1 ms integrals."""
        if self._geom_channel_lookup is None:
            self._bind_model_ids(model)
        assert self._geom_channel_lookup is not None

        self.physics_steps += 1
        dt_s = self.dt_s
        ncon = int(data.ncon)
        l_fz = 0.0
        r_fz = 0.0
        l_has_con = False
        r_has_con = False
        step_force_mag: dict[str, float] = {ch: 0.0 for ch in CONTACT_CHANNELS}

        if ncon > 0:
            step_force_z: dict[str, float] = {}
            wrench = self._wrench_buf
            lookup = self._geom_channel_lookup
            added_gids = self._added_col_gids

            for cid in range(ncon):
                con = data.contact[cid]
                g1 = int(con.geom1)
                g2 = int(con.geom2)
                hit = lookup.get((g1, g2))
                if hit is not None:
                    channel, sign = hit
                elif (g1 in added_gids) or (g2 in added_gids):
                    channel, sign = "added_leakage", 1.0
                else:
                    continue

                if channel == "left_foot_floor":
                    l_has_con = True
                elif channel == "right_foot_floor":
                    r_has_con = True

                mujoco.mj_contactForce(model, data, cid, wrench)
                w0 = float(wrench[0])
                w1 = float(wrench[1])
                w2 = float(wrench[2])
                # con.frame is orthonormal 3x3: ||frame.T @ w||_2 == ||w||_2, and world-z is col 2 of frame
                f_mag = math.sqrt(w0 * w0 + w1 * w1 + w2 * w2)
                cf = con.frame
                fz_g2 = float(cf[2]) * w0 + float(cf[5]) * w1 + float(cf[8]) * w2
                f_on_target_z = sign * fz_g2
                dist = float(con.dist)

                step_force_mag[channel] += f_mag
                fz_acc = max(0.0, f_on_target_z) if ("foot_floor" in channel) else f_on_target_z
                step_force_z[channel] = step_force_z.get(channel, 0.0) + fz_acc
                if dist < self.min_dist_m[channel]:
                    self.min_dist_m[channel] = dist

            for ch, fz_val in step_force_z.items():
                fm_val = step_force_mag[ch]
                self.active_contact_steps[ch] += 1
                self.cumulative_impulse_mag_ns[ch] += fm_val * dt_s
                self.cumulative_vertical_impulse_ns[ch] += fz_val * dt_s
                if fm_val > self.peak_force_mag_n[ch]:
                    self.peak_force_mag_n[ch] = fm_val

            l_fz = step_force_z.get("left_foot_floor", 0.0)
            r_fz = step_force_z.get("right_foot_floor", 0.0)

        self.last_left_fz_n = l_fz
        self.last_right_fz_n = r_fz
        if l_has_con and r_has_con:
            self.bilateral_active_contact_steps += 1

        # Update 30 ms touchdown / liftoff / flight state machine at physics-step resolution
        hold_steps = max(1, int(round(self.hold_duration_s / dt_s)))
        td_thresh = self.touchdown_bw_ratio * self.body_weight_n
        lo_thresh = self.liftoff_bw_ratio * self.body_weight_n

        for side, fz in (("left", l_fz), ("right", r_fz)):
            if not self.foot_in_stance[side]:
                if fz > td_thresh:
                    cnt = self._above_td_count[side] + 1
                    self._above_td_count[side] = cnt
                    if cnt >= hold_steps:
                        self.foot_in_stance[side] = True
                        self._below_lo_count[side] = 0
                        self.touchdown_events_s.append((side, float(data.time - (hold_steps - 1) * dt_s)))
                else:
                    self._above_td_count[side] = 0
            else:
                if fz < lo_thresh:
                    cnt = self._below_lo_count[side] + 1
                    self._below_lo_count[side] = cnt
                    if cnt >= hold_steps:
                        self.foot_in_stance[side] = False
                        self._above_td_count[side] = 0
                        self.liftoff_events_s.append((side, float(data.time - (hold_steps - 1) * dt_s)))
                else:
                    self._below_lo_count[side] = 0

        if (l_fz < lo_thresh) and (r_fz < lo_thresh):
            self.bilateral_low_load_steps += 1
            self._both_air_count += 1
            if self._both_air_count >= hold_steps:
                self.flight_steps_30ms_detected = True
        else:
            self._both_air_count = 0
            if max(l_fz, r_fz) <= td_thresh:
                self.grazing_0p02_to_0p05_steps += 1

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
    """Sum world +z vertical floor contact force across all collision geoms of left_foot and right_foot (N)."""
    floor_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    l_fgid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"))
    r_fgid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"))
    l_fbid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_foot"))
    r_fbid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_foot"))
    fz = {"left": 0.0, "right": 0.0}
    wrench = np.zeros(6, dtype=np.float64)

    for cid in range(data.ncon):
        con = data.contact[cid]
        g1, g2 = int(con.geom1), int(con.geom2)
        if g1 == floor_gid:
            other, sign_on_foot = g2, 1.0
        elif g2 == floor_gid:
            other, sign_on_foot = g1, -1.0
        else:
            continue

        other_bid = int(model.geom_bodyid[other])
        if other == l_fgid or (l_fbid >= 0 and other_bid == l_fbid):
            side_hit = "left"
        elif other == r_fgid or (r_fbid >= 0 and other_bid == r_fbid):
            side_hit = "right"
        else:
            continue

        mujoco.mj_contactForce(model, data, cid, wrench)
        c_frame = con.frame.reshape(3, 3)
        f_world_on_geom2 = c_frame.T @ wrench[:3]
        f_world_on_foot = sign_on_foot * f_world_on_geom2
        fz[side_hit] += max(0.0, float(f_world_on_foot[2]))

    return fz


def compute_foot_contact_tangential_slip_mps(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    jacp_buf: np.ndarray | None = None,
    foot_contact_ids: tuple[int, int, int, int, int] | None = None,
    wrench_buf: np.ndarray | None = None,
) -> dict[str, tuple[float, bool]]:
    """Compute true tangential relative speed (m/s) at active foot-floor contact point(s).

    Unlike horizontal translation of the spherical foot center (which is nonzero r * omega
    during pure no-slip rolling), this evaluates the 3D material-point velocity of the foot
    body at each active contact point `con.pos` via `mj_jac` (strictly read-only on `MjData`,
    requiring `mj_kinematics` + `mj_comPos` already up to date) and projects onto the contact
    tangent plane (`con.frame[1]`, `con.frame[2]`).

    Returns dict mapping 'left' and 'right' to `(tangential_speed_mps, has_active_contact)`.
    """
    ncon = int(data.ncon)
    if ncon == 0:
        return {"left": (0.0, False), "right": (0.0, False)}

    if foot_contact_ids is None:
        floor_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
        l_fgid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"))
        r_fgid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"))
        l_fbid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_foot"))
        r_fbid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_foot"))
    else:
        floor_gid, l_fgid, r_fgid, l_fbid, r_fbid = foot_contact_ids

    jacp = np.zeros((3, model.nv), dtype=np.float64) if jacp_buf is None else jacp_buf
    wrench = np.zeros(6, dtype=np.float64) if wrench_buf is None else wrench_buf

    l_wsum, l_wtot, l_usum, l_cnt = 0.0, 0.0, 0.0, 0
    r_wsum, r_wtot, r_usum, r_cnt = 0.0, 0.0, 0.0, 0

    for cid in range(ncon):
        con = data.contact[cid]
        g1 = int(con.geom1)
        g2 = int(con.geom2)
        if g1 == floor_gid:
            other = g2
        elif g2 == floor_gid:
            other = g1
        else:
            continue

        other_bid = int(model.geom_bodyid[other])
        if other == l_fgid or (l_fbid >= 0 and other_bid == l_fbid):
            is_left = True
            fbid = l_fbid
        elif other == r_fgid or (r_fbid >= 0 and other_bid == r_fbid):
            is_left = False
            fbid = r_fbid
        else:
            continue

        mujoco.mj_jac(model, data, jacp, None, con.pos, fbid)
        v_rel = jacp @ data.qvel
        vx, vy, vz = float(v_rel[0]), float(v_rel[1]), float(v_rel[2])
        cf = con.frame
        vt1 = vx * float(cf[3]) + vy * float(cf[4]) + vz * float(cf[5])
        vt2 = vx * float(cf[6]) + vy * float(cf[7]) + vz * float(cf[8])
        v_tang = math.hypot(vt1, vt2)

        mujoco.mj_contactForce(model, data, cid, wrench)
        fn = max(0.0, float(wrench[0]))

        if is_left:
            l_wsum += fn * v_tang
            l_wtot += fn
            l_usum += v_tang
            l_cnt += 1
        else:
            r_wsum += fn * v_tang
            r_wtot += fn
            r_usum += v_tang
            r_cnt += 1

    l_out = (0.0, False) if l_cnt == 0 else ((l_wsum / l_wtot if l_wtot > 1.0e-12 else l_usum / l_cnt), True)
    r_out = (0.0, False) if r_cnt == 0 else ((r_wsum / r_wtot if r_wtot > 1.0e-12 else r_usum / r_cnt), True)
    return {"left": l_out, "right": r_out}


def compute_load_reaction_moments_about_com(
    model: mujoco.MjModel,
    scratch_data: mujoco.MjData,
    src_data: mujoco.MjData | None = None,
) -> dict[str, np.ndarray]:
    """Compute 3D reaction moments (N*m, world frame) exerted BY chest and glute loads ON the body about whole-body CoM.

    Uses a separate `scratch_data` instance (`mj_forward` + `mj_rnePostConstraint`) when `src_data`
    is provided so that the live simulation `src_data` is never modified. Works identically for
    fixed 0-DOF loads (M1, fixed parts of M2/M3) and movable 3-DOF loads (M2..M5).
    """
    if src_data is not None:
        scratch_data.qpos[:] = src_data.qpos
        scratch_data.qvel[:] = src_data.qvel
        scratch_data.ctrl[:] = src_data.ctrl
        mujoco.mj_forward(model, scratch_data)
    mujoco.mj_rnePostConstraint(model, scratch_data)

    whole_com = scratch_data.subtree_com[1].copy()

    def _body_reaction_moment_on_parent(body_name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            return np.zeros(3, dtype=np.float64)
        # cfrc_int[bid] = [moment_about_root_subtree_com(3), force_world(3)] exerted BY parent ON body
        # Reaction exerted BY load body ON parent = -cfrc_int[bid]
        m_on_parent_ref = -scratch_data.cfrc_int[bid, :3].copy()
        f_on_parent = -scratch_data.cfrc_int[bid, 3:].copy()
        ref_pt = scratch_data.subtree_com[int(model.body_rootid[bid])]
        # Shift reference point to whole_com (zero shift for floating-base rootid==1)
        return m_on_parent_ref + np.cross(ref_pt - whole_com, f_on_parent)

    m_l_chest = _body_reaction_moment_on_parent("left_chest")
    m_r_chest = _body_reaction_moment_on_parent("right_chest")
    m_l_glute = _body_reaction_moment_on_parent("left_glute")
    m_r_glute = _body_reaction_moment_on_parent("right_glute")

    m_chest = m_l_chest + m_r_chest
    m_glute = m_l_glute + m_r_glute
    return {
        "chest_world_nm": m_chest,
        "glute_world_nm": m_glute,
        "total_world_nm": m_chest + m_glute,
    }

