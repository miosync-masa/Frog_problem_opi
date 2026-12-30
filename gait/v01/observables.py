"""Condition-invariant observation/actuator interface and biomechanical observables for gait-v01."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from generate_models import build_condition_xml, load_config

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


@dataclass(frozen=True)
class ConditionInvariantInterface:
    """Maps any M0..M5 model onto identical base-humanoid observation & actuator indices."""

    obs_names: tuple[str, ...]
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
    ) -> np.ndarray:
        """Return condition-invariant base-joint observation vector (hiding load states & condition ID)."""
        parts = [
            data.qpos[self.qpos_indices],
            data.qvel[self.qvel_indices],
        ]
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
                # mj_contactForce returns force on geom2 from geom1 in contact frame
                side_hit = side
                sign_on_foot = 1.0
            elif g2 == floor_gid and g1 == fgid:
                side_hit = side
                sign_on_foot = -1.0
        if side_hit is None:
            continue

        mujoco.mj_contactForce(model, data, cid, wrench)
        # Contact frame rows 0..2 are axis vectors in world coordinates (frame is 3x3 row-major)
        c_frame = con.frame.reshape(3, 3)
        f_world_on_geom2 = c_frame.T @ wrench[:3]
        f_world_on_foot = sign_on_foot * f_world_on_geom2
        fz[side_hit] += max(0.0, float(f_world_on_foot[2]))

    return fz
