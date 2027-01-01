"""GluteStudy v0.1 Phase G5-A — P1 Locomotion Input Audit & Read-Only 1 ms Closed-Loop Extraction.

Executes G5-A against the read-only P0.5 GO worktree (65c8c2ad4f1cd5702805a7ec669cfe58f2df7fd8)
without modifying any gait/v01 files or existing P1/Stage 1/Stage 2 outputs:
  1. Audits existing saved P1 evaluation artifacts (NatuPy manifest/CSV, open-loop pelvis CSVs,
     p1_all_episodes_300.csv) to confirm why closed-loop 1 ms pelvis + bilateral hip extraction is needed.
  2. Records complete 1 ms closed-loop pelvis 6-DOF kinematics/dynamics & bilateral thigh/hip series
     using an isolated scratch MjData + mj_rnePostConstraint (never substituting thorax for pelvis).
  3. Verifies bit-exact equivalence between Recording ON and Recording OFF (0.0 diff across ctrl,
     qpos, qvel, and survival_time_s) and cross-verifies against saved P1 episode metrics,
     open-loop M1 steady pelvis trajectories (2.011..4.020 s), and NatuPy thorax 1 ms CSV/manifest.
  4. Writes the complete 30-trial eval_seed=100 ledger (plus 300-episode P1 fall/mode audit) without
     post-hoc selection, reserving train_seed=4 strictly untouched for G6.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pandas as pd
import torch


DEFAULT_P05_RO_WORKTREE = Path("/home/antigravity/miosync-masa/Frog_problem_opi_p05_ro")
MAIN_REPO_ROOT = Path(__file__).resolve().parents[3]
GLUTE_V01_DIR = Path(__file__).resolve().parents[1]
G5_RESULTS_DIR = GLUTE_V01_DIR / "results" / "g5"
G5_TRAJ_NPZ_DIR = G5_RESULTS_DIR / "trajectories_1ms"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


G5A_SCHEMA_METADATA: dict[str, Any] = {
    "schema_id": "glute-study-v01-g5a-p1-pelvis-hip-1ms-v1",
    "sampling_period_s": 0.001,
    "sampling_frequency_hz": 1000.0,
    "control_period_s": 0.015,
    "frame_skip": 15,
    "transient_end_s": 2.010,
    "transient_ctrl_steps": 134,
    "coordinate_frames_and_conventions": {
        "world_frame_Fw": {
            "origin": "Horizontal floor surface plane origin (z = 0.0 m)",
            "axes": {
                "+X": "Initial anterior / forward progression axis",
                "+Y": "Initial left axis (-Y right)",
                "+Z": "Vertical upward axis (opposite gravity)",
            },
            "gravity_world_mps2": [0.0, 0.0, -9.81],
        },
        "pelvis_frame_Fp": {
            "mujoco_object": "mjOBJ_XBODY 'pelvis' (frame origin data.xpos[pelvis], distinct from CoM data.xipos[pelvis])",
            "axes": {
                "+X": "Pelvis anterior (-X posterior / gluteal prominence)",
                "+Y": "Pelvis medial-left (-Y lateral-right; unilateral right glute occupies Y < 0)",
                "+Z": "Pelvis superior / cranial (-Z inferior / caudal)",
            },
            "left_right_sign_convention": {
                "left_hip_origin_in_Fp_m": [0.0, +0.100, -0.040],
                "right_hip_origin_in_Fp_m": [0.0, -0.100, -0.040],
                "left_glute_p1_pointmass_origin_in_Fp_m": [-0.100, +0.080, -0.020],
                "right_glute_p1_pointmass_origin_in_Fp_m": [-0.100, -0.080, -0.020],
                "glutestudy_fem_hip_center_in_Fp_m": [0.0, -0.085, -0.045],
            },
            "quaternion_convention": (
                "Unit quaternion q = (w, x, y, z) (scalar-first wxyz) represents active body-to-world rotation: "
                "v_world = R_p(q) @ v_pelvis_local. Relative thigh quaternion q_thigh_pelvis = conj(q_pelvis_world) * q_thigh_world "
                "maps thigh-local vectors into F_p."
            ),
        },
        "hip_angle_conventions": {
            "mujoco_right_hip_x": "axis=[+1, 0, 0] in F_p, range=[-25, +30] deg",
            "mujoco_right_hip_y": "axis=[0, +1, 0] in F_p, range=[-110, +20] deg; NEGATIVE = flexion (+X thigh swing), POSITIVE = extension (-X thigh swing)",
            "mujoco_right_hip_z": "axis=[0, 0, +1] in F_p, range=[-60, +35] deg",
            "mujoco_left_hip_x": "axis=[-1, 0, 0] in F_p, range=[-30, +25] deg",
            "mujoco_left_hip_y": "axis=[0, +1, 0] in F_p, range=[-110, +20] deg; NEGATIVE = flexion, POSITIVE = extension",
            "mujoco_left_hip_z": "axis=[0, 0, -1] in F_p, range=[-35, +60] deg",
            "fem_mapping_q_hip_deg": "fem_q_hip_deg = -rad2deg(qpos[right_hip_y]) (>0 hip flexion +X, <0 hip extension -X, matching Stage 2 prescribe_hip_base_positions)",
        },
        "fem_inertial_and_gravity_non_double_counting": {
            "proper_acceleration_definition": (
                "pelvis_proper_acc_local_mps2 = R_p(t)^T @ (x_ddot_pelvis_world(t) - g_world), "
                "evaluated analytically via mj_rnePostConstraint + mj_objectAcceleration(mjOBJ_XBODY, 'pelvis', flg_local=1)[3:6]."
            ),
            "co_moving_body_force_per_unit_mass": (
                "b_eff_local(x_tilde, v_tilde, t) = -pelvis_proper_acc_local_mps2(t) "
                "- alpha_local(t) x x_tilde - omega_local(t) x (omega_local(t) x x_tilde) - 2 * omega_local(t) x v_tilde. "
                "At static upright 1G rest (x_ddot=0, R_p=I, omega=0, alpha=0), pelvis_proper_acc_local_mps2 = (0, 0, +9.81) m/s^2, "
                "so b_eff_local = (0, 0, -9.81) m/s^2 = g_local. Gravity enters ONLY through -pelvis_proper_acc_local_mps2 "
                "and is NEVER added separately. Linear and rotational non-inertial terms are evaluated about pelvis origin data.xpos[pelvis] "
                "(X_0 = (0,0,0) in F_p) and are NEVER superposed onto P1's secondary glute point-mass reactions."
            ),
        },
        "accepted_vs_unaccepted_input_components_in_glute_fem_v01": {
            "accepted_pelvis_dofs": [
                "pelvis_proper_acc_local_mps2 (3-DOF linear inertial + tilted 1G gravity in F_p: AP_X, ML_Y, SI_Z)",
                "pelvis_angvel_local_rads (3-DOF angular velocity omega_local for centrifugal & Coriolis forces: Roll_Rx, Pitch_Ry, Yaw_Rz)",
                "pelvis_angacc_local_rads2 (3-DOF angular acceleration alpha_local for Euler rotational inertial force: Roll_Rx, Pitch_Ry, Yaw_Rz)",
            ],
            "accepted_hip_dofs": [
                "right_hip_y -> fem_q_hip_deg, fem_qdot_hip_rads, fem_qddot_hip_rads2 (1-DOF right sagittal flexion/extension prescribed on w=0 femoral attachment zone)",
            ],
            "unaccepted_recorded_components": [
                "right_hip_x (right frontal ab/adduction) and right_hip_z (right transverse internal/external rotation): recorded in 1 ms archive & quantified, not prescribed on w=0 in Stage 2/G5 1-DOF sagittal hip boundary",
                "left_hip_x, left_hip_y, left_hip_z and left_thigh pose: recorded in 1 ms archive, unaccepted because GluteStudy v0.1 is a right unilateral gluteal domain (Y < 0)",
                "direct external contact tractions against outer gluteal skin (free outer skin traction boundary)",
                "two-way feedback of FEM tissue reaction onto MuJoCo skeletal motion (G5 is strictly one-way kinematic boundary replay)",
            ],
        },
    },
    "units": {
        "time": "s",
        "position": "m",
        "linear_velocity": "m/s",
        "linear_acceleration": "m/s^2",
        "quaternion": "1 (unitless w,x,y,z)",
        "angle_rad": "rad",
        "angle_deg": "deg",
        "angular_velocity": "rad/s",
        "angular_acceleration": "rad/s^2",
        "contact_force": "N",
    },
}


class PelvisHip1msRecorder:
    """Strictly read-only 1 ms closed-loop pelvis + bilateral hip kinematics/dynamics observer."""

    def __init__(self, env: Any, compute_torso_tilt_fn: Any) -> None:
        self.env = env
        self.model = env.model
        self._compute_torso_tilt = compute_torso_tilt_fn
        self._scratch = mujoco.MjData(self.model)

        self.pelvis_bid = int(env.pelvis_bid)
        self.torso_bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso"))
        self.l_thigh_bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_thigh"))
        self.r_thigh_bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_thigh"))
        self.g_world = np.array(self.model.opt.gravity, dtype=np.float64)

        self.r_hip_qadrs = np.array(
            [
                int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"right_hip_{ax}")])
                for ax in ("x", "y", "z")
            ],
            dtype=np.int32,
        )
        self.r_hip_dadrs = np.array(
            [
                int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"right_hip_{ax}")])
                for ax in ("x", "y", "z")
            ],
            dtype=np.int32,
        )
        self.l_hip_qadrs = np.array(
            [
                int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"left_hip_{ax}")])
                for ax in ("x", "y", "z")
            ],
            dtype=np.int32,
        )
        self.l_hip_dadrs = np.array(
            [
                int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"left_hip_{ax}")])
                for ax in ("x", "y", "z")
            ],
            dtype=np.int32,
        )

        self._vel_loc_buf = np.zeros(6, dtype=np.float64)
        self._acc_loc_buf = np.zeros(6, dtype=np.float64)
        self.init_t0_snapshot: dict[str, np.ndarray | float] = {}
        self._rows: dict[str, list[Any]] = {
            "time_s": [],
            "ctrl_step_idx": [],
            "pelvis_pos_world_m": [],
            "pelvis_com_world_m": [],
            "pelvis_quat_world_wxyz": [],
            "pelvis_rotmat_world": [],
            "pelvis_linvel_world_mps": [],
            "pelvis_linvel_local_mps": [],
            "pelvis_linacc_world_mps2": [],
            "pelvis_linacc_local_mps2": [],
            "pelvis_proper_acc_local_mps2": [],
            "pelvis_angvel_local_rads": [],
            "pelvis_angvel_world_rads": [],
            "pelvis_angacc_local_rads2": [],
            "pelvis_angacc_world_rads2": [],
            "left_hip_pos_pelvis_m": [],
            "right_hip_pos_pelvis_m": [],
            "left_thigh_quat_world_wxyz": [],
            "right_thigh_quat_world_wxyz": [],
            "left_thigh_quat_pelvis_wxyz": [],
            "right_thigh_quat_pelvis_wxyz": [],
            "left_thigh_rotmat_pelvis": [],
            "right_thigh_rotmat_pelvis": [],
            "left_hip_angles_rad": [],
            "left_hip_angles_deg": [],
            "right_hip_angles_rad": [],
            "right_hip_angles_deg": [],
            "left_hip_angvel_rads": [],
            "right_hip_angvel_rads": [],
            "left_hip_angacc_rads2": [],
            "right_hip_angacc_rads2": [],
            "fem_q_hip_deg": [],
            "fem_qdot_hip_rads": [],
            "fem_qddot_hip_rads2": [],
            "left_foot_raw_contact": [],
            "right_foot_raw_contact": [],
            "left_foot_in_stance": [],
            "right_foot_in_stance": [],
            "left_foot_fn_n": [],
            "right_foot_fn_n": [],
            "both_feet_airborne": [],
            "in_transient_window": [],
            "in_steady_valid_window": [],
            "fall_flag": [],
            "episode_terminated_flag": [],
            "episode_truncated_flag": [],
            "zero_padded_flag": [],
        }

    def _extract_instantaneous_sample(self, live_data: mujoco.MjData) -> dict[str, Any]:
        """Evaluate exact post-constraint kinematics & accelerations on isolated scratch MjData."""
        sd = self._scratch
        sd.time = float(live_data.time)
        sd.qpos[:] = live_data.qpos
        sd.qvel[:] = live_data.qvel
        sd.ctrl[:] = live_data.ctrl
        mujoco.mj_forward(self.model, sd)
        # CRITICAL: B0 has no <sensor> elements, so mj_forward skips cacc unless mj_rnePostConstraint is called!
        mujoco.mj_rnePostConstraint(self.model, sd)

        p_pos = sd.xpos[self.pelvis_bid].copy()
        p_com = sd.xipos[self.pelvis_bid].copy()
        p_quat = sd.xquat[self.pelvis_bid].copy()
        p_quat /= max(float(np.linalg.norm(p_quat)), 1.0e-12)
        r_pel = sd.xmat[self.pelvis_bid].reshape(3, 3).copy()

        self._vel_loc_buf.fill(0.0)
        self._acc_loc_buf.fill(0.0)
        mujoco.mj_objectVelocity(self.model, sd, mujoco.mjtObj.mjOBJ_XBODY, self.pelvis_bid, self._vel_loc_buf, 1)
        mujoco.mj_objectAcceleration(self.model, sd, mujoco.mjtObj.mjOBJ_XBODY, self.pelvis_bid, self._acc_loc_buf, 1)

        w_loc = self._vel_loc_buf[0:3].copy()
        v_loc = self._vel_loc_buf[3:6].copy()
        v_world = r_pel @ v_loc
        w_world = r_pel @ w_loc

        alpha_loc = self._acc_loc_buf[0:3].copy()
        a_prop_loc = self._acc_loc_buf[3:6].copy()  # R_p^T @ (a_world - g_world)
        a_kin_world = (r_pel @ a_prop_loc) + self.g_world
        a_kin_loc = r_pel.T @ a_kin_world
        alpha_world = r_pel @ alpha_loc

        p_quat_inv = _quat_conj_wxyz(p_quat)
        l_hip_pos_p = r_pel.T @ (sd.xpos[self.l_thigh_bid] - p_pos)
        r_hip_pos_p = r_pel.T @ (sd.xpos[self.r_thigh_bid] - p_pos)

        lt_qw = sd.xquat[self.l_thigh_bid].copy()
        lt_qw /= max(float(np.linalg.norm(lt_qw)), 1.0e-12)
        rt_qw = sd.xquat[self.r_thigh_bid].copy()
        rt_qw /= max(float(np.linalg.norm(rt_qw)), 1.0e-12)

        lt_qp = _quat_mul_wxyz(p_quat_inv, lt_qw)
        lt_qp /= max(float(np.linalg.norm(lt_qp)), 1.0e-12)
        rt_qp = _quat_mul_wxyz(p_quat_inv, rt_qw)
        rt_qp /= max(float(np.linalg.norm(rt_qp)), 1.0e-12)

        lt_rm_p = r_pel.T @ sd.xmat[self.l_thigh_bid].reshape(3, 3)
        rt_rm_p = r_pel.T @ sd.xmat[self.r_thigh_bid].reshape(3, 3)

        lh_q = sd.qpos[self.l_hip_qadrs].copy()
        rh_q = sd.qpos[self.r_hip_qadrs].copy()
        lh_qd = sd.qvel[self.l_hip_dadrs].copy()
        rh_qd = sd.qvel[self.r_hip_dadrs].copy()
        lh_qdd = sd.qacc[self.l_hip_dadrs].copy()
        rh_qdd = sd.qacc[self.r_hip_dadrs].copy()

        # Contact & fall flags from read-only env state
        crec = self.env.contact_rec
        l_fn = float(crec.last_foot_fn_n["left"]) if hasattr(crec, "last_foot_fn_n") else 0.0
        r_fn = float(crec.last_foot_fn_n["right"]) if hasattr(crec, "last_foot_fn_n") else 0.0
        # If last_foot_fn_n is not directly stored on crec, compute normal floor force on scratch data
        if not hasattr(crec, "last_foot_fn_n"):
            l_fn, r_fn = self._compute_foot_floor_normal_forces(sd)
        l_raw = bool(l_fn > 1.0)
        r_raw = bool(r_fn > 1.0)
        l_st = bool(crec.foot_in_stance["left"])
        r_st = bool(crec.foot_in_stance["right"])

        pelvis_z = float(p_pos[2])
        tilt_rad = float(self._compute_torso_tilt(self.model, sd))
        fall_now = bool((pelvis_z < self.env.fall_pelvis_z_thresh) or (tilt_rad > self.env.fall_tilt_rad_thresh))
        t_now = float(sd.time)
        t_steady_start = 134 * float(self.env.dt_ctrl)  # 2.010 s
        in_trans = bool(t_now <= t_steady_start + 0.5 * float(self.env.dt_phys))

        return {
            "time_s": t_now,
            "pelvis_pos_world_m": p_pos,
            "pelvis_com_world_m": p_com,
            "pelvis_quat_world_wxyz": p_quat,
            "pelvis_rotmat_world": r_pel,
            "pelvis_linvel_world_mps": v_world,
            "pelvis_linvel_local_mps": v_loc,
            "pelvis_linacc_world_mps2": a_kin_world,
            "pelvis_linacc_local_mps2": a_kin_loc,
            "pelvis_proper_acc_local_mps2": a_prop_loc,
            "pelvis_angvel_local_rads": w_loc,
            "pelvis_angvel_world_rads": w_world,
            "pelvis_angacc_local_rads2": alpha_loc,
            "pelvis_angacc_world_rads2": alpha_world,
            "left_hip_pos_pelvis_m": l_hip_pos_p,
            "right_hip_pos_pelvis_m": r_hip_pos_p,
            "left_thigh_quat_world_wxyz": lt_qw,
            "right_thigh_quat_world_wxyz": rt_qw,
            "left_thigh_quat_pelvis_wxyz": lt_qp,
            "right_thigh_quat_pelvis_wxyz": rt_qp,
            "left_thigh_rotmat_pelvis": lt_rm_p,
            "right_thigh_rotmat_pelvis": rt_rm_p,
            "left_hip_angles_rad": lh_q,
            "left_hip_angles_deg": np.rad2deg(lh_q),
            "right_hip_angles_rad": rh_q,
            "right_hip_angles_deg": np.rad2deg(rh_q),
            "left_hip_angvel_rads": lh_qd,
            "right_hip_angvel_rads": rh_qd,
            "left_hip_angacc_rads2": lh_qdd,
            "right_hip_angacc_rads2": rh_qdd,
            "fem_q_hip_deg": float(-math.degrees(float(rh_q[1]))),
            "fem_qdot_hip_rads": float(-rh_qd[1]),
            "fem_qddot_hip_rads2": float(-rh_qdd[1]),
            "left_foot_raw_contact": l_raw,
            "right_foot_raw_contact": r_raw,
            "left_foot_in_stance": l_st,
            "right_foot_in_stance": r_st,
            "left_foot_fn_n": l_fn,
            "right_foot_fn_n": r_fn,
            "both_feet_airborne": bool((not l_raw) and (not r_raw)),
            "in_transient_window": in_trans,
            "in_steady_valid_window": bool((not in_trans) and (not fall_now)),
            "fall_flag": fall_now,
        }

    def _compute_foot_floor_normal_forces(self, sd: mujoco.MjData) -> tuple[float, float]:
        floor_gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
        lf_gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot"))
        rf_gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot"))
        wrench = np.zeros(6, dtype=np.float64)
        l_fn = 0.0
        r_fn = 0.0
        for cid in range(int(sd.ncon)):
            con = sd.contact[cid]
            g1, g2 = int(con.geom[0]), int(con.geom[1])
            if (g1 == floor_gid and g2 == lf_gid) or (g2 == floor_gid and g1 == lf_gid):
                wrench.fill(0.0)
                mujoco.mj_contactForce(self.model, sd, cid, wrench)
                l_fn += max(0.0, float(wrench[0]))
            elif (g1 == floor_gid and g2 == rf_gid) or (g2 == floor_gid and g1 == rf_gid):
                wrench.fill(0.0)
                mujoco.mj_contactForce(self.model, sd, cid, wrench)
                r_fn += max(0.0, float(wrench[0]))
        return l_fn, r_fn

    def capture_initial_reset_state(self) -> None:
        """Record t = 0.000 s post-reset kinematics snapshot."""
        snap = self._extract_instantaneous_sample(self.env.data)
        self.init_t0_snapshot = {f"init_t0_{k}": np.asarray(v) for k, v in snap.items()}

    def observe_substep(self, model: mujoco.MjModel, live_data: mujoco.MjData, ctrl_step_idx: int) -> None:
        snap = self._extract_instantaneous_sample(live_data)
        for k, v in snap.items():
            self._rows[k].append(v)
        self._rows["ctrl_step_idx"].append(int(ctrl_step_idx))
        self._rows["episode_terminated_flag"].append(False)
        self._rows["episode_truncated_flag"].append(False)
        self._rows["zero_padded_flag"].append(False)

    def mark_episode_end(self, *, terminated: bool, truncated: bool) -> None:
        if self._rows["time_s"]:
            self._rows["episode_terminated_flag"][-1] = bool(terminated)
            self._rows["episode_truncated_flag"][-1] = bool(truncated)
            if terminated:
                # Propagate post-fall invalidity if any fall occurred at termination
                last_fall = bool(self._rows["fall_flag"][-1])
                if last_fall:
                    self._rows["in_steady_valid_window"][-1] = False

    def to_arrays(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        bool_keys = {
            "left_foot_raw_contact",
            "right_foot_raw_contact",
            "left_foot_in_stance",
            "right_foot_in_stance",
            "both_feet_airborne",
            "in_transient_window",
            "in_steady_valid_window",
            "fall_flag",
            "episode_terminated_flag",
            "episode_truncated_flag",
            "zero_padded_flag",
        }
        for k, vals in self._rows.items():
            if k == "ctrl_step_idx":
                out[k] = np.asarray(vals, dtype=np.int32)
            elif k in bool_keys:
                out[k] = np.asarray(vals, dtype=bool)
            else:
                out[k] = np.asarray(vals, dtype=np.float64)
        out.update(self.init_t0_snapshot)
        return out

    def save_compressed_npz(self, out_path: Path, episode_meta: dict[str, Any]) -> dict[str, Any]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arrs = self.to_arrays()
        payload_meta = {**G5A_SCHEMA_METADATA, "episode_meta": episode_meta}
        np.savez_compressed(out_path, schema_json=np.array(json.dumps(payload_meta, ensure_ascii=False)), **arrs)
        sha = _sha256_file(out_path)
        size_b = out_path.stat().st_size

        t = arrs["time_s"]
        mask_ss = arrs["in_steady_valid_window"]
        ap = arrs["pelvis_proper_acc_local_mps2"][mask_ss]
        om = arrs["pelvis_angvel_local_rads"][mask_ss]
        al = arrs["pelvis_angacc_local_rads2"][mask_ss]
        rh_deg = arrs["right_hip_angles_deg"][mask_ss]
        fq_deg = arrs["fem_q_hip_deg"][mask_ss]

        return {
            "filename": out_path.name,
            "relative_storage_path": str(out_path.relative_to(MAIN_REPO_ROOT)),
            "sha256": sha,
            "size_bytes": int(size_b),
            "n_samples_1ms": int(t.size),
            "n_steady_valid_samples_1ms": int(np.sum(mask_ss)),
            "time_start_s": float(t[0]) if t.size else math.nan,
            "time_end_s": float(t[-1]) if t.size else math.nan,
            "steady_window_start_s": float(t[mask_ss][0]) if np.any(mask_ss) else math.nan,
            "steady_window_end_s": float(t[mask_ss][-1]) if np.any(mask_ss) else math.nan,
            "steady_pelvis_proper_acc_rms_mps2": float(np.sqrt(np.mean(np.sum(ap**2, axis=1)))),
            "steady_pelvis_proper_acc_peak_mps2": float(np.max(np.linalg.norm(ap, axis=1))),
            "steady_pelvis_angvel_rms_rads": float(np.sqrt(np.mean(np.sum(om**2, axis=1)))),
            "steady_pelvis_angvel_peak_rads": float(np.max(np.linalg.norm(om, axis=1))),
            "steady_pelvis_angacc_rms_rads2": float(np.sqrt(np.mean(np.sum(al**2, axis=1)))),
            "steady_pelvis_angacc_peak_rads2": float(np.max(np.linalg.norm(al, axis=1))),
            "steady_fem_q_hip_min_deg": float(np.min(fq_deg)),
            "steady_fem_q_hip_max_deg": float(np.max(fq_deg)),
            "steady_unaccepted_right_hip_x_p2p_deg": float(np.max(rh_deg[:, 0]) - np.min(rh_deg[:, 0])),
            "steady_unaccepted_right_hip_z_p2p_deg": float(np.max(rh_deg[:, 2]) - np.min(rh_deg[:, 2])),
            "steady_both_feet_airborne_fraction": float(np.mean(arrs["both_feet_airborne"][mask_ss])),
            **episode_meta,
        }

    def export_csv_slice(self, out_csv: Path, t_start_s: float = 2.010, t_end_s: float = 3.010) -> None:
        arrs = self.to_arrays()
        t = arrs["time_s"]
        mask = (t >= t_start_s - 1.0e-7) & (t <= t_end_s + 1.0e-7)
        cols: dict[str, Any] = {
            "time_s": np.round(t[mask], 6),
            "ctrl_step_idx": arrs["ctrl_step_idx"][mask],
            "in_transient_window": arrs["in_transient_window"][mask],
            "in_steady_valid_window": arrs["in_steady_valid_window"][mask],
            "left_foot_in_stance": arrs["left_foot_in_stance"][mask],
            "right_foot_in_stance": arrs["right_foot_in_stance"][mask],
            "both_feet_airborne": arrs["both_feet_airborne"][mask],
            "fall_flag": arrs["fall_flag"][mask],
            "fem_q_hip_deg": np.round(arrs["fem_q_hip_deg"][mask], 6),
            "fem_qdot_hip_rads": np.round(arrs["fem_qdot_hip_rads"][mask], 6),
            "fem_qddot_hip_rads2": np.round(arrs["fem_qddot_hip_rads2"][mask], 6),
        }
        vec_fields = [
            ("pelvis_pos_world_m", ("x", "y", "z")),
            ("pelvis_quat_world_wxyz", ("w", "x", "y", "z")),
            ("pelvis_linvel_world_mps", ("x", "y", "z")),
            ("pelvis_linacc_world_mps2", ("x", "y", "z")),
            ("pelvis_proper_acc_local_mps2", ("x", "y", "z")),
            ("pelvis_angvel_local_rads", ("x", "y", "z")),
            ("pelvis_angacc_local_rads2", ("x", "y", "z")),
            ("right_thigh_quat_pelvis_wxyz", ("w", "x", "y", "z")),
            ("left_thigh_quat_pelvis_wxyz", ("w", "x", "y", "z")),
            ("right_hip_angles_deg", ("x", "y", "z")),
            ("left_hip_angles_deg", ("x", "y", "z")),
        ]
        for fname, axes in vec_fields:
            mat = arrs[fname][mask]
            for idx, ax in enumerate(axes):
                cols[f"{fname}_{ax}"] = np.round(mat[:, idx], 6)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cols).to_csv(out_csv, index=False)


def _assign_g5_trial_role(train_seed: int, condition_id: str, steady_reached: bool) -> tuple[str, bool, str]:
    if not steady_reached:
        return (
            "excluded_unestablished",
            False,
            "Did not reach P1 steady evaluation window (t > 2.010 s); retained in ledger without post-hoc deletion.",
        )
    if condition_id == "M1":
        if train_seed in (0, 1, 2, 3):
            return (
                "primary_M1",
                True,
                "Primary G5-B analysis trajectory (M1 fixed-load established locomotion, train_seed 0..3, eval_seed=100; running_or_hopping mode).",
            )
        return (
            "reserved_holdout_for_G6",
            False,
            "Reserved unused holdout candidate for Phase G6 reduced-order model validation (train_seed=4 M1, untouched in G5-B).",
        )
    if condition_id == "M4":
        if train_seed in (0, 1, 2, 3):
            return (
                "comparison_M4",
                True,
                "Trajectory-difference comparison candidate (M4 chest+glute movable secondary mass, train_seed 0..3, eval_seed=100).",
            )
        return (
            "reserved_holdout_for_G6",
            False,
            "Reserved unused holdout candidate for Phase G6 reduced-order model validation (train_seed=4 M4, untouched in G5-B).",
        )
    return (
        "out_of_g5_scope_condition",
        False,
        f"Condition {condition_id} audited at eval_seed=100 for completeness; outside G5 M1-primary / M4-comparison scope.",
    )


def run_g5a_audit_and_extraction(
    p05_worktree: Path = DEFAULT_P05_RO_WORKTREE,
    checkpoint_results_root: Path = MAIN_REPO_ROOT / "gait" / "v01" / "results",
    eval_seed: int = 100,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not p05_worktree.exists():
        raise FileNotFoundError(f"Read-only P0.5 worktree not found: {p05_worktree}")

    p05_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=p05_worktree, text=True).strip()
    p05_status = subprocess.check_output(["git", "status", "--porcelain"], cwd=p05_worktree, text=True).strip()
    if p05_sha != "65c8c2ad4f1cd5702805a7ec669cfe58f2df7fd8":
        raise RuntimeError(f"HOLD: Expected P0.5 GO SHA 65c8c2ad4f1cd5702805a7ec669cfe58f2df7fd8, got {p05_sha}")
    if p05_status != "":
        raise RuntimeError(f"HOLD: Read-only P0.5 worktree has dirty status:\n{p05_status}")

    gait_v01_ro = p05_worktree / "gait" / "v01"
    if str(gait_v01_ro) not in sys.path:
        sys.path.insert(0, str(gait_v01_ro))

    from gait_env import MAX_EPISODE_CTRL_STEPS, SingleGaitEnv
    from generate_models import load_config as load_gait_config
    from observables import compute_torso_tilt_rad
    from p1_evaluate import CONDITION_IDS, EpisodeBiomechanicsTracker
    from ppo_train import load_atomic_checkpoint, resolve_eval_body_context

    G5_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    G5_TRAJ_NPZ_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Audit existing saved P1 files in read-only P0.5 worktree
    p1_eval_ro = gait_v01_ro / "results" / "p1_eval"
    natupy_manifest_path = p1_eval_ro / "natupy_schema_and_manifest.json"
    natupy_sample_csv_path = p1_eval_ro / "natupy_sample_1ms_M4_steady_1s.csv"
    p1_all_ep_path = p1_eval_ro / "p1_all_episodes_300.csv"

    natupy_manifest = json.loads(natupy_manifest_path.read_text(encoding="utf-8"))
    natupy_fields = list(natupy_manifest["schema"]["fields"].keys())
    openloop_sample_df = pd.read_csv(p1_eval_ro / "openloop_pelvis_1ms_seed0.csv", nrows=5)
    p1_all_df = pd.read_csv(p1_all_ep_path)

    existing_audit = {
        "p05_worktree_path": str(p05_worktree),
        "p05_head_sha": p05_sha,
        "p05_worktree_clean": (p05_status == ""),
        "natupy_manifest_sha256": _sha256_file(natupy_manifest_path),
        "natupy_recorded_fields": natupy_fields,
        "natupy_has_pelvis_kinematics": any("pelvis" in k for k in natupy_fields),
        "natupy_has_hip_kinematics": any("hip" in k or "thigh" in k for k in natupy_fields),
        "openloop_pelvis_csv_columns": list(openloop_sample_df.columns),
        "openloop_pelvis_duration_s": 2.010,
        "openloop_has_pelvis_orientation_or_acc": False,
        "openloop_has_hip_angles": False,
        "openloop_is_closed_loop_full_episode": False,
        "audit_conclusion": (
            "Existing NatuPy archives contain only thorax (torso) and bilateral upper-arm kinematics; "
            "existing open-loop CSVs contain only 2.010 s open-loop pelvis world XYZ positions without "
            "orientation, velocity/acceleration, or hip angles. Read-only 1 ms closed-loop extraction "
            "from SingleGaitEnv.step(substep_observer=...) is required and executed below."
        ),
        "p1_300_episodes_overview": {
            "total_episodes": int(len(p1_all_df)),
            "strict_non_hopping_gait_4criteria_pass_count": int(p1_all_df["is_gait_candidate"].sum()),
            "M1_established_steady_count_of_50": int(
                p1_all_df[p1_all_df["condition_id"] == "M1"]["steady_window_reached"].sum()
            ),
            "M4_established_steady_count_of_50": int(
                p1_all_df[p1_all_df["condition_id"] == "M4"]["steady_window_reached"].sum()
            ),
            "fallen_episodes_across_all_300": p1_all_df[p1_all_df["termination_reason"] != "time_limit"][
                ["train_seed", "condition_id", "eval_seed", "survival_time_s", "termination_reason", "steady_window_reached"]
            ].to_dict(orient="records"),
        },
    }

    cfg = load_gait_config()
    device = torch.device("cpu")

    ledger_rows: list[dict[str, Any]] = []
    repro_rows: list[dict[str, Any]] = []
    traj_manifest_entries: list[dict[str, Any]] = []
    checkpoint_audit_records: list[dict[str, Any]] = []

    p1_e100 = p1_all_df[p1_all_df["eval_seed"] == int(eval_seed)].set_index(["train_seed", "condition_id"])

    for s_train in (0, 1, 2, 3, 4):
        ckpt_path = checkpoint_results_root / f"p1_M1_seed{s_train}" / "selected_checkpoint.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"HOLD: Missing representative checkpoint {ckpt_path}")
        ckpt_sha = _sha256_file(ckpt_path)
        policy, obs_rms, ckpt_meta = load_atomic_checkpoint(ckpt_path, device, allow_smoke=False)
        body_ctx = resolve_eval_body_context(
            ckpt_meta,
            requested_body_spec=None,
            requested_body_variant_id="baseline",
            allow_body_transfer=False,
            cfg=cfg,
        )
        checkpoint_audit_records.append(
            {
                "train_seed": int(s_train),
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": ckpt_sha,
                "selected_update_idx": int(ckpt_meta["update_idx"]),
                "train_condition": str(body_ctx["train_condition"]),
                "eval_body_variant_id": str(body_ctx["eval_body_variant_id"]),
                "body_eval_mode": str(body_ctx["body_eval_mode"]),
            }
        )

        # Open-loop reference CSV for M1 steady window [2.011, 4.020] s cross-check
        ol_df = pd.read_csv(p1_eval_ro / f"openloop_pelvis_1ms_seed{s_train}.csv")

        for cond_id in CONDITION_IDS:
            ref_row = p1_e100.loc[(s_train, cond_id)]
            extract_1ms = cond_id in ("M1", "M4")

            # Run with Recording ON (for M1/M4: PelvisHip1msRecorder + EpisodeBiomechanicsTracker;
            # for M0/M2/M3/M5: EpisodeBiomechanicsTracker verification)
            env_on = SingleGaitEnv(condition_id=cond_id, cfg=cfg, body_spec=None, body_variant_id="baseline")
            bio_tracker = EpisodeBiomechanicsTracker(env_on, record_natupy=(s_train == 0 and cond_id == "M4"))
            pel_rec = PelvisHip1msRecorder(env_on, compute_torso_tilt_rad) if extract_1ms else None

            obs_on = env_on.reset(rng=np.random.default_rng(int(eval_seed)))
            if pel_rec is not None:
                pel_rec.capture_initial_reset_state()

            ctrls_on: list[np.ndarray] = []
            qpos_trace_on: list[np.ndarray] = []
            qvel_trace_on: list[np.ndarray] = []
            ep_m_on = None

            def _combined_observer(m: mujoco.MjModel, d: mujoco.MjData, c_idx: int) -> None:
                bio_tracker.observe_substep(m, d, c_idx)
                if pel_rec is not None:
                    pel_rec.observe_substep(m, d, c_idx)

            for _ in range(MAX_EPISODE_CTRL_STEPS):
                act = policy.act_deterministic(obs_rms.normalize(obs_on), device)
                obs_on, _, term_on, trunc_on, info_on = env_on.step(act, substep_observer=_combined_observer)
                ctrls_on.append(env_on.data.ctrl.copy())
                qpos_trace_on.append(env_on.data.qpos.copy())
                qvel_trace_on.append(env_on.data.qvel.copy())
                if term_on or trunc_on:
                    if pel_rec is not None:
                        pel_rec.mark_episode_end(terminated=term_on, truncated=trunc_on)
                    ep_m_on = info_on["episode_metrics"]
                    break
            assert ep_m_on is not None
            bio_sum = bio_tracker.summarize()

            # For every extracted condition (M1 and M4 across all 5 seeds = 10 trajectories),
            # run Recording OFF (substep_observer=None) and verify bit-exact 0.0 difference!
            max_ctrl_diff_on_off = 0.0
            max_qpos_diff_on_off = 0.0
            max_qvel_diff_on_off = 0.0
            surv_diff_on_off = 0.0
            openloop_m1_pos_max_diff_m = math.nan
            natupy_m4_csv_max_diff = math.nan

            if extract_1ms:
                env_off = SingleGaitEnv(condition_id=cond_id, cfg=cfg, body_spec=None, body_variant_id="baseline")
                obs_off = env_off.reset(rng=np.random.default_rng(int(eval_seed)))
                ctrls_off: list[np.ndarray] = []
                qpos_trace_off: list[np.ndarray] = []
                qvel_trace_off: list[np.ndarray] = []
                ep_m_off = None
                for _ in range(MAX_EPISODE_CTRL_STEPS):
                    act_off = policy.act_deterministic(obs_rms.normalize(obs_off), device)
                    obs_off, _, term_off, trunc_off, info_off = env_off.step(act_off, substep_observer=None)
                    ctrls_off.append(env_off.data.ctrl.copy())
                    qpos_trace_off.append(env_off.data.qpos.copy())
                    qvel_trace_off.append(env_off.data.qvel.copy())
                    if term_off or trunc_off:
                        ep_m_off = info_off["episode_metrics"]
                        break
                assert ep_m_off is not None

                max_ctrl_diff_on_off = float(np.max(np.abs(np.asarray(ctrls_on) - np.asarray(ctrls_off))))
                max_qpos_diff_on_off = float(np.max(np.abs(np.asarray(qpos_trace_on) - np.asarray(qpos_trace_off))))
                max_qvel_diff_on_off = float(np.max(np.abs(np.asarray(qvel_trace_on) - np.asarray(qvel_trace_off))))
                surv_diff_on_off = abs(float(ep_m_on.survival_time_s) - float(ep_m_off.survival_time_s))

                if max(max_ctrl_diff_on_off, max_qpos_diff_on_off, max_qvel_diff_on_off, surv_diff_on_off) > 0.0:
                    raise RuntimeError(
                        f"HOLD: Recording ON vs OFF mismatch on seed={s_train} {cond_id}: "
                        f"ctrl={max_ctrl_diff_on_off}, qpos={max_qpos_diff_on_off}, qvel={max_qvel_diff_on_off}"
                    )

                assert pel_rec is not None
                arrs = pel_rec.to_arrays()

                # Cross-check M1 closed-loop pelvis world XYZ over [2.011, 4.020] s against openloop_pelvis_1ms_seed{s}.csv
                # Note: open-loop replay calls mj_resetData at t=2.010s (zeroing qacc_warmstart across M0..M5),
                # which introduces ~0..5 um iterative solver warmstart drift over 2,010 steps relative to continuous closed-loop.
                if cond_id == "M1":
                    p_cl_slice = arrs["pelvis_pos_world_m"][2010:4020]
                    p_ol_slice = ol_df[["p_M1_x_m", "p_M1_y_m", "p_M1_z_m"]].to_numpy(dtype=np.float64)
                    openloop_m1_pos_max_diff_m = float(np.max(np.abs(p_cl_slice - p_ol_slice)))
                    if openloop_m1_pos_max_diff_m > 5.0e-5:
                        raise RuntimeError(
                            f"HOLD: Closed-loop M1 pelvis xpos drift vs openloop_pelvis_1ms_seed{s_train}.csv "
                            f"exceeded warmstart tolerance: {openloop_m1_pos_max_diff_m:.3e} m"
                        )
                    # Also verify step_1ms=1 (first step at t=2.011s) matches to <= 1.0e-6 m (6-decimal CSV rounding)
                    first_step_diff_m = float(np.max(np.abs(p_cl_slice[0] - p_ol_slice[0])))
                    if first_step_diff_m > 1.0e-6:
                        raise RuntimeError(
                            f"HOLD: Open-loop onset t=2.011s pelvis xpos mismatch on seed={s_train}: {first_step_diff_m:.3e} m"
                        )

                # Cross-check against saved 1ms NatuPy NPZ archives (if present in checkpoint_results_root/p1_eval/natupy_1ms)
                saved_nat_npz = (
                    checkpoint_results_root / "p1_eval" / "natupy_1ms" / f"natupy_1ms_seed{s_train}_{cond_id}_eval{eval_seed}.npz"
                )
                if saved_nat_npz.exists():
                    with np.load(saved_nat_npz, allow_pickle=False) as zn:
                        if int(zn["time_s"].shape[0]) != int(arrs["time_s"].shape[0]):
                            raise RuntimeError(f"HOLD: Sample count mismatch vs {saved_nat_npz.name}")
                        t_diff_npz = float(np.max(np.abs(zn["time_s"] - arrs["time_s"])))
                        if t_diff_npz > 0.0:
                            raise RuntimeError(f"HOLD: Timestamp mismatch vs {saved_nat_npz.name}: {t_diff_npz}")

                # Cross-check seed=0 M4 against saved natupy_sample_1ms_M4_steady_1s.csv
                if s_train == 0 and cond_id == "M4" and bio_tracker.natupy is not None:
                    df_new_nat = bio_tracker.natupy.to_dataframe_slice(2.010, 3.010)
                    df_ref_nat = pd.read_csv(natupy_sample_csv_path)
                    num_cols = [c for c in df_new_nat.columns if c not in ("time_s", "ctrl_step_idx")]
                    natupy_m4_csv_max_diff = float(
                        np.max(np.abs(df_new_nat[num_cols].to_numpy() - df_ref_nat[num_cols].to_numpy()))
                    )
                    if natupy_m4_csv_max_diff > 1.0e-6:
                        raise RuntimeError(
                            f"HOLD: NatuPy sample CSV mismatch on seed=0 M4: {natupy_m4_csv_max_diff:.3e}"
                        )

            # Cross-check scalar episode metrics against saved p1_all_episodes_300.csv
            diff_surv_saved = abs(float(ep_m_on.survival_time_s) - float(ref_row["survival_time_s"]))
            diff_vx_saved = abs(float(ep_m_on.mean_vx_steady_mps) - float(ref_row["mean_vx_steady_mps"]))
            diff_slip_saved = abs(float(ep_m_on.total_foot_slip_m) - float(ref_row["total_foot_slip_m"]))
            diff_td_saved = abs(
                int(ep_m_on.left_touchdowns + ep_m_on.right_touchdowns)
                - int(ref_row["left_touchdowns"] + ref_row["right_touchdowns"])
            )
            ref_g_rms = float(ref_row["glute_disp_rms_mm"])
            cur_g_rms = float(bio_sum["glute_disp_rms_mm"])
            diff_glute_rms_saved = (
                0.0
                if (math.isnan(ref_g_rms) and math.isnan(cur_g_rms))
                else abs(cur_g_rms - ref_g_rms)
            )

            if max(diff_surv_saved, diff_vx_saved, diff_slip_saved, diff_glute_rms_saved) > 1.0e-9 or diff_td_saved != 0:
                raise RuntimeError(
                    f"HOLD: Saved P1 metric mismatch on seed={s_train} {cond_id}: "
                    f"dvx={diff_vx_saved:.3e}, dslip={diff_slip_saved:.3e}, dglute={diff_glute_rms_saved:.3e}, dtd={diff_td_saved}"
                )

            role, used_in_g5b, role_reason = _assign_g5_trial_role(
                int(s_train), cond_id, bool(ep_m_on.steady_window_reached)
            )

            ledger_rows.append(
                {
                    "train_seed": int(s_train),
                    "selected_update_idx": int(ckpt_meta["update_idx"]),
                    "condition_id": cond_id,
                    "eval_seed": int(eval_seed),
                    "body_variant_id": "baseline",
                    "g5_role": role,
                    "included_in_g5b_fem": bool(used_in_g5b),
                    "extracted_1ms_archive": bool(extract_1ms),
                    "survival_time_s": float(ep_m_on.survival_time_s),
                    "termination_reason": str(ep_m_on.termination_reason),
                    "steady_window_reached": bool(ep_m_on.steady_window_reached),
                    "common_valid_window_s": "2.011..10.005" if ep_m_on.steady_window_reached else "none",
                    "transient_window_s": "0.001..2.010",
                    "post_fall_samples_1ms": 0,
                    "zero_padded_samples_1ms": 0,
                    "mean_vx_steady_mps": float(ep_m_on.mean_vx_steady_mps),
                    "left_touchdowns": int(ep_m_on.left_touchdowns),
                    "right_touchdowns": int(ep_m_on.right_touchdowns),
                    "flight_30ms_detected": bool(ep_m_on.flight_30ms_detected),
                    "strict_non_hopping_gait_4criteria": bool(ep_m_on.is_gait_candidate),
                    "p1_locomotion_mode": str(ep_m_on.locomotion_mode),
                    "p1_glute_pointmass_disp_rms_mm": cur_g_rms,
                    "inclusion_or_exclusion_reason": role_reason,
                }
            )

            if extract_1ms and pel_rec is not None:
                npz_path = G5_TRAJ_NPZ_DIR / f"g5_p1_pelvis_hip_1ms_seed{s_train}_{cond_id}_eval{eval_seed}.npz"
                ep_meta = {
                    "p05_head_sha": p05_sha,
                    "checkpoint_sha256": ckpt_sha,
                    "eval_xml_sha256": env_on.xml_sha256,
                    "train_seed": int(s_train),
                    "selected_update_idx": int(ckpt_meta["update_idx"]),
                    "condition_id": cond_id,
                    "eval_seed": int(eval_seed),
                    "body_variant_id": "baseline",
                    "g5_role": role,
                    "included_in_g5b_fem": bool(used_in_g5b),
                    "survival_time_s": float(ep_m_on.survival_time_s),
                    "termination_reason": str(ep_m_on.termination_reason),
                    "steady_window_reached": bool(ep_m_on.steady_window_reached),
                    "strict_non_hopping_gait_4criteria": bool(ep_m_on.is_gait_candidate),
                    "p1_locomotion_mode": str(ep_m_on.locomotion_mode),
                    "mean_vx_steady_mps": float(ep_m_on.mean_vx_steady_mps),
                }
                m_entry = pel_rec.save_compressed_npz(npz_path, ep_meta)
                traj_manifest_entries.append(m_entry)

                # Save human-readable 1 ms sample CSV slices for seed=0 M1 and M4 (2.010..3.010 s)
                if s_train == 0:
                    pel_rec.export_csv_slice(
                        G5_RESULTS_DIR / f"g5a_sample_1ms_seed0_{cond_id}_steady_1s.csv",
                        t_start_s=2.010,
                        t_end_s=3.010,
                    )

                repro_rows.append(
                    {
                        "train_seed": int(s_train),
                        "condition_id": cond_id,
                        "eval_seed": int(eval_seed),
                        "g5_role": role,
                        "eval_xml_sha256": env_on.xml_sha256,
                        "checkpoint_sha256": ckpt_sha,
                        "on_vs_off_max_ctrl_abs_diff": max_ctrl_diff_on_off,
                        "on_vs_off_max_qpos_abs_diff": max_qpos_diff_on_off,
                        "on_vs_off_max_qvel_abs_diff": max_qvel_diff_on_off,
                        "on_vs_off_survival_time_abs_diff_s": surv_diff_on_off,
                        "vs_saved_p1_survival_time_abs_diff_s": diff_surv_saved,
                        "vs_saved_p1_mean_vx_steady_abs_diff_mps": diff_vx_saved,
                        "vs_saved_p1_foot_slip_abs_diff_m": diff_slip_saved,
                        "vs_saved_p1_touchdown_count_diff": int(diff_td_saved),
                        "vs_saved_p1_glute_disp_rms_abs_diff_mm": diff_glute_rms_saved,
                        "vs_saved_openloop_m1_pelvis_xpos_max_diff_m": openloop_m1_pos_max_diff_m,
                        "vs_saved_natupy_m4_1ms_csv_max_diff": natupy_m4_csv_max_diff,
                        "trajectory_npz_filename": npz_path.name,
                        "trajectory_npz_sha256": m_entry["sha256"],
                        "reproducibility_verdict": "PASS",
                    }
                )

    # Re-verify read-only P0.5 worktree remained untouched
    p05_status_after = subprocess.check_output(["git", "status", "--porcelain"], cwd=p05_worktree, text=True).strip()
    if p05_status_after != "":
        raise RuntimeError(f"HOLD: P0.5 worktree mutated during G5-A!\n{p05_status_after}")

    ledger_df = pd.DataFrame(ledger_rows)
    repro_df = pd.DataFrame(repro_rows)
    traj_summary_df = pd.DataFrame(traj_manifest_entries)

    ledger_df.to_csv(G5_RESULTS_DIR / "g5a_trial_ledger.csv", index=False)
    repro_df.to_csv(G5_RESULTS_DIR / "g5a_reproducibility_audit.csv", index=False)
    traj_summary_df.to_csv(G5_RESULTS_DIR / "g5a_extracted_trajectories_summary.csv", index=False)

    env_info = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_model": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy_version": np.__version__,
        "mujoco_version": mujoco.__version__,
        "torch_version": torch.__version__,
        "pandas_version": pd.__version__,
    }

    manifest = {
        "phase": "G5-A",
        "verdict": "GO",
        "elapsed_wall_s": round(time.perf_counter() - t0, 3),
        "environment": env_info,
        "source_p05_worktree": {
            "path": str(p05_worktree),
            "head_sha": p05_sha,
            "clean_before_and_after": True,
            "body_variant_id": "baseline",
            "eval_seed": int(eval_seed),
            "new_rl_training_performed": False,
        },
        "existing_p1_artifacts_audit": existing_audit,
        "checkpoints_audited": checkpoint_audit_records,
        "schema": G5A_SCHEMA_METADATA,
        "trial_counts": {
            "audited_eval100_trials_total": int(len(ledger_df)),
            "extracted_1ms_trajectories_total": int(len(traj_manifest_entries)),
            "g5b_primary_M1_count": int((ledger_df["g5_role"] == "primary_M1").sum()),
            "g5b_comparison_M4_count": int((ledger_df["g5_role"] == "comparison_M4").sum()),
            "reserved_holdout_G6_count": int((ledger_df["g5_role"] == "reserved_holdout_for_G6").sum()),
            "out_of_scope_other_M_conditions_count": int((ledger_df["g5_role"] == "out_of_g5_scope_condition").sum()),
            "unestablished_at_eval100_count": int((ledger_df["g5_role"] == "excluded_unestablished").sum()),
        },
        "large_binary_regeneration": {
            "storage_directory": str(G5_TRAJ_NPZ_DIR.relative_to(MAIN_REPO_ROOT)),
            "gitignored_pattern": "glute_study/v01/**/*.npz (via glute_study/v01/.gitignore)",
            "regeneration_command": (
                "PYTHONPATH=. python3 -m glute_study.v01.experiments.run_g5a_p1_trajectory_audit "
                "--p05-worktree /home/antigravity/miosync-masa/Frog_problem_opi_p05_ro"
            ),
        },
        "extracted_1ms_archives": traj_manifest_entries,
    }
    (G5_RESULTS_DIR / "g5a_input_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[G5-A] GO in {manifest['elapsed_wall_s']:.2f}s | "
        f"audited={len(ledger_df)} trials | extracted={len(traj_manifest_entries)} 1ms archives | "
        f"ON/OFF max diff = {repro_df[['on_vs_off_max_ctrl_abs_diff', 'on_vs_off_max_qpos_abs_diff', 'on_vs_off_max_qvel_abs_diff']].to_numpy().max():.1e}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GluteStudy v0.1 Phase G5-A input audit & 1ms extraction.")
    parser.add_argument("--p05-worktree", type=Path, default=DEFAULT_P05_RO_WORKTREE)
    parser.add_argument("--checkpoint-root", type=Path, default=MAIN_REPO_ROOT / "gait" / "v01" / "results")
    parser.add_argument("--eval-seed", type=int, default=100)
    args = parser.parse_args()
    run_g5a_audit_and_extraction(
        p05_worktree=args.p05_worktree,
        checkpoint_results_root=args.checkpoint_root,
        eval_seed=args.eval_seed,
    )


if __name__ == "__main__":
    main()
