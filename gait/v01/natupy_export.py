"""NatuPy Coupling Exporter (1 ms physics-step resolution, explicit coordinate frames & SI units).

Records thorax (torso) 3D position, orientation, linear velocity/acceleration, angular velocity/acceleration,
and left/right upper-arm poses during deterministic evaluation without mutating the live simulation MjData.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pandas as pd


def quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit quaternion) of (w, x, y, z)."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 for (w, x, y, z) quaternions."""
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


NATUPY_SCHEMA_METADATA: dict[str, Any] = {
    "schema_id": "gait-v01-B0-natupy-coupling-v1",
    "sampling_period_s": 0.001,
    "sampling_frequency_hz": 1000.0,
    "coordinate_frames": {
        "world": {
            "origin": "Floor surface origin (z = 0.0 m)",
            "axes": {"+x": "initial anterior/forward", "+y": "initial left", "+z": "vertical upward (opposite gravity)"},
            "gravity_mps2": [0.0, 0.0, -9.81],
        },
        "torso_local": {
            "origin": "MuJoCo 'torso' body frame origin data.xpos[torso] (= qpos[0:3]). Left/right chest attachment origins sit at (+0.13, +0.105, 0.0) m and (+0.13, -0.105, 0.0) m in this frame.",
            "axes": {"+x": "thorax anterior", "+y": "thorax left", "+z": "thorax cranial/superior"},
            "rotation_convention": "Unit quaternion q = (w, x, y, z) represents body-to-reference active rotation: v_world = R(torso_quat_world_wxyz) @ v_torso_local.",
        },
        "upper_arm_local": {
            "origin": "Shoulder joint center data.xpos[{side}_upper_arm], fixed at (0.0, +0.17, +0.06) m (left) and (0.0, -0.17, +0.06) m (right) in torso_local.",
            "rest_pose_note": "In B0 (Humanoid-v5), at q=0 the upper-arm capsule shaft (shoulder -> elbow) points along (+1, +1, -1)/sqrt(3) for left_upper_arm and (+1, -1, -1)/sqrt(3) for right_upper_arm (45 deg frontal abduction, 45 deg sagittal flexion). Both the body frame quaternion and the anatomical shoulder-to-elbow unit vector in torso_local are exported.",
            "relative_quaternion_convention": "{side}_uarm_quat_torso_wxyz = conj(torso_quat_world_wxyz) * {side}_uarm_quat_world_wxyz, mapping upper-arm local vectors into torso_local: v_torso = R(uarm_quat_torso) @ v_uarm_local.",
        },
    },
    "fields": {
        "time_s": {"shape": ["N"], "unit": "s", "frame": "scalar", "description": "Simulation timestamp at each 1 ms physics substep"},
        "ctrl_step_idx": {"shape": ["N"], "unit": "index", "frame": "scalar", "description": "0-indexed 15 ms control step index"},
        "torso_pos_world_m": {"shape": ["N", 3], "unit": "m", "frame": "world", "description": "Thorax (torso) frame origin position x(t)"},
        "torso_com_world_m": {"shape": ["N", 3], "unit": "m", "frame": "world", "description": "Thorax (torso) body center-of-mass position data.xipos[torso]"},
        "torso_quat_world_wxyz": {"shape": ["N", 4], "unit": "1 (unitless quaternion w,x,y,z)", "frame": "torso_local -> world", "description": "Thorax orientation quaternion"},
        "torso_linvel_world_mps": {"shape": ["N", 3], "unit": "m/s", "frame": "world", "description": "Thorax origin linear velocity dx/dt"},
        "torso_linacc_world_mps2": {"shape": ["N", 3], "unit": "m/s^2", "frame": "world", "description": "Thorax origin kinematic linear acceleration d^2x/dt^2 (= qacc[0:3])"},
        "torso_linacc_local_mps2": {"shape": ["N", 3], "unit": "m/s^2", "frame": "torso_local", "description": "Thorax origin kinematic linear acceleration expressed in torso_local: R_torso^T @ a_world"},
        "torso_proper_acc_local_mps2": {"shape": ["N", 3], "unit": "m/s^2", "frame": "torso_local", "description": "Thorax origin proper (specific/IMU) acceleration R_torso^T @ (a_world - g_world); equals (0, 0, +9.81) m/s^2 at static upright rest"},
        "torso_angvel_local_rads": {"shape": ["N", 3], "unit": "rad/s", "frame": "torso_local", "description": "Thorax angular velocity omega_local (= qvel[3:6])"},
        "torso_angvel_world_rads": {"shape": ["N", 3], "unit": "rad/s", "frame": "world", "description": "Thorax angular velocity omega_world = R_torso @ omega_local"},
        "torso_angacc_local_rads2": {"shape": ["N", 3], "unit": "rad/s^2", "frame": "torso_local", "description": "Thorax angular acceleration alpha_local = d(omega_local)/dt (= qacc[3:6])"},
        "torso_angacc_world_rads2": {"shape": ["N", 3], "unit": "rad/s^2", "frame": "world", "description": "Thorax angular acceleration alpha_world = d(omega_world)/dt = R_torso @ alpha_local"},
        "left_uarm_pos_torso_m": {"shape": ["N", 3], "unit": "m", "frame": "torso_local", "description": "Left shoulder (left_upper_arm origin) position in torso_local"},
        "right_uarm_pos_torso_m": {"shape": ["N", 3], "unit": "m", "frame": "torso_local", "description": "Right shoulder (right_upper_arm origin) position in torso_local"},
        "left_uarm_quat_world_wxyz": {"shape": ["N", 4], "unit": "1 (unitless quaternion w,x,y,z)", "frame": "left_upper_arm -> world", "description": "Left upper-arm orientation in world frame"},
        "right_uarm_quat_world_wxyz": {"shape": ["N", 4], "unit": "1 (unitless quaternion w,x,y,z)", "frame": "right_upper_arm -> world", "description": "Right upper-arm orientation in world frame"},
        "left_uarm_quat_torso_wxyz": {"shape": ["N", 4], "unit": "1 (unitless quaternion w,x,y,z)", "frame": "left_upper_arm -> torso_local", "description": "Left upper-arm orientation relative to torso_local"},
        "right_uarm_quat_torso_wxyz": {"shape": ["N", 4], "unit": "1 (unitless quaternion w,x,y,z)", "frame": "right_upper_arm -> torso_local", "description": "Right upper-arm orientation relative to torso_local"},
        "left_uarm_shaft_torso_unit": {"shape": ["N", 3], "unit": "1 (unit vector)", "frame": "torso_local", "description": "Left upper-arm anatomical unit vector (shoulder -> elbow) in torso_local"},
        "right_uarm_shaft_torso_unit": {"shape": ["N", 3], "unit": "1 (unit vector)", "frame": "torso_local", "description": "Right upper-arm anatomical unit vector (shoulder -> elbow) in torso_local"},
    },
}


class NatuPyRecorder:
    """Read-only 1 ms physics-substep kinematics/dynamics recorder using an isolated scratch MjData."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self._scratch = mujoco.MjData(model)
        self.torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.l_uarm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_upper_arm")
        self.r_uarm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_upper_arm")
        self.l_larm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_lower_arm")
        self.r_larm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_lower_arm")
        self.g_world = np.array(model.opt.gravity, dtype=np.float64)

        self._rows: dict[str, list[Any]] = {k: [] for k in NATUPY_SCHEMA_METADATA["fields"]}

    def record_substep(self, live_data: mujoco.MjData, ctrl_step_idx: int) -> None:
        """Evaluate exact instantaneous accelerations on isolated scratch MjData without touching live_data."""
        sd = self._scratch
        sd.time = float(live_data.time)
        sd.qpos[:] = live_data.qpos
        sd.qvel[:] = live_data.qvel
        sd.ctrl[:] = live_data.ctrl
        mujoco.mj_forward(self.model, sd)

        t_pos = sd.xpos[self.torso_bid].copy()
        t_com = sd.xipos[self.torso_bid].copy()
        t_quat = sd.xquat[self.torso_bid].copy()
        t_qn = float(np.linalg.norm(t_quat))
        if t_qn > 0.0:
            t_quat /= t_qn
        r_torso = sd.xmat[self.torso_bid].reshape(3, 3)

        # torso is the root freejoint body: qvel[0:3]=v_world, qvel[3:6]=omega_local, qacc[0:3]=a_world, qacc[3:6]=alpha_local
        v_world = sd.qvel[0:3].copy()
        a_world = sd.qacc[0:3].copy()
        a_local = r_torso.T @ a_world
        a_proper_local = r_torso.T @ (a_world - self.g_world)

        w_local = sd.qvel[3:6].copy()
        w_world = r_torso @ w_local
        alpha_local = sd.qacc[3:6].copy()
        alpha_world = r_torso @ alpha_local

        t_quat_inv = quat_conj_wxyz(t_quat)

        l_pos_torso = r_torso.T @ (sd.xpos[self.l_uarm_bid] - t_pos)
        r_pos_torso = r_torso.T @ (sd.xpos[self.r_uarm_bid] - t_pos)

        l_quat_w = sd.xquat[self.l_uarm_bid].copy()
        l_quat_w /= max(float(np.linalg.norm(l_quat_w)), 1.0e-12)
        r_quat_w = sd.xquat[self.r_uarm_bid].copy()
        r_quat_w /= max(float(np.linalg.norm(r_quat_w)), 1.0e-12)

        l_quat_t = quat_mul_wxyz(t_quat_inv, l_quat_w)
        l_quat_t /= max(float(np.linalg.norm(l_quat_t)), 1.0e-12)
        r_quat_t = quat_mul_wxyz(t_quat_inv, r_quat_w)
        r_quat_t /= max(float(np.linalg.norm(r_quat_t)), 1.0e-12)

        l_vec = sd.xpos[self.l_larm_bid] - sd.xpos[self.l_uarm_bid]
        l_shaft_t = (r_torso.T @ l_vec) / max(float(np.linalg.norm(l_vec)), 1.0e-12)
        r_vec = sd.xpos[self.r_larm_bid] - sd.xpos[self.r_uarm_bid]
        r_shaft_t = (r_torso.T @ r_vec) / max(float(np.linalg.norm(r_vec)), 1.0e-12)

        self._rows["time_s"].append(float(sd.time))
        self._rows["ctrl_step_idx"].append(int(ctrl_step_idx))
        self._rows["torso_pos_world_m"].append(t_pos)
        self._rows["torso_com_world_m"].append(t_com)
        self._rows["torso_quat_world_wxyz"].append(t_quat)
        self._rows["torso_linvel_world_mps"].append(v_world)
        self._rows["torso_linacc_world_mps2"].append(a_world)
        self._rows["torso_linacc_local_mps2"].append(a_local)
        self._rows["torso_proper_acc_local_mps2"].append(a_proper_local)
        self._rows["torso_angvel_local_rads"].append(w_local)
        self._rows["torso_angvel_world_rads"].append(w_world)
        self._rows["torso_angacc_local_rads2"].append(alpha_local)
        self._rows["torso_angacc_world_rads2"].append(alpha_world)
        self._rows["left_uarm_pos_torso_m"].append(l_pos_torso)
        self._rows["right_uarm_pos_torso_m"].append(r_pos_torso)
        self._rows["left_uarm_quat_world_wxyz"].append(l_quat_w)
        self._rows["right_uarm_quat_world_wxyz"].append(r_quat_w)
        self._rows["left_uarm_quat_torso_wxyz"].append(l_quat_t)
        self._rows["right_uarm_quat_torso_wxyz"].append(r_quat_t)
        self._rows["left_uarm_shaft_torso_unit"].append(l_shaft_t)
        self._rows["right_uarm_shaft_torso_unit"].append(r_shaft_t)

    def to_arrays(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, vals in self._rows.items():
            dtype = np.int32 if k == "ctrl_step_idx" else np.float64
            out[k] = np.asarray(vals, dtype=dtype)
        return out

    def save_compressed_npz(self, out_npz_path: Path, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Save full 1 ms resolution arrays as compressed .npz and return manifest entry with SHA-256."""
        out_npz_path.parent.mkdir(parents=True, exist_ok=True)
        arrs = self.to_arrays()
        meta_json = json.dumps(
            {**NATUPY_SCHEMA_METADATA, "episode_meta": extra_meta or {}},
            ensure_ascii=False,
        )
        np.savez_compressed(out_npz_path, schema_json=np.array(meta_json), **arrs)
        raw_bytes = out_npz_path.read_bytes()
        return {
            "filename": out_npz_path.name,
            "n_samples_1ms": int(arrs["time_s"].shape[0]),
            "duration_s": float(arrs["time_s"][-1] - arrs["time_s"][0] + 0.001) if arrs["time_s"].size > 0 else 0.0,
            "size_bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            **(extra_meta or {}),
        }

    def to_dataframe_slice(self, t_start_s: float = 2.010, t_end_s: float = 3.010) -> pd.DataFrame:
        """Export a human-readable 1 ms CSV slice with explicit unit-suffixed column names."""
        arrs = self.to_arrays()
        t = arrs["time_s"]
        mask = (t >= t_start_s - 1.0e-7) & (t <= t_end_s + 1.0e-7)
        cols: dict[str, Any] = {
            "time_s": t[mask],
            "ctrl_step_idx": arrs["ctrl_step_idx"][mask],
        }
        vec_specs = [
            ("torso_pos_world_m", ("x", "y", "z")),
            ("torso_quat_world_wxyz", ("w", "x", "y", "z")),
            ("torso_linvel_world_mps", ("x", "y", "z")),
            ("torso_linacc_world_mps2", ("x", "y", "z")),
            ("torso_linacc_local_mps2", ("x", "y", "z")),
            ("torso_proper_acc_local_mps2", ("x", "y", "z")),
            ("torso_angvel_local_rads", ("x", "y", "z")),
            ("torso_angvel_world_rads", ("x", "y", "z")),
            ("torso_angacc_local_rads2", ("x", "y", "z")),
            ("torso_angacc_world_rads2", ("x", "y", "z")),
            ("left_uarm_quat_world_wxyz", ("w", "x", "y", "z")),
            ("right_uarm_quat_world_wxyz", ("w", "x", "y", "z")),
            ("left_uarm_quat_torso_wxyz", ("w", "x", "y", "z")),
            ("right_uarm_quat_torso_wxyz", ("w", "x", "y", "z")),
            ("left_uarm_shaft_torso_unit", ("x", "y", "z")),
            ("right_uarm_shaft_torso_unit", ("x", "y", "z")),
        ]
        for field_name, comps in vec_specs:
            mat = arrs[field_name][mask]
            for idx, c in enumerate(comps):
                cols[f"{field_name}_{c}"] = np.round(mat[:, idx], 6)
        return pd.DataFrame(cols)

    def summarize_steady_window(self, steady_start_s: float = 2.010) -> dict[str, float]:
        """Compute steady-state kinematics/dynamics summary statistics for cross-condition comparison."""
        arrs = self.to_arrays()
        t = arrs["time_s"]
        mask = t > (steady_start_s + 1.0e-7)
        if not np.any(mask):
            return {
                "natupy_steady_samples_1ms": 0,
                "torso_linacc_local_rms_mps2": float("nan"),
                "torso_linacc_local_peak_mps2": float("nan"),
                "torso_proper_acc_z_mean_mps2": float("nan"),
                "torso_angvel_local_rms_rads": float("nan"),
                "torso_angacc_local_rms_rads2": float("nan"),
                "torso_angacc_local_peak_rads2": float("nan"),
            }
        a_loc = arrs["torso_linacc_local_mps2"][mask]
        ap_loc = arrs["torso_proper_acc_local_mps2"][mask]
        w_loc = arrs["torso_angvel_local_rads"][mask]
        al_loc = arrs["torso_angacc_local_rads2"][mask]
        a_norm = np.linalg.norm(a_loc, axis=1)
        w_norm = np.linalg.norm(w_loc, axis=1)
        al_norm = np.linalg.norm(al_loc, axis=1)
        return {
            "natupy_steady_samples_1ms": int(np.sum(mask)),
            "torso_linacc_local_rms_mps2": float(np.sqrt(np.mean(a_norm**2))),
            "torso_linacc_local_peak_mps2": float(np.max(a_norm)),
            "torso_proper_acc_z_mean_mps2": float(np.mean(ap_loc[:, 2])),
            "torso_angvel_local_rms_rads": float(np.sqrt(np.mean(w_norm**2))),
            "torso_angacc_local_rms_rads2": float(np.sqrt(np.mean(al_norm**2))),
            "torso_angacc_local_peak_rads2": float(np.max(al_norm)),
        }
