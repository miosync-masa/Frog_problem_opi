"""GluteStudy v0.1 Phase G5 — 6-DOF Co-Moving Pelvis + Prescribed-Hip Dynamic 3D FEM Solver.

Leaves frozen Stage 1 (solvers/fem3d_solver.py) and Stage 2 (solvers/fem3d_stage2.py) untouched
while providing a unified nonlinear implicit Newmark-beta (beta=1/4, gamma=1/2) time-domain
solver for one-way P1 locomotion boundary replay across:
  - L1 (L1_SetA_Then2012, conformal two-layer Hex8-Fbar baseline)
  - L2_Tied (deep fascia + skin membranes + pure adipose + bonded split interface)
  - L2_Slip (deep fascia + skin membranes + pure adipose + hyaluronan sliding interface)
  - L3_Full (a = 0.0 and a = 0.75 fixed assumed intervention levels; fiber anisotropy + active stress + stiffening)

Key physics & numerical invariants:
  1. Zero gravity double-counting: uses pelvis local proper acceleration a_proper = R_p^T (x_ddot_w - g_w),
     so -a_proper supplies BOTH tilted 1G gravity and 3D linear inertial acceleration once and only once.
  2. Full 6-DOF pelvic non-inertial mechanics in co-moving frame F_p (data.xpos[pelvis]):
     - Linear proper force, Euler angular acceleration (-alpha x x_tilde), centrifugal (-omega x (omega x x_tilde)),
       and skew-symmetric zero-work Coriolis (-2 omega x v_tilde), integrated consistently via M_full.
  3. Time-varying Dirichlet femoral base kinematics (X_b(q_hip), V_b(q_hip, qdot), A_b(q_hip, qdot, qddot))
     applied identically across L1, L2_Tied, L2_Slip, and L3_Full.
  4. Exact co-moving energy balance tracking:
       dE_kin_rel + dE_strain_pas + W_diss = W_frame + W_base_hip + W_act + R_energy
  5. Direct Lagrangian material-pair slip (u_slip_mat) and apparent closest-point projection shift (u_slip_proj)
     computed via vectorized exact triangle projection and reported in strictly separate columns.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional

import numpy as np
from scipy.interpolate import CubicSpline
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from glute_study.v01.geometry.glute_geometry import (
    REGION_NAMES,
    GlutealGeometryParams,
    evaluate_base_and_normal,
)
from glute_study.v01.materials.constitutive import build_material_configs
from glute_study.v01.meshes.mesh_generator import GlutealMesh3D, generate_gluteal_mesh
from glute_study.v01.meshes.mesh_stage2 import (
    SplitInterfaceGlutealMesh3D,
    _compute_surface_quad_areas_and_tris,
    generate_split_interface_gluteal_mesh,
)
from glute_study.v01.solvers.fem3d_solver import FEM3DSolver
from glute_study.v01.solvers.fem3d_stage2 import Stage2ConstitutiveSpec, Stage2FEM3DSolver


def _skew3(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def fast_closest_point_on_triangles(
    query_pts: np.ndarray,
    surf_vertices: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fully vectorized Ericson closest-point projection of (M, 3) points onto (T, 3) triangles."""
    a = surf_vertices[tris[:, 0]]  # (T, 3)
    b = surf_vertices[tris[:, 1]]
    c = surf_vertices[tris[:, 2]]
    ab = b - a  # (T, 3)
    ac = c - a  # (T, 3)

    ap = query_pts[:, None, :] - a[None, :, :]  # (M, T, 3)
    bp = query_pts[:, None, :] - b[None, :, :]
    cp = query_pts[:, None, :] - c[None, :, :]

    d1 = np.einsum("ti,mti->mt", ab, ap)
    d2 = np.einsum("ti,mti->mt", ac, ap)
    d3 = np.einsum("ti,mti->mt", ab, bp)
    d4 = np.einsum("ti,mti->mt", ac, bp)
    d5 = np.einsum("ti,mti->mt", ab, cp)
    d6 = np.einsum("ti,mti->mt", ac, cp)

    M, T = d1.shape
    w0 = np.zeros((M, T), dtype=np.float64)
    w1 = np.zeros((M, T), dtype=np.float64)
    w2 = np.zeros((M, T), dtype=np.float64)
    assigned = np.zeros((M, T), dtype=bool)

    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    w0[m_a] = 1.0
    assigned |= m_a

    m_b = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    w1[m_b] = 1.0
    assigned |= m_b

    vc = d1 * d4 - d3 * d2
    m_ab = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = d1 / np.maximum(d1 - d3, 1.0e-30)
    w0[m_ab] = 1.0 - v_ab[m_ab]
    w1[m_ab] = v_ab[m_ab]
    assigned |= m_ab

    m_c = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    w2[m_c] = 1.0
    assigned |= m_c

    vb = d5 * d2 - d1 * d6
    m_ac = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = d2 / np.maximum(d2 - d6, 1.0e-30)
    w0[m_ac] = 1.0 - w_ac[m_ac]
    w2[m_ac] = w_ac[m_ac]
    assigned |= m_ac

    va = d3 * d6 - d5 * d4
    m_bc = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    w_bc = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1.0e-30)
    w1[m_bc] = 1.0 - w_bc[m_bc]
    w2[m_bc] = w_bc[m_bc]
    assigned |= m_bc

    m_in = ~assigned
    denom_in = np.maximum(va + vb + vc, 1.0e-30)
    v_in = vb / denom_in
    w_in = vc / denom_in
    w1[m_in] = v_in[m_in]
    w2[m_in] = w_in[m_in]
    w0[m_in] = 1.0 - v_in[m_in] - w_in[m_in]

    q = (
        w0[:, :, None] * a[None, :, :]
        + w1[:, :, None] * b[None, :, :]
        + w2[:, :, None] * c[None, :, :]
    )  # (M, T, 3)
    dist2 = np.sum((q - query_pts[:, None, :]) ** 2, axis=2)  # (M, T)
    best_tri = np.argmin(dist2, axis=1).astype(np.int32)
    rows = np.arange(M)
    proj_pts = q[rows, best_tri]
    bary = np.stack([w0[rows, best_tri], w1[rows, best_tri], w2[rows, best_tri]], axis=1)
    return proj_pts, best_tri, bary


def compute_fascia_vertex_normals(vertices: np.ndarray, fascia_tris: np.ndarray, skin_ids_count: int, fm_node_ids: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit outward normals at fascia_muscle_node_ids from deformed fascia_tris."""
    p0 = vertices[fascia_tris[:, 0]]
    p1 = vertices[fascia_tris[:, 1]]
    p2 = vertices[fascia_tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)  # (T, 3)

    # Map global node ID -> surface index 0..N_surf-1
    n_tot = vertices.shape[0]
    g2s = np.full(n_tot, -1, dtype=np.int32)
    g2s[fm_node_ids] = np.arange(skin_ids_count, dtype=np.int32)

    acc = np.zeros((skin_ids_count, 3), dtype=np.float64)
    for c in range(3):
        s_idx = g2s[fascia_tris[:, c]]
        np.add.at(acc, s_idx, fn)
    norms = np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1.0e-15)
    return acc / norms


@dataclass
class G5BoundarySample:
    t_s: float
    a_proper_local_mps2: np.ndarray   # (3,) R_p^T (x_ddot_world - g_world)
    omega_local_rads: np.ndarray      # (3,)
    alpha_local_rads2: np.ndarray     # (3,)
    q_hip_deg: float                  # >0 flexion, <0 extension
    qdot_hip_rads: float              # rad/s
    qddot_hip_rads2: float            # rad/s^2
    x_pelvis_world_m: np.ndarray      # (3,)
    R_pelvis_world: np.ndarray        # (3, 3)


class G5TrajectoryInterpolator:
    """Continuous boundary waveform evaluator supporting linear/cubic interpolation, FD diff, and LP filtering."""

    def __init__(
        self,
        t_s: np.ndarray,
        a_proper_local_mps2: np.ndarray,
        omega_local_rads: np.ndarray,
        alpha_local_rads2: np.ndarray,
        q_hip_deg: np.ndarray,
        qdot_hip_rads: np.ndarray,
        qddot_hip_rads2: np.ndarray,
        x_pelvis_world_m: Optional[np.ndarray] = None,
        R_pelvis_world: Optional[np.ndarray] = None,
        interp_mode: str = "linear",
    ) -> None:
        self.t_s = np.asarray(t_s, dtype=np.float64)
        self.a_proper = np.asarray(a_proper_local_mps2, dtype=np.float64)
        self.omega = np.asarray(omega_local_rads, dtype=np.float64)
        self.alpha = np.asarray(alpha_local_rads2, dtype=np.float64)
        self.q_hip_deg = np.asarray(q_hip_deg, dtype=np.float64)
        self.qdot_hip = np.asarray(qdot_hip_rads, dtype=np.float64)
        self.qddot_hip = np.asarray(qddot_hip_rads2, dtype=np.float64)
        n = self.t_s.size
        self.x_pelvis = np.zeros((n, 3)) if x_pelvis_world_m is None else np.asarray(x_pelvis_world_m, dtype=np.float64)
        self.R_pelvis = (
            np.tile(np.eye(3)[None, :, :], (n, 1, 1))
            if R_pelvis_world is None
            else np.asarray(R_pelvis_world, dtype=np.float64)
        )
        self.interp_mode = interp_mode

        if interp_mode == "cubic":
            self._cs_ap = CubicSpline(self.t_s, self.a_proper, axis=0)
            self._cs_om = CubicSpline(self.t_s, self.omega, axis=0)
            self._cs_al = CubicSpline(self.t_s, self.alpha, axis=0)
            self._cs_q = CubicSpline(self.t_s, self.q_hip_deg)
            self._cs_qd = CubicSpline(self.t_s, self.qdot_hip)
            self._cs_qdd = CubicSpline(self.t_s, self.qddot_hip)
            self._cs_xp = CubicSpline(self.t_s, self.x_pelvis, axis=0)
        elif interp_mode != "linear":
            raise ValueError(f"Unsupported interp_mode: {interp_mode}")

    @classmethod
    def from_g5a_npz(
        cls,
        npz_data: Any,
        *,
        include_t0: bool = True,
        interp_mode: str = "linear",
        acceleration_mode: str = "exact_rne",
        lowpass_cutoff_hz: Optional[float] = None,
        enable_hip_motion: bool = True,
        enable_pelvis_rotation: bool = True,
    ) -> "G5TrajectoryInterpolator":
        t = np.asarray(npz_data["time_s"], dtype=np.float64)
        ap = np.asarray(npz_data["pelvis_proper_acc_local_mps2"], dtype=np.float64).copy()
        om = np.asarray(npz_data["pelvis_angvel_local_rads"], dtype=np.float64).copy()
        al = np.asarray(npz_data["pelvis_angacc_local_rads2"], dtype=np.float64).copy()
        q_deg = np.asarray(npz_data["fem_q_hip_deg"], dtype=np.float64).copy()
        qd = np.asarray(npz_data["fem_qdot_hip_rads"], dtype=np.float64).copy()
        qdd = np.asarray(npz_data["fem_qddot_hip_rads2"], dtype=np.float64).copy()
        xp = np.asarray(npz_data["pelvis_pos_world_m"], dtype=np.float64).copy()
        Rp = np.asarray(npz_data["pelvis_rotmat_world"], dtype=np.float64).copy()
        vw = np.asarray(npz_data["pelvis_linvel_world_mps"], dtype=np.float64).copy()

        if include_t0 and "init_t0_time_s" in npz_data:
            t = np.concatenate([[float(npz_data["init_t0_time_s"])], t])
            ap = np.vstack([np.asarray(npz_data["init_t0_pelvis_proper_acc_local_mps2"])[None, :], ap])
            om = np.vstack([np.asarray(npz_data["init_t0_pelvis_angvel_local_rads"])[None, :], om])
            al = np.vstack([np.asarray(npz_data["init_t0_pelvis_angacc_local_rads2"])[None, :], al])
            q_deg = np.concatenate([[float(npz_data["init_t0_fem_q_hip_deg"])], q_deg])
            qd = np.concatenate([[float(npz_data["init_t0_fem_qdot_hip_rads"])], qd])
            qdd = np.concatenate([[float(npz_data["init_t0_fem_qddot_hip_rads2"])], qdd])
            xp = np.vstack([np.asarray(npz_data["init_t0_pelvis_pos_world_m"])[None, :], xp])
            Rp = np.concatenate([np.asarray(npz_data["init_t0_pelvis_rotmat_world"])[None, :, :], Rp], axis=0)
            vw = np.vstack([np.asarray(npz_data["init_t0_pelvis_linvel_world_mps"])[None, :], vw])

        if acceleration_mode == "finite_diff_1ms":
            # Reconstruct accelerations via 2nd-order central difference on 1 ms velocities (for gateway audit!)
            g_w = np.array([0.0, 0.0, -9.81], dtype=np.float64)
            aw_fd = np.gradient(vw, t, axis=0)
            ap = np.einsum("nji,nj->ni", Rp, aw_fd - g_w[None, :])
            al = np.gradient(om, t, axis=0)
            q_rad = np.deg2rad(q_deg)
            qd = np.gradient(q_rad, t)
            qdd = np.gradient(qd, t)
        elif acceleration_mode != "exact_rne":
            raise ValueError(f"Unknown acceleration_mode: {acceleration_mode}")

        if lowpass_cutoff_hz is not None and lowpass_cutoff_hz > 0.0:
            # Zero-phase FFT cosine-tapered brickwall / Gaussian-edge low-pass filter on dynamic fluctuations
            dt_mean = float(np.mean(np.diff(t)))
            freqs = np.fft.rfftfreq(t.size, d=dt_mean)
            # Smooth 4th-order Butterworth-like magnitude transfer |H(f)|^2 = 1 / (1 + (f/fc)^8) -> zero-phase real multiplier
            gain = 1.0 / np.sqrt(1.0 + (freqs / float(lowpass_cutoff_hz)) ** 8)

            def _lp(sig: np.ndarray) -> np.ndarray:
                mu_s = np.mean(sig, axis=0, keepdims=True)
                spec = np.fft.rfft(sig - mu_s, axis=0)
                if sig.ndim == 1:
                    return (mu_s.squeeze() + np.fft.irfft(spec * gain, n=t.size))
                return mu_s + np.fft.irfft(spec * gain[:, None], n=t.size, axis=0)

            ap = _lp(ap)
            om = _lp(om)
            al = _lp(al)
            q_deg = _lp(q_deg)
            qd = np.gradient(np.deg2rad(q_deg), t)
            qdd = np.gradient(qd, t)

        if not enable_hip_motion:
            q_deg = np.zeros_like(q_deg)
            qd = np.zeros_like(qd)
            qdd = np.zeros_like(qdd)

        if not enable_pelvis_rotation:
            om = np.zeros_like(om)
            al = np.zeros_like(al)

        return cls(
            t_s=t,
            a_proper_local_mps2=ap,
            omega_local_rads=om,
            alpha_local_rads2=al,
            q_hip_deg=q_deg,
            qdot_hip_rads=qd,
            qddot_hip_rads2=qdd,
            x_pelvis_world_m=xp,
            R_pelvis_world=Rp,
            interp_mode=interp_mode,
        )

    def eval_at(self, t_query: float) -> G5BoundarySample:
        tq = float(np.clip(t_query, self.t_s[0], self.t_s[-1]))
        idx_hi = int(np.searchsorted(self.t_s, tq, side="right"))
        if idx_hi <= 0:
            return self._at_index(0)
        if idx_hi >= self.t_s.size:
            return self._at_index(self.t_s.size - 1)
        idx_lo = idx_hi - 1
        t0, t1 = float(self.t_s[idx_lo]), float(self.t_s[idx_hi])
        if abs(tq - t0) <= 1.0e-12:
            return self._at_index(idx_lo)
        if abs(tq - t1) <= 1.0e-12:
            return self._at_index(idx_hi)

        s = (tq - t0) / max(t1 - t0, 1.0e-15)
        R_near = self.R_pelvis[idx_lo] if s < 0.5 else self.R_pelvis[idx_hi]
        if self.interp_mode == "cubic":
            return G5BoundarySample(
                t_s=tq,
                a_proper_local_mps2=np.asarray(self._cs_ap(tq), dtype=np.float64),
                omega_local_rads=np.asarray(self._cs_om(tq), dtype=np.float64),
                alpha_local_rads2=np.asarray(self._cs_al(tq), dtype=np.float64),
                q_hip_deg=float(self._cs_q(tq)),
                qdot_hip_rads=float(self._cs_qd(tq)),
                qddot_hip_rads2=float(self._cs_qdd(tq)),
                x_pelvis_world_m=np.asarray(self._cs_xp(tq), dtype=np.float64),
                R_pelvis_world=R_near,
            )

        w0 = 1.0 - s
        return G5BoundarySample(
            t_s=tq,
            a_proper_local_mps2=w0 * self.a_proper[idx_lo] + s * self.a_proper[idx_hi],
            omega_local_rads=w0 * self.omega[idx_lo] + s * self.omega[idx_hi],
            alpha_local_rads2=w0 * self.alpha[idx_lo] + s * self.alpha[idx_hi],
            q_hip_deg=float(w0 * self.q_hip_deg[idx_lo] + s * self.q_hip_deg[idx_hi]),
            qdot_hip_rads=float(w0 * self.qdot_hip[idx_lo] + s * self.qdot_hip[idx_hi]),
            qddot_hip_rads2=float(w0 * self.qddot_hip[idx_lo] + s * self.qddot_hip[idx_hi]),
            x_pelvis_world_m=w0 * self.x_pelvis[idx_lo] + s * self.x_pelvis[idx_hi],
            R_pelvis_world=R_near,
        )

    def _at_index(self, i: int) -> G5BoundarySample:
        return G5BoundarySample(
            t_s=float(self.t_s[i]),
            a_proper_local_mps2=self.a_proper[i].copy(),
            omega_local_rads=self.omega[i].copy(),
            alpha_local_rads2=self.alpha[i].copy(),
            q_hip_deg=float(self.q_hip_deg[i]),
            qdot_hip_rads=float(self.qdot_hip[i]),
            qddot_hip_rads2=float(self.qddot_hip[i]),
            x_pelvis_world_m=self.x_pelvis[i].copy(),
            R_pelvis_world=self.R_pelvis[i].copy(),
        )


class G5DynamicFEMSolver:
    """Unified G5 dynamic 3D FEM wrapper supporting L1 (Stage 1) and L2_Tied / L2_Slip / L3_Full (Stage 2)."""

    def __init__(
        self,
        cfg: dict,
        model_id: str,
        activation: float = 0.0,
        mesh_level: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.model_id = model_id
        self.activation = float(activation)
        level = cfg["meshes"]["default_experiment_level"] if mesh_level is None else mesh_level
        mesh_spec = cfg["meshes"][level]
        self.gp = GlutealGeometryParams.from_config(cfg)
        self.cap_dv = float(cfg["stage2"]["g2_g3_experiments"]["capsule_transition_dv"])
        self.hip_center_m = np.array(cfg["study"]["coordinate_frame"]["right_hip_center_m"], dtype=np.float64)

        if model_id == "L1":
            if abs(self.activation) > 1.0e-12:
                raise ValueError("Passive L1 model requires activation = 0.0")
            self.is_stage2 = False
            self.mesh_l1: GlutealMesh3D = generate_gluteal_mesh(self.gp, **mesh_spec, elem_type="hex8_fbar")
            mat_sets = build_material_configs(cfg, 1.0, 1.0)
            self.slv_l1 = FEM3DSolver.from_gluteal_mesh(self.mesh_l1, mat_sets["L1_SetA_Then2012"])

            self.nodes_ref = self.slv_l1.nodes_ref
            self.n_nodes = self.slv_l1.n_nodes
            self.n_dofs = self.slv_l1.n_dofs
            self.free_dofs = self.slv_l1.free_dofs
            self.fixed_dofs = self.slv_l1.fixed_dofs
            self.M_full = self.slv_l1.M_full
            self.M_muscle = self.slv_l1.M_muscle
            self.M_fat = self.slv_l1.M_fat
            self.C_vis = self.slv_l1.C_vis_full
            self.total_mass_kg = self.slv_l1.total_mass_kg
            self.free_mass_kg = self.slv_l1.free_mass_kg

            self.base_node_ids = self.mesh_l1.base_node_ids
            self.base_attachment_id = self.mesh_l1.base_attachment_id
            self.skin_node_ids = self.mesh_l1.skin_node_ids
            self.fascia_muscle_node_ids = self.mesh_l1.fascia_node_ids
            self.fat_inner_node_ids = self.mesh_l1.fascia_node_ids  # Conformal single-node interface!
            self.skin_region_id = self.mesh_l1.skin_region_id
            self.skin_patch_area = self.mesh_l1.skin_patch_area

            # Build exact identical peri-articular capsule hip weight & fascia triangulation for L1
            v_bnd = self.gp.femur_boundary_intercept_v + self.gp.femur_boundary_slope_u * self.mesh_l1.skin_uv[:, 0]
            self.base_femur_weight = 0.5 * (
                1.0 - np.tanh((self.mesh_l1.skin_uv[:, 1] - v_bnd) / max(self.cap_dv, 1.0e-6))
            )
            _, n_hat = evaluate_base_and_normal(
                self.mesh_l1.skin_uv[:, 0], self.mesh_l1.skin_uv[:, 1], self.gp
            )
            self.skin_normal_ref = n_hat.reshape(-1, 3)

            nu = mesh_spec["n_u"]
            nv = mesh_spec["n_v"]
            u_1d = np.linspace(-1.0, 1.0, nu + 1)
            v_1d = np.linspace(-1.0, 1.0, nv + 1)
            fas_grid_ids = self.fascia_muscle_node_ids.reshape(nu + 1, nv + 1)
            fas_grid_coords = self.nodes_ref[fas_grid_ids]
            _, self.fascia_tris, _ = _compute_surface_quad_areas_and_tris(
                fas_grid_coords, fas_grid_ids, self.gp, u_1d, v_1d
            )

            # Depth-decayed static predictor weight for initial q_hip continuation
            nwm = mesh_spec["n_w_muscle"]
            n_w = nwm + mesh_spec["n_w_fat"]
            all_grid = np.arange(self.n_nodes, dtype=np.int32).reshape(nu + 1, nv + 1, n_w + 1)
            self._node_rot_w = np.zeros(self.n_nodes, dtype=np.float64)
            for km in range(nwm):
                df = km / float(nwm)
                self._node_rot_w[all_grid[:, :, km].reshape(-1)] = self.base_femur_weight * ((1.0 - df) ** 2)
        else:
            self.is_stage2 = True
            self.mesh_s2: SplitInterfaceGlutealMesh3D = generate_split_interface_gluteal_mesh(
                self.gp, **mesh_spec, capsule_transition_dv=self.cap_dv
            )
            spec_s2 = Stage2ConstitutiveSpec.from_config(cfg, model_id)
            if model_id in ("L2_Tied", "L2_Slip") and abs(self.activation) > 1.0e-12:
                raise ValueError(f"Passive {model_id} requires activation = 0.0")
            self.slv_s2 = Stage2FEM3DSolver(self.mesh_s2, spec_s2)

            self.nodes_ref = self.slv_s2.nodes_ref
            self.n_nodes = self.slv_s2.n_nodes
            self.n_dofs = self.slv_s2.n_dofs
            self.free_dofs = self.slv_s2.free_dofs
            self.fixed_dofs = self.slv_s2.fixed_dofs
            self.M_full = self.slv_s2.M_full
            self.M_muscle = self.slv_s2.M_muscle
            self.M_fat = self.slv_s2.M_fat
            self.C_vis = self.slv_s2.build_viscoelastic_matrix(activation=self.activation)
            self.total_mass_kg = self.slv_s2.total_mass_kg
            self.free_mass_kg = self.slv_s2.free_mass_kg

            self.base_node_ids = self.mesh_s2.base_node_ids
            self.base_attachment_id = self.mesh_s2.base_attachment_id
            self.base_femur_weight = self.mesh_s2.base_femur_weight
            self.skin_node_ids = self.mesh_s2.skin_node_ids
            self.fascia_muscle_node_ids = self.mesh_s2.fascia_muscle_node_ids
            self.fat_inner_node_ids = self.mesh_s2.fat_inner_node_ids
            self.skin_region_id = self.mesh_s2.skin_region_id
            self.skin_patch_area = self.mesh_s2.skin_patch_area
            self.skin_normal_ref = self.mesh_s2.skin_normal_ref
            self.fascia_tris = self.mesh_s2.fascia_tris

            nwm = self.mesh_s2.muscle_grid_node_ids.shape[2] - 1
            self._node_rot_w = np.zeros(self.n_nodes, dtype=np.float64)
            for km in range(nwm):
                df = km / float(nwm)
                self._node_rot_w[self.mesh_s2.muscle_grid_node_ids[:, :, km].reshape(-1)] = (
                    self.base_femur_weight * ((1.0 - df) ** 2)
                )

        is_fem = self.base_attachment_id == 1
        self.pelvis_base_node_ids = self.base_node_ids[~is_fem]
        self.femur_base_node_ids = self.base_node_ids[is_fem]

        # Precompute block-diagonal 3x3 sparse pattern I_N (x) A_3x3 -> (M_ff @ B_rot_ff)
        n_free_nodes_check = self.free_dofs.size
        self._eye_free = sp.eye(n_free_nodes_check, format="csc")

    def prescribe_base_kinematics(
        self,
        q_hip_deg: float,
        qdot_hip_rads: float = 0.0,
        qddot_hip_rads2: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact analytical base positions, velocities, and accelerations in F_p for base_node_ids."""
        xb0 = self.nodes_ref[self.base_node_ids]
        rel = xb0 - self.hip_center_m[None, :]
        w = self.base_femur_weight
        theta = math.radians(q_hip_deg) * w
        thetad = qdot_hip_rads * w
        thetadd = qddot_hip_rads2 * w

        ca = np.cos(theta)
        sa = np.sin(theta)
        dx = ca * rel[:, 0] - sa * rel[:, 2]
        dz = sa * rel[:, 0] + ca * rel[:, 2]

        x_b = np.empty_like(xb0)
        x_b[:, 0] = self.hip_center_m[0] + dx
        x_b[:, 1] = self.hip_center_m[1] + rel[:, 1]
        x_b[:, 2] = self.hip_center_m[2] + dz

        v_b = np.zeros_like(xb0)
        v_b[:, 0] = -thetad * dz
        v_b[:, 2] = +thetad * dx

        a_b = np.zeros_like(xb0)
        a_b[:, 0] = -thetadd * dz - (thetad**2) * dx
        a_b[:, 2] = +thetadd * dx - (thetad**2) * dz
        return x_b, v_b, a_b

    def assemble_unified(self, x_cur: np.ndarray, compute_tangent: bool = True) -> dict[str, Any]:
        """Unified Total-Lagrangian assembly across L1 and Stage 2 L2/L3."""
        if not self.is_stage2:
            st1 = self.slv_l1.assemble(x_cur, compute_tangent=compute_tangent)
            if st1.status != 0:
                return {"status": st1.status}
            is_m = self.slv_l1.elem_layer == 0
            m_e = float(np.sum(st1.elem_energy[is_m]))
            f_e = float(np.sum(st1.elem_energy[~is_m]))
            vol_r = float(np.sum(st1.elem_vol_cur) / max(np.sum(st1.elem_vol_ref), 1.0e-30))
            x3 = x_cur.reshape(self.n_nodes, 3)
            nm = compute_fascia_vertex_normals(
                x3, self.fascia_tris, self.skin_node_ids.size, self.fascia_muscle_node_ids
            )
            return {
                "status": 0,
                "total_potential": st1.strain_energy,
                "passive_strain_energy": st1.strain_energy,
                "muscle_strain_energy": m_e,
                "fat_strain_energy": f_e,
                "membrane_strain_energy": 0.0,
                "interface_strain_energy": 0.0,
                "f_int": st1.f_int,
                "K_T": st1.K_T,
                "gp_lambda_fib": np.zeros(0, dtype=np.float64),
                "gp_Vg_Tact": np.zeros(0, dtype=np.float64),
                "interface_slip_tan": np.zeros((self.skin_node_ids.size, 3), dtype=np.float64),
                "interface_normal": nm,
                "j_min": float(np.min(st1.elem_j_min)),
                "vol_ratio": vol_r,
            }
        st2 = self.slv_s2.assemble(x_cur, activation=self.activation, compute_tangent=compute_tangent)
        if st2.status != 0:
            return {"status": st2.status}
        return {
            "status": 0,
            "total_potential": st2.total_potential,
            "passive_strain_energy": st2.passive_strain_energy,
            "muscle_strain_energy": st2.muscle_strain_energy,
            "fat_strain_energy": st2.fat_strain_energy,
            "membrane_strain_energy": st2.membrane_strain_energy,
            "interface_strain_energy": st2.interface_strain_energy,
            "f_int": st2.f_int,
            "K_T": st2.K_T,
            "gp_lambda_fib": st2.gp_lambda_fib,
            "gp_Vg_Tact": st2.gp_Vg_Tact,
            "interface_slip_tan": st2.interface_slip_tan,
            "interface_normal": st2.interface_normal,
            "j_min": float(np.min(st2.elem_j_min)),
            "vol_ratio": st2.vol_ratio,
        }

    def _solve_fast_static_newton(
        self,
        x_init: np.ndarray,
        f_ext: np.ndarray,
        tol_force_n: float = 1.0e-7,
        max_iters: int = 60,
    ) -> np.ndarray:
        """Fast Shamanskii damped Newton-Raphson with MMD_AT_PLUS_A SuperLU ordering (exact same residual)."""
        x = x_init.copy().reshape(-1)
        x_ref_flat = self.nodes_ref.reshape(-1)
        free = self.free_dofs
        lu_cached = None

        for _ in range(max_iters):
            st_f = self.assemble_unified(x, compute_tangent=False)
            if st_f["status"] != 0:
                raise RuntimeError(f"Element inversion in static Newton (status={st_f['status']})")
            grad = st_f["f_int"][free] - f_ext[free]
            res_n = float(np.linalg.norm(grad))
            if res_n <= tol_force_n:
                return x.reshape(self.n_nodes, 3)

            if lu_cached is not None:
                dx_c = lu_cached.solve(-grad)
                if np.all(np.isfinite(dx_c)):
                    x_try_c = x.copy()
                    x_try_c[free] += dx_c
                    st_c = self.assemble_unified(x_try_c, compute_tangent=False)
                    if st_c["status"] == 0:
                        res_c = float(np.linalg.norm(st_c["f_int"][free] - f_ext[free]))
                        if res_c <= 0.65 * res_n:
                            x = x_try_c
                            continue

            st = self.assemble_unified(x, compute_tangent=True)
            if st["status"] != 0 or st["K_T"] is None:
                raise RuntimeError("Tangent inversion in static Newton")
            E0 = float(st["total_potential"]) - float(np.dot(f_ext, x - x_ref_flat))
            K_ff = 0.5 * (st["K_T"][free, :][:, free] + st["K_T"][free, :][:, free].T)

            accepted = False
            for reg in (0.0, 1.0e-1, 1.0e1, 1.0e3, 1.0e5):
                try:
                    lu = spla.splu((K_ff + reg * self._eye_free).tocsc(), permc_spec="COLAMD")
                    dx = lu.solve(-grad)
                except Exception:
                    continue
                slope = float(np.dot(grad, dx))
                if not np.all(np.isfinite(dx)) or slope >= 0.0:
                    continue
                alpha = 1.0
                while alpha >= 1.0e-6:
                    x_try = x.copy()
                    x_try[free] += alpha * dx
                    st_t = self.assemble_unified(x_try, compute_tangent=False)
                    if st_t["status"] == 0:
                        Et = float(st_t["total_potential"]) - float(np.dot(f_ext, x_try - x_ref_flat))
                        rt = float(np.linalg.norm(st_t["f_int"][free] - f_ext[free]))
                        if (Et <= E0 + 1.0e-4 * alpha * slope + 1.0e-12 * max(abs(E0), 1.0)) or (
                            rt <= (1.0 - 0.1 * alpha) * res_n
                        ):
                            x = x_try
                            lu_cached = lu if (reg == 0.0 and alpha >= 0.5) else None
                            accepted = True
                            break
                    alpha *= 0.5
                if accepted:
                    break
            if not accepted:
                raise RuntimeError(f"Static Newton stalled at residual={res_n:.3e} N")

        st_fin = self.assemble_unified(x, compute_tangent=False)
        res_fin = float(np.linalg.norm(st_fin["f_int"][free] - f_ext[free]))
        if res_fin > max(tol_force_n * 50.0, 1.0e-5):
            raise RuntimeError(f"Static Newton max_iters reached at residual={res_fin:.3e} N")
        return x.reshape(self.n_nodes, 3)

    def _gravity_force(self, g_vec: np.ndarray) -> np.ndarray:
        g_field = np.tile(np.asarray(g_vec, dtype=np.float64).reshape(1, 3), (self.n_nodes, 1)).reshape(-1)
        return self.M_full @ g_field

    def _get_upright_1g_warmstart(self, tol_force_n: float = 1.0e-7) -> np.ndarray:
        """Obtain or cache exact upright 1G q_hip=0 equilibrium for (model_id, activation, n_nodes)."""
        cache_dir = Path(__file__).resolve().parents[1] / "results" / "g5" / "eq_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"upright1g_{self.model_id}_a{self.activation:.3f}_n{self.n_nodes}.npz"
        g_up = np.array([0.0, 0.0, -9.81], dtype=np.float64)
        f_up = self._gravity_force(g_up)

        if cache_file.exists():
            try:
                x_c = np.load(cache_file)["x_eq"]
                if x_c.shape == (self.n_nodes, 3):
                    st_c = self.assemble_unified(x_c, compute_tangent=False)
                    if st_c["status"] == 0 and float(np.linalg.norm(st_c["f_int"][self.free_dofs] - f_up[self.free_dofs])) <= 5.0e-5:
                        return x_c.copy()
            except Exception:
                pass

        if self.is_stage2:
            if abs(self.activation) > 1.0e-9:
                slv_pas = G5DynamicFEMSolver(
                    self.cfg,
                    self.model_id,
                    activation=0.0,
                    mesh_level=None if self.n_nodes == 1560 else "coarse",
                )
                x_pas = slv_pas._get_upright_1g_warmstart(tol_force_n=tol_force_n)
                x_cur = self.slv_s2.solve_equilibrium_continuation(
                    g_up,
                    q_hip_deg=0.0,
                    activation=self.activation,
                    n_steps=4,
                    x_start=x_pas,
                    q_hip_start_deg=0.0,
                    activation_start=0.0,
                    compute_projection=False,
                    tol_force_n=tol_force_n,
                ).x_eq
            else:
                x_cur = self.slv_s2.solve_equilibrium_continuation(
                    g_up,
                    q_hip_deg=0.0,
                    activation=0.0,
                    n_steps=1,
                    compute_projection=False,
                    tol_force_n=tol_force_n,
                ).x_eq
        else:
            x_cur = self.slv_l1.solve_static_equilibrium(g_up, tol_force_n=tol_force_n).x_eq

        try:
            tmp_cf = cache_file.with_suffix(f".{id(self)}.tmp.npz")
            np.savez_compressed(tmp_cf, x_eq=x_cur)
            tmp_cf.replace(cache_file)
        except Exception:
            pass
        return x_cur

    def solve_initial_equilibrium(
        self,
        g_local_init_mps2: np.ndarray,
        q_hip_init_deg: float,
        tol_force_n: float = 1.0e-7,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Solve exact static initial equilibrium at (g_local_init, q_hip_init, activation)."""
        g_loc = np.asarray(g_local_init_mps2, dtype=np.float64)
        f_grav = self._gravity_force(g_loc)
        if float(np.linalg.norm(g_loc)) < 1.0e-9 and abs(q_hip_init_deg) < 1.0e-9 and abs(self.activation) < 1.0e-9:
            x0 = self.nodes_ref.copy()
            return x0, self.assemble_unified(x0, compute_tangent=True)

        cache_dir = Path(__file__).resolve().parents[1] / "results" / "g5" / "eq_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        key_str = f"{self.model_id}_a{self.activation:.4f}_n{self.n_nodes}_g{g_loc[0]:.5f}_{g_loc[1]:.5f}_{g_loc[2]:.5f}_q{q_hip_init_deg:.5f}"
        key_hash = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:16]
        eq_cache_file = cache_dir / f"initeq_{self.model_id}_n{self.n_nodes}_{key_hash}.npz"

        if eq_cache_file.exists():
            try:
                xc = np.load(eq_cache_file)["x_eq"]
                if xc.shape == (self.n_nodes, 3):
                    xc_b, _, _ = self.prescribe_base_kinematics(q_hip_init_deg)
                    if float(np.max(np.abs(xc[self.base_node_ids] - xc_b))) <= 1.0e-11:
                        stc = self.assemble_unified(xc, compute_tangent=True)
                        if stc["status"] == 0 and float(np.linalg.norm(stc["f_int"][self.free_dofs] - f_grav[self.free_dofs])) <= 5.0e-5:
                            return xc.copy(), stc
            except Exception:
                pass

        x_cur = self._get_upright_1g_warmstart(tol_force_n=tol_force_n)
        g_up = np.array([0.0, 0.0, -9.81], dtype=np.float64)
        need_cont = (float(np.linalg.norm(g_loc - g_up)) > 1.0e-9) or (abs(q_hip_init_deg) > 1.0e-9)
        if need_cont:
            if self.is_stage2:
                # First tilt gravity at q_hip=0 from warmstarted x_cur, then adaptive hip continuation
                if float(np.linalg.norm(g_loc - g_up)) > 1.0e-9:
                    x_cur = self.slv_s2.solve_equilibrium_continuation(
                        g_loc,
                        q_hip_deg=0.0,
                        activation=self.activation,
                        n_steps=2,
                        x_start=x_cur,
                        q_hip_start_deg=0.0,
                        activation_start=self.activation,
                        compute_projection=False,
                        tol_force_n=tol_force_n,
                    ).x_eq
                if abs(q_hip_init_deg) > 1.0e-9:
                    n_st = max(2, int(math.ceil(abs(q_hip_init_deg) / 12.0)))
                    x_cur = self.slv_s2.solve_equilibrium_continuation(
                        g_loc,
                        q_hip_deg=q_hip_init_deg,
                        activation=self.activation,
                        n_steps=n_st,
                        x_start=x_cur,
                        q_hip_start_deg=0.0,
                        activation_start=self.activation,
                        compute_projection=False,
                        tol_force_n=tol_force_n,
                    ).x_eq
            else:
                n_st = max(1, int(math.ceil(abs(q_hip_init_deg) / 15.0)))
                s_prog = 0.0
                ds = 1.0 / float(n_st)
                q_prev = 0.0
                while s_prog < 1.0 - 1.0e-12:
                    ds_try = min(ds, 1.0 - s_prog)
                    s_next = s_prog + ds_try
                    g_s = (1.0 - s_next) * g_up + s_next * g_loc
                    f_s = self._gravity_force(g_s)
                    q_s = s_next * q_hip_init_deg
                    dq = q_s - q_prev
                    x_pred = x_cur.copy()
                    if abs(dq) > 1.0e-12:
                        ang = np.deg2rad(dq) * self._node_rot_w
                        ca, sa = np.cos(ang), np.sin(ang)
                        rel = x_cur - self.hip_center_m[None, :]
                        x_pred[:, 0] = self.hip_center_m[0] + ca * rel[:, 0] - sa * rel[:, 2]
                        x_pred[:, 2] = self.hip_center_m[2] + sa * rel[:, 0] + ca * rel[:, 2]
                    x_pred[self.base_node_ids], _, _ = self.prescribe_base_kinematics(q_s)
                    try:
                        x_cur = self._solve_fast_static_newton(x_pred, f_s, tol_force_n=tol_force_n)
                    except RuntimeError:
                        if ds_try <= 1.0 / 32.0:
                            raise
                        ds = ds_try * 0.5
                        continue
                    q_prev = q_s
                    s_prog = s_next

        try:
            np.savez_compressed(eq_cache_file, x_eq=x_cur)
        except Exception:
            pass
        return x_cur, self.assemble_unified(x_cur, compute_tangent=True)

    def compute_non_inertial_force(
        self,
        x_flat: np.ndarray,
        v_flat: np.ndarray,
        a_proper_local: np.ndarray,
        omega_local: np.ndarray,
        alpha_local: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact consistent 6-DOF non-inertial nodal force f_ni and Coriolis-free positional part f_ni_pos."""
        x3 = x_flat.reshape(self.n_nodes, 3)
        v3 = v_flat.reshape(self.n_nodes, 3)
        W = _skew3(omega_local)
        Al = _skew3(alpha_local)
        Rot_mat = Al + (W @ W)  # [alpha]_x + [omega]_x^2

        # b_pos_i = -a_proper - (Al + W^2) x_i
        b_pos = -a_proper_local[None, :] - (x3 @ Rot_mat.T)
        # b_cor_i = -2 W v_i
        b_tot = b_pos - 2.0 * (v3 @ W.T)
        f_ni = self.M_full @ b_tot.reshape(-1)
        f_ni_pos = self.M_full @ b_pos.reshape(-1)
        return f_ni, f_ni_pos

    def _build_rotational_tangent_full(self, omega_local: np.ndarray, alpha_local: np.ndarray, c1: float) -> sp.csc_matrix:
        """Exact derivative d(-f_ni)/dx_{n+1} = M_full @ (I_N (x) ([alpha]_x + [omega]_x^2 + 2*c1*[omega]_x))."""
        W = _skew3(omega_local)
        A3 = _skew3(alpha_local) + (W @ W) + (2.0 * c1) * W
        if float(np.max(np.abs(A3))) < 1.0e-14:
            return sp.csc_matrix((self.n_dofs, self.n_dofs))
        B_diag = sp.kron(sp.eye(self.n_nodes, format="csc"), sp.csc_matrix(A3), format="csc")
        return (self.M_full @ B_diag).tocsc()

    def simulate_trajectory(
        self,
        traj: G5TrajectoryInterpolator,
        t_start_s: float,
        t_end_s: float,
        dt_s: float = 0.001,
        onset_ramp_s: float = 0.0,
        tol_force_n: float = 1.0e-6,
        projection_stride: int = 1,
        g_world_mps2: np.ndarray = np.array([0.0, 0.0, -9.81]),
    ) -> dict[str, Any]:
        """Integrate 6-DOF pelvic + 1-DOF hip boundary trajectory from t_start_s to t_end_s."""
        t_wall0 = time.perf_counter()
        n_steps = int(round((t_end_s - t_start_s) / dt_s))
        t_grid = np.linspace(t_start_s, t_start_s + n_steps * dt_s, n_steps + 1)

        s0 = traj.eval_at(t_start_s)
        g_local_init = s0.R_pelvis_world.T @ np.asarray(g_world_mps2, dtype=np.float64)
        ap_quasi_static_init = -g_local_init  # Proper acceleration corresponding to static tilted 1G rest at t_start
        q_init_deg = s0.q_hip_deg

        x_eq_init, st_init = self.solve_initial_equilibrium(
            g_local_init_mps2=g_local_init,
            q_hip_init_deg=q_init_deg,
            tol_force_n=min(tol_force_n * 0.1, 1.0e-7),
        )

        def _ramped_sample(t_val: float) -> G5BoundarySample:
            raw = traj.eval_at(t_val)
            if onset_ramp_s <= 1.0e-12 or (t_val - t_start_s) >= onset_ramp_s:
                return raw
            u = max(0.0, min(1.0, (t_val - t_start_s) / onset_ramp_s))
            lam = 0.5 * (1.0 - math.cos(math.pi * u))
            dlam_dt = 0.5 * (math.pi / onset_ramp_s) * math.sin(math.pi * u)
            d2lam_dt2 = 0.5 * ((math.pi / onset_ramp_s) ** 2) * math.cos(math.pi * u)

            dq = raw.q_hip_deg - q_init_deg
            dq_rad = math.radians(dq)
            q_r = q_init_deg + lam * dq
            qd_r = dlam_dt * dq_rad + lam * raw.qdot_hip_rads
            qdd_r = d2lam_dt2 * dq_rad + 2.0 * dlam_dt * raw.qdot_hip_rads + lam * raw.qddot_hip_rads2
            return G5BoundarySample(
                t_s=t_val,
                a_proper_local_mps2=ap_quasi_static_init + lam * (raw.a_proper_local_mps2 - ap_quasi_static_init),
                omega_local_rads=lam * raw.omega_local_rads,
                alpha_local_rads2=dlam_dt * raw.omega_local_rads + lam * raw.alpha_local_rads2,
                q_hip_deg=q_r,
                qdot_hip_rads=qd_r,
                qddot_hip_rads2=qdd_r,
                x_pelvis_world_m=raw.x_pelvis_world_m,
                R_pelvis_world=raw.R_pelvis_world,
            )

        free = self.free_dofs
        fixed = self.fixed_dofs
        M_ff = self.M_full[free, :][:, free]
        C_ff = self.C_vis[free, :][:, free]

        x_cur = x_eq_init.copy().reshape(-1)
        v_cur = np.zeros(self.n_dofs, dtype=np.float64)
        a_cur = np.zeros(self.n_dofs, dtype=np.float64)

        b0 = _ramped_sample(t_start_s)
        xb0, vb0, ab0 = self.prescribe_base_kinematics(b0.q_hip_deg, b0.qdot_hip_rads, b0.qddot_hip_rads2)
        x_cur.reshape(self.n_nodes, 3)[self.base_node_ids] = xb0
        v_cur.reshape(self.n_nodes, 3)[self.base_node_ids] = vb0
        a_cur.reshape(self.n_nodes, 3)[self.base_node_ids] = ab0

        f_ni0, _ = self.compute_non_inertial_force(
            x_cur, v_cur, b0.a_proper_local_mps2, b0.omega_local_rads, b0.alpha_local_rads2
        )
        # Solve consistent initial free acceleration M_ff a_f0 = (f_ni0 - f_int0 - C_vis v_0 - M_fb a_b0)_f
        rhs_a0 = f_ni0[free] - st_init["f_int"][free] - (self.C_vis @ v_cur)[free] - (self.M_full @ a_cur)[free]
        a_cur[free] = spla.spsolve(M_ff, rhs_a0)

        # Allocate time-series buffers
        n_pts = n_steps + 1
        n_surf = self.skin_node_ids.size
        areas = self.skin_patch_area
        area_tot = float(np.sum(areas))
        reg_masks = [self.skin_region_id == r_i for r_i in range(len(REGION_NAMES))]
        reg_weights = [areas[m] for m in reg_masks]
        reg_wsums = [float(np.sum(w)) for w in reg_weights]

        # Nodal surface displacement histories relative to X_0 (Total-Lagrangian §7.1/§11.4)
        u_s_hist = np.zeros((n_pts, n_surf, 3), dtype=np.float64)
        u_m_hist = np.zeros((n_pts, n_surf, 3), dtype=np.float64)
        u_f_hist = np.zeros((n_pts, n_surf, 3), dtype=np.float64)
        u_slip_mat_hist = np.zeros((n_pts, n_surf, 3), dtype=np.float64)
        u_slip_proj_hist = np.zeros((n_pts, n_surf, 3), dtype=np.float64)

        # Area-weighted RMS instantaneous norms (mm)
        us_rms_t = np.zeros(n_pts)
        um_rms_t = np.zeros(n_pts)
        uf_rms_t = np.zeros(n_pts)
        uslip_mat_rms_t = np.zeros(n_pts)
        uslip_proj_rms_t = np.zeros(n_pts)
        us_norm_mean_t = np.zeros(n_pts)
        u_central_s_m = np.zeros((n_pts, 3))
        u_central_m_m = np.zeros((n_pts, 3))
        u_central_f_m = np.zeros((n_pts, 3))
        u_central_slip_mat_m = np.zeros((n_pts, 3))
        u_central_slip_proj_m = np.zeros((n_pts, 3))

        f_pel_t = np.zeros((n_pts, 3))
        m_pel_t = np.zeros((n_pts, 3))
        f_fem_t = np.zeros((n_pts, 3))
        m_fem_t = np.zeros((n_pts, 3))

        e_kin_m_t = np.zeros(n_pts)
        e_kin_f_t = np.zeros(n_pts)
        e_kin_tot_t = np.zeros(n_pts)
        e_strain_pas_t = np.zeros(n_pts)
        e_strain_m_t = np.zeros(n_pts)
        e_strain_f_t = np.zeros(n_pts)
        p_diss_t = np.zeros(n_pts)
        w_diss_t = np.zeros(n_pts)
        w_act_t = np.zeros(n_pts)
        w_frame_t = np.zeros(n_pts)
        w_base_hip_t = np.zeros(n_pts)
        e_res_t = np.zeros(n_pts)

        j_min_t = np.zeros(n_pts)
        vol_ratio_t = np.zeros(n_pts)
        newton_iters_t = np.zeros(n_pts, dtype=np.int32)
        substeps_t = np.zeros(n_pts, dtype=np.int32)
        res_norm_t = np.zeros(n_pts)

        X0 = self.nodes_ref
        s_ids = self.skin_node_ids
        fm_ids = self.fascia_muscle_node_ids
        fi_ids = self.fat_inner_node_ids
        n_s0 = self.skin_normal_ref
        cmask = reg_masks[1]
        cw = reg_weights[1]
        cws = reg_wsums[1]

        e_kin0 = 0.5 * float(v_cur @ (self.M_full @ v_cur))
        e_pas0 = float(st_init["passive_strain_energy"])
        last_u_proj_tan = np.zeros((n_surf, 3), dtype=np.float64)

        def _record_step(
            idx: int,
            xv: np.ndarray,
            vv: np.ndarray,
            av: np.ndarray,
            st: dict[str, Any],
            bsamp: G5BoundarySample,
            pd_val: float,
            wd_val: float,
            wa_val: float,
            wf_val: float,
            wb_val: float,
            nit: int,
            nsub: int,
            rnorm: float,
        ) -> np.ndarray:
            nonlocal last_u_proj_tan
            x3 = xv.reshape(self.n_nodes, 3)
            u_s = x3[s_ids] - X0[s_ids]
            u_m = x3[fm_ids] - X0[fm_ids]
            u_slip_jump = x3[fi_ids] - x3[fm_ids]
            u_slip_tan = st["interface_slip_tan"]
            u_f_bulk = (x3[s_ids] - x3[fi_ids]) - (X0[s_ids] - X0[fi_ids])
            u_f = u_slip_jump + u_f_bulk

            if (idx % max(1, projection_stride) == 0) or (idx == n_pts - 1):
                proj_pts, _, _ = fast_closest_point_on_triangles(x3[s_ids], x3, self.fascia_tris)
                u_proj_app = proj_pts - x3[fm_ids]
                nm = st["interface_normal"]
                dn_p = np.einsum("ij,ij->i", u_proj_app, nm)
                last_u_proj_tan = u_proj_app - dn_p[:, None] * nm

            u_s_hist[idx] = u_s
            u_m_hist[idx] = u_m
            u_f_hist[idx] = u_f
            u_slip_mat_hist[idx] = u_slip_tan
            u_slip_proj_hist[idx] = last_u_proj_tan

            us_rms_t[idx] = math.sqrt(float(np.sum(areas * np.sum(u_s**2, axis=1)) / area_tot)) * 1.0e3
            um_rms_t[idx] = math.sqrt(float(np.sum(areas * np.sum(u_m**2, axis=1)) / area_tot)) * 1.0e3
            uf_rms_t[idx] = math.sqrt(float(np.sum(areas * np.sum(u_f**2, axis=1)) / area_tot)) * 1.0e3
            uslip_mat_rms_t[idx] = math.sqrt(float(np.sum(areas * np.sum(u_slip_tan**2, axis=1)) / area_tot)) * 1.0e3
            uslip_proj_rms_t[idx] = (
                math.sqrt(float(np.sum(areas * np.sum(last_u_proj_tan**2, axis=1)) / area_tot)) * 1.0e3
            )
            us_n = np.einsum("ij,ij->i", u_s, n_s0)
            us_norm_mean_t[idx] = float(np.sum(areas * us_n) / area_tot) * 1.0e3

            u_central_s_m[idx] = np.sum(cw[:, None] * u_s[cmask], axis=0) / cws
            u_central_m_m[idx] = np.sum(cw[:, None] * u_m[cmask], axis=0) / cws
            u_central_f_m[idx] = np.sum(cw[:, None] * u_f[cmask], axis=0) / cws
            u_central_slip_mat_m[idx] = np.sum(cw[:, None] * u_slip_tan[cmask], axis=0) / cws
            u_central_slip_proj_m[idx] = np.sum(cw[:, None] * last_u_proj_tan[cmask], axis=0) / cws

            f_ni_now, _ = self.compute_non_inertial_force(
                xv, vv, bsamp.a_proper_local_mps2, bsamp.omega_local_rads, bsamp.alpha_local_rads2
            )
            r_sup_vec = (self.M_full @ av) + (self.C_vis @ vv) + st["f_int"] - f_ni_now
            r_sup_3d = r_sup_vec.reshape(self.n_nodes, 3)
            f_on_bone = -r_sup_3d

            pel_ids = self.pelvis_base_node_ids
            fem_ids = self.femur_base_node_ids
            f_pel_t[idx] = np.sum(f_on_bone[pel_ids], axis=0)
            m_pel_t[idx] = np.sum(np.cross(x3[pel_ids], f_on_bone[pel_ids]), axis=0)
            f_fem_t[idx] = np.sum(f_on_bone[fem_ids], axis=0)
            m_fem_t[idx] = np.sum(np.cross(x3[fem_ids], f_on_bone[fem_ids]), axis=0)

            ek_m = 0.5 * float(vv @ (self.M_muscle @ vv))
            ek_f = 0.5 * float(vv @ (self.M_fat @ vv))
            ek_tot = 0.5 * float(vv @ (self.M_full @ vv))
            ep_now = float(st["passive_strain_energy"])

            e_kin_m_t[idx] = ek_m
            e_kin_f_t[idx] = ek_f
            e_kin_tot_t[idx] = ek_tot
            e_strain_pas_t[idx] = ep_now
            e_strain_m_t[idx] = float(st["muscle_strain_energy"])
            e_strain_f_t[idx] = float(st["fat_strain_energy"])
            p_diss_t[idx] = pd_val
            w_diss_t[idx] = wd_val
            w_act_t[idx] = wa_val
            w_frame_t[idx] = wf_val
            w_base_hip_t[idx] = wb_val
            e_res_t[idx] = ((ek_tot - e_kin0) + (ep_now - e_pas0) + wd_val) - (wf_val + wb_val + wa_val)

            j_min_t[idx] = float(st["j_min"])
            vol_ratio_t[idx] = float(st["vol_ratio"])
            newton_iters_t[idx] = int(nit)
            substeps_t[idx] = int(nsub)
            res_norm_t[idx] = float(rnorm)
            return r_sup_vec

        r_sup_prev = _record_step(
            0, x_cur, v_cur, a_cur, st_init, b0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 1,
            float(np.linalg.norm((self.M_full @ a_cur + self.C_vis @ v_cur + st_init["f_int"] - f_ni0)[free])),
        )
        st_prev = st_init
        f_ni_pos_prev = self.compute_non_inertial_force(
            x_cur, v_cur, b0.a_proper_local_mps2, b0.omega_local_rads, b0.alpha_local_rads2
        )[1]

        # Cached SuperLU dynamic Jacobian for main dt_s
        lu_cache: dict[float, Any] = {}
        n_refactorizations = 0

        def _factor_jacobian(
            x_state: np.ndarray,
            h: float,
            bsamp: G5BoundarySample,
            exact_pivoted: bool = False,
            reg_scale: float = 0.0,
        ) -> Any:
            nonlocal n_refactorizations
            c0_h = 4.0 / (h * h)
            c1_h = 2.0 / h
            st_t = self.assemble_unified(x_state, compute_tangent=True)
            if st_t["status"] != 0 or st_t["K_T"] is None:
                raise RuntimeError("Tangent assembly inverted element during Jacobian refactorization")
            K_ff_raw = st_t["K_T"][free, :][:, free]
            n_refactorizations += 1
            if not exact_pivoted:
                K_ff_sym = 0.5 * (K_ff_raw + K_ff_raw.T)
                J_sym = ((c0_h * (1.0 + reg_scale)) * M_ff + c1_h * C_ff + K_ff_sym).tocsc()
                try:
                    return spla.splu(J_sym, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01)
                except Exception:
                    pass
            J_rot_ff = self._build_rotational_tangent_full(bsamp.omega_local_rads, bsamp.alpha_local_rads2, c1_h)[
                free, :
            ][:, free]
            J_ex = ((c0_h * (1.0 + reg_scale)) * M_ff + c1_h * C_ff + K_ff_raw + J_rot_ff).tocsc()
            return spla.splu(J_ex, permc_spec="COLAMD", diag_pivot_thresh=0.1)

        lu_cache[round(dt_s, 9)] = _factor_jacobian(x_cur, dt_s, b0)

        cum_diss = 0.0
        cum_act = 0.0
        cum_frame = 0.0
        cum_base_hip = 0.0

        def _eval_dynamic_state(
            w_inc: np.ndarray,
            x0: np.ndarray,
            v0: np.ndarray,
            a0: np.ndarray,
            u_pred_f: np.ndarray,
            xb1: np.ndarray,
            vb1: np.ndarray,
            ab1: np.ndarray,
            c0_h: float,
            c1_h: float,
            h: float,
            ap1: np.ndarray,
            Rot1_T: np.ndarray,
            W1_2T: np.ndarray,
        ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
            x_vec = x0.copy()
            x_vec.reshape(self.n_nodes, 3)[self.base_node_ids] = xb1
            x_vec[free] = x0[free] + (u_pred_f + w_inc)

            v_vec = np.zeros_like(v0)
            a_vec = np.zeros_like(a0)
            v_vec.reshape(self.n_nodes, 3)[self.base_node_ids] = vb1
            a_vec.reshape(self.n_nodes, 3)[self.base_node_ids] = ab1
            a_vec[free] = a0[free] + c0_h * w_inc
            v_vec[free] = v0[free] + h * a0[free] + c1_h * w_inc

            st_val = self.assemble_unified(x_vec, compute_tangent=False)
            if st_val["status"] != 0:
                return (
                    st_val,
                    x_vec,
                    v_vec,
                    a_vec,
                    np.zeros((self.n_nodes, 3)),
                    np.zeros_like(x_vec),
                    np.zeros(free.size),
                    math.inf,
                )

            x3_t = x_vec.reshape(self.n_nodes, 3)
            v3_t = v_vec.reshape(self.n_nodes, 3)
            b_pos_3d = -ap1[None, :] - (x3_t @ Rot1_T)
            b_tot_flat = (b_pos_3d - (v3_t @ W1_2T)).reshape(-1)
            full_vec = (self.M_full @ (a_vec - b_tot_flat)) + (self.C_vis @ v_vec) + st_val["f_int"]
            res_f = full_vec[free]
            return st_val, x_vec, v_vec, a_vec, b_pos_3d, full_vec, res_f, float(np.linalg.norm(res_f))

        def _advance_substep(
            t0_sub: float,
            h: float,
            x0: np.ndarray,
            v0: np.ndarray,
            a0: np.ndarray,
            st0_sub: dict[str, Any],
            f_ni_pos0: np.ndarray,
            r_sup0: np.ndarray,
        ) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, dict[str, Any], G5BoundarySample, np.ndarray, np.ndarray, int, float]:
            t1_sub = t0_sub + h
            b1 = _ramped_sample(t1_sub)
            xb1, vb1, ab1 = self.prescribe_base_kinematics(b1.q_hip_deg, b1.qdot_hip_rads, b1.qddot_hip_rads2)

            c0_h = 4.0 / (h * h)
            c1_h = 2.0 / h
            is_substep = h < (dt_s * 0.999)
            h_key = round(h, 9)

            W1 = _skew3(b1.omega_local_rads)
            Rot1_T = (_skew3(b1.alpha_local_rads2) + (W1 @ W1)).T
            W1_2T = 2.0 * W1.T
            ap1 = b1.a_proper_local_mps2

            # Cancellation-free Newmark predictor u_pred_f = h*v0 + 0.5*h^2*a0 (w_inc = 0 => a_1 = a_0)
            u_pred_f = h * v0[free] + 0.5 * (h * h) * a0[free]
            w_inc = np.zeros_like(u_pred_f)

            st_try, x_try, v_try, a_try, b_pos_3d, full_vec, res_f, res_norm = _eval_dynamic_state(
                w_inc, x0, v0, a0, u_pred_f, xb1, vb1, ab1, c0_h, c1_h, h, ap1, Rot1_T, W1_2T
            )
            if st_try["status"] != 0:
                w_inc = -u_pred_f.copy()
                st_try, x_try, v_try, a_try, b_pos_3d, full_vec, res_f, res_norm = _eval_dynamic_state(
                    w_inc, x0, v0, a0, u_pred_f, xb1, vb1, ab1, c0_h, c1_h, h, ap1, Rot1_T, W1_2T
                )
                if st_try["status"] != 0:
                    return False, x0, v0, a0, st0_sub, b1, f_ni_pos0, r_sup0, 1, math.inf

            if res_norm <= tol_force_n:
                f_ni_pos1 = self.M_full @ b_pos_3d.reshape(-1)
                return True, x_try, v_try, a_try, st_try, b1, f_ni_pos1, full_vec, 1, res_norm

            res_init = res_norm
            nonmono_used = 0
            force_exact_newton = False

            if h_key not in lu_cache:
                try:
                    lu_h = _factor_jacobian(x_try, h, b1, exact_pivoted=False)
                    lu_cache[h_key] = lu_h
                except Exception:
                    return False, x0, v0, a0, st0_sub, b1, f_ni_pos0, r_sup0, 1, res_norm
            else:
                lu_h = lu_cache[h_key]

            max_iters = 30 if is_substep else 22
            for it in range(1, max_iters + 1):
                if not force_exact_newton:
                    delta_f = lu_h.solve(-res_f)
                    if np.all(np.isfinite(delta_f)):
                        w_cand = w_inc + delta_f
                        st_c, xc, vc, ac, bp_c, fv_c, rf_c, rc = _eval_dynamic_state(
                            w_cand, x0, v0, a0, u_pred_f, xb1, vb1, ab1, c0_h, c1_h, h, ap1, Rot1_T, W1_2T
                        )
                        chord_thresh = 0.88 if it <= 6 else 0.70
                        if st_c["status"] == 0 and (rc <= tol_force_n or rc < chord_thresh * res_norm):
                            w_inc, x_try, st_try, v_try, a_try, b_pos_3d, full_vec, res_f, res_norm = (
                                w_cand, xc, st_c, vc, ac, bp_c, fv_c, rf_c, rc
                            )
                            if res_norm <= tol_force_n:
                                f_ni_pos1 = self.M_full @ b_pos_3d.reshape(-1)
                                return True, x_try, v_try, a_try, st_try, b1, f_ni_pos1, full_vec, it, res_norm
                            continue

                        # Second-Order Correction (SOC) requiring >= 25% two-step reduction
                        if st_c["status"] == 0 and np.isfinite(rc) and rc < 25.0 * max(res_norm, 1.0):
                            delta_soc = lu_h.solve(-rf_c)
                            if np.all(np.isfinite(delta_soc)):
                                w_soc = w_cand + delta_soc
                                st_s, xs, vs, as_, bp_s, fv_s, rf_s, rs = _eval_dynamic_state(
                                    w_soc, x0, v0, a0, u_pred_f, xb1, vb1, ab1, c0_h, c1_h, h, ap1, Rot1_T, W1_2T
                                )
                                if st_s["status"] == 0 and (rs <= tol_force_n or rs < 0.75 * res_norm):
                                    w_inc, x_try, st_try, v_try, a_try, b_pos_3d, full_vec, res_f, res_norm = (
                                        w_soc, xs, st_s, vs, as_, bp_s, fv_s, rf_s, rs
                                    )
                                    if res_norm <= tol_force_n:
                                        f_ni_pos1 = self.M_full @ b_pos_3d.reshape(-1)
                                        return True, x_try, v_try, a_try, st_try, b1, f_ni_pos1, full_vec, it, res_norm
                                    continue

                # Full Newton refactorization at current x_try with SOC-aware backtracking
                accepted_ls = False
                modes_to_try = [(True, 0.0), (True, 0.20), (True, 1.0)] if force_exact_newton else [
                    (False, 0.0),
                    (True, 0.0),
                    (True, 0.20),
                    (True, 1.0),
                ]
                best_nonmono: tuple[float, Any, Any] | None = None

                for use_exact_piv, reg_s in modes_to_try:
                    try:
                        lu_cand = _factor_jacobian(x_try, h, b1, exact_pivoted=use_exact_piv, reg_scale=reg_s)
                    except Exception:
                        continue
                    delta_f = lu_cand.solve(-res_f)
                    if not np.all(np.isfinite(delta_f)):
                        continue

                    alpha_ls = 1.0
                    while alpha_ls >= 1.0 / 64.0:
                        w_cand = w_inc + alpha_ls * delta_f
                        st_c, xc, vc, ac, bp_c, fv_c, rf_c, rc = _eval_dynamic_state(
                            w_cand, x0, v0, a0, u_pred_f, xb1, vb1, ab1, c0_h, c1_h, h, ap1, Rot1_T, W1_2T
                        )
                        if st_c["status"] == 0 and (rc <= tol_force_n or rc < (1.0 - 0.05 * alpha_ls) * res_norm):
                            w_inc, x_try, st_try, v_try, a_try, b_pos_3d, full_vec, res_f, res_norm = (
                                w_cand, xc, st_c, vc, ac, bp_c, fv_c, rf_c, rc
                            )
                            if reg_s == 0.0:
                                lu_h = lu_cand
                                force_exact_newton = False
                                if (not use_exact_piv) and alpha_ls == 1.0:
                                    lu_cache[h_key] = lu_cand
                            else:
                                force_exact_newton = True
                            accepted_ls = True
                            break

                        if st_c["status"] == 0 and np.isfinite(rc) and use_exact_piv and reg_s == 0.0 and alpha_ls == 1.0:
                            if best_nonmono is None or rc < best_nonmono[0]:
                                best_nonmono = (rc, (w_cand, xc, st_c, vc, ac, bp_c, fv_c, rf_c, rc), lu_cand)

                        if alpha_ls == 1.0 and st_c["status"] == 0 and np.isfinite(rc) and rc < 50.0 * max(res_norm, 1.0):
                            delta_soc2 = lu_cand.solve(-rf_c)
                            if np.all(np.isfinite(delta_soc2)):
                                w_soc2 = w_cand + delta_soc2
                                st_s2, xs2, vs2, as2, bp_s2, fv_s2, rf_s2, rs2 = _eval_dynamic_state(
                                    w_soc2, x0, v0, a0, u_pred_f, xb1, vb1, ab1, c0_h, c1_h, h, ap1, Rot1_T, W1_2T
                                )
                                if st_s2["status"] == 0 and (rs2 <= tol_force_n or rs2 < 0.90 * res_norm):
                                    w_inc, x_try, st_try, v_try, a_try, b_pos_3d, full_vec, res_f, res_norm = (
                                        w_soc2, xs2, st_s2, vs2, as2, bp_s2, fv_s2, rf_s2, rs2
                                    )
                                    if reg_s == 0.0:
                                        lu_h = lu_cand
                                        force_exact_newton = False
                                        if not use_exact_piv:
                                            lu_cache[h_key] = lu_cand
                                    else:
                                        force_exact_newton = True
                                    accepted_ls = True
                                    break
                                if st_s2["status"] == 0 and np.isfinite(rs2) and use_exact_piv and reg_s == 0.0:
                                    if best_nonmono is None or rs2 < best_nonmono[0]:
                                        best_nonmono = (rs2, (w_soc2, xs2, st_s2, vs2, as2, bp_s2, fv_s2, rf_s2, rs2), lu_cand)
                        alpha_ls *= 0.5
                    if accepted_ls:
                        break

                if (not accepted_ls) and (best_nonmono is not None) and (nonmono_used < 6):
                    if best_nonmono[0] < 30.0 * max(res_init, 1.0):
                        w_inc, x_try, st_try, v_try, a_try, b_pos_3d, full_vec, res_f, res_norm = best_nonmono[1]
                        lu_h = best_nonmono[2]
                        force_exact_newton = True
                        nonmono_used += 1
                        accepted_ls = True

                if not accepted_ls:
                    return False, x0, v0, a0, st0_sub, b1, f_ni_pos0, r_sup0, it, res_norm
                if res_norm <= tol_force_n:
                    f_ni_pos1 = self.M_full @ b_pos_3d.reshape(-1)
                    return True, x_try, v_try, a_try, st_try, b1, f_ni_pos1, full_vec, it, res_norm

            return False, x0, v0, a0, st0_sub, b1, f_ni_pos0, r_sup0, max_iters, res_norm

        for step_idx in range(n_steps):
            t_s_cur = float(t_grid[step_idx])
            t_target = float(t_grid[step_idx + 1])
            h_cur = t_target - t_s_cur
            t_prog = t_s_cur
            step_iters = 0
            step_subs = 0
            last_pd = 0.0
            last_rnorm = 0.0
            b_end = b0

            while t_prog < t_target - 1.0e-12:
                h_try = min(h_cur, t_target - t_prog)
                ok, x_n, v_n, a_n, st_n, b_n, f_ni_pos_n, r_sup_n, nit, rnorm = _advance_substep(
                    t_prog, h_try, x_cur, v_cur, a_cur, st_prev, f_ni_pos_prev, r_sup_prev
                )
                if not ok:
                    if h_try <= dt_s / 256.0:
                        raise RuntimeError(
                            f"G5 solver failed to converge at t={t_prog:.6f}s ({self.model_id}, a={self.activation}): res={rnorm:.3e} N"
                        )
                    h_cur = h_try * 0.5
                    continue

                if nit <= 5 and h_cur < dt_s:
                    h_cur = min(dt_s, h_cur * 2.0)

                # Midpoint energetics across [t_prog, t_prog + h_try]
                v_mid = 0.5 * (v_cur + v_n)
                pd_sub = float(v_mid @ (self.C_vis @ v_mid))
                cum_diss += h_try * pd_sub

                # Frame non-inertial power (Coriolis power is identically zero: v^T M (-2 W v) == 0)
                f_ni_pos_mid = 0.5 * (f_ni_pos_prev + f_ni_pos_n)
                cum_frame += h_try * float(np.dot(v_mid, f_ni_pos_mid))

                # Prescribed moving femoral base boundary work: v_B^T r_sup_B
                r_sup_mid_B = 0.5 * (r_sup_prev[fixed] + r_sup_n[fixed])
                cum_base_hip += h_try * float(np.dot(v_mid[fixed], r_sup_mid_B))

                # Active muscle fiber contractile work: -sum(Vg * T_act * d_lambda_fib)
                if st_prev["gp_lambda_fib"].size > 0 and st_n["gp_lambda_fib"].size > 0:
                    d_lam = st_n["gp_lambda_fib"] - st_prev["gp_lambda_fib"]
                    vt_mid = 0.5 * (st_prev["gp_Vg_Tact"] + st_n["gp_Vg_Tact"])
                    cum_act += float(-np.sum(vt_mid * d_lam))

                x_cur, v_cur, a_cur = x_n, v_n, a_n
                st_prev = st_n
                f_ni_pos_prev = f_ni_pos_n
                r_sup_prev = r_sup_n
                b_end = b_n
                t_prog += h_try
                step_iters += nit
                step_subs += 1
                last_pd = pd_sub
                last_rnorm = rnorm
                if step_subs == 1 and h_cur < dt_s:
                    h_cur = min(dt_s, h_cur * 2.0)

            _record_step(
                step_idx + 1,
                x_cur,
                v_cur,
                a_cur,
                st_prev,
                b_end,
                last_pd,
                cum_diss,
                cum_act,
                cum_frame,
                cum_base_hip,
                step_iters,
                step_subs,
                last_rnorm,
            )

        summary = self._summarize_window_histories(
            t_grid=t_grid,
            u_s_hist=u_s_hist,
            u_m_hist=u_m_hist,
            u_f_hist=u_f_hist,
            u_slip_mat_hist=u_slip_mat_hist,
            u_slip_proj_hist=u_slip_proj_hist,
            us_rms_t=us_rms_t,
            um_rms_t=um_rms_t,
            uf_rms_t=uf_rms_t,
            uslip_mat_rms_t=uslip_mat_rms_t,
            uslip_proj_rms_t=uslip_proj_rms_t,
            f_pel_t=f_pel_t,
            m_pel_t=m_pel_t,
            f_fem_t=f_fem_t,
            m_fem_t=m_fem_t,
            e_kin_m_t=e_kin_m_t,
            e_kin_f_t=e_kin_f_t,
            e_kin_tot_t=e_kin_tot_t,
            e_strain_pas_t=e_strain_pas_t,
            w_diss_t=w_diss_t,
            p_diss_t=p_diss_t,
            w_act_t=w_act_t,
            w_frame_t=w_frame_t,
            w_base_hip_t=w_base_hip_t,
            e_res_t=e_res_t,
            j_min_t=j_min_t,
            vol_ratio_t=vol_ratio_t,
            newton_iters_t=newton_iters_t,
            substeps_t=substeps_t,
            res_norm_t=res_norm_t,
            n_refactorizations=n_refactorizations,
            wall_s=time.perf_counter() - t_wall0,
        )

        return {
            "summary": summary["global"],
            "regional_summary": summary["regional"],
            "timeseries": {
                "time_s": t_grid,
                "u_s_area_rms_mm": us_rms_t,
                "u_m_area_rms_mm": um_rms_t,
                "u_f_area_rms_mm": uf_rms_t,
                "u_slip_mat_area_rms_mm": uslip_mat_rms_t,
                "u_slip_proj_area_rms_mm": uslip_proj_rms_t,
                "u_s_normal_mean_mm": us_norm_mean_t,
                "u_central_s_m": u_central_s_m,
                "u_central_m_m": u_central_m_m,
                "u_central_f_m": u_central_f_m,
                "u_central_slip_mat_m": u_central_slip_mat_m,
                "u_central_slip_proj_m": u_central_slip_proj_m,
                "f_pelvis_n": f_pel_t,
                "m_pelvis_nm": m_pel_t,
                "f_femur_n": f_fem_t,
                "m_femur_nm": m_fem_t,
                "e_kin_muscle_j": e_kin_m_t,
                "e_kin_fat_j": e_kin_f_t,
                "e_kin_total_j": e_kin_tot_t,
                "e_strain_passive_j": e_strain_pas_t,
                "e_strain_muscle_j": e_strain_m_t,
                "e_strain_fat_j": e_strain_f_t,
                "p_diss_w": p_diss_t,
                "w_diss_j": w_diss_t,
                "w_act_j": w_act_t,
                "w_frame_j": w_frame_t,
                "w_base_hip_j": w_base_hip_t,
                "energy_residual_j": e_res_t,
                "j_min": j_min_t,
                "vol_ratio": vol_ratio_t,
                "newton_iters": newton_iters_t,
                "substeps": substeps_t,
                "residual_force_norm_n": res_norm_t,
            },
            "x_eq_init": x_eq_init,
        }

    def _summarize_window_histories(
        self,
        *,
        t_grid: np.ndarray,
        u_s_hist: np.ndarray,
        u_m_hist: np.ndarray,
        u_f_hist: np.ndarray,
        u_slip_mat_hist: np.ndarray,
        u_slip_proj_hist: np.ndarray,
        us_rms_t: np.ndarray,
        um_rms_t: np.ndarray,
        uf_rms_t: np.ndarray,
        uslip_mat_rms_t: np.ndarray,
        uslip_proj_rms_t: np.ndarray,
        f_pel_t: np.ndarray,
        m_pel_t: np.ndarray,
        f_fem_t: np.ndarray,
        m_fem_t: np.ndarray,
        e_kin_m_t: np.ndarray,
        e_kin_f_t: np.ndarray,
        e_kin_tot_t: np.ndarray,
        e_strain_pas_t: np.ndarray,
        w_diss_t: np.ndarray,
        p_diss_t: np.ndarray,
        w_act_t: np.ndarray,
        w_frame_t: np.ndarray,
        w_base_hip_t: np.ndarray,
        e_res_t: np.ndarray,
        j_min_t: np.ndarray,
        vol_ratio_t: np.ndarray,
        newton_iters_t: np.ndarray,
        substeps_t: np.ndarray,
        res_norm_t: np.ndarray,
        n_refactorizations: int,
        wall_s: float,
    ) -> dict[str, Any]:
        areas = self.skin_patch_area
        n_s0 = self.skin_normal_ref

        # Also compute dynamic fluctuation (time-demeaned over the evaluated window) alongside total wrt X_0!
        du_s_hist = u_s_hist - np.mean(u_s_hist, axis=0, keepdims=True)
        du_m_hist = u_m_hist - np.mean(u_m_hist, axis=0, keepdims=True)
        du_f_hist = u_f_hist - np.mean(u_f_hist, axis=0, keepdims=True)
        du_sl_mat = u_slip_mat_hist - np.mean(u_slip_mat_hist, axis=0, keepdims=True)
        du_sl_prj = u_slip_proj_hist - np.mean(u_slip_proj_hist, axis=0, keepdims=True)

        def _region_metrics(mask: np.ndarray, r_name: str) -> dict[str, Any]:
            w = areas[mask]
            ws = float(np.sum(w))
            us_r = u_s_hist[:, mask, :]
            um_r = u_m_hist[:, mask, :]
            uf_r = u_f_hist[:, mask, :]
            uslm_r = u_slip_mat_hist[:, mask, :]
            uslp_r = u_slip_proj_hist[:, mask, :]

            ms_s = float(np.sum(w * np.mean(np.sum(us_r**2, axis=2), axis=0)) / ws) * 1.0e6
            ms_m = float(np.sum(w * np.mean(np.sum(um_r**2, axis=2), axis=0)) / ws) * 1.0e6
            ms_f = float(np.sum(w * np.mean(np.sum(uf_r**2, axis=2), axis=0)) / ws) * 1.0e6
            ms_slm = float(np.sum(w * np.mean(np.sum(uslm_r**2, axis=2), axis=0)) / ws) * 1.0e6
            ms_slp = float(np.sum(w * np.mean(np.sum(uslp_r**2, axis=2), axis=0)) / ws) * 1.0e6
            cr_mf = float(np.sum(w * np.mean(2.0 * np.sum(um_r * uf_r, axis=2), axis=0)) / ws) * 1.0e6

            # Dynamic AC (mean-subtracted) components
            dus_r = du_s_hist[:, mask, :]
            dum_r = du_m_hist[:, mask, :]
            duf_r = du_f_hist[:, mask, :]
            duslm_r = du_sl_mat[:, mask, :]
            duslp_r = du_sl_prj[:, mask, :]
            dms_s = float(np.sum(w * np.mean(np.sum(dus_r**2, axis=2), axis=0)) / ws) * 1.0e6
            dms_m = float(np.sum(w * np.mean(np.sum(dum_r**2, axis=2), axis=0)) / ws) * 1.0e6
            dms_f = float(np.sum(w * np.mean(np.sum(duf_r**2, axis=2), axis=0)) / ws) * 1.0e6
            dms_slm = float(np.sum(w * np.mean(np.sum(duslm_r**2, axis=2), axis=0)) / ws) * 1.0e6
            dms_slp = float(np.sum(w * np.mean(np.sum(duslp_r**2, axis=2), axis=0)) / ws) * 1.0e6
            dcr_mf = float(np.sum(w * np.mean(2.0 * np.sum(dum_r * duf_r, axis=2), axis=0)) / ws) * 1.0e6

            us_n_r = np.einsum("tij,ij->ti", us_r, n_s0[mask]) * 1.0e3
            dus_n_r = us_n_r - np.mean(us_n_r, axis=0, keepdims=True)
            norm_rms_mm = math.sqrt(float(np.sum(w * np.mean(us_n_r**2, axis=0)) / ws))
            dyn_norm_rms_mm = math.sqrt(float(np.sum(w * np.mean(dus_n_r**2, axis=0)) / ws))

            # Time-varying regional area-RMS norms for peak & peak-time extraction
            reg_us_t = np.sqrt(np.sum(w[None, :] * np.sum(us_r**2, axis=2), axis=1) / ws) * 1.0e3
            reg_uf_t = np.sqrt(np.sum(w[None, :] * np.sum(uf_r**2, axis=2), axis=1) / ws) * 1.0e3
            reg_slm_t = np.sqrt(np.sum(w[None, :] * np.sum(uslm_r**2, axis=2), axis=1) / ws) * 1.0e3
            reg_slp_t = np.sqrt(np.sum(w[None, :] * np.sum(uslp_r**2, axis=2), axis=1) / ws) * 1.0e3
            i_pk_s = int(np.argmax(reg_us_t))
            i_pk_f = int(np.argmax(reg_uf_t))
            i_pk_slm = int(np.argmax(reg_slm_t))

            row: dict[str, Any] = {
                "region": r_name,
                "area_cm2": ws * 1.0e4,
                "u_s_rms_mm": math.sqrt(max(ms_s, 0.0)),
                "u_m_rms_mm": math.sqrt(max(ms_m, 0.0)),
                "u_f_rms_mm": math.sqrt(max(ms_f, 0.0)),
                "u_slip_mat_rms_mm": math.sqrt(max(ms_slm, 0.0)),
                "u_slip_proj_apparent_rms_mm": math.sqrt(max(ms_slp, 0.0)),
                "rel_ratio_uf_over_us": math.sqrt(ms_f / ms_s) if ms_s > 1.0e-18 else 0.0,
                "ms_u_s_mm2": ms_s,
                "ms_u_m_mm2": ms_m,
                "ms_u_f_mm2": ms_f,
                "cross_2um_uf_mm2": cr_mf,
                "identity_ms_residual_mm2": abs(ms_s - (ms_m + ms_f + cr_mf)),
                "dyn_u_s_rms_mm": math.sqrt(max(dms_s, 0.0)),
                "dyn_u_m_rms_mm": math.sqrt(max(dms_m, 0.0)),
                "dyn_u_f_rms_mm": math.sqrt(max(dms_f, 0.0)),
                "dyn_u_slip_mat_rms_mm": math.sqrt(max(dms_slm, 0.0)),
                "dyn_u_slip_proj_apparent_rms_mm": math.sqrt(max(dms_slp, 0.0)),
                "dyn_rel_ratio_uf_over_us": math.sqrt(dms_f / dms_s) if dms_s > 1.0e-18 else 0.0,
                "dyn_ms_u_s_mm2": dms_s,
                "dyn_ms_u_m_mm2": dms_m,
                "dyn_ms_u_f_mm2": dms_f,
                "dyn_cross_2um_uf_mm2": dcr_mf,
                "normal_bulge_s_rms_mm": norm_rms_mm,
                "dyn_normal_bulge_s_rms_mm": dyn_norm_rms_mm,
                "u_s_peak_mm": float(reg_us_t[i_pk_s]),
                "u_s_peak_time_s": float(t_grid[i_pk_s]),
                "u_f_peak_mm": float(reg_uf_t[i_pk_f]),
                "u_f_peak_time_s": float(t_grid[i_pk_f]),
                "u_slip_mat_peak_mm": float(reg_slm_t[i_pk_slm]),
                "u_slip_mat_peak_time_s": float(t_grid[i_pk_slm]),
                "u_slip_proj_apparent_peak_mm": float(np.max(reg_slp_t)),
            }
            for ax_i, ax_lbl in enumerate(("x", "y", "z")):
                row[f"u_s_{ax_lbl}_rms_mm"] = math.sqrt(
                    float(np.sum(w * np.mean(us_r[:, :, ax_i] ** 2, axis=0)) / ws)
                ) * 1.0e3
                row[f"u_m_{ax_lbl}_rms_mm"] = math.sqrt(
                    float(np.sum(w * np.mean(um_r[:, :, ax_i] ** 2, axis=0)) / ws)
                ) * 1.0e3
                row[f"u_f_{ax_lbl}_rms_mm"] = math.sqrt(
                    float(np.sum(w * np.mean(uf_r[:, :, ax_i] ** 2, axis=0)) / ws)
                ) * 1.0e3
                row[f"dyn_u_s_{ax_lbl}_rms_mm"] = math.sqrt(
                    float(np.sum(w * np.mean(dus_r[:, :, ax_i] ** 2, axis=0)) / ws)
                ) * 1.0e3
                row[f"dyn_u_f_{ax_lbl}_rms_mm"] = math.sqrt(
                    float(np.sum(w * np.mean(duf_r[:, :, ax_i] ** 2, axis=0)) / ws)
                ) * 1.0e3
            return row

        regional_rows = [_region_metrics(np.ones(self.skin_node_ids.size, dtype=bool), "all")]
        for r_i, r_name in enumerate(REGION_NAMES):
            regional_rows.append(_region_metrics(self.skin_region_id == r_i, r_name))

        g_base = dict(regional_rows[0])
        g_base.pop("region")

        f_pel_mag = np.linalg.norm(f_pel_t, axis=1)
        m_pel_mag = np.linalg.norm(m_pel_t, axis=1)
        f_fem_mag = np.linalg.norm(f_fem_t, axis=1)
        m_fem_mag = np.linalg.norm(m_fem_t, axis=1)
        f_tot_t = f_pel_t + f_fem_t
        m_tot_t = m_pel_t + m_fem_t
        f_tot_mag = np.linalg.norm(f_tot_t, axis=1)
        m_tot_mag = np.linalg.norm(m_tot_t, axis=1)

        df_pel = f_pel_t - np.mean(f_pel_t, axis=0, keepdims=True)
        dm_pel = m_pel_t - np.mean(m_pel_t, axis=0, keepdims=True)
        df_fem = f_fem_t - np.mean(f_fem_t, axis=0, keepdims=True)
        dm_fem = m_fem_t - np.mean(m_fem_t, axis=0, keepdims=True)
        df_tot = f_tot_t - np.mean(f_tot_t, axis=0, keepdims=True)

        i_fp = int(np.argmax(f_pel_mag))
        i_mp = int(np.argmax(m_pel_mag))
        i_ff = int(np.argmax(f_fem_mag))
        i_mf = int(np.argmax(m_fem_mag))
        i_ft = int(np.argmax(f_tot_mag))
        i_jm = int(np.argmin(j_min_t))

        # Relative energy balance error scaled by total cumulative mechanical work throughput
        work_scale = max(
            float(w_diss_t[-1])
            + float(np.max(np.abs(w_frame_t)))
            + float(np.max(np.abs(w_base_hip_t)))
            + float(np.max(np.abs(w_act_t)))
            + float(np.max(e_kin_tot_t)),
            1.0e-9,
        )

        g_base.update(
            {
                "model_id": self.model_id,
                "activation": self.activation,
                "total_mass_kg": self.total_mass_kg,
                "free_mass_kg": self.free_mass_kg,
                "t_start_s": float(t_grid[0]),
                "t_end_s": float(t_grid[-1]),
                "duration_s": float(t_grid[-1] - t_grid[0]),
                "n_steps": int(t_grid.size - 1),
                "f_pelvis_rms_n": float(np.sqrt(np.mean(f_pel_mag**2))),
                "f_pelvis_dyn_rms_n": float(np.sqrt(np.mean(np.sum(df_pel**2, axis=1)))),
                "f_pelvis_peak_n": float(f_pel_mag[i_fp]),
                "f_pelvis_peak_time_s": float(t_grid[i_fp]),
                "m_pelvis_rms_nm": float(np.sqrt(np.mean(m_pel_mag**2))),
                "m_pelvis_dyn_rms_nm": float(np.sqrt(np.mean(np.sum(dm_pel**2, axis=1)))),
                "m_pelvis_peak_nm": float(m_pel_mag[i_mp]),
                "m_pelvis_peak_time_s": float(t_grid[i_mp]),
                "f_femur_rms_n": float(np.sqrt(np.mean(f_fem_mag**2))),
                "f_femur_dyn_rms_n": float(np.sqrt(np.mean(np.sum(df_fem**2, axis=1)))),
                "f_femur_peak_n": float(f_fem_mag[i_ff]),
                "f_femur_peak_time_s": float(t_grid[i_ff]),
                "m_femur_rms_nm": float(np.sqrt(np.mean(m_fem_mag**2))),
                "m_femur_dyn_rms_nm": float(np.sqrt(np.mean(np.sum(dm_fem**2, axis=1)))),
                "m_femur_peak_nm": float(m_fem_mag[i_mf]),
                "m_femur_peak_time_s": float(t_grid[i_mf]),
                "f_total_skeleton_rms_n": float(np.sqrt(np.mean(f_tot_mag**2))),
                "f_total_skeleton_dyn_rms_n": float(np.sqrt(np.mean(np.sum(df_tot**2, axis=1)))),
                "f_total_skeleton_peak_n": float(f_tot_mag[i_ft]),
                "f_total_skeleton_peak_time_s": float(t_grid[i_ft]),
                "m_total_skeleton_rms_nm": float(np.sqrt(np.mean(m_tot_mag**2))),
                "e_kin_muscle_mean_j": float(np.mean(e_kin_m_t)),
                "e_kin_muscle_peak_j": float(np.max(e_kin_m_t)),
                "e_kin_fat_mean_j": float(np.mean(e_kin_f_t)),
                "e_kin_fat_peak_j": float(np.max(e_kin_f_t)),
                "e_strain_passive_mean_j": float(np.mean(e_strain_pas_t)),
                "e_strain_passive_peak_j": float(np.max(e_strain_pas_t)),
                "w_diss_total_j": float(w_diss_t[-1]),
                "min_p_diss_w": float(np.min(p_diss_t)),
                "w_act_net_j": float(w_act_t[-1]),
                "w_frame_net_j": float(w_frame_t[-1]),
                "w_base_hip_net_j": float(w_base_hip_t[-1]),
                "energy_residual_final_j": float(e_res_t[-1]),
                "energy_residual_max_abs_j": float(np.max(np.abs(e_res_t))),
                "energy_residual_rel_to_throughput": float(np.max(np.abs(e_res_t)) / work_scale),
                "j_min_overall": float(j_min_t[i_jm]),
                "j_min_time_s": float(t_grid[i_jm]),
                "vol_ratio_max_dev": float(np.max(np.abs(vol_ratio_t - 1.0))),
                "newton_iters_mean": float(np.mean(newton_iters_t[1:])) if t_grid.size > 1 else 0.0,
                "newton_iters_max": int(np.max(newton_iters_t)),
                "substeps_total": int(np.sum(substeps_t[1:])) if t_grid.size > 1 else 0,
                "substeps_max_per_step": int(np.max(substeps_t)),
                "lu_refactorizations": int(n_refactorizations),
                "max_converged_force_residual_n": float(np.max(res_norm_t)),
                "wall_time_s": float(wall_s),
            }
        )
        return {"global": g_base, "regional": regional_rows}
