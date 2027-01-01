"""3D Total-Lagrangian Finite-Strain FEM Solver (G0 Static, G1 Modal, Harmonic & Free-Decay).

Extends the numerical architecture of FlexStudy (v08-v010) to 3D locking-free Hex8-Fbar elements
with exact analytical gradient/tangent assembly, damped Newton-Raphson + load bisection,
generalized sparse eigenproblem + directional modal effective mass, and unconditionally stable
trapezoidal Newmark-beta viscoelastic time integration.
"""

from __future__ import annotations
import ctypes
from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Dict, Optional
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from glute_study.v01.geometry.glute_geometry import REGION_NAMES
from glute_study.v01.materials.constitutive import ModelMaterialConfig
from glute_study.v01.meshes.mesh_generator import GlutealMesh3D


def _load_cpp_kernel() -> ctypes.CDLL:
    here = Path(__file__).resolve().parent
    src = here / "fem3d_core.cpp"
    so = here / "_fem3d_core.so"
    if (not so.exists()) or (src.stat().st_mtime > so.stat().st_mtime):
        subprocess.run(
            ["g++", "-O3", "-Wall", "-Wextra", "-shared", "-fPIC", str(src), "-o", str(so)],
            check=True,
        )
    lib = ctypes.CDLL(str(so))

    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int32)

    lib.assemble_hex8.argtypes = [
        ctypes.c_int, ctypes.c_int,
        dp, dp, ip, dp, dp,
        ctypes.c_int, ctypes.c_int,
        dp, dp, dp, dp, dp, dp, dp, dp, dp, dp,
    ]
    lib.assemble_hex8.restype = ctypes.c_int

    lib.assemble_hex8_mass.argtypes = [
        ctypes.c_int, dp, ip, dp, dp, dp,
    ]
    lib.assemble_hex8_mass.restype = ctypes.c_int

    lib.assemble_tet4.argtypes = [
        ctypes.c_int, ctypes.c_int,
        dp, dp, ip, dp, dp, ctypes.c_int,
        dp, dp, dp,
    ]
    lib.assemble_tet4.restype = ctypes.c_int
    return lib


_LIB = _load_cpp_kernel()


@dataclass
class AssemblyState3D:
    strain_energy: float
    f_int: np.ndarray                # (3*N,)
    K_T: Optional[sp.csc_matrix]     # (3*N, 3*N)
    elem_energy: np.ndarray          # (E,)
    elem_vol_ref: np.ndarray         # (E,)
    elem_vol_cur: np.ndarray         # (E,)
    elem_j_min: np.ndarray           # (E,)
    elem_j_max: np.ndarray           # (E,)
    elem_vm: np.ndarray              # (E,) von Mises Cauchy stress [Pa]
    elem_cauchy: np.ndarray          # (E, 6)
    status: int                      # 0 = OK, 1 = inverted element, -1 = degenerate


@dataclass
class StaticEquilibriumResult:
    x_eq: np.ndarray                 # (N, 3) converged equilibrium positions [m]
    u_eq: np.ndarray                 # (N, 3) displacement X_eq - X_ref [m]
    newton_iters: int
    residual_force_norm_n: float
    total_mass_kg: float
    muscle_mass_kg: float
    fat_mass_kg: float
    vol_ratio: float                 # V_cur / V_ref
    j_min: float
    j_max: float
    strain_energy_j: float
    muscle_strain_energy_j: float
    fat_strain_energy_j: float
    f_react_pelvis_n: np.ndarray     # (3,) force exerted BY soft tissue ON pelvis [N] (or support reaction)
    m_react_pelvis_nm: np.ndarray    # (3,) moment about origin [N*m]
    f_react_femur_n: np.ndarray      # (3,)
    m_react_femur_nm: np.ndarray     # (3,)
    force_balance_err_n: float
    moment_balance_err_nm: float
    elem_vm_pa: np.ndarray
    decomposition: Dict[str, dict]   # Global & 5-region u_s, u_m, u_f metrics


@dataclass
class ModalAnalysisResult:
    freqs_hz: np.ndarray             # (K,)
    omegas_rad_s: np.ndarray         # (K,)
    modes_full: np.ndarray           # (K, N, 3) mass-normalized mode shapes
    modal_eff_mass_kg: np.ndarray    # (K, 3) along X (AP), Y (ML), Z (SI)
    free_mass_kg: float
    modal_mass_fraction: np.ndarray  # (K, 3) fraction of free_mass_kg
    region_mode_amp: np.ndarray      # (K, 5) area-RMS amplitude per surface region
    region_rel_ratio: np.ndarray     # (K, 5) RMS(|u_f|) / RMS(|u_s|) per mode & region
    harmonic_freqs_hz: np.ndarray    # (F,)
    dyn_eff_mass_kg: np.ndarray      # (F, 3) |M_dyn(omega)| along X, Y, Z [kg]
    surface_frf_gain: np.ndarray     # (F, 3) central surface transmissibility gain
    surface_frf_phase_deg: np.ndarray # (F, 3) phase lag [deg]


@dataclass
class FreeDecayResult:
    t_s: np.ndarray                  # (T,)
    u_central_s_m: np.ndarray        # (T, 3) central region mean u_s(t) relative to 1G eq [m]
    u_central_m_m: np.ndarray        # (T, 3) central region mean u_m(t) relative to 1G eq [m]
    u_central_f_m: np.ndarray        # (T, 3) central region mean u_f(t) relative to 1G eq [m]
    e_kin_muscle_j: np.ndarray       # (T,)
    e_kin_fat_j: np.ndarray          # (T,)
    e_strain_muscle_j: np.ndarray    # (T,)
    e_strain_fat_j: np.ndarray       # (T,)
    e_grav_j: np.ndarray             # (T,)
    p_diss_w: np.ndarray             # (T,) instantaneous viscoelastic dissipation rate [W] (>= 0)
    w_diss_j: np.ndarray             # (T,) cumulative dissipated work [J]
    f_react_pelvis_n: np.ndarray     # (T, 3)
    f_react_femur_n: np.ndarray      # (T, 3)
    energy_balance_rel_err: float
    min_dissipation_rate_w: float
    region_dynamic_rms: Dict[str, dict]


class FEM3DSolver:
    """3D Total-Lagrangian FEM model for Hex8-Fbar, Hex8-Full, and Tet4 meshes."""

    def __init__(
        self,
        nodes_ref: np.ndarray,
        elements: np.ndarray,
        elem_type: str,
        elem_mu: np.ndarray,
        elem_kappa: np.ndarray,
        elem_rho: np.ndarray,
        elem_eta_s: np.ndarray,
        fixed_node_ids: np.ndarray,
        elem_layer: Optional[np.ndarray] = None,
        glute_mesh: Optional[GlutealMesh3D] = None,
    ):
        self.nodes_ref = np.ascontiguousarray(nodes_ref, dtype=np.float64)
        self.elements = np.ascontiguousarray(elements, dtype=np.int32)
        self.elem_type = elem_type
        self.n_nodes = self.nodes_ref.shape[0]
        self.n_elems = self.elements.shape[0]
        self.n_dofs = 3 * self.n_nodes

        self.elem_mu = np.ascontiguousarray(elem_mu, dtype=np.float64)
        self.elem_kappa = np.ascontiguousarray(elem_kappa, dtype=np.float64)
        self.elem_rho = np.ascontiguousarray(elem_rho, dtype=np.float64)
        self.elem_eta_s = np.ascontiguousarray(elem_eta_s, dtype=np.float64)
        self.elem_layer = (
            np.zeros(self.n_elems, dtype=np.int32)
            if elem_layer is None
            else np.ascontiguousarray(elem_layer, dtype=np.int32)
        )
        self.glute_mesh = glute_mesh

        self.fixed_node_ids = np.unique(np.asarray(fixed_node_ids, dtype=np.int32))
        fixed_dofs = np.hstack([3 * self.fixed_node_ids + d for d in range(3)])
        fixed_dofs.sort()
        self.fixed_dofs = fixed_dofs
        mask = np.ones(self.n_dofs, dtype=bool)
        mask[self.fixed_dofs] = False
        self.free_dofs = np.nonzero(mask)[0]

        # Precompute sparse COO row/col pattern once
        n_loc = 24 if self.elem_type in ("hex8_fbar", "hex8_full") else 12
        nodes_per_el = 8 if n_loc == 24 else 4
        edofs = np.empty((self.n_elems, n_loc), dtype=np.int32)
        for a in range(nodes_per_el):
            edofs[:, 3 * a + 0] = 3 * self.elements[:, a] + 0
            edofs[:, 3 * a + 1] = 3 * self.elements[:, a] + 1
            edofs[:, 3 * a + 2] = 3 * self.elements[:, a] + 2
        rows = np.repeat(edofs, n_loc, axis=1).reshape(-1)
        cols = np.tile(edofs, (1, n_loc)).reshape(-1)
        self._coo_rows = rows
        self._coo_cols = cols
        self._n_loc2 = n_loc * n_loc

        # Assemble consistent mass matrix M, layer-specific M_muscle / M_fat, and C_vis
        self.M_full, self.nodal_mass, self.M_muscle, self.M_fat = self._build_mass_matrices()
        self.total_mass_kg = float(np.sum(self.nodal_mass))
        self.free_mass_kg = float(np.sum(self.nodal_mass[np.setdiff1d(np.arange(self.n_nodes), self.fixed_node_ids)]))
        self.C_vis_full = self._build_viscoelastic_damping_matrix()

    @classmethod
    def from_gluteal_mesh(cls, mesh: GlutealMesh3D, mat_cfg: ModelMaterialConfig) -> "FEM3DSolver":
        is_m = mesh.elem_layer == 0
        mu = np.where(is_m, mat_cfg.muscle.mu_inf, mat_cfg.fat.mu_inf)
        kappa = np.where(is_m, mat_cfg.muscle.kappa, mat_cfg.fat.kappa)
        rho = np.where(is_m, mat_cfg.muscle.density, mat_cfg.fat.density)
        eta_s = np.where(is_m, mat_cfg.muscle.eta_visco_s, mat_cfg.fat.eta_visco_s)
        return cls(
            nodes_ref=mesh.nodes_ref,
            elements=mesh.elements,
            elem_type=mesh.elem_type,
            elem_mu=mu,
            elem_kappa=kappa,
            elem_rho=rho,
            elem_eta_s=eta_s,
            fixed_node_ids=mesh.base_node_ids,
            elem_layer=mesh.elem_layer,
            glute_mesh=mesh,
        )

    def _build_mass_matrices(self) -> tuple[sp.csc_matrix, np.ndarray, sp.csc_matrix, sp.csc_matrix]:
        if self.elem_type in ("hex8_fbar", "hex8_full"):
            m_vals = np.zeros(self.n_elems * 576, dtype=np.float64)
            nodal_m = np.zeros(self.n_nodes, dtype=np.float64)
            rc = _LIB.assemble_hex8_mass(
                self.n_elems,
                self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.elements.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.elem_rho.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                m_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                nodal_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc != 0:
                raise RuntimeError(f"Mass assembly failed with code {rc}")
            M_full = sp.csc_matrix((m_vals, (self._coo_rows, self._coo_cols)), shape=(self.n_dofs, self.n_dofs))

            is_m_block = np.repeat(self.elem_layer == 0, 576)
            m_vals_m = np.where(is_m_block, m_vals, 0.0)
            m_vals_f = np.where(~is_m_block, m_vals, 0.0)
            M_m = sp.csc_matrix((m_vals_m, (self._coo_rows, self._coo_cols)), shape=(self.n_dofs, self.n_dofs))
            M_f = sp.csc_matrix((m_vals_f, (self._coo_rows, self._coo_cols)), shape=(self.n_dofs, self.n_dofs))
            return M_full, nodal_m, M_m, M_f
        else:
            # Lumped/consistent mass for Tet4 validation benchmark
            nodal_m = np.zeros(self.n_nodes, dtype=np.float64)
            v1 = self.nodes_ref[self.elements[:, 1]] - self.nodes_ref[self.elements[:, 0]]
            v2 = self.nodes_ref[self.elements[:, 2]] - self.nodes_ref[self.elements[:, 0]]
            v3 = self.nodes_ref[self.elements[:, 3]] - self.nodes_ref[self.elements[:, 0]]
            vols = np.einsum("ij,ij->i", np.cross(v1, v2), v3) / 6.0
            for e in range(self.n_elems):
                dm = self.elem_rho[e] * vols[e] * 0.25
                for a in range(4):
                    nodal_m[self.elements[e, a]] += dm
            diag_m = np.repeat(nodal_m, 3)
            M_full = sp.diags(diag_m, format="csc")
            return M_full, nodal_m, M_full, sp.csc_matrix((self.n_dofs, self.n_dofs))

    def _build_viscoelastic_damping_matrix(self) -> sp.csc_matrix:
        """Assemble strictly positive-semidefinite Kelvin-Voigt viscoelastic matrix C_vis = sum_e tau_{d,e} K_{0,e}."""
        if np.all(self.elem_eta_s == 0.0):
            return sp.csc_matrix((self.n_dofs, self.n_dofs))
        # Purely isochoric (deviatoric) viscoelasticity: biological soft-tissue relaxation is
        # governed by shear distortion (kappa_vis = 0), avoiding parasitic volumetric damping at finite strain.
        mu_vis = self.elem_eta_s * self.elem_mu
        kappa_vis = np.zeros_like(self.elem_kappa)
        n_vals = self.n_elems * self._n_loc2
        k_vals = np.zeros(n_vals, dtype=np.float64)
        e_out = ctypes.c_double(0.0)
        f_out = np.zeros(self.n_dofs, dtype=np.float64)

        if self.elem_type in ("hex8_fbar", "hex8_full"):
            ee = np.zeros(self.n_elems, dtype=np.float64)
            vr = np.zeros(self.n_elems, dtype=np.float64)
            vc = np.zeros(self.n_elems, dtype=np.float64)
            jmin = np.zeros(self.n_elems, dtype=np.float64)
            jmax = np.zeros(self.n_elems, dtype=np.float64)
            vm = np.zeros(self.n_elems, dtype=np.float64)
            cs = np.zeros(self.n_elems * 6, dtype=np.float64)
            fbar = 1 if self.elem_type == "hex8_fbar" else 0
            _LIB.assemble_hex8(
                self.n_nodes, self.n_elems,
                self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.elements.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                mu_vis.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                kappa_vis.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                fbar, 1,
                ctypes.byref(e_out),
                f_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                k_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ee.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                jmin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                jmax.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                cs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        else:
            _LIB.assemble_tet4(
                self.n_nodes, self.n_elems,
                self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.elements.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                mu_vis.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                kappa_vis.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1,
                ctypes.byref(e_out),
                f_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                k_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        C = sp.csc_matrix((k_vals, (self._coo_rows, self._coo_cols)), shape=(self.n_dofs, self.n_dofs))
        return 0.5 * (C + C.T)

    def assemble(self, x_cur: np.ndarray, compute_tangent: bool = True) -> AssemblyState3D:
        x_flat = np.ascontiguousarray(x_cur.reshape(-1), dtype=np.float64)
        e_out = ctypes.c_double(0.0)
        f_int = np.zeros(self.n_dofs, dtype=np.float64)
        k_vals = np.zeros(self.n_elems * self._n_loc2, dtype=np.float64) if compute_tangent else None
        k_ptr = k_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if compute_tangent else ctypes.POINTER(ctypes.c_double)()

        ee = np.zeros(self.n_elems, dtype=np.float64)
        vr = np.zeros(self.n_elems, dtype=np.float64)
        vc = np.zeros(self.n_elems, dtype=np.float64)
        jmin = np.zeros(self.n_elems, dtype=np.float64)
        jmax = np.zeros(self.n_elems, dtype=np.float64)
        vm = np.zeros(self.n_elems, dtype=np.float64)
        cs = np.zeros(self.n_elems * 6, dtype=np.float64)

        if self.elem_type in ("hex8_fbar", "hex8_full"):
            fbar = 1 if self.elem_type == "hex8_fbar" else 0
            rc = _LIB.assemble_hex8(
                self.n_nodes, self.n_elems,
                self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                x_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.elements.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.elem_mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.elem_kappa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                fbar, 1 if compute_tangent else 0,
                ctypes.byref(e_out),
                f_int.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                k_ptr,
                ee.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                jmin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                jmax.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                cs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        else:
            rc = _LIB.assemble_tet4(
                self.n_nodes, self.n_elems,
                self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                x_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.elements.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.elem_mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.elem_kappa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1 if compute_tangent else 0,
                ctypes.byref(e_out),
                f_int.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                k_ptr,
            )

        K_T = None
        if rc == 0 and compute_tangent:
            K_T = sp.csc_matrix((k_vals, (self._coo_rows, self._coo_cols)), shape=(self.n_dofs, self.n_dofs))

        return AssemblyState3D(
            strain_energy=float(e_out.value) if rc == 0 else np.inf,
            f_int=f_int,
            K_T=K_T,
            elem_energy=ee,
            elem_vol_ref=vr,
            elem_vol_cur=vc,
            elem_j_min=jmin,
            elem_j_max=jmax,
            elem_vm=vm,
            elem_cauchy=cs.reshape(self.n_elems, 6),
            status=rc,
        )

    def gravity_force_vector(self, g_vec: np.ndarray) -> np.ndarray:
        """Compute consistent external body force f_grav = M * (1_N x g_vec)."""
        g_field = np.tile(np.asarray(g_vec, dtype=np.float64).reshape(1, 3), (self.n_nodes, 1)).reshape(-1)
        return self.M_full @ g_field

    def solve_static_equilibrium(
        self,
        g_vec: np.ndarray,
        f_ext_extra: Optional[np.ndarray] = None,
        x_init: Optional[np.ndarray] = None,
        tol_force_n: float = 1e-8,
        max_iters: int = 40,
        load_steps: int = 2,
    ) -> StaticEquilibriumResult:
        """Solve Total-Lagrangian static equilibrium via damped Newton-Raphson + Armijo backtracking."""
        f_target = self.gravity_force_vector(g_vec)
        if f_ext_extra is not None:
            f_target = f_target + np.asarray(f_ext_extra, dtype=np.float64).reshape(-1)

        x = self.nodes_ref.copy().reshape(-1) if x_init is None else x_init.copy().reshape(-1)
        free = self.free_dofs
        eye_free = sp.eye(free.size, format="csc")
        total_iters = 0

        for step_idx in range(1, load_steps + 1):
            lam = step_idx / float(load_steps)
            f_ext = lam * f_target

            for it in range(max_iters):
                st = self.assemble(x, compute_tangent=True)
                if st.status != 0:
                    raise RuntimeError(f"Inverted element encountered at start of Newton iter {it} (status={st.status})")
                grad_free = st.f_int[free] - f_ext[free]
                res_norm = float(np.linalg.norm(grad_free))
                if res_norm <= tol_force_n:
                    break
                total_iters += 1

                E0 = st.strain_energy - float(np.dot(f_ext, x - self.nodes_ref.reshape(-1)))
                K_ff = st.K_T[free, :][:, free]

                # Damped Newton with Levenberg-Marquardt fallback + Armijo backtracking (FlexStudy v08 heritage)
                step_accepted = False
                for reg in (0.0, 1e-2, 1e0, 1e2, 1e4):
                    try:
                        dx_free = spla.spsolve(K_ff + reg * eye_free, -grad_free)
                    except Exception:
                        continue
                    if not np.all(np.isfinite(dx_free)):
                        continue
                    slope = float(np.dot(grad_free, dx_free))
                    if slope >= 0.0:
                        continue

                    alpha = 1.0
                    while alpha >= 1e-6:
                        x_try = x.copy()
                        x_try[free] += alpha * dx_free
                        st_try = self.assemble(x_try, compute_tangent=False)
                        if st_try.status == 0:
                            E_try = st_try.strain_energy - float(np.dot(f_ext, x_try - self.nodes_ref.reshape(-1)))
                            res_try = float(np.linalg.norm(st_try.f_int[free] - f_ext[free]))
                            energy_ok = E_try <= E0 + 1e-4 * alpha * slope + 1e-13 * max(abs(E0), 1.0)
                            residual_ok = res_try <= (1.0 - 0.1 * alpha) * res_norm
                            if energy_ok or residual_ok:
                                x = x_try
                                step_accepted = True
                                break
                        alpha *= 0.5
                    if step_accepted:
                        break

                if not step_accepted:
                    raise RuntimeError(f"Newton line search stalled at load step {step_idx}, residual={res_norm:.3e} N")

        # Final equilibrium diagnostic evaluation
        st_fin = self.assemble(x, compute_tangent=False)
        res_fin = float(np.linalg.norm(st_fin.f_int[free] - f_target[free]))
        x_3d = x.reshape(self.n_nodes, 3)
        u_3d = x_3d - self.nodes_ref

        # Reaction forces: support reaction exerted BY bone ON soft tissue is r_support = f_int - f_target
        # Force transmitted BY soft tissue ONTO bone is f_trans = -r_support = f_target - f_int
        r_support = (st_fin.f_int - f_target).reshape(self.n_nodes, 3)
        f_trans_on_bone = -r_support

        if self.glute_mesh is not None:
            b_ids = self.glute_mesh.base_node_ids
            is_fem = self.glute_mesh.base_attachment_id == 1
            pel_ids = b_ids[~is_fem]
            fem_ids = b_ids[is_fem]
        else:
            pel_ids = self.fixed_node_ids
            fem_ids = np.array([], dtype=np.int32)

        f_pel = np.sum(f_trans_on_bone[pel_ids], axis=0)
        m_pel = np.sum(np.cross(x_3d[pel_ids], f_trans_on_bone[pel_ids]), axis=0)
        f_fem = np.sum(f_trans_on_bone[fem_ids], axis=0) if fem_ids.size > 0 else np.zeros(3)
        m_fem = np.sum(np.cross(x_3d[fem_ids], f_trans_on_bone[fem_ids]), axis=0) if fem_ids.size > 0 else np.zeros(3)

        # Static global equilibrium check:
        # Support reaction ON soft tissue (-f_pel - f_fem) + total external force f_target == 0
        f_ext_3d = f_target.reshape(self.n_nodes, 3)
        total_ext_force = np.sum(f_ext_3d, axis=0)
        total_ext_moment = np.sum(np.cross(x_3d, f_ext_3d), axis=0)
        force_err = float(np.linalg.norm(total_ext_force - (f_pel + f_fem)))
        moment_err = float(np.linalg.norm(total_ext_moment - (m_pel + m_fem)))

        vol_ref = float(np.sum(st_fin.elem_vol_ref))
        vol_cur = float(np.sum(st_fin.elem_vol_cur))
        is_m = self.elem_layer == 0
        m_mass = float(np.sum(st_fin.elem_vol_ref[is_m] * self.elem_rho[is_m])) if vol_ref > 0 else 0.0
        f_mass = float(np.sum(st_fin.elem_vol_ref[~is_m] * self.elem_rho[~is_m])) if vol_ref > 0 else 0.0

        decomp = self.compute_surface_decomposition(x_3d) if self.glute_mesh is not None else {}

        return StaticEquilibriumResult(
            x_eq=x_3d,
            u_eq=u_3d,
            newton_iters=total_iters,
            residual_force_norm_n=res_fin,
            total_mass_kg=self.total_mass_kg,
            muscle_mass_kg=m_mass,
            fat_mass_kg=f_mass,
            vol_ratio=(vol_cur / vol_ref) if vol_ref > 0 else 1.0,
            j_min=float(np.min(st_fin.elem_j_min)) if vol_ref > 0 else 1.0,
            j_max=float(np.max(st_fin.elem_j_max)) if vol_ref > 0 else 1.0,
            strain_energy_j=st_fin.strain_energy,
            muscle_strain_energy_j=float(np.sum(st_fin.elem_energy[is_m])),
            fat_strain_energy_j=float(np.sum(st_fin.elem_energy[~is_m])),
            f_react_pelvis_n=f_pel,
            m_react_pelvis_nm=m_pel,
            f_react_femur_n=f_fem,
            m_react_femur_nm=m_fem,
            force_balance_err_n=force_err,
            moment_balance_err_nm=moment_err,
            elem_vm_pa=st_fin.elem_vm,
            decomposition=decomp,
        )

    def compute_surface_decomposition(
        self,
        x_cur_in_pelvis: np.ndarray,
        x_ref_override: Optional[np.ndarray] = None,
    ) -> Dict[str, dict]:
        """Decompose gluteal surface displacement into u_s = u_m + u_f across all & 5 sub-regions.

        Exact finite-deformation identity (§7.1):
          X_s0 + u_m + u_f == x_s_tilde
        where:
          u_m = x_m_tilde(X_m0) - X_m0
          u_f = (x_s_tilde(X_s0) - x_m_tilde(X_m0)) - (X_s0 - X_m0)
        """
        if self.glute_mesh is None:
            return {}
        gm = self.glute_mesh
        X0 = self.nodes_ref if x_ref_override is None else x_ref_override
        s_ids = gm.skin_node_ids
        m_ids = gm.fascia_node_ids

        u_s = x_cur_in_pelvis[s_ids] - X0[s_ids]
        u_m = x_cur_in_pelvis[m_ids] - X0[m_ids]
        h_f0 = X0[s_ids] - X0[m_ids]
        u_f = (x_cur_in_pelvis[s_ids] - x_cur_in_pelvis[m_ids]) - h_f0

        # Verify exact identity residual
        id_err = float(np.max(np.linalg.norm((X0[s_ids] + u_m + u_f) - x_cur_in_pelvis[s_ids], axis=1)))

        ns_mag = np.linalg.norm(u_s, axis=1)
        nm_mag = np.linalg.norm(u_m, axis=1)
        nf_mag = np.linalg.norm(u_f, axis=1)
        areas = gm.skin_patch_area

        def _summarize(mask: np.ndarray) -> dict:
            w = areas[mask]
            w_sum = float(np.sum(w))
            us_rms = float(np.sqrt(np.sum(w * (ns_mag[mask] ** 2)) / w_sum))
            um_rms = float(np.sqrt(np.sum(w * (nm_mag[mask] ** 2)) / w_sum))
            uf_rms = float(np.sqrt(np.sum(w * (nf_mag[mask] ** 2)) / w_sum))
            mean_us = np.sum(w[:, None] * u_s[mask], axis=0) / w_sum
            mean_um = np.sum(w[:, None] * u_m[mask], axis=0) / w_sum
            mean_uf = np.sum(w[:, None] * u_f[mask], axis=0) / w_sum
            return {
                "area_cm2": w_sum * 1e4,
                "u_s_rms_mm": us_rms * 1e3,
                "u_m_rms_mm": um_rms * 1e3,
                "u_f_rms_mm": uf_rms * 1e3,
                "u_s_max_mm": float(np.max(ns_mag[mask])) * 1e3,
                "rel_ratio_uf_over_us": (uf_rms / us_rms) if us_rms > 1e-15 else 0.0,
                "mean_u_s_mm": (mean_us * 1e3).tolist(),
                "mean_u_m_mm": (mean_um * 1e3).tolist(),
                "mean_u_f_mm": (mean_uf * 1e3).tolist(),
                "identity_max_err_m": id_err,
            }

        out: Dict[str, dict] = {"all": _summarize(np.ones(s_ids.size, dtype=bool))}
        for r_idx, r_name in enumerate(REGION_NAMES):
            out[r_name] = _summarize(gm.skin_region_id == r_idx)
        return out

    def solve_modal_and_harmonic(
        self,
        x_eq: np.ndarray,
        num_modes: int = 10,
        loss_factor: float = 0.12,
        freqs_hz: Optional[np.ndarray] = None,
    ) -> ModalAnalysisResult:
        """Solve generalized eigenproblem K_T(x_eq) phi = omega^2 M phi and harmonic base-excitation preview."""
        st = self.assemble(x_eq, compute_tangent=True)
        if st.status != 0 or st.K_T is None:
            raise RuntimeError("Cannot linearize around non-converged or inverted state.")

        free = self.free_dofs
        K_ff = 0.5 * (st.K_T[free, :][:, free] + st.K_T[free, :][:, free].T)
        M_ff = 0.5 * (self.M_full[free, :][:, free] + self.M_full[free, :][:, free].T)

        k_req = min(num_modes, free.size - 2)
        evals, evecs = spla.eigsh(K_ff, k=k_req, M=M_ff, sigma=0.0, which="LM")
        order = np.argsort(evals)
        evals = np.maximum(evals[order], 0.0)
        evecs = evecs[:, order]

        omegas = np.sqrt(evals)
        freqs = omegas / (2.0 * np.pi)

        # Unit rigid-translation influence vectors d_alpha on free DOFs
        d_vecs_full = np.zeros((3, self.n_dofs), dtype=np.float64)
        for alpha in range(3):
            d_vecs_full[alpha, alpha::3] = 1.0
        d_free = d_vecs_full[:, free]  # (3, n_free)

        modes_full = np.zeros((k_req, self.n_nodes, 3), dtype=np.float64)
        modal_eff_mass = np.zeros((k_req, 3), dtype=np.float64)
        region_amp = np.zeros((k_req, len(REGION_NAMES)), dtype=np.float64)
        region_ratio = np.zeros((k_req, len(REGION_NAMES)), dtype=np.float64)

        for k in range(k_req):
            phi_f = evecs[:, k]
            norm_m = float(np.sqrt(phi_f @ (M_ff @ phi_f)))
            phi_f = phi_f / norm_m

            # Orient mode sign consistently so dominant participation is positive
            part_vec = np.array([float(phi_f @ (M_ff @ d_free[a])) for a in range(3)])
            dom_axis = int(np.argmax(np.abs(part_vec)))
            if part_vec[dom_axis] < 0.0:
                phi_f = -phi_f
                part_vec = -part_vec

            modal_eff_mass[k, :] = part_vec ** 2
            full_vec = np.zeros(self.n_dofs, dtype=np.float64)
            full_vec[free] = phi_f
            phi_3d = full_vec.reshape(self.n_nodes, 3)
            modes_full[k] = phi_3d

            if self.glute_mesh is not None:
                gm = self.glute_mesh
                us_mode = phi_3d[gm.skin_node_ids]
                um_mode = phi_3d[gm.fascia_node_ids]
                uf_mode = us_mode - um_mode
                us_n = np.linalg.norm(us_mode, axis=1)
                uf_n = np.linalg.norm(uf_mode, axis=1)
                for r_idx in range(len(REGION_NAMES)):
                    rmask = gm.skin_region_id == r_idx
                    w = gm.skin_patch_area[rmask]
                    ws = float(np.sum(w))
                    s_rms = float(np.sqrt(np.sum(w * (us_n[rmask] ** 2)) / ws))
                    f_rms = float(np.sqrt(np.sum(w * (uf_n[rmask] ** 2)) / ws))
                    region_amp[k, r_idx] = s_rms
                    region_ratio[k, r_idx] = (f_rms / s_rms) if s_rms > 1e-15 else 0.0

        # Harmonic dynamic effective mass M_dyn(omega) along X, Y, Z (linearized around 1G eq)
        if freqs_hz is None:
            freqs_hz = np.linspace(0.5, 35.0, 140)
        dyn_mass = np.zeros((freqs_hz.size, 3), dtype=np.float64)
        surf_gain = np.zeros((freqs_hz.size, 3), dtype=np.float64)
        surf_phase = np.zeros((freqs_hz.size, 3), dtype=np.float64)

        # Using exact modal + static residual expansion or direct sparse complex solve?
        # Let's check: direct sparse complex solve on free DOFs (~2,500 DOFs) or exact modal projection?
        # Wait: only 140 frequencies, or even faster: use C_vis_ff + K_ff! Wait: 140 complex solves of 2,500 3D sparse matrix might take ~15s, whereas modal expansion with static residual (mode-acceleration method!) takes 0.002s, OR let's check both: with 35 modes + static residual, M_dyn(0) == M_total identically!
        # Let's derive exact dynamic effective mass for base acceleration a_p(omega) = -omega^2 x_p(omega) e_alpha:
        # Relative displacement u_free satisfies: (-omega^2 M_ff + i*omega*C_ff + K_ff) u_free = -M_fv a_base - M_ff d_alpha a_p
        # Total inertial reaction on base: F_react = -M_tot * a_p - d_alpha^T M_ff (-omega^2 u_free / a_p * a_p)
        # With hysteretic/viscous modal damping on k_req modes (or 40 modes):
        k_harm = min(max(k_req, 36), free.size - 2)
        if k_harm > k_req:
            ev_h, vec_h = spla.eigsh(K_ff, k=k_harm, M=M_ff, sigma=0.0, which="LM")
            ord_h = np.argsort(ev_h)
            om_h = np.sqrt(np.maximum(ev_h[ord_h], 0.0))
            vec_h = vec_h[:, ord_h]
        else:
            om_h = omegas
            vec_h = evecs

        gamma_h = np.zeros((k_harm, 3), dtype=np.float64)
        phi_central = np.zeros((k_harm, 3), dtype=np.float64)
        C_ff = self.C_vis_full[free, :][:, free]
        zeta_h = np.zeros(k_harm, dtype=np.float64)

        for k in range(k_harm):
            pf = vec_h[:, k]
            pf = pf / float(np.sqrt(pf @ (M_ff @ pf)))
            for a in range(3):
                gamma_h[k, a] = float(pf @ (M_ff @ d_free[a]))
            if om_h[k] > 1e-6:
                c_modal = float(pf @ (C_ff @ pf))
                zeta_h[k] = 0.5 * c_modal / om_h[k] if c_modal > 0 else 0.5 * loss_factor
            else:
                zeta_h[k] = 0.5 * loss_factor

            if self.glute_mesh is not None:
                gm = self.glute_mesh
                fvec = np.zeros(self.n_dofs, dtype=np.float64)
                fvec[free] = pf
                p3 = fvec.reshape(self.n_nodes, 3)[gm.skin_node_ids]
                cmask = gm.skin_region_id == 1  # central
                w = gm.skin_patch_area[cmask]
                phi_central[k] = np.sum(w[:, None] * p3[cmask], axis=0) / np.sum(w)

        unaccounted_rigid_mass = self.total_mass_kg - np.sum(gamma_h ** 2, axis=0)

        for idx_f, f_hz in enumerate(freqs_hz):
            w = 2.0 * np.pi * f_hz
            for a in range(3):
                # Complex dynamic effective mass:
                # M_dyn,a(w) = M_unaccounted + sum_k gamma_{k,a}^2 * (om_k^2 + 2*i*zeta_k*om_k*w) / (om_k^2 - w^2 + 2*i*zeta_k*om_k*w)
                num = om_h ** 2 + 2j * zeta_h * om_h * w
                den = (om_h ** 2 - w ** 2) + 2j * zeta_h * om_h * w
                H_trans = num / den
                m_complex = unaccounted_rigid_mass[a] + np.sum((gamma_h[:, a] ** 2) * H_trans)
                dyn_mass[idx_f, a] = float(np.abs(m_complex))

                # Total central skin absolute acceleration transmissibility = 1 + sum_k phi_central_{k,a} * gamma_{k,a} * w^2 / den
                t_surf = 1.0 + np.sum(phi_central[:, a] * gamma_h[:, a] * (w ** 2) / den)
                surf_gain[idx_f, a] = float(np.abs(t_surf))
                surf_phase[idx_f, a] = float(-np.rad2deg(np.angle(t_surf)))

        return ModalAnalysisResult(
            freqs_hz=freqs,
            omegas_rad_s=omegas,
            modes_full=modes_full,
            modal_eff_mass_kg=modal_eff_mass,
            free_mass_kg=self.free_mass_kg,
            modal_mass_fraction=modal_eff_mass / max(self.free_mass_kg, 1e-12),
            region_mode_amp=region_amp,
            region_rel_ratio=region_ratio,
            harmonic_freqs_hz=freqs_hz,
            dyn_eff_mass_kg=dyn_mass,
            surface_frf_gain=surf_gain,
            surface_frf_phase_deg=surf_phase,
        )

    def simulate_free_decay(
        self,
        x_eq_1g: np.ndarray,
        x_init: np.ndarray,
        g_vec: np.ndarray,
        duration_s: float = 0.45,
        dt_s: float = 0.001,
        damping_scale: float = 1.0,
        tol_force_n: float = 1e-7,
    ) -> FreeDecayResult:
        """Simulate nonlinear viscoelastic free decay in 1G using trapezoidal Newmark-beta (beta=1/4, gamma=1/2)."""
        n_steps = int(round(duration_s / dt_s))
        t_arr = np.linspace(0.0, n_steps * dt_s, n_steps + 1)

        free = self.free_dofs
        M_ff = self.M_full[free, :][:, free]
        C_ff = damping_scale * self.C_vis_full[free, :][:, free]
        f_grav = self.gravity_force_vector(g_vec)

        x = x_init.copy().reshape(-1)
        x_ref_flat = self.nodes_ref.reshape(-1)
        v_free = np.zeros(free.size, dtype=np.float64)

        st0 = self.assemble(x, compute_tangent=False)
        a_free = spla.spsolve(M_ff, f_grav[free] - st0.f_int[free] - (C_ff @ v_free))

        e_kin_m = np.zeros(n_steps + 1)
        e_kin_f = np.zeros(n_steps + 1)
        e_str_m = np.zeros(n_steps + 1)
        e_str_f = np.zeros(n_steps + 1)
        e_grav = np.zeros(n_steps + 1)
        p_diss = np.zeros(n_steps + 1)
        w_diss = np.zeros(n_steps + 1)
        f_pel_hist = np.zeros((n_steps + 1, 3))
        f_fem_hist = np.zeros((n_steps + 1, 3))
        u_cs = np.zeros((n_steps + 1, 3))
        u_cm = np.zeros((n_steps + 1, 3))
        u_cf = np.zeros((n_steps + 1, 3))

        is_m = self.elem_layer == 0
        gm = self.glute_mesh
        if gm is not None:
            s_ids = gm.skin_node_ids
            m_ids = gm.fascia_node_ids
            cmask = gm.skin_region_id == 1
            c_w = gm.skin_patch_area[cmask]
            c_wsum = float(np.sum(c_w))
            b_ids = gm.base_node_ids
            is_fem = gm.base_attachment_id == 1
            pel_ids = b_ids[~is_fem]
            fem_ids = b_ids[is_fem]
            # Track dynamic surface displacement history across all skin/fascia pairs relative to 1G equilibrium!
            us_dyn_hist = np.zeros((n_steps + 1, s_ids.size, 3))
            um_dyn_hist = np.zeros((n_steps + 1, s_ids.size, 3))
            uf_dyn_hist = np.zeros((n_steps + 1, s_ids.size, 3))
        else:
            pel_ids = self.fixed_node_ids
            fem_ids = np.array([], dtype=np.int32)

        def _record(step_i: int, x_vec: np.ndarray, vf: np.ndarray, af: np.ndarray, st: AssemblyState3D, pd_val: float, wd_val: float):
            v_full = np.zeros(self.n_dofs)
            v_full[free] = vf
            a_full = np.zeros(self.n_dofs)
            a_full[free] = af
            e_kin_m[step_i] = 0.5 * float(v_full @ (self.M_muscle @ v_full))
            e_kin_f[step_i] = 0.5 * float(v_full @ (self.M_fat @ v_full))
            e_str_m[step_i] = float(np.sum(st.elem_energy[is_m]))
            e_str_f[step_i] = float(np.sum(st.elem_energy[~is_m]))
            e_grav[step_i] = -float(np.dot(f_grav, x_vec - x_ref_flat))
            p_diss[step_i] = pd_val
            w_diss[step_i] = wd_val

            # Dynamic transmitted force onto bone: f_trans = f_grav - f_int - M*a - C*v
            r_sup = (self.M_full @ a_full + damping_scale * (self.C_vis_full @ v_full) + st.f_int - f_grav).reshape(self.n_nodes, 3)
            f_on_bone = -r_sup
            f_pel_hist[step_i] = np.sum(f_on_bone[pel_ids], axis=0)
            if fem_ids.size > 0:
                f_fem_hist[step_i] = np.sum(f_on_bone[fem_ids], axis=0)

            if gm is not None:
                x3 = x_vec.reshape(self.n_nodes, 3)
                # Dynamic excursion relative to 1G static equilibrium state x_eq_1g
                du_s = x3[s_ids] - x_eq_1g[s_ids]
                du_m = x3[m_ids] - x_eq_1g[m_ids]
                du_f = du_s - du_m
                us_dyn_hist[step_i] = du_s
                um_dyn_hist[step_i] = du_m
                uf_dyn_hist[step_i] = du_f
                u_cs[step_i] = np.sum(c_w[:, None] * du_s[cmask], axis=0) / c_wsum
                u_cm[step_i] = np.sum(c_w[:, None] * du_m[cmask], axis=0) / c_wsum
                u_cf[step_i] = np.sum(c_w[:, None] * du_f[cmask], axis=0) / c_wsum

        _record(0, x, v_free, a_free, st0, 0.0, 0.0)

        c0 = 4.0 / (dt_s * dt_s)
        c1 = 2.0 / dt_s
        cum_diss = 0.0

        # Pre-factor dynamic Jacobian around 1G equilibrium for fast Modified-Newton solves
        # (converges to the exact same nonlinear residual R(x_{n+1}) <= tol_force_n ~50x faster)
        st_eq_tan = self.assemble(x_eq_1g, compute_tangent=True)
        J_dyn_ref = (c0 * M_ff + c1 * C_ff + st_eq_tan.K_T[free, :][:, free]).tocsc()
        lu_dyn = spla.splu(J_dyn_ref)

        for n in range(n_steps):
            x_old_f = x[free].copy()
            v_old_f = v_free.copy()
            a_old_f = a_free.copy()

            # Predictor: u_{n+1} = u_n + dt * v_n + (dt^2 / 4) * a_n
            x_new = x.copy()
            x_new[free] = x_old_f + dt_s * v_old_f + 0.25 * (dt_s ** 2) * a_old_f

            for _it in range(25):
                dx_f = x_new[free] - x_old_f
                a_new_f = c0 * dx_f - (4.0 / dt_s) * v_old_f - a_old_f
                v_new_f = c1 * dx_f - v_old_f

                need_refactor = (_it > 0 and _it % 8 == 0)
                st = self.assemble(x_new, compute_tangent=need_refactor)
                if st.status != 0:
                    raise RuntimeError(f"Dynamic step {n} inverted element!")
                res = (M_ff @ a_new_f) + (C_ff @ v_new_f) + st.f_int[free] - f_grav[free]
                if float(np.linalg.norm(res)) <= tol_force_n:
                    break
                if need_refactor and st.K_T is not None:
                    lu_dyn = spla.splu((c0 * M_ff + c1 * C_ff + st.K_T[free, :][:, free]).tocsc())
                delta = lu_dyn.solve(-res)
                x_new[free] += delta

            dx_f = x_new[free] - x_old_f
            a_new_f = c0 * dx_f - (4.0 / dt_s) * v_old_f - a_old_f
            v_new_f = c1 * dx_f - v_old_f
            v_mid = 0.5 * (v_old_f + v_new_f)

            # Midpoint instantaneous dissipation rate P_diss = v_mid^T C_ff v_mid >= 0
            pd_step = float(v_mid @ (C_ff @ v_mid))
            cum_diss += dt_s * pd_step

            x = x_new
            v_free = v_new_f
            a_free = a_new_f
            st_end = self.assemble(x, compute_tangent=False)
            _record(n + 1, x, v_free, a_free, st_end, pd_step, cum_diss)

        e_tot = e_kin_m + e_kin_f + e_str_m + e_str_f + e_grav + w_diss
        # Normalize energy conservation error by excitation potential excess above 1G rest energy
        st_1g = self.assemble(x_eq_1g.reshape(-1), compute_tangent=False)
        e_1g = st_1g.strain_energy - float(np.dot(f_grav, x_eq_1g.reshape(-1) - x_ref_flat))
        delta_e_exc = max(abs(float(e_tot[0]) - e_1g), 1e-12)
        rel_err = float(np.max(np.abs(e_tot - e_tot[0])) / delta_e_exc)

        reg_dyn: Dict[str, dict] = {}
        if gm is not None:
            us_m2 = np.mean(np.sum(us_dyn_hist ** 2, axis=2), axis=0)  # time-mean |du_s|^2 per skin node
            um_m2 = np.mean(np.sum(um_dyn_hist ** 2, axis=2), axis=0)
            uf_m2 = np.mean(np.sum(uf_dyn_hist ** 2, axis=2), axis=0)

            def _reg_rms(mask: np.ndarray) -> dict:
                w = gm.skin_patch_area[mask]
                ws = float(np.sum(w))
                rs = float(np.sqrt(np.sum(w * us_m2[mask]) / ws))
                rm = float(np.sqrt(np.sum(w * um_m2[mask]) / ws))
                rf = float(np.sqrt(np.sum(w * uf_m2[mask]) / ws))
                return {
                    "u_s_dyn_rms_mm": rs * 1e3,
                    "u_m_dyn_rms_mm": rm * 1e3,
                    "u_f_dyn_rms_mm": rf * 1e3,
                    "rel_ratio_uf_over_us": (rf / rs) if rs > 1e-15 else 0.0,
                }

            reg_dyn["all"] = _reg_rms(np.ones(gm.skin_node_ids.size, dtype=bool))
            for r_idx, r_name in enumerate(REGION_NAMES):
                reg_dyn[r_name] = _reg_rms(gm.skin_region_id == r_idx)

        return FreeDecayResult(
            t_s=t_arr,
            u_central_s_m=u_cs,
            u_central_m_m=u_cm,
            u_central_f_m=u_cf,
            e_kin_muscle_j=e_kin_m,
            e_kin_fat_j=e_kin_f,
            e_strain_muscle_j=e_str_m,
            e_strain_fat_j=e_str_f,
            e_grav_j=e_grav,
            p_diss_w=p_diss,
            w_diss_j=w_diss,
            f_react_pelvis_n=f_pel_hist,
            f_react_femur_n=f_fem_hist,
            energy_balance_rel_err=rel_err,
            min_dissipation_rate_w=float(np.min(p_diss)),
            region_dynamic_rms=reg_dyn,
        )
