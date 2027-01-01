"""Stage 2 Multi-Layer Active/Sliding 3D FEM Solver (L2 & L3; G2, G3, and G4).

Preserves Stage 1 solvers/fem3d_solver.py untouched while binding the Stage 2 C++ kernels:
  - Hex8-Fbar bulk muscle (with activation-dependent shear stiffening) & pure adipose (no skin double-count)
  - L3 transversely isotropic passive muscle fibers + active Hill force-length contractile stress & work W_act
  - L2/L3 3D curved hyperelastic fascia & skin membranes
  - L2/L3 SO(3)-objective split-node hyaluronan sliding interface
  - Full 5-component, 5-region, 3-axis + normal decomposition (including mean-squares, cross-terms,
    and direct Lagrangian material-pair slip vs apparent closest-point projection shift)
  - Exact full-space sparse complex 6-DOF harmonic solver (zero modal truncation) & nonlinear Newmark integrator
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
from glute_study.v01.materials.constitutive import shear_and_nu_to_kappa
from glute_study.v01.meshes.mesh_stage2 import (
    SplitInterfaceGlutealMesh3D,
    closest_point_on_triangles,
    prescribe_hip_base_positions,
)


def _load_stage2_cpp_kernel() -> ctypes.CDLL:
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
        ctypes.c_int, ctypes.c_int, dp, dp, ip, dp, dp,
        ctypes.c_int, ctypes.c_int, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp,
    ]
    lib.assemble_hex8.restype = ctypes.c_int

    lib.assemble_hex8_mass.argtypes = [ctypes.c_int, dp, ip, dp, dp, dp]
    lib.assemble_hex8_mass.restype = ctypes.c_int

    lib.assemble_hex8_aniso_active.argtypes = [
        ctypes.c_int, ctypes.c_int, dp, dp, ip, dp, dp, dp, dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_int,
        dp, dp, dp, dp, dp, dp,
    ]
    lib.assemble_hex8_aniso_active.restype = ctypes.c_int

    lib.assemble_membrane_tri3.argtypes = [
        ctypes.c_int, ctypes.c_int, dp, dp, ip, dp, dp, dp, dp,
        ctypes.c_int, dp, dp, dp, dp,
    ]
    lib.assemble_membrane_tri3.restype = ctypes.c_int

    lib.assemble_sliding_interface.argtypes = [
        ctypes.c_int, ctypes.c_int, dp, ip, dp, dp, dp,
        ctypes.c_int, dp, dp, dp, dp, dp, dp,
    ]
    lib.assemble_sliding_interface.restype = ctypes.c_int
    return lib


_LIB2 = _load_stage2_cpp_kernel()


@dataclass(frozen=True)
class Stage2ConstitutiveSpec:
    variant_id: str
    provenance_tier: str
    nu: float = 0.495
    rho_muscle: float = 1060.0
    mu_muscle_passive: float = 881.0
    eta_muscle_s: float = 0.012
    rho_fat: float = 930.0
    mu_fat_pure: float = 650.0          # Pure subcutaneous adipose (never double-counting skin!)
    eta_fat_s: float = 0.016

    enable_fascia_membrane: bool = True
    h_fascia_m: float = 0.0010
    mu_fascia_pa: float = 45000.0
    k_fascia_fib_pa: float = 250000.0
    rho_fascia: float = 1100.0

    enable_skin_membrane: bool = True
    h_skin_m: float = 0.0018
    mu_skin_pa: float = 22000.0
    k_skin_fib_pa: float = 0.0
    rho_skin: float = 1100.0

    k_int_normal: float = 3.0e6
    k_int_tangent: float = 3.5e4        # 35 kPa/m slip; 3.0e6 Pa/m for tied control
    eta_int_s: float = 0.015

    beta_aniso: float = 1.0             # 1.0 = L3 passive 38-deg fiber anisotropy
    beta_act_stress: float = 1.0        # 1.0 = L3 active Hill fiber contraction stress
    beta_act_stiff: float = 1.0         # 1.0 = L3 activation-dependent cross-bridge shear stiffening
    k1_pas_fib_pa: float = 1500.0
    k2_pas_fib_pa: float = 12000.0
    delta_mu_act_pa: float = 24000.0
    sigma_max_act_pa: float = 45000.0
    lambda_opt: float = 1.00
    fl_width: float = 0.36

    @classmethod
    def from_config(cls, cfg: dict, variant_id: str = "L3_Full") -> "Stage2ConstitutiveSpec":
        s2 = cfg["stage2"]["l2_l3_materials"]
        mm = s2["muscle_matrix"]
        pa = s2["pure_adipose"]
        fm = s2["deep_fascia_membrane"]
        sm = s2["skin_membrane"]
        si = s2["sliding_interface"]
        l3 = s2["l3_muscle_active_aniso"]

        common = dict(
            nu=float(s2["poisson_ratio"]),
            rho_muscle=float(mm["density_kg_m3"]),
            mu_muscle_passive=float(mm["mu_passive_pa"]),
            eta_muscle_s=float(mm["eta_visco_s"]),
            rho_fat=float(pa["density_kg_m3"]),
            mu_fat_pure=float(pa["mu_passive_pa"]),
            eta_fat_s=float(pa["eta_visco_s"]),
            h_fascia_m=float(fm["thickness_m"]),
            mu_fascia_pa=float(fm["mu_membrane_pa"]),
            k_fascia_fib_pa=float(fm["k_fiber_tension_pa"]),
            rho_fascia=float(fm["density_kg_m3"]),
            h_skin_m=float(sm["thickness_m"]),
            mu_skin_pa=float(sm["mu_membrane_pa"]),
            k_skin_fib_pa=float(sm["k_fiber_tension_pa"]),
            rho_skin=float(sm["density_kg_m3"]),
            k_int_normal=float(si["k_normal_pa_per_m"]),
            eta_int_s=float(si["eta_visco_s"]),
            k1_pas_fib_pa=float(l3["k1_passive_fiber_pa"]),
            k2_pas_fib_pa=float(l3["k2_passive_stretch_pa"]),
            delta_mu_act_pa=float(l3["delta_mu_active_pa"]),
            sigma_max_act_pa=float(l3["sigma_max_active_pa"]),
            lambda_opt=float(l3["lambda_opt"]),
            fl_width=float(l3["fl_width"]),
        )

        if variant_id == "L2_Tied":
            return cls(
                variant_id=variant_id, provenance_tier="A+B",
                k_int_tangent=float(si["k_tangent_tied_pa_per_m"]),
                beta_aniso=0.0, beta_act_stress=0.0, beta_act_stiff=0.0, **common,
            )
        elif variant_id == "L2_Slip":
            return cls(
                variant_id=variant_id, provenance_tier="A+B",
                k_int_tangent=float(si["k_tangent_slip_pa_per_m"]),
                beta_aniso=0.0, beta_act_stress=0.0, beta_act_stiff=0.0, **common,
            )
        elif variant_id == "L2_SkinOnly_NoFascia":
            return cls(
                variant_id=variant_id, provenance_tier="A+B",
                enable_fascia_membrane=False, enable_skin_membrane=True,
                k_int_tangent=float(si["k_tangent_tied_pa_per_m"]),
                beta_aniso=0.0, beta_act_stress=0.0, beta_act_stiff=0.0, **common,
            )
        elif variant_id == "L3_PasAniso":
            return cls(
                variant_id=variant_id, provenance_tier="A+B",
                k_int_tangent=float(si["k_tangent_slip_pa_per_m"]),
                beta_aniso=1.0, beta_act_stress=0.0, beta_act_stiff=0.0, **common,
            )
        elif variant_id == "L3_ActStiffOnly":
            return cls(
                variant_id=variant_id, provenance_tier="A+B",
                k_int_tangent=float(si["k_tangent_slip_pa_per_m"]),
                beta_aniso=1.0, beta_act_stress=0.0, beta_act_stiff=1.0, **common,
            )
        elif variant_id == "L3_ActStressOnly":
            return cls(
                variant_id=variant_id, provenance_tier="A+B",
                k_int_tangent=float(si["k_tangent_slip_pa_per_m"]),
                beta_aniso=1.0, beta_act_stress=1.0, beta_act_stiff=0.0, **common,
            )
        elif variant_id == "L3_Full":
            return cls(
                variant_id=variant_id, provenance_tier="A+B",
                k_int_tangent=float(si["k_tangent_slip_pa_per_m"]),
                beta_aniso=1.0, beta_act_stress=1.0, beta_act_stiff=1.0, **common,
            )
        else:
            raise ValueError(f"Unknown Stage 2 variant_id: {variant_id}")


@dataclass
class Stage2AssemblyState:
    total_potential: float           # Passive elastic + interface + active potential
    passive_strain_energy: float     # Strictly passive stored elastic energy (bulk + pas_fib + mem + int)
    muscle_strain_energy: float
    fat_strain_energy: float
    membrane_strain_energy: float
    interface_strain_energy: float
    f_int: np.ndarray                # (3*N,)
    K_T: Optional[sp.csc_matrix]
    gp_lambda_fib: np.ndarray        # (N_m_elem * 8,)
    gp_Vg_Tact: np.ndarray           # (N_m_elem * 8,)
    interface_delta_n: np.ndarray    # (N_surf,)
    interface_slip_tan: np.ndarray   # (N_surf, 3) direct Lagrangian material-pair tangential slip!
    interface_normal: np.ndarray     # (N_surf, 3) deformed fascia unit normal
    elem_vm: np.ndarray              # (N_hex,)
    elem_j_min: np.ndarray           # (N_hex,)
    vol_ratio: float
    status: int


@dataclass
class Stage2EquilibriumResult:
    x_eq: np.ndarray
    q_hip_deg: float
    activation: float
    active_work_j: float
    passive_strain_energy_j: float
    muscle_strain_energy_j: float
    fat_strain_energy_j: float
    membrane_strain_energy_j: float
    interface_strain_energy_j: float
    mean_fiber_stretch: float
    vol_ratio: float
    j_min: float
    f_pelvis_n: np.ndarray
    m_pelvis_nm: np.ndarray
    f_femur_n: np.ndarray
    m_femur_nm: np.ndarray
    residual_force_n: float
    decomposition: Dict[str, dict]
    elem_vm_pa: np.ndarray


class Stage2FEM3DSolver:
    """Unified 3D FEM Solver for L2 & L3 Multi-Layer Sliding/Active Gluteal Models."""

    def __init__(self, mesh: SplitInterfaceGlutealMesh3D, spec: Stage2ConstitutiveSpec):
        self.mesh = mesh
        self.spec = spec
        self.nodes_ref = np.ascontiguousarray(mesh.nodes_ref, dtype=np.float64)
        self.n_nodes = self.nodes_ref.shape[0]
        self.n_dofs = 3 * self.n_nodes
        self.n_hex = mesh.hex_elements.shape[0]

        self.fixed_node_ids = np.unique(mesh.base_node_ids)
        fixed_dofs = np.hstack([3 * self.fixed_node_ids + d for d in range(3)])
        fixed_dofs.sort()
        self.fixed_dofs = fixed_dofs
        mask = np.ones(self.n_dofs, dtype=bool)
        mask[self.fixed_dofs] = False
        self.free_dofs = np.nonzero(mask)[0]

        # Precompute COO indices for Hex8, Muscle-Hex8, Membrane-Tri3, and Sliding-Stencil6
        self._hex_rows, self._hex_cols = self._build_coo_indices(mesh.hex_elements, 8)
        self._mhex_elems = np.ascontiguousarray(mesh.hex_elements[mesh.muscle_elem_ids], dtype=np.int32)
        self._mhex_fib = np.ascontiguousarray(mesh.elem_fiber_dir[mesh.muscle_elem_ids], dtype=np.float64)
        self._mhex_rows, self._mhex_cols = self._build_coo_indices(self._mhex_elems, 8)

        # Combine active membrane triangles (fascia + skin)
        tri_blocks = []
        tri_h = []
        tri_mu = []
        tri_kf = []
        tri_fib = []
        tri_rho = []
        if spec.enable_fascia_membrane:
            nt_f = mesh.fascia_tris.shape[0]
            tri_blocks.append(mesh.fascia_tris)
            tri_h.append(np.full(nt_f, spec.h_fascia_m))
            tri_mu.append(np.full(nt_f, spec.mu_fascia_pa))
            tri_kf.append(np.full(nt_f, spec.k_fascia_fib_pa))
            tri_fib.append(mesh.fascia_tri_fiber)
            tri_rho.append(np.full(nt_f, spec.rho_fascia))
        if spec.enable_skin_membrane:
            nt_s = mesh.skin_tris.shape[0]
            tri_blocks.append(mesh.skin_tris)
            tri_h.append(np.full(nt_s, spec.h_skin_m))
            tri_mu.append(np.full(nt_s, spec.mu_skin_pa))
            tri_kf.append(np.full(nt_s, spec.k_skin_fib_pa))
            tri_fib.append(mesh.skin_tri_fiber)
            tri_rho.append(np.full(nt_s, spec.rho_skin))

        if len(tri_blocks) > 0:
            self._mem_tris = np.ascontiguousarray(np.vstack(tri_blocks), dtype=np.int32)
            self._mem_h = np.ascontiguousarray(np.concatenate(tri_h), dtype=np.float64)
            self._mem_mu = np.ascontiguousarray(np.concatenate(tri_mu), dtype=np.float64)
            self._mem_kf = np.ascontiguousarray(np.concatenate(tri_kf), dtype=np.float64)
            self._mem_fib = np.ascontiguousarray(np.vstack(tri_fib), dtype=np.float64)
            self._mem_rho = np.ascontiguousarray(np.concatenate(tri_rho), dtype=np.float64)
            self._mem_rows, self._mem_cols = self._build_coo_indices(self._mem_tris, 3)
        else:
            self._mem_tris = np.zeros((0, 3), dtype=np.int32)

        self._int_stencils = np.ascontiguousarray(mesh.interface_stencils, dtype=np.int32)
        self._int_area = np.ascontiguousarray(mesh.interface_area, dtype=np.float64)
        self._int_kn = np.full(self._int_area.size, spec.k_int_normal, dtype=np.float64)
        self._int_kt = np.full(self._int_area.size, spec.k_int_tangent, dtype=np.float64)
        self._int_rows, self._int_cols = self._build_coo_indices(self._int_stencils, 6)

        self.M_full, self.nodal_mass, self.M_muscle, self.M_fat = self._build_mass_matrices()
        self.total_mass_kg = float(np.sum(self.nodal_mass))
        free_nodes = np.setdiff1d(np.arange(self.n_nodes), self.fixed_node_ids)
        self.free_mass_kg = float(np.sum(self.nodal_mass[free_nodes]))

    @staticmethod
    def _build_coo_indices(conn: np.ndarray, nodes_per_el: int) -> tuple[np.ndarray, np.ndarray]:
        n_el = conn.shape[0]
        n_loc = 3 * nodes_per_el
        edofs = np.empty((n_el, n_loc), dtype=np.int32)
        for a in range(nodes_per_el):
            edofs[:, 3 * a + 0] = 3 * conn[:, a] + 0
            edofs[:, 3 * a + 1] = 3 * conn[:, a] + 1
            edofs[:, 3 * a + 2] = 3 * conn[:, a] + 2
        rows = np.repeat(edofs, n_loc, axis=1).reshape(-1)
        cols = np.tile(edofs, (1, n_loc)).reshape(-1)
        return rows, cols

    def _build_mass_matrices(self) -> tuple[sp.csc_matrix, np.ndarray, sp.csc_matrix, sp.csc_matrix]:
        is_m = self.mesh.elem_layer == 0
        elem_rho = np.ascontiguousarray(
            np.where(is_m, self.spec.rho_muscle, self.spec.rho_fat), dtype=np.float64
        )
        m_vals = np.zeros(self.n_hex * 576, dtype=np.float64)
        nodal_m = np.zeros(self.n_nodes, dtype=np.float64)
        rc = _LIB2.assemble_hex8_mass(
            self.n_hex,
            self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.mesh.hex_elements.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            elem_rho.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            m_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            nodal_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"Stage 2 mass assembly failed: {rc}")

        # Add lumped membrane mass (fascia + skin)
        mem_diag = np.zeros(self.n_dofs, dtype=np.float64)
        if self._mem_tris.shape[0] > 0:
            p0 = self.nodes_ref[self._mem_tris[:, 0]]
            p1 = self.nodes_ref[self._mem_tris[:, 1]]
            p2 = self.nodes_ref[self._mem_tris[:, 2]]
            tri_areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
            tri_masses = tri_areas * self._mem_h * self._mem_rho
            for t_idx in range(self._mem_tris.shape[0]):
                dm = tri_masses[t_idx] / 3.0
                for a in range(3):
                    nid = int(self._mem_tris[t_idx, a])
                    nodal_m[nid] += dm
                    mem_diag[3 * nid : 3 * nid + 3] += dm

        M_bulk = sp.csc_matrix((m_vals, (self._hex_rows, self._hex_cols)), shape=(self.n_dofs, self.n_dofs))
        M_full = M_bulk + sp.diags(mem_diag, format="csc")

        is_m_blk = np.repeat(is_m, 576)
        M_m = sp.csc_matrix((np.where(is_m_blk, m_vals, 0.0), (self._hex_rows, self._hex_cols)), shape=(self.n_dofs, self.n_dofs))
        M_f = sp.csc_matrix((np.where(~is_m_blk, m_vals, 0.0), (self._hex_rows, self._hex_cols)), shape=(self.n_dofs, self.n_dofs))
        return M_full, nodal_m, M_m, M_f

    def build_viscoelastic_matrix(self, activation: float = 0.0) -> sp.csc_matrix:
        """Build purely isochoric (kappa_vis=0) + interface tangential damping matrix C_vis(a)."""
        is_m = self.mesh.elem_layer == 0
        mu_m_act = self.spec.mu_muscle_passive + self.spec.beta_act_stiff * self.spec.delta_mu_act_pa * activation
        mu_vis = np.ascontiguousarray(
            np.where(is_m, self.spec.eta_muscle_s * mu_m_act, self.spec.eta_fat_s * self.spec.mu_fat_pure),
            dtype=np.float64,
        )
        kap_vis = np.zeros_like(mu_vis)
        k_vals = np.zeros(self.n_hex * 576, dtype=np.float64)
        e_out = ctypes.c_double(0.0)
        f_out = np.zeros(self.n_dofs, dtype=np.float64)
        ee = np.zeros(self.n_hex)
        vr = np.zeros(self.n_hex)
        vc = np.zeros(self.n_hex)
        jmin = np.zeros(self.n_hex)
        jmax = np.zeros(self.n_hex)
        vm = np.zeros(self.n_hex)
        cs = np.zeros(self.n_hex * 6)

        _LIB2.assemble_hex8(
            self.n_nodes, self.n_hex,
            self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.mesh.hex_elements.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            mu_vis.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            kap_vis.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1, 1,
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
        C = sp.csc_matrix((k_vals, (self._hex_rows, self._hex_cols)), shape=(self.n_dofs, self.n_dofs))

        # Add hyaluronan sliding interface viscous shear damping
        if self.spec.eta_int_s > 0.0:
            kn_v = np.ascontiguousarray(0.05 * self.spec.eta_int_s * self._int_kn, dtype=np.float64)
            kt_v = np.ascontiguousarray(self.spec.eta_int_s * self._int_kt, dtype=np.float64)
            ki_vals = np.zeros(self._int_area.size * 324, dtype=np.float64)
            dn = np.zeros(self._int_area.size)
            st = np.zeros(self._int_area.size * 3)
            nv = np.zeros(self._int_area.size * 3)
            _LIB2.assemble_sliding_interface(
                self.n_nodes, self._int_area.size,
                self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._int_stencils.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._int_area.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                kn_v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                kt_v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1,
                ctypes.byref(e_out),
                f_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ki_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dn.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                st.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                nv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            C = C + sp.csc_matrix((ki_vals, (self._int_rows, self._int_cols)), shape=(self.n_dofs, self.n_dofs))

        return 0.5 * (C + C.T)

    def assemble(
        self,
        x_cur: np.ndarray,
        activation: float = 0.0,
        compute_tangent: bool = True,
    ) -> Stage2AssemblyState:
        x_flat = np.ascontiguousarray(x_cur.reshape(-1), dtype=np.float64)
        is_m = self.mesh.elem_layer == 0

        # 1. Bulk Hex8-Fbar (activation-stiffened muscle + pure adipose)
        mu_m_eff = self.spec.mu_muscle_passive + self.spec.beta_act_stiff * self.spec.delta_mu_act_pa * activation
        elem_mu = np.ascontiguousarray(np.where(is_m, mu_m_eff, self.spec.mu_fat_pure), dtype=np.float64)
        # Keep bulk modulus kappa anchored to passive incompressibility or scaled smoothly so volume stays conserved
        kap_m = shear_and_nu_to_kappa(max(mu_m_eff, self.spec.mu_muscle_passive), self.spec.nu)
        kap_f = shear_and_nu_to_kappa(self.spec.mu_fat_pure, self.spec.nu)
        elem_kap = np.ascontiguousarray(np.where(is_m, kap_m, kap_f), dtype=np.float64)

        e_bulk = ctypes.c_double(0.0)
        f_bulk = np.zeros(self.n_dofs, dtype=np.float64)
        k_bulk = np.zeros(self.n_hex * 576, dtype=np.float64) if compute_tangent else None
        kb_ptr = k_bulk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if compute_tangent else ctypes.POINTER(ctypes.c_double)()

        ee = np.zeros(self.n_hex)
        vr = np.zeros(self.n_hex)
        vc = np.zeros(self.n_hex)
        jmin = np.zeros(self.n_hex)
        jmax = np.zeros(self.n_hex)
        vm = np.zeros(self.n_hex)
        cs = np.zeros(self.n_hex * 6)

        rc = _LIB2.assemble_hex8(
            self.n_nodes, self.n_hex,
            self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.mesh.hex_elements.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            elem_mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            elem_kap.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            2, 1 if compute_tangent else 0,
            ctypes.byref(e_bulk),
            f_bulk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            kb_ptr,
            ee.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            jmin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            jmax.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            return Stage2AssemblyState(
                np.inf, np.inf, 0, 0, 0, 0, f_bulk, None,
                np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)),
                vm, jmin, 1.0, rc,
            )

        f_tot = f_bulk
        rows_list = [self._hex_rows] if compute_tangent else []
        cols_list = [self._hex_cols] if compute_tangent else []
        vals_list = [k_bulk] if compute_tangent else []

        m_strain = float(np.sum(ee[is_m]))
        f_strain = float(np.sum(ee[~is_m]))

        # 2. L3 Muscle Fiber Anisotropy + Active Contractile Stress
        n_mel = self._mhex_elems.shape[0]
        gp_lam = np.ones(n_mel * 8, dtype=np.float64)
        gp_vt = np.zeros(n_mel * 8, dtype=np.float64)
        e_pas_fib = ctypes.c_double(0.0)
        e_act_pot = ctypes.c_double(0.0)

        if (self.spec.beta_aniso > 0.0) or (self.spec.beta_act_stress * activation > 0.0):
            k1_arr = np.full(n_mel, self.spec.beta_aniso * self.spec.k1_pas_fib_pa, dtype=np.float64)
            k2_arr = np.full(n_mel, self.spec.beta_aniso * self.spec.k2_pas_fib_pa, dtype=np.float64)
            sa_arr = np.full(n_mel, self.spec.beta_act_stress * activation * self.spec.sigma_max_act_pa, dtype=np.float64)
            f_fib = np.zeros(self.n_dofs, dtype=np.float64)
            k_fib = np.zeros(n_mel * 576, dtype=np.float64) if compute_tangent else None
            kf_ptr = k_fib.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if compute_tangent else ctypes.POINTER(ctypes.c_double)()

            rc_f = _LIB2.assemble_hex8_aniso_active(
                self.n_nodes, n_mel,
                self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                x_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._mhex_elems.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._mhex_fib.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                k1_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                k2_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                sa_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.spec.lambda_opt, self.spec.fl_width,
                1 if compute_tangent else 0,
                ctypes.byref(e_pas_fib), ctypes.byref(e_act_pot),
                f_fib.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                kf_ptr,
                gp_lam.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                gp_vt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc_f != 0:
                return Stage2AssemblyState(
                    np.inf, np.inf, 0, 0, 0, 0, f_tot, None,
                    gp_lam, gp_vt, np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), vm, jmin, 1.0, rc_f,
                )
            f_tot = f_tot + f_fib
            m_strain += float(e_pas_fib.value)
            if compute_tangent:
                rows_list.append(self._mhex_rows)
                cols_list.append(self._mhex_cols)
                vals_list.append(k_fib)

        # 3. L2/L3 Deep Fascia & Skin 3D Curved Membranes
        e_mem = ctypes.c_double(0.0)
        if self._mem_tris.shape[0] > 0:
            nt = self._mem_tris.shape[0]
            f_mem = np.zeros(self.n_dofs, dtype=np.float64)
            k_mem = np.zeros(nt * 81, dtype=np.float64) if compute_tangent else None
            km_ptr = k_mem.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if compute_tangent else ctypes.POINTER(ctypes.c_double)()
            tri_js = np.zeros(nt, dtype=np.float64)

            rc_m = _LIB2.assemble_membrane_tri3(
                self.n_nodes, nt,
                self.nodes_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                x_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._mem_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._mem_h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._mem_mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._mem_kf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._mem_fib.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1 if compute_tangent else 0,
                ctypes.byref(e_mem),
                f_mem.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                km_ptr,
                tri_js.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc_m != 0:
                return Stage2AssemblyState(
                    np.inf, np.inf, 0, 0, 0, 0, f_tot, None,
                    gp_lam, gp_vt, np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), vm, jmin, 1.0, rc_m,
                )
            f_tot = f_tot + f_mem
            if compute_tangent:
                rows_list.append(self._mem_rows)
                cols_list.append(self._mem_cols)
                vals_list.append(k_mem)

        # 4. Split-Node Hyaluronan Sliding Interface
        npairs = self._int_area.size
        e_int = ctypes.c_double(0.0)
        f_int_if = np.zeros(self.n_dofs, dtype=np.float64)
        k_int = np.zeros(npairs * 324, dtype=np.float64) if compute_tangent else None
        ki_ptr = k_int.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if compute_tangent else ctypes.POINTER(ctypes.c_double)()
        dn_arr = np.zeros(npairs, dtype=np.float64)
        slip_arr = np.zeros(npairs * 3, dtype=np.float64)
        nvec_arr = np.zeros(npairs * 3, dtype=np.float64)

        rc_i = _LIB2.assemble_sliding_interface(
            self.n_nodes, npairs,
            x_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._int_stencils.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._int_area.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._int_kn.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._int_kt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1 if compute_tangent else 0,
            ctypes.byref(e_int),
            f_int_if.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ki_ptr,
            dn_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            slip_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            nvec_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc_i != 0:
            return Stage2AssemblyState(
                np.inf, np.inf, 0, 0, 0, 0, f_tot, None,
                gp_lam, gp_vt, dn_arr, slip_arr.reshape(-1, 3), nvec_arr.reshape(-1, 3), vm, jmin, 1.0, rc_i,
            )
        f_tot = f_tot + f_int_if
        if compute_tangent:
            rows_list.append(self._int_rows)
            cols_list.append(self._int_cols)
            vals_list.append(k_int)

        K_T = None
        if compute_tangent:
            all_r = np.concatenate(rows_list)
            all_c = np.concatenate(cols_list)
            all_v = np.concatenate(vals_list)
            K_T = sp.csc_matrix((all_v, (all_r, all_c)), shape=(self.n_dofs, self.n_dofs))

        pas_e = m_strain + f_strain + float(e_mem.value) + float(e_int.value)
        tot_pot = pas_e + float(e_act_pot.value)
        vol_ratio = float(np.sum(vc) / max(np.sum(vr), 1e-30))

        return Stage2AssemblyState(
            total_potential=tot_pot,
            passive_strain_energy=pas_e,
            muscle_strain_energy=m_strain,
            fat_strain_energy=f_strain,
            membrane_strain_energy=float(e_mem.value),
            interface_strain_energy=float(e_int.value),
            f_int=f_tot,
            K_T=K_T,
            gp_lambda_fib=gp_lam,
            gp_Vg_Tact=gp_vt,
            interface_delta_n=dn_arr,
            interface_slip_tan=slip_arr.reshape(npairs, 3),
            interface_normal=nvec_arr.reshape(npairs, 3),
            elem_vm=vm,
            elem_j_min=jmin,
            vol_ratio=vol_ratio,
            status=0,
        )

    def gravity_force_vector(self, g_vec: np.ndarray) -> np.ndarray:
        g_field = np.tile(np.asarray(g_vec, dtype=np.float64).reshape(1, 3), (self.n_nodes, 1)).reshape(-1)
        return self.M_full @ g_field

    def _newton_solve_fixed_state(
        self,
        x_init: np.ndarray,
        f_ext: np.ndarray,
        activation: float,
        tol_force_n: float = 1e-7,
        max_iters: int = 85,
    ) -> tuple[np.ndarray, Stage2AssemblyState, float]:
        x = x_init.copy().reshape(-1)
        x_ref_flat = self.nodes_ref.reshape(-1)
        free = self.free_dofs
        eye_f = sp.eye(free.size, format="csc")
        lu_cached = None

        for _it in range(max_iters):
            st_f = self.assemble(x, activation=activation, compute_tangent=False)
            if st_f.status != 0:
                raise RuntimeError(f"Element inversion in Stage 2 Newton solve (status={st_f.status})")
            grad_f = st_f.f_int[free] - f_ext[free]
            res_n = float(np.linalg.norm(grad_f))
            if res_n <= tol_force_n:
                return x.reshape(self.n_nodes, 3), st_f, res_n

            # Fast Shamanskii chord step reusing cached sparse LU when contraction rate <= 0.65
            if lu_cached is not None:
                dx_c = lu_cached.solve(-grad_f)
                if np.all(np.isfinite(dx_c)):
                    x_try_c = x.copy()
                    x_try_c[free] += dx_c
                    st_c = self.assemble(x_try_c, activation=activation, compute_tangent=False)
                    if st_c.status == 0:
                        res_c = float(np.linalg.norm(st_c.f_int[free] - f_ext[free]))
                        if res_c <= 0.65 * res_n:
                            x = x_try_c
                            continue

            st = self.assemble(x, activation=activation, compute_tangent=True)
            if st.status != 0:
                raise RuntimeError(f"Element inversion in Stage 2 tangent assembly (status={st.status})")
            E0 = st.total_potential - float(np.dot(f_ext, x - x_ref_flat))
            K_ff = 0.5 * (st.K_T[free, :][:, free] + st.K_T[free, :][:, free].T)

            accepted = False
            for reg in (0.0, 1e-1, 1e1, 1e3, 1e5):
                try:
                    lu = spla.splu((K_ff + reg * eye_f).tocsc())
                    dx = lu.solve(-grad_f)
                except Exception:
                    continue
                if not np.all(np.isfinite(dx)):
                    continue
                slope = float(np.dot(grad_f, dx))
                if slope >= 0.0:
                    continue

                alpha = 1.0
                while alpha >= 1e-6:
                    x_try = x.copy()
                    x_try[free] += alpha * dx
                    st_try = self.assemble(x_try, activation=activation, compute_tangent=False)
                    if st_try.status == 0:
                        E_try = st_try.total_potential - float(np.dot(f_ext, x_try - x_ref_flat))
                        res_try = float(np.linalg.norm(st_try.f_int[free] - f_ext[free]))
                        if (E_try <= E0 + 1e-4 * alpha * slope + 1e-12 * max(abs(E0), 1.0)) or (
                            res_try <= (1.0 - 0.1 * alpha) * res_n
                        ):
                            x = x_try
                            lu_cached = lu if (reg == 0.0 and alpha >= 0.5) else None
                            accepted = True
                            break
                    alpha *= 0.5
                if accepted:
                    break
            if not accepted:
                raise RuntimeError(f"Stage 2 Newton line search stalled at residual={res_n:.3e} N")

        st_fin = self.assemble(x, activation=activation, compute_tangent=False)
        res_fin = float(np.linalg.norm(st_fin.f_int[free] - f_ext[free]))
        if res_fin > max(tol_force_n * 100.0, 1e-5):
            raise RuntimeError(f"Stage 2 Newton max_iters reached at residual={res_fin:.3e} N")
        return x.reshape(self.n_nodes, 3), st_fin, res_fin

    def solve_equilibrium_continuation(
        self,
        g_vec: np.ndarray,
        q_hip_deg: float = 0.0,
        activation: float = 0.0,
        n_steps: int = 4,
        x_start: Optional[np.ndarray] = None,
        q_hip_start_deg: float = 0.0,
        activation_start: float = 0.0,
        compute_projection: bool = True,
        tol_force_n: float = 1e-7,
    ) -> Stage2EquilibriumResult:
        """Homotopy continuation over gravity, hip angle q_hip, and activation a, with adaptive bisection."""
        f_grav_full = self.gravity_force_vector(g_vec)
        if x_start is None:
            x_cur = self.nodes_ref.copy()
            for gs in (0.35, 0.70, 1.0):
                x_cur, st_prev, _ = self._newton_solve_fixed_state(
                    x_cur, gs * f_grav_full, activation=0.0, tol_force_n=tol_force_n
                )
            q0 = 0.0
            a0 = 0.0
        else:
            x_cur = x_start.copy()
            st_prev = self.assemble(x_cur, activation=activation_start, compute_tangent=False)
            q0 = q_hip_start_deg
            a0 = activation_start

        # Depth-decayed basal hip-rotation predictor: km=0 follows bone 100%, decays to 0% at fascia & fat/skin
        gm = self.mesh
        nwm = gm.muscle_grid_node_ids.shape[2] - 1
        node_rot_w = np.zeros(self.n_nodes, dtype=np.float64)
        for km in range(nwm):
            df = km / float(nwm)
            node_rot_w[gm.muscle_grid_node_ids[:, :, km].reshape(-1)] = gm.base_femur_weight * ((1.0 - df) ** 2)

        w_act_cum = 0.0
        steps_eff = max(1, n_steps) if (abs(q_hip_deg - q0) > 1e-9 or abs(activation - a0) > 1e-9) else 1
        s_prog = 0.0
        ds = 1.0 / float(steps_eff)
        q_prev = q0

        while s_prog < 1.0 - 1e-12:
            ds_try = min(ds, 1.0 - s_prog)
            s_target = s_prog + ds_try
            q_s = q0 + s_target * (q_hip_deg - q0)
            a_s = a0 + s_target * (activation - a0)
            dq = q_s - q_prev

            x_old_eq = x_cur
            x_pred = x_cur.copy()
            if abs(dq) > 1e-12:
                ang_node = np.deg2rad(dq) * node_rot_w
                ca = np.cos(ang_node)
                sa = np.sin(ang_node)
                rel = x_pred - gm.hip_center_m[None, :]
                x_pred[:, 0] = gm.hip_center_m[0] + ca * rel[:, 0] - sa * rel[:, 2]
                x_pred[:, 1] = gm.hip_center_m[1] + rel[:, 1]
                x_pred[:, 2] = gm.hip_center_m[2] + sa * rel[:, 0] + ca * rel[:, 2]
            x_pred[gm.base_node_ids] = prescribe_hip_base_positions(gm, q_s)

            try:
                st_before = self.assemble(x_old_eq, activation=a_s, compute_tangent=False)
                x_next, st_after, _ = self._newton_solve_fixed_state(
                    x_pred, f_grav_full, activation=a_s, tol_force_n=tol_force_n
                )
            except RuntimeError:
                if ds_try <= 1.0 / 64.0:
                    raise
                ds = ds_try * 0.5
                continue

            if st_before.gp_lambda_fib.size > 0 and st_after.gp_lambda_fib.size > 0:
                d_lam = st_after.gp_lambda_fib - st_before.gp_lambda_fib
                vt_mid = 0.5 * (st_before.gp_Vg_Tact + st_after.gp_Vg_Tact)
                w_act_cum += float(-np.sum(vt_mid * d_lam))
            x_cur = x_next
            st_prev = st_after
            q_prev = q_s
            s_prog = s_target

        # Partition skeletal reactions onto Pelvis vs Femur
        r_sup = (st_prev.f_int - f_grav_full).reshape(self.n_nodes, 3)
        f_on_bone = -r_sup
        b_ids = self.mesh.base_node_ids
        is_fem = self.mesh.base_attachment_id == 1
        pel_ids = b_ids[~is_fem]
        fem_ids = b_ids[is_fem]

        f_pel = np.sum(f_on_bone[pel_ids], axis=0)
        m_pel = np.sum(np.cross(x_cur[pel_ids], f_on_bone[pel_ids]), axis=0)
        f_fem = np.sum(f_on_bone[fem_ids], axis=0)
        m_fem = np.sum(np.cross(x_cur[fem_ids], f_on_bone[fem_ids]), axis=0)

        decomp = self.compute_full_motion_decomposition(
            x_cur, st_prev, compute_projection=compute_projection
        )

        return Stage2EquilibriumResult(
            x_eq=x_cur,
            q_hip_deg=q_hip_deg,
            activation=activation,
            active_work_j=w_act_cum,
            passive_strain_energy_j=st_prev.passive_strain_energy,
            muscle_strain_energy_j=st_prev.muscle_strain_energy,
            fat_strain_energy_j=st_prev.fat_strain_energy,
            membrane_strain_energy_j=st_prev.membrane_strain_energy,
            interface_strain_energy_j=st_prev.interface_strain_energy,
            mean_fiber_stretch=float(np.mean(st_prev.gp_lambda_fib)) if st_prev.gp_lambda_fib.size > 0 else 1.0,
            vol_ratio=st_prev.vol_ratio,
            j_min=float(np.min(st_prev.elem_j_min)),
            f_pelvis_n=f_pel,
            m_pelvis_nm=m_pel,
            f_femur_n=f_fem,
            m_femur_nm=m_fem,
            residual_force_n=float(np.linalg.norm(st_prev.f_int[self.free_dofs] - f_grav_full[self.free_dofs])),
            decomposition=decomp,
            elem_vm_pa=st_prev.elem_vm,
        )

    def compute_full_motion_decomposition(
        self,
        x_cur_pelvis: np.ndarray,
        st: Optional[Stage2AssemblyState] = None,
        x_ref_override: Optional[np.ndarray] = None,
        x_pelvis_world: Optional[np.ndarray] = None,
        R_pelvis_world: Optional[np.ndarray] = None,
        compute_projection: bool = True,
    ) -> Dict[str, dict]:
        """Full Stage 2 5-component, 5-region, 3-axis + normal decomposition (§11.4).

        Components in pelvis frame F_p:
          u_s_tot   = x_skin - X_skin0 = u_m + u_f_tot
          u_m       = x_fascia_m - X_fascia0
          u_slip    = x_fat_inner - x_fascia_m  (direct Lagrangian material-pair jump)
          u_slip_t  = (I - n_m n_m^T) u_slip    (direct tangential material slip)
          u_f_bulk  = (x_skin - x_fat_inner) - (X_skin0 - X_fascia0)
          u_f_tot   = u_slip + u_f_bulk
          u_proj_ap = x_fascia_closest_to_skin - x_fascia_m (apparent closest-point projection shift!)
          u_s_norm  = u_s_tot . n_skin_ref      (local outward surface normal prominence / bulging)
        """
        gm = self.mesh
        X0 = self.nodes_ref if x_ref_override is None else x_ref_override
        if st is None:
            st = self.assemble(x_cur_pelvis, activation=0.0, compute_tangent=False)

        s_ids = gm.skin_node_ids
        fm_ids = gm.fascia_muscle_node_ids
        fi_ids = gm.fat_inner_node_ids
        n_s0 = gm.skin_normal_ref

        u_s = x_cur_pelvis[s_ids] - X0[s_ids]
        u_m = x_cur_pelvis[fm_ids] - X0[fm_ids]
        u_slip = x_cur_pelvis[fi_ids] - x_cur_pelvis[fm_ids]
        u_slip_tan = st.interface_slip_tan
        u_f_bulk = (x_cur_pelvis[s_ids] - x_cur_pelvis[fi_ids]) - (X0[s_ids] - X0[fi_ids])
        u_f = u_slip + u_f_bulk

        # Pelvis rigid-body motion contribution in world frame
        xp = np.zeros(3) if x_pelvis_world is None else np.asarray(x_pelvis_world, dtype=float)
        Rp = np.eye(3) if R_pelvis_world is None else np.asarray(R_pelvis_world, dtype=float)
        u_pelvis_rigid = xp[None, :] + (X0[s_ids] @ (Rp.T - np.eye(3)))

        # Local outward surface normal prominence (bulging > 0 outward, flattening/sag < 0 inward)
        u_s_n = np.einsum("ij,ij->i", u_s, n_s0)
        u_m_n = np.einsum("ij,ij->i", u_m, n_s0)
        u_f_n = np.einsum("ij,ij->i", u_f, n_s0)

        # Closest-point projection onto deformed fascia triangulated surface (apparent shift vs true slip)
        if compute_projection:
            proj_pts, _, _ = closest_point_on_triangles(
                x_cur_pelvis[s_ids], x_cur_pelvis, gm.fascia_tris
            )
            u_proj_apparent = proj_pts - x_cur_pelvis[fm_ids]
            # Project onto deformed fascia tangent plane
            nm = st.interface_normal
            dn_p = np.einsum("ij,ij->i", u_proj_apparent, nm)
            u_proj_tan = u_proj_apparent - dn_p[:, None] * nm
        else:
            u_proj_tan = np.zeros_like(u_slip_tan)

        id_err = float(np.max(np.linalg.norm((X0[s_ids] + u_m + u_slip + u_f_bulk) - x_cur_pelvis[s_ids], axis=1)))
        areas = gm.skin_patch_area

        def _w_ms(arr: np.ndarray, w: np.ndarray, ws: float) -> float:
            return float(np.sum(w * arr) / ws)

        def _summarize(mask: np.ndarray) -> dict:
            w = areas[mask]
            ws = float(np.sum(w))

            us_sq = np.sum(u_s[mask] ** 2, axis=1)
            um_sq = np.sum(u_m[mask] ** 2, axis=1)
            uf_sq = np.sum(u_f[mask] ** 2, axis=1)
            ufb_sq = np.sum(u_f_bulk[mask] ** 2, axis=1)
            usl_sq = np.sum(u_slip_tan[mask] ** 2, axis=1)
            uprj_sq = np.sum(u_proj_tan[mask] ** 2, axis=1)
            upel_sq = np.sum(u_pelvis_rigid[mask] ** 2, axis=1)
            cross_mf = 2.0 * np.sum(u_m[mask] * u_f[mask], axis=1)

            ms_s = _w_ms(us_sq, w, ws)
            ms_m = _w_ms(um_sq, w, ws)
            ms_f = _w_ms(uf_sq, w, ws)
            ms_fb = _w_ms(ufb_sq, w, ws)
            ms_sl = _w_ms(usl_sq, w, ws)
            ms_prj = _w_ms(uprj_sq, w, ws)
            ms_pel = _w_ms(upel_sq, w, ws)
            ms_cross = _w_ms(cross_mf, w, ws)

            # 3-axis RMS & mean-squares (mm and mm^2)
            axes_dict = {}
            for d_i, ax_lbl in enumerate(("x", "y", "z")):
                ms_sd = _w_ms(u_s[mask, d_i] ** 2, w, ws) * 1e6
                ms_md = _w_ms(u_m[mask, d_i] ** 2, w, ws) * 1e6
                ms_fd = _w_ms(u_f[mask, d_i] ** 2, w, ws) * 1e6
                ms_sld = _w_ms(u_slip_tan[mask, d_i] ** 2, w, ws) * 1e6
                cr_d = _w_ms(2.0 * u_m[mask, d_i] * u_f[mask, d_i], w, ws) * 1e6
                axes_dict[ax_lbl] = {
                    "u_s_rms_mm": float(np.sqrt(ms_sd)),
                    "u_m_rms_mm": float(np.sqrt(ms_md)),
                    "u_f_rms_mm": float(np.sqrt(ms_fd)),
                    "u_slip_mat_rms_mm": float(np.sqrt(ms_sld)),
                    "ms_u_s_mm2": ms_sd,
                    "ms_u_m_mm2": ms_md,
                    "ms_u_f_mm2": ms_fd,
                    "cross_2um_uf_mm2": cr_d,
                    "mean_u_s_mm": float(np.sum(w * u_s[mask, d_i]) / ws) * 1e3,
                }

            return {
                "area_cm2": ws * 1e4,
                "pelvis_rigid_rms_mm": float(np.sqrt(ms_pel)) * 1e3,
                "u_s_rms_mm": float(np.sqrt(ms_s)) * 1e3,
                "u_m_rms_mm": float(np.sqrt(ms_m)) * 1e3,
                "u_f_rms_mm": float(np.sqrt(ms_f)) * 1e3,
                "u_f_bulk_rms_mm": float(np.sqrt(ms_fb)) * 1e3,
                "u_slip_mat_rms_mm": float(np.sqrt(ms_sl)) * 1e3,
                "u_slip_proj_apparent_rms_mm": float(np.sqrt(ms_prj)) * 1e3,
                "rel_ratio_uf_over_us": float(np.sqrt(ms_f / ms_s)) if ms_s > 1e-24 else 0.0,
                "ms_u_s_mm2": ms_s * 1e6,
                "ms_u_m_mm2": ms_m * 1e6,
                "ms_u_f_mm2": ms_f * 1e6,
                "ms_u_slip_mat_mm2": ms_sl * 1e6,
                "cross_2um_uf_mm2": ms_cross * 1e6,
                "normal_bulge_s_mean_mm": float(np.sum(w * u_s_n[mask]) / ws) * 1e3,
                "normal_bulge_s_rms_mm": float(np.sqrt(_w_ms(u_s_n[mask] ** 2, w, ws))) * 1e3,
                "normal_bulge_m_mean_mm": float(np.sum(w * u_m_n[mask]) / ws) * 1e3,
                "normal_bulge_f_mean_mm": float(np.sum(w * u_f_n[mask]) / ws) * 1e3,
                "axes": axes_dict,
                "identity_max_err_m": id_err,
            }

        out: Dict[str, dict] = {"all": _summarize(np.ones(s_ids.size, dtype=bool))}
        for r_idx, r_name in enumerate(REGION_NAMES):
            out[r_name] = _summarize(gm.skin_region_id == r_idx)
        return out

    def solve_modal(self, x_eq: np.ndarray, activation: float = 0.0, num_modes: int = 10) -> dict:
        """Compute exact linearized eigenfrequencies and directional modal effective masses at (x_eq, a)."""
        st = self.assemble(x_eq, activation=activation, compute_tangent=True)
        if st.status != 0 or st.K_T is None:
            raise RuntimeError("Modal linearization failed.")
        free = self.free_dofs
        K_ff = 0.5 * (st.K_T[free, :][:, free] + st.K_T[free, :][:, free].T)
        M_ff = 0.5 * (self.M_full[free, :][:, free] + self.M_full[free, :][:, free].T)

        k_req = min(num_modes, free.size - 2)
        evals, evecs = spla.eigsh(K_ff, k=k_req, M=M_ff, sigma=0.0, which="LM")
        order = np.argsort(evals)
        evals = np.maximum(evals[order], 0.0)
        evecs = evecs[:, order]
        freqs = np.sqrt(evals) / (2.0 * np.pi)

        d_vecs = np.zeros((3, self.n_dofs))
        for a in range(3):
            d_vecs[a, a::3] = 1.0
        d_free = d_vecs[:, free]

        m_eff = np.zeros((k_req, 3))
        for k in range(k_req):
            pf = evecs[:, k]
            pf /= float(np.sqrt(pf @ (M_ff @ pf)))
            for a in range(3):
                m_eff[k, a] = float(pf @ (M_ff @ d_free[a])) ** 2

        return {
            "freqs_hz": freqs,
            "modal_eff_mass_kg": m_eff,
            "free_mass_kg": self.free_mass_kg,
        }

    def solve_exact_harmonic_6dof(
        self,
        x_eq: np.ndarray,
        activation: float,
        freqs_hz: np.ndarray,
        acc_amp_trans_mps2: float = 1.0,
        ang_acc_amp_rads2: float = 10.0,
    ) -> list[dict]:
        """Solve exact full-space sparse complex harmonic response across all 6 pelvic DOFs.

        Pelvic 6-DOF unit excitations:
          0: AP_X, 1: ML_Y, 2: SI_Z (unit base acceleration acc_amp_trans_mps2 [m/s^2])
          3: Roll_Rx, 4: Pitch_Ry, 5: Yaw_Rz (angular acceleration ang_acc_amp_rads2 [rad/s^2] about origin)
        """
        st = self.assemble(x_eq, activation=activation, compute_tangent=True)
        if st.status != 0 or st.K_T is None:
            raise RuntimeError("Harmonic linearization failed.")

        free = self.free_dofs
        K_ff = 0.5 * (st.K_T[free, :][:, free] + st.K_T[free, :][:, free].T)
        M_ff = self.M_full[free, :][:, free]
        C_vis = self.build_viscoelastic_matrix(activation=activation)
        C_ff = C_vis[free, :][:, free]

        # Build 6-column base kinematic influence matrix D_all (3*N, 6)
        D_all = np.zeros((self.n_dofs, 6), dtype=np.float64)
        for a in range(3):
            D_all[a::3, a] = 1.0
        # Rotational rigid acceleration field about pelvis origin: e_rot x x_eq
        e_axes = np.eye(3)
        for r_i in range(3):
            rot_field = np.cross(e_axes[r_i][None, :], x_eq)  # (N, 3)
            D_all[:, 3 + r_i] = rot_field.reshape(-1)

        amps = np.array([
            acc_amp_trans_mps2, acc_amp_trans_mps2, acc_amp_trans_mps2,
            ang_acc_amp_rads2, ang_acc_amp_rads2, ang_acc_amp_rads2,
        ])
        # Effective inertial load on free DOFs for base acceleration A_col: RHS = - (M_full @ D_all)[free] * amps
        MD_full = self.M_full @ D_all  # (3*N, 6)
        RHS_free = -(MD_full[free, :] * amps[None, :]).astype(np.complex128)

        gm = self.mesh
        s_ids = gm.skin_node_ids
        fm_ids = gm.fascia_muscle_node_ids
        fi_ids = gm.fat_inner_node_ids
        nm_eq = st.interface_normal
        ns_0 = gm.skin_normal_ref
        areas = gm.skin_patch_area
        area_tot = float(np.sum(areas))
        cmask = gm.skin_region_id == 1
        cw = areas[cmask]
        cw_sum = float(np.sum(cw))

        b_ids = gm.base_node_ids
        is_fem = gm.base_attachment_id == 1
        pel_ids = b_ids[~is_fem]
        fem_ids = b_ids[is_fem]
        dof_names = ("AP_X", "ML_Y", "SI_Z", "Roll_Rx", "Pitch_Ry", "Yaw_Rz")

        rows = []
        for f_hz in freqs_hz:
            w = 2.0 * np.pi * float(f_hz)
            Z_dyn = (-(w ** 2) * M_ff + (1j * w) * C_ff + K_ff).tocsc()
            lu = spla.splu(Z_dyn)
            U_free = lu.solve(RHS_free)  # (n_free, 6) complex128

            U_full = np.zeros((self.n_dofs, 6), dtype=np.complex128)
            U_full[free, :] = U_free

            # Total complex base reaction force:
            # r_support = (K_T + i*w*C_vis - w^2*M_full) U_full + M_full D_all amps
            # Force ON bone: f_on_bone = -r_support
            KU = st.K_T @ U_full + (1j * w) * (C_vis @ U_full) - (w ** 2) * (self.M_full @ U_full)
            F_on_bone_all = -(KU + MD_full * amps[None, :])  # (3*N, 6)

            for col, d_name in enumerate(dof_names):
                uf_col = U_free[:, col]
                u3 = U_full[:, col].reshape(self.n_nodes, 3)

                # Viscoelastic dissipated energy per cycle: E_diss = pi * w * u_f^H C_ff u_f
                # (Since u(t) = Re(U e^{iwt}), time-average power is 0.5 * w^2 * U^H C U, cycle T = 2*pi/w -> pi * w * U^H C U)
                e_diss_cycle = float(np.pi * w * np.real(np.vdot(uf_col, C_ff @ uf_col)))

                us = u3[s_ids]               # (N_surf, 3) complex
                um = u3[fm_ids]
                uslip = u3[fi_ids] - u3[fm_ids]
                # Project slip onto fascia tangent plane
                dn_c = np.einsum("ij,ij->i", uslip, nm_eq)
                uslip_t = uslip - dn_c[:, None] * nm_eq
                uf = us - um
                us_norm = np.einsum("ij,ij->i", us, ns_0)

                # Time-averaged mean squares over one harmonic cycle: <Re(A e^{iwt})^2> = 0.5 * |A|^2
                # Cross-term <2 u_m . u_f> = Re(u_m^* . u_f)
                ms_s = float(0.5 * np.sum(areas * np.sum(np.abs(us) ** 2, axis=1)) / area_tot)
                ms_m = float(0.5 * np.sum(areas * np.sum(np.abs(um) ** 2, axis=1)) / area_tot)
                ms_f = float(0.5 * np.sum(areas * np.sum(np.abs(uf) ** 2, axis=1)) / area_tot)
                ms_sl = float(0.5 * np.sum(areas * np.sum(np.abs(uslip_t) ** 2, axis=1)) / area_tot)
                ms_cr = float(np.sum(areas * np.real(np.sum(np.conj(um) * uf, axis=1))) / area_tot)
                ms_sn = float(0.5 * np.sum(areas * (np.abs(us_norm) ** 2)) / area_tot)

                # Central region dominant response & phase lag relative to inertial forcing (-amps[col])
                dom_ax = col if col < 3 else 2
                us_c_mean = np.sum(cw[:, None] * us[cmask], axis=0) / cw_sum
                um_c_mean = np.sum(cw[:, None] * um[cmask], axis=0) / cw_sum
                uf_c_mean = np.sum(cw[:, None] * uf[cmask], axis=0) / cw_sum

                # Relative displacement response wrt -base_acc (static limit phase = 0 deg)
                phase_s_deg = float(-np.rad2deg(np.angle(-us_c_mean[dom_ax])))
                if phase_s_deg < -30.0:
                    phase_s_deg += 360.0
                # Phase lag of fat relative motion behind fascia motion
                phase_f_rel_m_deg = float(-np.rad2deg(np.angle(uf_c_mean[dom_ax] / (um_c_mean[dom_ax] + 1e-30))))

                f_bone_3 = F_on_bone_all[:, col].reshape(self.n_nodes, 3)
                f_pel = np.sum(f_bone_3[pel_ids], axis=0)
                f_fem = np.sum(f_bone_3[fem_ids], axis=0)
                f_tot_b = f_pel + f_fem

                if col < 3:
                    dyn_eff_mass = float(np.abs(f_tot_b[col]) / amps[col])
                else:
                    # Rotational effective moment of inertia [kg*m^2]
                    m_tot_b = np.sum(np.cross(x_eq[b_ids], f_bone_3[b_ids]), axis=0)
                    dyn_eff_mass = float(np.abs(m_tot_b[col - 3]) / amps[col])

                row = {
                    "activation": activation,
                    "freq_hz": float(f_hz),
                    "excitation_dof": d_name,
                    "amp_input": float(amps[col]),
                    "u_s_rms_mm": float(np.sqrt(ms_s)) * 1e3,
                    "u_m_rms_mm": float(np.sqrt(ms_m)) * 1e3,
                    "u_f_rms_mm": float(np.sqrt(ms_f)) * 1e3,
                    "u_slip_mat_rms_mm": float(np.sqrt(ms_sl)) * 1e3,
                    "u_s_normal_rms_mm": float(np.sqrt(ms_sn)) * 1e3,
                    "rel_ratio_uf_over_us": float(np.sqrt(ms_f / ms_s)) if ms_s > 1e-30 else 0.0,
                    "ms_u_s_mm2": ms_s * 1e6,
                    "ms_u_m_mm2": ms_m * 1e6,
                    "ms_u_f_mm2": ms_f * 1e6,
                    "cross_2um_uf_mm2": ms_cr * 1e6,
                    "central_u_s_amp_mm": float(np.abs(us_c_mean[dom_ax])) * 1e3,
                    "central_u_f_amp_mm": float(np.abs(uf_c_mean[dom_ax])) * 1e3,
                    "phase_lag_s_deg": phase_s_deg,
                    "phase_lag_f_vs_m_deg": phase_f_rel_m_deg,
                    "dyn_eff_mass_or_inertia": dyn_eff_mass,
                    "f_react_total_amp_n": float(np.linalg.norm(np.abs(f_tot_b))),
                    "f_react_pelvis_amp_n": float(np.linalg.norm(np.abs(f_pel))),
                    "f_react_femur_amp_n": float(np.linalg.norm(np.abs(f_fem))),
                    "e_diss_per_cycle_mj": e_diss_cycle * 1e3,
                }
                # Regional amplitudes
                for r_i, r_name in enumerate(REGION_NAMES):
                    rm = gm.skin_region_id == r_i
                    rw = areas[rm]
                    rws = float(np.sum(rw))
                    rms_rs = float(np.sqrt(0.5 * np.sum(rw * np.sum(np.abs(us[rm]) ** 2, axis=1)) / rws)) * 1e3
                    rms_rf = float(np.sqrt(0.5 * np.sum(rw * np.sum(np.abs(uf[rm]) ** 2, axis=1)) / rws)) * 1e3
                    row[f"u_s_rms_{r_name}_mm"] = rms_rs
                    row[f"u_f_rms_{r_name}_mm"] = rms_rf
                rows.append(row)

        return rows

    def simulate_dynamic_excitation(
        self,
        x_eq: np.ndarray,
        g_vec: np.ndarray,
        activation: float,
        pelvis_acc_fn,
        duration_s: float,
        dt_s: float = 0.001,
        tol_force_n: float = 1e-6,
        record_frames_stride: int = 0,
    ) -> dict:
        """Nonlinear implicit Newmark-beta time-domain response under arbitrary pelvic acceleration a_p(t)."""
        n_steps = int(round(duration_s / dt_s))
        t_arr = np.linspace(0.0, n_steps * dt_s, n_steps + 1)

        free = self.free_dofs
        M_ff = self.M_full[free, :][:, free]
        C_vis = self.build_viscoelastic_matrix(activation=activation)
        C_ff = C_vis[free, :][:, free]
        f_grav = self.gravity_force_vector(g_vec)

        c0 = 4.0 / (dt_s * dt_s)
        c1 = 2.0 / dt_s
        st_eq = self.assemble(x_eq, activation=activation, compute_tangent=True)
        lu_dyn = spla.splu((c0 * M_ff + c1 * C_ff + st_eq.K_T[free, :][:, free]).tocsc())

        x = x_eq.copy().reshape(-1)
        v_free = np.zeros(free.size)
        ap0 = np.asarray(pelvis_acc_fn(0.0), dtype=float)
        f_inert0 = -self.gravity_force_vector(ap0)
        a_free = spla.spsolve(M_ff, f_grav[free] + f_inert0[free] - st_eq.f_int[free])

        gm = self.mesh
        s_ids = gm.skin_node_ids
        fm_ids = gm.fascia_muscle_node_ids
        fi_ids = gm.fat_inner_node_ids
        b_ids = gm.base_node_ids
        is_fem = gm.base_attachment_id == 1
        pel_ids = b_ids[~is_fem]
        fem_ids = b_ids[is_fem]
        cmask = gm.skin_region_id == 1
        cw = gm.skin_patch_area[cmask]
        cws = float(np.sum(cw))

        u_cs = np.zeros((n_steps + 1, 3))
        u_cm = np.zeros((n_steps + 1, 3))
        u_cf = np.zeros((n_steps + 1, 3))
        u_cslip = np.zeros((n_steps + 1, 3))
        f_pel_h = np.zeros((n_steps + 1, 3))
        f_fem_h = np.zeros((n_steps + 1, 3))
        w_diss_h = np.zeros(n_steps + 1)
        frames = []

        us_all_h = np.zeros((n_steps + 1, s_ids.size, 3))
        um_all_h = np.zeros((n_steps + 1, s_ids.size, 3))
        uf_all_h = np.zeros((n_steps + 1, s_ids.size, 3))
        uslip_all_h = np.zeros((n_steps + 1, s_ids.size, 3))

        def _rec(idx: int, xv: np.ndarray, vf: np.ndarray, af: np.ndarray, st: Stage2AssemblyState, ap: np.ndarray, wd: float):
            x3 = xv.reshape(self.n_nodes, 3)
            du_s = x3[s_ids] - x_eq[s_ids]
            du_m = x3[fm_ids] - x_eq[fm_ids]
            du_sl = st.interface_slip_tan - st_eq.interface_slip_tan
            du_f = du_s - du_m
            us_all_h[idx] = du_s
            um_all_h[idx] = du_m
            uf_all_h[idx] = du_f
            uslip_all_h[idx] = du_sl

            u_cs[idx] = np.sum(cw[:, None] * du_s[cmask], axis=0) / cws
            u_cm[idx] = np.sum(cw[:, None] * du_m[cmask], axis=0) / cws
            u_cf[idx] = np.sum(cw[:, None] * du_f[cmask], axis=0) / cws
            u_cslip[idx] = np.sum(cw[:, None] * du_sl[cmask], axis=0) / cws

            v_full = np.zeros(self.n_dofs)
            v_full[free] = vf
            a_full = np.zeros(self.n_dofs)
            a_full[free] = af
            f_in = -self.gravity_force_vector(ap)
            r_sup = (self.M_full @ a_full + C_vis @ v_full + st.f_int - f_grav - f_in).reshape(self.n_nodes, 3)
            f_on_b = -r_sup
            f_pel_h[idx] = np.sum(f_on_b[pel_ids], axis=0)
            f_fem_h[idx] = np.sum(f_on_b[fem_ids], axis=0)
            w_diss_h[idx] = wd
            if record_frames_stride > 0 and (idx % record_frames_stride == 0):
                frames.append((t_arr[idx], x3.copy()))

        _rec(0, x, v_free, a_free, st_eq, ap0, 0.0)
        cum_diss = 0.0

        for n in range(n_steps):
            t_next = t_arr[n + 1]
            ap_next = np.asarray(pelvis_acc_fn(t_next), dtype=float)
            f_ext_next = f_grav - self.gravity_force_vector(ap_next)

            x_old_f = x[free].copy()
            v_old_f = v_free.copy()
            a_old_f = a_free.copy()

            x_new = x.copy()
            x_new[free] = x_old_f + dt_s * v_old_f + 0.25 * (dt_s ** 2) * a_old_f

            for _it in range(25):
                dx_f = x_new[free] - x_old_f
                a_new_f = c0 * dx_f - (4.0 / dt_s) * v_old_f - a_old_f
                v_new_f = c1 * dx_f - v_old_f

                need_ref = (_it > 0 and _it % 8 == 0)
                st = self.assemble(x_new, activation=activation, compute_tangent=need_ref)
                if st.status != 0:
                    raise RuntimeError(f"Stage 2 dynamic step {n} inverted element!")
                res = (M_ff @ a_new_f) + (C_ff @ v_new_f) + st.f_int[free] - f_ext_next[free]
                if float(np.linalg.norm(res)) <= tol_force_n:
                    break
                if need_ref and st.K_T is not None:
                    lu_dyn = spla.splu((c0 * M_ff + c1 * C_ff + st.K_T[free, :][:, free]).tocsc())
                x_new[free] += lu_dyn.solve(-res)

            dx_f = x_new[free] - x_old_f
            a_new_f = c0 * dx_f - (4.0 / dt_s) * v_old_f - a_old_f
            v_new_f = c1 * dx_f - v_old_f
            v_mid = 0.5 * (v_old_f + v_new_f)
            pd_step = float(v_mid @ (C_ff @ v_mid))
            cum_diss += dt_s * pd_step

            x = x_new
            v_free = v_new_f
            a_free = a_new_f
            st_end = self.assemble(x, activation=activation, compute_tangent=False)
            _rec(n + 1, x, v_free, a_free, st_end, ap_next, cum_diss)

        # Steady-half window (second half of simulation) regional RMS, mean-squares, and cross-terms
        half_idx = n_steps // 2
        areas = gm.skin_patch_area
        area_tot = float(np.sum(areas))
        us_ss = us_all_h[half_idx:]
        um_ss = um_all_h[half_idx:]
        uf_ss = uf_all_h[half_idx:]
        usl_ss = uslip_all_h[half_idx:]

        ms_s_node = np.mean(np.sum(us_ss ** 2, axis=2), axis=0)
        ms_m_node = np.mean(np.sum(um_ss ** 2, axis=2), axis=0)
        ms_f_node = np.mean(np.sum(uf_ss ** 2, axis=2), axis=0)
        ms_sl_node = np.mean(np.sum(usl_ss ** 2, axis=2), axis=0)
        cr_node = np.mean(2.0 * np.sum(um_ss * uf_ss, axis=2), axis=0)

        ms_s = float(np.sum(areas * ms_s_node) / area_tot)
        ms_m = float(np.sum(areas * ms_m_node) / area_tot)
        ms_f = float(np.sum(areas * ms_f_node) / area_tot)
        ms_sl = float(np.sum(areas * ms_sl_node) / area_tot)
        ms_cr = float(np.sum(areas * cr_node) / area_tot)

        f_tot_ss = f_pel_h[half_idx:] + f_fem_h[half_idx:]
        fz_p2p = float(np.max(f_tot_ss[:, 2]) - np.min(f_tot_ss[:, 2]))

        return {
            "t_s": t_arr,
            "u_central_s_m": u_cs,
            "u_central_m_m": u_cm,
            "u_central_f_m": u_cf,
            "u_central_slip_m": u_cslip,
            "f_pelvis_n": f_pel_h,
            "f_femur_n": f_fem_h,
            "w_diss_j": w_diss_h,
            "steady_u_s_rms_mm": float(np.sqrt(ms_s)) * 1e3,
            "steady_u_m_rms_mm": float(np.sqrt(ms_m)) * 1e3,
            "steady_u_f_rms_mm": float(np.sqrt(ms_f)) * 1e3,
            "steady_u_slip_mat_rms_mm": float(np.sqrt(ms_sl)) * 1e3,
            "steady_ms_u_s_mm2": ms_s * 1e6,
            "steady_ms_u_m_mm2": ms_m * 1e6,
            "steady_ms_u_f_mm2": ms_f * 1e6,
            "steady_cross_2um_uf_mm2": ms_cr * 1e6,
            "steady_fz_p2p_n": fz_p2p,
            "frames": frames,
        }
