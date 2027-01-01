"""Fast deterministic regression tests for GluteStudy v0.1 invariants (< 2 seconds)."""

from __future__ import annotations
import unittest
import numpy as np

from glute_study.v01.geometry.glute_geometry import GlutealGeometryParams, REGION_NAMES
from glute_study.v01.materials.constitutive import (
    build_material_configs,
    load_config,
    shear_and_nu_to_kappa,
)
from glute_study.v01.meshes.mesh_generator import generate_box_mesh, generate_gluteal_mesh
from glute_study.v01.solvers.fem3d_solver import FEM3DSolver


class TestGluteStudyV01Invariants(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()
        self.gp = GlutealGeometryParams.from_config(self.cfg)
        self.mesh = generate_gluteal_mesh(self.gp, n_u=4, n_v=5, n_w_muscle=2, n_w_fat=2)
        self.mats = build_material_configs(self.cfg, 5.5e-4, 4.0e-4)

    def test_analytical_gradient_and_symmetric_tangent_hex8_fbar(self) -> None:
        slv = FEM3DSolver.from_gluteal_mesh(self.mesh, self.mats["L1_SetA_Then2012"])
        rng = np.random.default_rng(123)
        x = self.mesh.nodes_ref.reshape(-1).copy()
        x[slv.free_dofs] += 0.0008 * rng.standard_normal(slv.free_dofs.size)
        st = slv.assemble(x, compute_tangent=True)
        self.assertEqual(st.status, 0)

        K = st.K_T.toarray()
        sym_err = np.max(np.abs(K - K.T)) / np.max(np.abs(K))
        self.assertLess(sym_err, 1e-13)

        v = np.zeros_like(x)
        v[slv.free_dofs] = rng.standard_normal(slv.free_dofs.size)
        v /= np.linalg.norm(v)
        eps = 1e-7
        sp_p = slv.assemble(x + eps * v, compute_tangent=False)
        sp_m = slv.assemble(x - eps * v, compute_tangent=False)
        fd_g = (sp_p.strain_energy - sp_m.strain_energy) / (2.0 * eps)
        an_g = float(np.dot(st.f_int, v))
        self.assertLess(abs(fd_g - an_g) / max(abs(an_g), 1e-12), 1e-7)

        fd_kv = (sp_p.f_int - sp_m.f_int) / (2.0 * eps)
        an_kv = K @ v
        self.assertLess(np.linalg.norm(fd_kv - an_kv) / np.linalg.norm(an_kv), 1e-7)

    def test_finite_deformation_surface_decomposition_identity(self) -> None:
        slv = FEM3DSolver.from_gluteal_mesh(self.mesh, self.mats["L1_SetB_SWE_Adipose"])
        rng = np.random.default_rng(999)
        # Apply large arbitrary finite displacement field up to 25 mm
        x_def = self.mesh.nodes_ref + 0.015 * rng.standard_normal(self.mesh.nodes_ref.shape)
        decomp = slv.compute_surface_decomposition(x_def)
        self.assertIn("all", decomp)
        for r_name in REGION_NAMES:
            self.assertIn(r_name, decomp)
            self.assertGreater(decomp[r_name]["area_cm2"], 0.0)
            self.assertLess(decomp[r_name]["identity_max_err_m"], 1e-14)

    def test_l0_and_l1_exact_mass_equality(self) -> None:
        slv_l1 = FEM3DSolver.from_gluteal_mesh(self.mesh, self.mats["L1_SetA_Then2012"])
        st = slv_l1.assemble(self.mesh.nodes_ref, compute_tangent=False)
        is_m = self.mesh.elem_layer == 0
        vm = float(np.sum(st.elem_vol_ref[is_m]))
        vf = float(np.sum(st.elem_vol_ref[~is_m]))
        mats_exact = build_material_configs(self.cfg, vm, vf)
        slv_l0 = FEM3DSolver.from_gluteal_mesh(self.mesh, mats_exact["L0_Homogeneous_SetA"])
        self.assertAlmostEqual(slv_l0.total_mass_kg, slv_l1.total_mass_kg, places=12)

    def test_tet4_analytical_tangent(self) -> None:
        nodes, elems = generate_box_mesh(0.04, 0.04, 0.04, 2, 2, 2, elem_type="tet4")
        nel = elems.shape[0]
        mu = np.full(nel, 1500.0)
        kap = np.full(nel, shear_and_nu_to_kappa(1500.0, 0.45))
        slv = FEM3DSolver(nodes, elems, "tet4", mu, kap, np.full(nel, 1000.0), np.zeros(nel), np.array([0]))
        rng = np.random.default_rng(7)
        x = nodes.reshape(-1) + 0.001 * rng.standard_normal(nodes.size)
        st = slv.assemble(x, compute_tangent=True)
        K = st.K_T.toarray()
        v = rng.standard_normal(nodes.size)
        v /= np.linalg.norm(v)
        eps = 1e-7
        p = slv.assemble(x + eps * v, compute_tangent=False)
        m = slv.assemble(x - eps * v, compute_tangent=False)
        self.assertLess(np.linalg.norm((p.f_int - m.f_int) / (2 * eps) - K @ v) / np.linalg.norm(K @ v), 1e-7)


if __name__ == "__main__":
    unittest.main()
