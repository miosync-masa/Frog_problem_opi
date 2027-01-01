"""Deterministic verification tests for Stage 2 L2/L3 constitutive laws, slip, and invariants."""

from __future__ import annotations
import unittest
import numpy as np

from glute_study.v01.geometry.glute_geometry import GlutealGeometryParams
from glute_study.v01.materials.constitutive import load_config
from glute_study.v01.meshes.mesh_stage2 import generate_split_interface_gluteal_mesh
from glute_study.v01.solvers.fem3d_stage2 import Stage2ConstitutiveSpec, Stage2FEM3DSolver


class TestGluteStudyStage2Invariants(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()
        self.gp = GlutealGeometryParams.from_config(self.cfg)
        self.mesh = generate_split_interface_gluteal_mesh(
            self.gp, n_u=4, n_v=5, n_w_muscle=2, n_w_fat=2
        )

    def test_l3_full_analytical_gradient_and_symmetric_tangent_with_activation(self) -> None:
        spec = Stage2ConstitutiveSpec.from_config(self.cfg, "L3_Full")
        slv = Stage2FEM3DSolver(self.mesh, spec)
        rng = np.random.default_rng(2026)
        x = self.mesh.nodes_ref.reshape(-1).copy()
        x[slv.free_dofs] += 0.0006 * rng.standard_normal(slv.free_dofs.size)

        act = 0.65
        st = slv.assemble(x, activation=act, compute_tangent=True)
        self.assertEqual(st.status, 0)
        K = st.K_T.toarray()
        sym_err = np.max(np.abs(K - K.T)) / np.max(np.abs(K))
        self.assertLess(sym_err, 1e-12)

        v = np.zeros_like(x)
        v[slv.free_dofs] = rng.standard_normal(slv.free_dofs.size)
        v /= np.linalg.norm(v)
        eps = 1e-7
        sp_p = slv.assemble(x + eps * v, activation=act, compute_tangent=False)
        sp_m = slv.assemble(x - eps * v, activation=act, compute_tangent=False)

        fd_g = (sp_p.total_potential - sp_m.total_potential) / (2.0 * eps)
        an_g = float(np.dot(st.f_int, v))
        self.assertLess(abs(fd_g - an_g) / max(abs(an_g), 1e-12), 1e-6)

        fd_kv = (sp_p.f_int - sp_m.f_int) / (2.0 * eps)
        an_kv = K @ v
        self.assertLess(np.linalg.norm(fd_kv - an_kv) / np.linalg.norm(an_kv), 1e-6)

    def test_so3_rigid_rotation_invariance_membranes_interface_and_fibers(self) -> None:
        spec = Stage2ConstitutiveSpec.from_config(self.cfg, "L3_Full")
        slv = Stage2FEM3DSolver(self.mesh, spec)
        axis = np.array([1.0, -2.0, 2.0]) / 3.0
        th = np.deg2rad(67.0)
        K = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])
        R = np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)
        t_shift = np.array([0.30, -0.18, 0.42])

        x_rot = (self.mesh.nodes_ref @ R.T) + t_shift[None, :]
        st = slv.assemble(x_rot, activation=0.0, compute_tangent=False)
        self.assertEqual(st.status, 0)
        self.assertLess(abs(st.passive_strain_energy), 1e-12)
        self.assertLess(float(np.max(np.abs(st.f_int))), 1e-10)

    def test_direct_material_slip_vs_apparent_projection_and_variance_identity(self) -> None:
        g_vec = np.array([0.0, 0.0, -9.81])
        slv_tied = Stage2FEM3DSolver(self.mesh, Stage2ConstitutiveSpec.from_config(self.cfg, "L2_Tied"))
        slv_slip = Stage2FEM3DSolver(self.mesh, Stage2ConstitutiveSpec.from_config(self.cfg, "L2_Slip"))

        eq_tied = slv_tied.solve_equilibrium_continuation(g_vec, q_hip_deg=0.0, activation=0.0)
        eq_slip = slv_slip.solve_equilibrium_continuation(g_vec, q_hip_deg=0.0, activation=0.0)

        d_tied = eq_tied.decomposition["all"]
        d_slip = eq_slip.decomposition["all"]

        # 1. Bonded L2_Tied has negligible true material slip, whereas apparent projection shift is large!
        self.assertLess(d_tied["u_slip_mat_rms_mm"], 0.05)
        self.assertGreater(d_tied["u_slip_proj_apparent_rms_mm"], 1.0)
        # 2. Sliding L2_Slip has >10x higher true material slip than L2_Tied
        self.assertGreater(d_slip["u_slip_mat_rms_mm"], 10.0 * d_tied["u_slip_mat_rms_mm"])
        # 3. Exact 4-term vector identity and mean-square variance + cross-term identity
        self.assertLess(d_slip["identity_max_err_m"], 1e-14)
        ms_lhs = d_slip["ms_u_s_mm2"]
        ms_rhs = d_slip["ms_u_m_mm2"] + d_slip["ms_u_f_mm2"] + d_slip["cross_2um_uf_mm2"]
        self.assertAlmostEqual(ms_lhs, ms_rhs, places=8)

    def test_no_skin_double_counting_in_l2_l3(self) -> None:
        spec_l2 = Stage2ConstitutiveSpec.from_config(self.cfg, "L2_SkinOnly_NoFascia")
        spec_l3 = Stage2ConstitutiveSpec.from_config(self.cfg, "L3_Full")
        # Bulk fat in L2/L3 must strictly be pure adipose (650 Pa), NOT SetA lumped S/F (1850 Pa)
        self.assertAlmostEqual(spec_l2.mu_fat_pure, 650.0, places=6)
        self.assertAlmostEqual(spec_l3.mu_fat_pure, 650.0, places=6)
        self.assertTrue(spec_l2.enable_skin_membrane)


if __name__ == "__main__":
    unittest.main()
