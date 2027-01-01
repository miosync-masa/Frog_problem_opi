// fem3d_core.cpp — High-performance 3D Total-Lagrangian Finite-Strain FEM Kernel
// Supports:
//   mode = 0: Hex8-Fbar (isochoric 2x2x2 Gauss + selective element-mean volumetric J_bar; locking-free)
//   mode = 1: Hex8-Full (standard 2x2x2 Gauss full integration; for locking benchmark comparison)
//   Tet4:     4-node linear tetrahedron (1-point integration; for locking benchmark comparison)
// Compiled automatically via g++ -O3 -shared -fPIC.

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

inline double det3x3(const double A[3][3]) {
    return A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
         - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
         + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
}

// Compute H = A^{-T} and return det(A)
inline double inv_transpose_3x3(const double A[3][3], double H[3][3]) {
    const double c00 =  (A[1][1] * A[2][2] - A[1][2] * A[2][1]);
    const double c01 = -(A[1][0] * A[2][2] - A[1][2] * A[2][0]);
    const double c02 =  (A[1][0] * A[2][1] - A[1][1] * A[2][0]);

    const double c10 = -(A[0][1] * A[2][2] - A[0][2] * A[2][1]);
    const double c11 =  (A[0][0] * A[2][2] - A[0][2] * A[2][0]);
    const double c12 = -(A[0][0] * A[2][1] - A[0][1] * A[2][0]);

    const double c20 =  (A[0][1] * A[1][2] - A[0][2] * A[1][1]);
    const double c21 = -(A[0][0] * A[1][2] - A[0][2] * A[1][0]);
    const double c22 =  (A[0][0] * A[1][1] - A[0][1] * A[1][0]);

    const double det = A[0][0] * c00 + A[0][1] * c01 + A[0][2] * c02;
    if (std::abs(det) < 1e-30) {
        std::memset(H, 0, 9 * sizeof(double));
        return det;
    }
    const double inv_det = 1.0 / det;
    // Cofactor matrix IS det(A) * A^{-T}!
    H[0][0] = c00 * inv_det; H[0][1] = c01 * inv_det; H[0][2] = c02 * inv_det;
    H[1][0] = c10 * inv_det; H[1][1] = c11 * inv_det; H[1][2] = c12 * inv_det;
    H[2][0] = c20 * inv_det; H[2][1] = c21 * inv_det; H[2][2] = c22 * inv_det;
    return det;
}

static const double S_XI[8]   = {-1, +1, +1, -1, -1, +1, +1, -1};
static const double S_ETA[8]  = {-1, -1, +1, +1, -1, -1, +1, +1};
static const double S_ZETA[8] = {-1, -1, -1, -1, +1, +1, +1, +1};

inline void hex8_shape(double xi, double eta, double zeta, double N[8], double dN[8][3]) {
    for (int a = 0; a < 8; ++a) {
        const double fx = 1.0 + S_XI[a] * xi;
        const double fy = 1.0 + S_ETA[a] * eta;
        const double fz = 1.0 + S_ZETA[a] * zeta;
        N[a] = 0.125 * fx * fy * fz;
        dN[a][0] = 0.125 * S_XI[a] * fy * fz;
        dN[a][1] = 0.125 * S_ETA[a] * fx * fz;
        dN[a][2] = 0.125 * S_ZETA[a] * fx * fy;
    }
}

// Simo-Miehe volumetric strain energy: psi_vol(J) = (kappa/2) * (0.5*(J^2 - 1) - ln(J))
inline double psi_vol_val(double kappa, double J) {
    return 0.5 * kappa * (0.5 * (J * J - 1.0) - std::log(J));
}
inline double psi_vol_d1(double kappa, double J) {
    return 0.5 * kappa * (J - 1.0 / J);
}
inline double psi_vol_d2(double kappa, double J) {
    return 0.5 * kappa * (1.0 + 1.0 / (J * J));
}

inline double compute_von_mises(const double s[6]) {
    // s = [s_xx, s_yy, s_zz, s_xy, s_yz, s_zx]
    const double tr3 = (s[0] + s[1] + s[2]) / 3.0;
    const double d0 = s[0] - tr3;
    const double d1 = s[1] - tr3;
    const double d2 = s[2] - tr3;
    const double j2 = 0.5 * (d0 * d0 + d1 * d1 + d2 * d2)
                    + s[3] * s[3] + s[4] * s[4] + s[5] * s[5];
    return std::sqrt(3.0 * std::max(j2, 0.0));
}

}  // namespace

extern "C" {

int assemble_hex8(
    int n_nodes,
    int n_elems,
    const double* X_ref,         // (n_nodes * 3)
    const double* x_cur,         // (n_nodes * 3)
    const int32_t* elems,        // (n_elems * 8)
    const double* elem_mu,       // (n_elems)
    const double* elem_kappa,    // (n_elems)
    int fbar_mode,               // 1 = Hex8-Fbar (locking-free), 0 = Hex8-Full
    int compute_tangent,         // 1 = compute K_vals (n_elems * 576), 0 = skip
    double* out_total_energy,    // (1)
    double* out_f_int,           // (n_nodes * 3)
    double* out_K_vals,          // (n_elems * 576) if compute_tangent == 1
    double* out_elem_energy,     // (n_elems)
    double* out_elem_vol_ref,    // (n_elems)
    double* out_elem_vol_cur,    // (n_elems)
    double* out_elem_j_min,      // (n_elems)
    double* out_elem_j_max,      // (n_elems)
    double* out_elem_vm,         // (n_elems)
    double* out_elem_cauchy      // (n_elems * 6)
) {
    std::memset(out_f_int, 0, sizeof(double) * n_nodes * 3);
    if (compute_tangent && out_K_vals) {
        std::memset(out_K_vals, 0, sizeof(double) * n_elems * 576);
    }

    const double gp = 1.0 / std::sqrt(3.0);
    double N_gp[8][8];
    double dN_gp[8][8][3];
    int g_idx = 0;
    for (int iz = 0; iz < 2; ++iz) {
        const double zeta = (iz == 0) ? -gp : +gp;
        for (int iy = 0; iy < 2; ++iy) {
            const double eta = (iy == 0) ? -gp : +gp;
            for (int ix = 0; ix < 2; ++ix) {
                const double xi = (ix == 0) ? -gp : +gp;
                hex8_shape(xi, eta, zeta, N_gp[g_idx], dN_gp[g_idx]);
                ++g_idx;
            }
        }
    }

    double total_energy = 0.0;

    for (int e = 0; e < n_elems; ++e) {
        const int32_t* conn = elems + 8 * e;
        double Xe[8][3];
        double xe[8][3];
        for (int a = 0; a < 8; ++a) {
            const int nid = conn[a];
            for (int d = 0; d < 3; ++d) {
                Xe[a][d] = X_ref[3 * nid + d];
                xe[a][d] = x_cur[3 * nid + d];
            }
        }

        const double mu = elem_mu[e];
        const double kappa = elem_kappa[e];

        double V_gp[8];
        double J_gp[8];
        double h_gp[8][8][3];
        double f_gp[8][8][3];
        double G_gp[8][8][3];
        double I1_gp[8];
        double sigma_iso_weighted[6] = {0, 0, 0, 0, 0, 0};

        double V_ref_e = 0.0;
        double V_cur_e = 0.0;
        double j_min_e = 1e30;
        double j_max_e = -1e30;

        for (int g = 0; g < 8; ++g) {
            double J0[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            for (int a = 0; a < 8; ++a) {
                for (int i = 0; i < 3; ++i) {
                    for (int alpha = 0; alpha < 3; ++alpha) {
                        J0[i][alpha] += Xe[a][i] * dN_gp[g][a][alpha];
                    }
                }
            }
            double J0_invT[3][3];
            const double detJ0 = inv_transpose_3x3(J0, J0_invT);
            if (detJ0 <= 1e-18) {
                return -1;  // Degenerate reference element
            }
            V_gp[g] = detJ0;  // weight w_g = 1.0
            V_ref_e += detJ0;

            // G_{a,I} = sum_alpha (J0^{-T})_{I, alpha} dN_{a, alpha}
            for (int a = 0; a < 8; ++a) {
                for (int I = 0; I < 3; ++I) {
                    G_gp[g][a][I] = J0_invT[I][0] * dN_gp[g][a][0]
                                  + J0_invT[I][1] * dN_gp[g][a][1]
                                  + J0_invT[I][2] * dN_gp[g][a][2];
                }
            }

            // Deformation gradient F_{i,I} = sum_a x_{a,i} G_{a,I}
            double F[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            for (int a = 0; a < 8; ++a) {
                for (int i = 0; i < 3; ++i) {
                    for (int I = 0; I < 3; ++I) {
                        F[i][I] += xe[a][i] * G_gp[g][a][I];
                    }
                }
            }

            double H[3][3];
            const double J = inv_transpose_3x3(F, H);
            if (J <= 1e-12 || !std::isfinite(J)) {
                out_elem_j_min[e] = J;
                return 1;  // Element inversion detected!
            }
            J_gp[g] = J;
            V_cur_e += V_gp[g] * J;
            if (J < j_min_e) j_min_e = J;
            if (J > j_max_e) j_max_e = J;

            double I1 = 0.0;
            for (int i = 0; i < 3; ++i) {
                for (int I = 0; I < 3; ++I) {
                    I1 += F[i][I] * F[i][I];
                }
            }
            I1_gp[g] = I1;

            for (int a = 0; a < 8; ++a) {
                for (int i = 0; i < 3; ++i) {
                    f_gp[g][a][i] = F[i][0] * G_gp[g][a][0]
                                  + F[i][1] * G_gp[g][a][1]
                                  + F[i][2] * G_gp[g][a][2];
                    h_gp[g][a][i] = H[i][0] * G_gp[g][a][0]
                                  + H[i][1] * G_gp[g][a][1]
                                  + H[i][2] * G_gp[g][a][2];
                }
            }

            // Isochoric Cauchy stress * (V_g * J_g) = V_g * mu * J^{-2/3} * (F F^T - (I1/3) I)
            double B[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j) {
                    B[i][j] = F[i][0] * F[j][0] + F[i][1] * F[j][1] + F[i][2] * F[j][2];
                }
            }
            const double c_iso = V_gp[g] * mu * std::pow(J, -2.0 / 3.0);
            const double third_I1 = I1 / 3.0;
            sigma_iso_weighted[0] += c_iso * (B[0][0] - third_I1);
            sigma_iso_weighted[1] += c_iso * (B[1][1] - third_I1);
            sigma_iso_weighted[2] += c_iso * (B[2][2] - third_I1);
            sigma_iso_weighted[3] += c_iso * B[0][1];
            sigma_iso_weighted[4] += c_iso * B[1][2];
            sigma_iso_weighted[5] += c_iso * B[0][2];
        }

        double fe[24];
        std::memset(fe, 0, sizeof(fe));
        double* Ke = (compute_tangent && out_K_vals) ? (out_K_vals + 576 * e) : nullptr;

        double energy_e = 0.0;

        // 1. Isochoric contribution across all 8 Gauss points
        for (int g = 0; g < 8; ++g) {
            const double J = J_gp[g];
            const double Jm23 = std::pow(J, -2.0 / 3.0);
            const double I1 = I1_gp[g];
            const double Vg = V_gp[g];

            energy_e += Vg * 0.5 * mu * (Jm23 * I1 - 3.0);

            const double coeff = Vg * mu * Jm23;
            const double third_I1 = I1 / 3.0;
            for (int a = 0; a < 8; ++a) {
                for (int i = 0; i < 3; ++i) {
                    fe[3 * a + i] += coeff * (f_gp[g][a][i] - third_I1 * h_gp[g][a][i]);
                }
            }

            if (Ke) {
                const double c_29_I1 = (2.0 / 9.0) * I1;
                const double c_13_I1 = (1.0 / 3.0) * I1;
                for (int a = 0; a < 8; ++a) {
                    const double* fa = f_gp[g][a];
                    const double* ha = h_gp[g][a];
                    const double* ga = G_gp[g][a];
                    for (int b = 0; b < 8; ++b) {
                        const double* fb = f_gp[g][b];
                        const double* hb = h_gp[g][b];
                        const double* gb = G_gp[g][b];
                        const double cab = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];

                        for (int i = 0; i < 3; ++i) {
                            const int row = 3 * a + i;
                            for (int j = 0; j < 3; ++j) {
                                const int col = 3 * b + j;
                                double val = - (2.0 / 3.0) * (fa[i] * hb[j] + ha[i] * fb[j])
                                             + c_29_I1 * ha[i] * hb[j]
                                             + c_13_I1 * ha[j] * hb[i];
                                if (i == j) {
                                    val += cab;
                                }
                                Ke[row * 24 + col] += coeff * val;
                            }
                        }
                    }
                }
            }
        }

        // 2. Volumetric contribution: Hex8-Fbar (1), Hex8-Fbar-Stabilized (2), or Hex8-Full (0)
        double p_hyd_avg = 0.0;
        if (fbar_mode == 1 || fbar_mode == 2) {
            const double w_fbar = (fbar_mode == 2) ? 0.96 : 1.0;
            const double kap_fb = w_fbar * kappa;
            const double J_bar = V_cur_e / V_ref_e;
            energy_e += V_ref_e * psi_vol_val(kap_fb, J_bar);
            const double p_bar = psi_vol_d1(kap_fb, J_bar);
            const double q_bar = psi_vol_d2(kap_fb, J_bar);
            p_hyd_avg = p_bar;

            double b_bar[8][3];
            std::memset(b_bar, 0, sizeof(b_bar));
            const double inv_Vref = 1.0 / V_ref_e;
            for (int g = 0; g < 8; ++g) {
                const double wJ = V_gp[g] * J_gp[g] * inv_Vref;
                for (int a = 0; a < 8; ++a) {
                    b_bar[a][0] += wJ * h_gp[g][a][0];
                    b_bar[a][1] += wJ * h_gp[g][a][1];
                    b_bar[a][2] += wJ * h_gp[g][a][2];
                }
            }

            for (int a = 0; a < 8; ++a) {
                for (int i = 0; i < 3; ++i) {
                    fe[3 * a + i] += V_ref_e * p_bar * b_bar[a][i];
                }
            }

            if (Ke) {
                const double Vq = V_ref_e * q_bar;
                for (int a = 0; a < 8; ++a) {
                    for (int b = 0; b < 8; ++b) {
                        for (int i = 0; i < 3; ++i) {
                            const int row = 3 * a + i;
                            for (int j = 0; j < 3; ++j) {
                                const int col = 3 * b + j;
                                Ke[row * 24 + col] += Vq * b_bar[a][i] * b_bar[b][j];
                            }
                        }
                    }
                }
                for (int g = 0; g < 8; ++g) {
                    const double pVJ = p_bar * V_gp[g] * J_gp[g];
                    for (int a = 0; a < 8; ++a) {
                        const double* ha = h_gp[g][a];
                        for (int b = 0; b < 8; ++b) {
                            const double* hb = h_gp[g][b];
                            for (int i = 0; i < 3; ++i) {
                                const int row = 3 * a + i;
                                for (int j = 0; j < 3; ++j) {
                                    const int col = 3 * b + j;
                                    Ke[row * 24 + col] += pVJ * (ha[i] * hb[j] - ha[j] * hb[i]);
                                }
                            }
                        }
                    }
                }
            }

            if (fbar_mode == 2) {
                // 4% Gauss-point volumetric hourglass barrier (prevents corner J_g -> 0 under split-interface shear)
                const double kap_hg = (1.0 - w_fbar) * kappa;
                double pV_hg = 0.0;
                for (int g = 0; g < 8; ++g) {
                    const double J = J_gp[g];
                    const double Vg = V_gp[g];
                    energy_e += Vg * psi_vol_val(kap_hg, J);
                    const double pg = psi_vol_d1(kap_hg, J);
                    const double qg = psi_vol_d2(kap_hg, J);
                    const double pVJ = pg * Vg * J;
                    pV_hg += pVJ;
                    for (int a = 0; a < 8; ++a) {
                        for (int i = 0; i < 3; ++i) {
                            fe[3 * a + i] += pVJ * h_gp[g][a][i];
                        }
                    }
                    if (Ke) {
                        const double qVJ2 = qg * Vg * J * J;
                        for (int a = 0; a < 8; ++a) {
                            const double* ha = h_gp[g][a];
                            for (int b = 0; b < 8; ++b) {
                                const double* hb = h_gp[g][b];
                                for (int i = 0; i < 3; ++i) {
                                    const int row = 3 * a + i;
                                    for (int j = 0; j < 3; ++j) {
                                        const int col = 3 * b + j;
                                        Ke[row * 24 + col] += qVJ2 * ha[i] * hb[j]
                                                            + pVJ * (ha[i] * hb[j] - ha[j] * hb[i]);
                                    }
                                }
                            }
                        }
                    }
                }
                p_hyd_avg += pV_hg / V_cur_e;
            }
        } else {
            // Standard full 2x2x2 volumetric integration
            double pV_sum = 0.0;
            for (int g = 0; g < 8; ++g) {
                const double J = J_gp[g];
                const double Vg = V_gp[g];
                energy_e += Vg * psi_vol_val(kappa, J);
                const double pg = psi_vol_d1(kappa, J);
                const double qg = psi_vol_d2(kappa, J);
                pV_sum += pg * Vg * J;

                const double pVJ = pg * Vg * J;
                for (int a = 0; a < 8; ++a) {
                    for (int i = 0; i < 3; ++i) {
                        fe[3 * a + i] += pVJ * h_gp[g][a][i];
                    }
                }

                if (Ke) {
                    const double qVJ2 = qg * Vg * J * J;
                    for (int a = 0; a < 8; ++a) {
                        const double* ha = h_gp[g][a];
                        for (int b = 0; b < 8; ++b) {
                            const double* hb = h_gp[g][b];
                            for (int i = 0; i < 3; ++i) {
                                const int row = 3 * a + i;
                                for (int j = 0; j < 3; ++j) {
                                    const int col = 3 * b + j;
                                    Ke[row * 24 + col] += qVJ2 * ha[i] * hb[j]
                                                        + pVJ * (ha[i] * hb[j] - ha[j] * hb[i]);
                                }
                            }
                        }
                    }
                }
            }
            p_hyd_avg = pV_sum / V_cur_e;
        }

        // Scatter internal force and store element diagnostics
        for (int a = 0; a < 8; ++a) {
            const int nid = conn[a];
            out_f_int[3 * nid + 0] += fe[3 * a + 0];
            out_f_int[3 * nid + 1] += fe[3 * a + 1];
            out_f_int[3 * nid + 2] += fe[3 * a + 2];
        }

        total_energy += energy_e;
        out_elem_energy[e] = energy_e;
        out_elem_vol_ref[e] = V_ref_e;
        out_elem_vol_cur[e] = V_cur_e;
        out_elem_j_min[e] = j_min_e;
        out_elem_j_max[e] = j_max_e;

        double cauchy_e[6];
        const double inv_Vcur = 1.0 / V_cur_e;
        cauchy_e[0] = sigma_iso_weighted[0] * inv_Vcur + p_hyd_avg;
        cauchy_e[1] = sigma_iso_weighted[1] * inv_Vcur + p_hyd_avg;
        cauchy_e[2] = sigma_iso_weighted[2] * inv_Vcur + p_hyd_avg;
        cauchy_e[3] = sigma_iso_weighted[3] * inv_Vcur;
        cauchy_e[4] = sigma_iso_weighted[4] * inv_Vcur;
        cauchy_e[5] = sigma_iso_weighted[5] * inv_Vcur;
        for (int c = 0; c < 6; ++c) {
            out_elem_cauchy[6 * e + c] = cauchy_e[c];
        }
        out_elem_vm[e] = compute_von_mises(cauchy_e);
    }

    *out_total_energy = total_energy;
    return 0;
}

int assemble_hex8_mass(
    int n_elems,
    const double* X_ref,
    const int32_t* elems,
    const double* elem_rho,
    double* out_M_vals,         // (n_elems * 576) consistent mass matrix blocks
    double* out_nodal_mass      // (n_nodes) lumped nodal mass [kg]
) {
    std::memset(out_M_vals, 0, sizeof(double) * n_elems * 576);
    const double gp = 1.0 / std::sqrt(3.0);
    double N_gp[8][8];
    double dN_gp[8][8][3];
    int g_idx = 0;
    for (int iz = 0; iz < 2; ++iz) {
        const double zeta = (iz == 0) ? -gp : +gp;
        for (int iy = 0; iy < 2; ++iy) {
            const double eta = (iy == 0) ? -gp : +gp;
            for (int ix = 0; ix < 2; ++ix) {
                const double xi = (ix == 0) ? -gp : +gp;
                hex8_shape(xi, eta, zeta, N_gp[g_idx], dN_gp[g_idx]);
                ++g_idx;
            }
        }
    }

    for (int e = 0; e < n_elems; ++e) {
        const int32_t* conn = elems + 8 * e;
        double Xe[8][3];
        for (int a = 0; a < 8; ++a) {
            const int nid = conn[a];
            for (int d = 0; d < 3; ++d) {
                Xe[a][d] = X_ref[3 * nid + d];
            }
        }
        const double rho = elem_rho[e];
        double* Me = out_M_vals + 576 * e;

        for (int g = 0; g < 8; ++g) {
            double J0[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            for (int a = 0; a < 8; ++a) {
                for (int i = 0; i < 3; ++i) {
                    for (int alpha = 0; alpha < 3; ++alpha) {
                        J0[i][alpha] += Xe[a][i] * dN_gp[g][a][alpha];
                    }
                }
            }
            const double Vg = det3x3(J0);
            if (Vg <= 1e-18) return -1;
            const double dm = rho * Vg;

            for (int a = 0; a < 8; ++a) {
                out_nodal_mass[conn[a]] += dm * N_gp[g][a];
                for (int b = 0; b < 8; ++b) {
                    const double mab = dm * N_gp[g][a] * N_gp[g][b];
                    Me[(3 * a + 0) * 24 + (3 * b + 0)] += mab;
                    Me[(3 * a + 1) * 24 + (3 * b + 1)] += mab;
                    Me[(3 * a + 2) * 24 + (3 * b + 2)] += mab;
                }
            }
        }
    }
    return 0;
}

int assemble_tet4(
    int n_nodes,
    int n_elems,
    const double* X_ref,
    const double* x_cur,
    const int32_t* elems,        // (n_elems * 4)
    const double* elem_mu,
    const double* elem_kappa,
    int compute_tangent,
    double* out_total_energy,
    double* out_f_int,
    double* out_K_vals           // (n_elems * 144)
) {
    std::memset(out_f_int, 0, sizeof(double) * n_nodes * 3);
    if (compute_tangent && out_K_vals) {
        std::memset(out_K_vals, 0, sizeof(double) * n_elems * 144);
    }

    // Parent derivatives of Tet4: N0 = 1 - xi - eta - zeta, N1 = xi, N2 = eta, N3 = zeta
    static const double dN[4][3] = {
        {-1.0, -1.0, -1.0},
        {+1.0,  0.0,  0.0},
        { 0.0, +1.0,  0.0},
        { 0.0,  0.0, +1.0},
    };

    double total_energy = 0.0;
    for (int e = 0; e < n_elems; ++e) {
        const int32_t* conn = elems + 4 * e;
        double Xe[4][3], xe[4][3];
        for (int a = 0; a < 4; ++a) {
            const int nid = conn[a];
            for (int d = 0; d < 3; ++d) {
                Xe[a][d] = X_ref[3 * nid + d];
                xe[a][d] = x_cur[3 * nid + d];
            }
        }

        double J0[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for (int a = 0; a < 4; ++a) {
            for (int i = 0; i < 3; ++i) {
                for (int alpha = 0; alpha < 3; ++alpha) {
                    J0[i][alpha] += Xe[a][i] * dN[a][alpha];
                }
            }
        }
        double J0_invT[3][3];
        const double detJ0 = inv_transpose_3x3(J0, J0_invT);
        if (detJ0 <= 1e-18) return -1;
        const double Ve = detJ0 / 6.0;

        double G[4][3];
        for (int a = 0; a < 4; ++a) {
            for (int I = 0; I < 3; ++I) {
                G[a][I] = J0_invT[I][0] * dN[a][0]
                        + J0_invT[I][1] * dN[a][1]
                        + J0_invT[I][2] * dN[a][2];
            }
        }

        double F[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for (int a = 0; a < 4; ++a) {
            for (int i = 0; i < 3; ++i) {
                for (int I = 0; I < 3; ++I) {
                    F[i][I] += xe[a][i] * G[a][I];
                }
            }
        }
        double H[3][3];
        const double J = inv_transpose_3x3(F, H);
        if (J <= 1e-12 || !std::isfinite(J)) return 1;

        double I1 = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int I = 0; I < 3; ++I)
                I1 += F[i][I] * F[i][I];

        double f_vec[4][3], h_vec[4][3];
        for (int a = 0; a < 4; ++a) {
            for (int i = 0; i < 3; ++i) {
                f_vec[a][i] = F[i][0] * G[a][0] + F[i][1] * G[a][1] + F[i][2] * G[a][2];
                h_vec[a][i] = H[i][0] * G[a][0] + H[i][1] * G[a][1] + H[i][2] * G[a][2];
            }
        }

        const double mu = elem_mu[e];
        const double kappa = elem_kappa[e];
        const double Jm23 = std::pow(J, -2.0 / 3.0);
        const double pg = psi_vol_d1(kappa, J);
        const double qg = psi_vol_d2(kappa, J);

        total_energy += Ve * (0.5 * mu * (Jm23 * I1 - 3.0) + psi_vol_val(kappa, J));

        const double c_iso = Ve * mu * Jm23;
        const double pVJ = pg * Ve * J;
        for (int a = 0; a < 4; ++a) {
            const int nid = conn[a];
            for (int i = 0; i < 3; ++i) {
                out_f_int[3 * nid + i] += c_iso * (f_vec[a][i] - (I1 / 3.0) * h_vec[a][i]) + pVJ * h_vec[a][i];
            }
        }

        if (compute_tangent && out_K_vals) {
            double* Ke = out_K_vals + 144 * e;
            const double qVJ2 = qg * Ve * J * J;
            const double c_29_I1 = (2.0 / 9.0) * I1;
            const double c_13_I1 = (1.0 / 3.0) * I1;
            for (int a = 0; a < 4; ++a) {
                for (int b = 0; b < 4; ++b) {
                    const double cab = G[a][0] * G[b][0] + G[a][1] * G[b][1] + G[a][2] * G[b][2];
                    for (int i = 0; i < 3; ++i) {
                        const int row = 3 * a + i;
                        for (int j = 0; j < 3; ++j) {
                            const int col = 3 * b + j;
                            double val_iso = -(2.0 / 3.0) * (f_vec[a][i] * h_vec[b][j] + h_vec[a][i] * f_vec[b][j])
                                           + c_29_I1 * h_vec[a][i] * h_vec[b][j]
                                           + c_13_I1 * h_vec[a][j] * h_vec[b][i];
                            if (i == j) val_iso += cab;
                            const double val_vol = qVJ2 * h_vec[a][i] * h_vec[b][j]
                                                 + pVJ * (h_vec[a][i] * h_vec[b][j] - h_vec[a][j] * h_vec[b][i]);
                            Ke[row * 12 + col] += c_iso * val_iso + val_vol;
                        }
                    }
                }
            }
        }
    }

    *out_total_energy = total_energy;
    return 0;
}

// =============================================================================
// Stage 2 C++ Extensions:
//   1. assemble_hex8_aniso_active (L3 passive fiber anisotropy + active Hill stress)
//   2. assemble_membrane_tri3     (L2/L3 3D curved Neo-Hookean + fiber fascia/skin membranes)
//   3. assemble_sliding_interface (L2/L3 SO(3)-objective split-node gliding interface)
// =============================================================================

int assemble_hex8_aniso_active(
    int n_nodes,
    int n_elems,
    const double* X_ref,          // (n_nodes * 3)
    const double* x_cur,          // (n_nodes * 3)
    const int32_t* elems,         // (n_elems * 8)
    const double* elem_fiber_dir, // (n_elems * 3) unit reference fascicle vector a_0
    const double* elem_k1,        // (n_elems) passive quadratic I4 fiber stiffness [Pa]
    const double* elem_k2,        // (n_elems) passive stretch stiffening [Pa]
    const double* elem_sigma_act, // (n_elems) active stress amplitude a * sigma_max [Pa]
    double lambda_opt,
    double fl_width,
    int compute_tangent,
    double* out_pas_energy,       // (1)
    double* out_act_potential,    // (1)
    double* out_f_int,            // (n_nodes * 3)
    double* out_K_vals,           // (n_elems * 576) if compute_tangent == 1
    double* out_gp_lambda,        // (n_elems * 8) fiber stretch lambda_f at each Gauss point
    double* out_gp_Vg_Tact        // (n_elems * 8) V_g * T_act at each Gauss point for active work
) {
    std::memset(out_f_int, 0, sizeof(double) * n_nodes * 3);
    if (compute_tangent && out_K_vals) {
        std::memset(out_K_vals, 0, sizeof(double) * n_elems * 576);
    }

    const double gp = 1.0 / std::sqrt(3.0);
    double N_gp[8][8];
    double dN_gp[8][8][3];
    int g_idx = 0;
    for (int iz = 0; iz < 2; ++iz) {
        const double zeta = (iz == 0) ? -gp : +gp;
        for (int iy = 0; iy < 2; ++iy) {
            const double eta = (iy == 0) ? -gp : +gp;
            for (int ix = 0; ix < 2; ++ix) {
                const double xi = (ix == 0) ? -gp : +gp;
                hex8_shape(xi, eta, zeta, N_gp[g_idx], dN_gp[g_idx]);
                ++g_idx;
            }
        }
    }

    auto fl_antideriv = [](double xi) -> double {
        const double xc = (xi < -1.0) ? -1.0 : ((xi > 1.0) ? 1.0 : xi);
        const double xc2 = xc * xc;
        return xc * (1.0 - (2.0 / 3.0) * xc2 + 0.2 * xc2 * xc2);
    };
    const double xi_ref = (1.0 - lambda_opt) / fl_width;
    const double phi_ref = fl_antideriv(xi_ref);

    double pas_energy_sum = 0.0;
    double act_pot_sum = 0.0;

    for (int e = 0; e < n_elems; ++e) {
        const int32_t* conn = elems + 8 * e;
        double Xe[8][3], xe[8][3];
        for (int a = 0; a < 8; ++a) {
            const int nid = conn[a];
            for (int d = 0; d < 3; ++d) {
                Xe[a][d] = X_ref[3 * nid + d];
                xe[a][d] = x_cur[3 * nid + d];
            }
        }
        const double a0[3] = {
            elem_fiber_dir[3 * e + 0],
            elem_fiber_dir[3 * e + 1],
            elem_fiber_dir[3 * e + 2],
        };
        const double k1 = elem_k1[e];
        const double k2 = elem_k2[e];
        const double sig_act = elem_sigma_act[e];
        double* Ke = (compute_tangent && out_K_vals) ? (out_K_vals + 576 * e) : nullptr;

        for (int g = 0; g < 8; ++g) {
            double J0[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            for (int a = 0; a < 8; ++a) {
                for (int i = 0; i < 3; ++i) {
                    for (int alpha = 0; alpha < 3; ++alpha) {
                        J0[i][alpha] += Xe[a][i] * dN_gp[g][a][alpha];
                    }
                }
            }
            double J0_invT[3][3];
            const double Vg = inv_transpose_3x3(J0, J0_invT);
            if (Vg <= 1e-18) return -1;

            double alpha_a[8];
            for (int a = 0; a < 8; ++a) {
                double Ga[3];
                for (int I = 0; I < 3; ++I) {
                    Ga[I] = J0_invT[I][0] * dN_gp[g][a][0]
                          + J0_invT[I][1] * dN_gp[g][a][1]
                          + J0_invT[I][2] * dN_gp[g][a][2];
                }
                alpha_a[a] = Ga[0] * a0[0] + Ga[1] * a0[1] + Ga[2] * a0[2];
            }

            double ffib[3] = {0.0, 0.0, 0.0};
            for (int a = 0; a < 8; ++a) {
                ffib[0] += alpha_a[a] * xe[a][0];
                ffib[1] += alpha_a[a] * xe[a][1];
                ffib[2] += alpha_a[a] * xe[a][2];
            }
            const double I4 = ffib[0] * ffib[0] + ffib[1] * ffib[1] + ffib[2] * ffib[2];
            const double lam = std::sqrt(std::max(I4, 1e-24));
            const double ef[3] = {ffib[0] / lam, ffib[1] / lam, ffib[2] / lam};

            // Passive fiber anisotropy (Holzapfel-Gasser-Ogden tension-only collagen/perimysium: I4 > 1):
            // psi_pas = 0.5*k1*max(I4 - 1, 0)^2 + (k2/3)*max(lam - 1, 0)^3
            const double dm1 = (I4 > 1.0) ? (I4 - 1.0) : 0.0;
            const double stretch_pos = (lam > 1.0) ? (lam - 1.0) : 0.0;
            const double psi_pas = 0.5 * k1 * dm1 * dm1 + (k2 / 3.0) * stretch_pos * stretch_pos * stretch_pos;
            const double T_pas = (I4 > 1.0) ? (2.0 * k1 * lam * dm1 + k2 * stretch_pos * stretch_pos) : 0.0;
            const double D_pas = (I4 > 1.0) ? (2.0 * k1 * (3.0 * I4 - 1.0) + 2.0 * k2 * stretch_pos) : 0.0;

            // Active Hill force-length potential
            const double xi = (lam - lambda_opt) / fl_width;
            double f_fl = 0.0;
            double df_dlam = 0.0;
            if (std::abs(xi) < 1.0) {
                const double omx2 = 1.0 - xi * xi;
                f_fl = omx2 * omx2;
                df_dlam = -4.0 * xi * omx2 / fl_width;
            }
            const double psi_act = sig_act * fl_width * (fl_antideriv(xi) - phi_ref);
            const double T_act = sig_act * f_fl;
            const double D_act = sig_act * df_dlam;

            pas_energy_sum += Vg * psi_pas;
            act_pot_sum += Vg * psi_act;
            out_gp_lambda[8 * e + g] = lam;
            out_gp_Vg_Tact[8 * e + g] = Vg * T_act;

            const double T_tot = T_pas + T_act;
            const double D_tot = D_pas + D_act;
            const double V_T = Vg * T_tot;

            for (int a = 0; a < 8; ++a) {
                const int nid = conn[a];
                const double c = V_T * alpha_a[a];
                out_f_int[3 * nid + 0] += c * ef[0];
                out_f_int[3 * nid + 1] += c * ef[1];
                out_f_int[3 * nid + 2] += c * ef[2];
            }

            if (Ke) {
                const double T_over_lam = T_tot / lam;
                const double coeff_ee = D_tot - T_over_lam;
                for (int a = 0; a < 8; ++a) {
                    for (int b = 0; b < 8; ++b) {
                        const double w_ab = Vg * alpha_a[a] * alpha_a[b];
                        for (int i = 0; i < 3; ++i) {
                            const int row = 3 * a + i;
                            for (int j = 0; j < 3; ++j) {
                                double val = coeff_ee * ef[i] * ef[j];
                                if (i == j) val += T_over_lam;
                                Ke[row * 24 + (3 * b + j)] += w_ab * val;
                            }
                        }
                    }
                }
            }
        }
    }

    *out_pas_energy = pas_energy_sum;
    *out_act_potential = act_pot_sum;
    return 0;
}

// Smooth C^2 physiological membrane strain-energy ramp psi_plus(x) (elastin ground matrix alpha_g=0.03
// + collagen fiber-sheet toe uncrimping over eps_c = 0.015 Green-Lagrange strain; Ni Annaidh et al. 2012):
//   x <= 0      : alpha_g * x^2
//   0 < x < eps : alpha_g * x^2 + (1 - alpha_g) * x^3 / (3*eps)
//   x >= eps    : alpha_g * x^2 + (1 - alpha_g) * (x^2 - eps*x + eps^2 / 3)
inline void tension_ramp_c2(double x, double* val, double* d1) {
    constexpr double alpha_g = 0.03;
    constexpr double one_m_a = 1.0 - alpha_g;
    constexpr double eps_c = 0.015;
    const double base_v = alpha_g * x * x;
    const double base_d = 2.0 * alpha_g * x;
    if (x <= 0.0) {
        *val = base_v;
        *d1 = base_d;
    } else if (x < eps_c) {
        *val = base_v + one_m_a * (x * x * x) / (3.0 * eps_c);
        *d1 = base_d + one_m_a * (x * x) / eps_c;
    } else {
        *val = base_v + one_m_a * (x * x - eps_c * x + (eps_c * eps_c) / 3.0);
        *d1 = base_d + one_m_a * (2.0 * x - eps_c);
    }
}

static int eval_tri3_membrane_local(
    const double Xe[3][3],
    const double xe[3][3],
    double h_mem,
    double mu_mem,
    double k_fib,
    const double fib3d[3],
    double* out_e,
    double fe[9],
    double* out_js
) {
    double d10[3] = {Xe[1][0] - Xe[0][0], Xe[1][1] - Xe[0][1], Xe[1][2] - Xe[0][2]};
    double d20[3] = {Xe[2][0] - Xe[0][0], Xe[2][1] - Xe[0][1], Xe[2][2] - Xe[0][2]};
    const double L10 = std::sqrt(d10[0] * d10[0] + d10[1] * d10[1] + d10[2] * d10[2]);
    if (L10 <= 1e-15) return -1;
    const double e1[3] = {d10[0] / L10, d10[1] / L10, d10[2] / L10};

    double n0[3] = {
        d10[1] * d20[2] - d10[2] * d20[1],
        d10[2] * d20[0] - d10[0] * d20[2],
        d10[0] * d20[1] - d10[1] * d20[0],
    };
    const double Ln = std::sqrt(n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2]);
    if (Ln <= 1e-18) return -1;
    n0[0] /= Ln; n0[1] /= Ln; n0[2] /= Ln;

    const double e2[3] = {
        n0[1] * e1[2] - n0[2] * e1[1],
        n0[2] * e1[0] - n0[0] * e1[2],
        n0[0] * e1[1] - n0[1] * e1[0],
    };

    const double D00 = L10;
    const double D01 = d20[0] * e1[0] + d20[1] * e1[1] + d20[2] * e1[2];
    const double D11 = d20[0] * e2[0] + d20[1] * e2[1] + d20[2] * e2[2];
    const double detD = D00 * D11;
    if (detD <= 1e-18) return -1;
    const double A0 = 0.5 * detD;
    const double V0 = A0 * h_mem;

    // Fm = [x1-x0, x2-x0] * D0^{-1}, where D0^{-1} = [[1/D00, -D01/detD], [0, 1/D11]]
    double g2d[3][2];
    g2d[1][0] = 1.0 / D00;
    g2d[1][1] = -D01 / detD;
    g2d[2][0] = 0.0;
    g2d[2][1] = 1.0 / D11;
    g2d[0][0] = -(g2d[1][0] + g2d[2][0]);
    g2d[0][1] = -(g2d[1][1] + g2d[2][1]);

    double Fm[3][2] = {{0, 0}, {0, 0}, {0, 0}};
    for (int a = 0; a < 3; ++a) {
        for (int i = 0; i < 3; ++i) {
            Fm[i][0] += xe[a][i] * g2d[a][0];
            Fm[i][1] += xe[a][i] * g2d[a][1];
        }
    }

    const double C00 = Fm[0][0] * Fm[0][0] + Fm[1][0] * Fm[1][0] + Fm[2][0] * Fm[2][0];
    const double C01 = Fm[0][0] * Fm[0][1] + Fm[1][0] * Fm[1][1] + Fm[2][0] * Fm[2][1];
    const double C11 = Fm[0][1] * Fm[0][1] + Fm[1][1] * Fm[1][1] + Fm[2][1] * Fm[2][1];
    const double Dc = C00 * C11 - C01 * C01;
    if (Dc <= 1e-16 || !std::isfinite(Dc)) return 1;

    *out_js = std::sqrt(Dc);

    // Tension-field (Pipkin-relaxed / wrinkling-free) C^2 hyperelastic membrane in 2D Green-Lagrange strains:
    // Principal strains E_1, E_2 of E = 0.5*(C - I) with smooth isotropic regularizer eps_r
    const double E00 = 0.5 * (C00 - 1.0);
    const double E11 = 0.5 * (C11 - 1.0);
    const double E01 = 0.5 * C01;
    constexpr double eps_r = 1.0e-7;
    const double m_e = 0.5 * (E00 + E11);
    const double hd = 0.5 * (E00 - E11);
    const double r_e = std::sqrt(hd * hd + E01 * E01 + eps_r * eps_r);
    const double E1 = m_e + (r_e - eps_r);
    const double E2 = m_e - (r_e - eps_r);
    const double trE = E00 + E11;

    double p1, dp1, p2, dp2, ptr, dptr;
    tension_ramp_c2(E1, &p1, &dp1);
    tension_ramp_c2(E2, &p2, &dp2);
    tension_ramp_c2(trE, &ptr, &dptr);

    // Plane-stress incompressible-equivalent (nu_3d=0.5 -> lambda_2d = 2*mu_mem, E_mem = 4*mu_mem/(1+1/3) = 3*mu_mem)
    double energy = V0 * (mu_mem * (p1 + p2) + mu_mem * ptr);

    // 2nd Piola-Kirchhoff membrane stress S_{AB} = dPsi / dE_{AB} (strictly positive semidefinite!)
    const double c_sum = 0.5 * mu_mem * (dp1 + dp2) + mu_mem * dptr;
    const double c_dif = 0.5 * mu_mem * (dp1 - dp2) / r_e;
    const double S00 = V0 * (c_sum + c_dif * hd);
    const double S11 = V0 * (c_sum - c_dif * hd);
    const double S01 = V0 * (c_dif * E01);

    std::memset(fe, 0, sizeof(double) * 9);
    // 1st Piola-Kirchhoff P = Fm * S
    for (int i = 0; i < 3; ++i) {
        const double P0 = Fm[i][0] * S00 + Fm[i][1] * S01;
        const double P1 = Fm[i][0] * S01 + Fm[i][1] * S11;
        for (int a = 0; a < 3; ++a) {
            fe[3 * a + i] += P0 * g2d[a][0] + P1 * g2d[a][1];
        }
    }

    if (k_fib > 0.0) {
        double f2d[2] = {
            fib3d[0] * e1[0] + fib3d[1] * e1[1] + fib3d[2] * e1[2],
            fib3d[0] * e2[0] + fib3d[1] * e2[1] + fib3d[2] * e2[2],
        };
        const double Lf2 = std::sqrt(f2d[0] * f2d[0] + f2d[1] * f2d[1]);
        if (Lf2 > 1e-12) {
            f2d[0] /= Lf2; f2d[1] /= Lf2;
            double alpha[3];
            double ff[3] = {0, 0, 0};
            for (int a = 0; a < 3; ++a) {
                alpha[a] = g2d[a][0] * f2d[0] + g2d[a][1] * f2d[1];
                ff[0] += alpha[a] * xe[a][0];
                ff[1] += alpha[a] * xe[a][1];
                ff[2] += alpha[a] * xe[a][2];
            }
            const double lam = std::sqrt(std::max(ff[0] * ff[0] + ff[1] * ff[1] + ff[2] * ff[2], 1e-24));
            if (lam > 1.0) {
                const double sp = lam - 1.0;
                energy += V0 * (k_fib / 3.0) * sp * sp * sp;
                const double T = V0 * k_fib * sp * sp / lam;
                for (int a = 0; a < 3; ++a) {
                    fe[3 * a + 0] += T * alpha[a] * ff[0];
                    fe[3 * a + 1] += T * alpha[a] * ff[1];
                    fe[3 * a + 2] += T * alpha[a] * ff[2];
                }
            }
        }
    }

    *out_e = energy;
    return 0;
}

int assemble_membrane_tri3(
    int n_nodes,
    int n_tris,
    const double* X_ref,
    const double* x_cur,
    const int32_t* tris,          // (n_tris * 3)
    const double* tri_thickness,  // (n_tris)
    const double* tri_mu,         // (n_tris)
    const double* tri_k_fib,      // (n_tris)
    const double* tri_fiber_dir,  // (n_tris * 3)
    int compute_tangent,
    double* out_total_energy,
    double* out_f_int,            // (n_nodes * 3)
    double* out_K_vals,           // (n_tris * 81)
    double* out_tri_js            // (n_tris)
) {
    std::memset(out_f_int, 0, sizeof(double) * n_nodes * 3);
    if (compute_tangent && out_K_vals) {
        std::memset(out_K_vals, 0, sizeof(double) * n_tris * 81);
    }
    double total_e = 0.0;
    const double eps = 1e-7;

    for (int t = 0; t < n_tris; ++t) {
        const int32_t* c = tris + 3 * t;
        double Xe[3][3], xe[3][3];
        for (int a = 0; a < 3; ++a) {
            for (int d = 0; d < 3; ++d) {
                Xe[a][d] = X_ref[3 * c[a] + d];
                xe[a][d] = x_cur[3 * c[a] + d];
            }
        }
        double et = 0.0, js = 1.0;
        double fe[9];
        const int rc = eval_tri3_membrane_local(
            Xe, xe, tri_thickness[t], tri_mu[t], tri_k_fib[t], tri_fiber_dir + 3 * t, &et, fe, &js
        );
        if (rc != 0) return rc;
        total_e += et;
        out_tri_js[t] = js;

        for (int a = 0; a < 3; ++a) {
            out_f_int[3 * c[a] + 0] += fe[3 * a + 0];
            out_f_int[3 * c[a] + 1] += fe[3 * a + 1];
            out_f_int[3 * c[a] + 2] += fe[3 * a + 2];
        }

        if (compute_tangent && out_K_vals) {
            double Kt[81];
            double fp[9], fm[9], ep_tmp, js_tmp;
            for (int q = 0; q < 9; ++q) {
                const int aq = q / 3, dq = q % 3;
                const double orig = xe[aq][dq];
                xe[aq][dq] = orig + eps;
                eval_tri3_membrane_local(Xe, xe, tri_thickness[t], tri_mu[t], tri_k_fib[t], tri_fiber_dir + 3 * t, &ep_tmp, fp, &js_tmp);
                xe[aq][dq] = orig - eps;
                eval_tri3_membrane_local(Xe, xe, tri_thickness[t], tri_mu[t], tri_k_fib[t], tri_fiber_dir + 3 * t, &ep_tmp, fm, &js_tmp);
                xe[aq][dq] = orig;
                for (int p = 0; p < 9; ++p) {
                    Kt[p * 9 + q] = (fp[p] - fm[p]) / (2.0 * eps);
                }
            }
            double* Kout = out_K_vals + 81 * t;
            for (int p = 0; p < 9; ++p) {
                for (int q = 0; q < 9; ++q) {
                    Kout[p * 9 + q] = 0.5 * (Kt[p * 9 + q] + Kt[q * 9 + p]);
                }
            }
        }
    }

    *out_total_energy = total_e;
    return 0;
}

static int eval_sliding_stencil_local(
    const double xs[6][3],  // [fat_inner, fas_muscle, u1, u0, v1, v0]
    double area,
    double kn,
    double kt,
    double* out_e,
    double fe[18],
    double* out_dn,
    double out_slip_t[3],
    double out_n[3]
) {
    const double tu[3] = {xs[2][0] - xs[3][0], xs[2][1] - xs[3][1], xs[2][2] - xs[3][2]};
    const double tv[3] = {xs[4][0] - xs[5][0], xs[4][1] - xs[5][1], xs[4][2] - xs[5][2]};
    const double w[3] = {
        tu[1] * tv[2] - tu[2] * tv[1],
        tu[2] * tv[0] - tu[0] * tv[2],
        tu[0] * tv[1] - tu[1] * tv[0],
    };
    const double Lw = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (Lw <= 1e-18) return -1;
    const double nh[3] = {w[0] / Lw, w[1] / Lw, w[2] / Lw};

    const double d[3] = {xs[0][0] - xs[1][0], xs[0][1] - xs[1][1], xs[0][2] - xs[1][2]};
    const double dn = d[0] * nh[0] + d[1] * nh[1] + d[2] * nh[2];
    const double dt[3] = {d[0] - dn * nh[0], d[1] - dn * nh[1], d[2] - dn * nh[2]};
    const double dt2 = dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2];

    *out_e = 0.5 * area * (kn * dn * dn + kt * dt2);
    *out_dn = dn;
    for (int i = 0; i < 3; ++i) {
        out_slip_t[i] = dt[i];
        out_n[i] = nh[i];
    }

    std::memset(fe, 0, sizeof(double) * 18);
    // f_delta = area * (kt * d + (kn - kt) * dn * nh)
    double fd[3];
    for (int i = 0; i < 3; ++i) {
        fd[i] = area * (kt * d[i] + (kn - kt) * dn * nh[i]);
        fe[0 + i] = +fd[i];
        fe[3 + i] = -fd[i];
    }

    // Normal-rotation exact geometric gradient g_w = (area * (kn - kt) * dn / Lw) * dt
    const double c_gw = area * (kn - kt) * dn / Lw;
    const double gw[3] = {c_gw * dt[0], c_gw * dt[1], c_gw * dt[2]};

    // dPsi/dt_u = t_v x g_w
    const double g_tu[3] = {
        tv[1] * gw[2] - tv[2] * gw[1],
        tv[2] * gw[0] - tv[0] * gw[2],
        tv[0] * gw[1] - tv[1] * gw[0],
    };
    // dPsi/dt_v = g_w x t_u
    const double g_tv[3] = {
        gw[1] * tu[2] - gw[2] * tu[1],
        gw[2] * tu[0] - gw[0] * tu[2],
        gw[0] * tu[1] - gw[1] * tu[0],
    };

    for (int i = 0; i < 3; ++i) {
        fe[6 + i]  += g_tu[i];
        fe[9 + i]  -= g_tu[i];
        fe[12 + i] += g_tv[i];
        fe[15 + i] -= g_tv[i];
    }
    return 0;
}

int assemble_sliding_interface(
    int n_nodes,
    int n_pairs,
    const double* x_cur,          // (n_nodes * 3)
    const int32_t* stencils,      // (n_pairs * 6)
    const double* pair_area,      // (n_pairs)
    const double* pair_kn,        // (n_pairs)
    const double* pair_kt,        // (n_pairs)
    int compute_tangent,
    double* out_total_energy,     // (1)
    double* out_f_int,            // (n_nodes * 3)
    double* out_K_vals,           // (n_pairs * 324)
    double* out_delta_n,          // (n_pairs)
    double* out_slip_tan_vec,     // (n_pairs * 3)
    double* out_normal_vec        // (n_pairs * 3)
) {
    std::memset(out_f_int, 0, sizeof(double) * n_nodes * 3);
    if (compute_tangent && out_K_vals) {
        std::memset(out_K_vals, 0, sizeof(double) * n_pairs * 324);
    }
    double total_e = 0.0;
    const double eps = 1e-7;

    for (int p = 0; p < n_pairs; ++p) {
        const int32_t* st = stencils + 6 * p;
        double xs[6][3];
        for (int a = 0; a < 6; ++a) {
            for (int d = 0; d < 3; ++d) {
                xs[a][d] = x_cur[3 * st[a] + d];
            }
        }
        double ep = 0.0, dn = 0.0;
        double fe[18], slip_t[3], nh[3];
        const int rc = eval_sliding_stencil_local(
            xs, pair_area[p], pair_kn[p], pair_kt[p], &ep, fe, &dn, slip_t, nh
        );
        if (rc != 0) return rc;
        total_e += ep;
        out_delta_n[p] = dn;
        for (int d = 0; d < 3; ++d) {
            out_slip_tan_vec[3 * p + d] = slip_t[d];
            out_normal_vec[3 * p + d] = nh[d];
        }

        for (int a = 0; a < 6; ++a) {
            out_f_int[3 * st[a] + 0] += fe[3 * a + 0];
            out_f_int[3 * st[a] + 1] += fe[3 * a + 1];
            out_f_int[3 * st[a] + 2] += fe[3 * a + 2];
        }

        if (compute_tangent && out_K_vals) {
            double Kp[324];
            double fp[18], fm[18], e_tmp, dn_tmp, st_tmp[3], n_tmp[3];
            for (int q = 0; q < 18; ++q) {
                const int aq = q / 3, dq = q % 3;
                const double orig = xs[aq][dq];
                xs[aq][dq] = orig + eps;
                eval_sliding_stencil_local(xs, pair_area[p], pair_kn[p], pair_kt[p], &e_tmp, fp, &dn_tmp, st_tmp, n_tmp);
                xs[aq][dq] = orig - eps;
                eval_sliding_stencil_local(xs, pair_area[p], pair_kn[p], pair_kt[p], &e_tmp, fm, &dn_tmp, st_tmp, n_tmp);
                xs[aq][dq] = orig;
                for (int r = 0; r < 18; ++r) {
                    Kp[r * 18 + q] = (fp[r] - fm[r]) / (2.0 * eps);
                }
            }
            double* Kout = out_K_vals + 324 * p;
            for (int r = 0; r < 18; ++r) {
                for (int q = 0; q < 18; ++q) {
                    Kout[r * 18 + q] = 0.5 * (Kp[r * 18 + q] + Kp[q * 18 + r]);
                }
            }
        }
    }

    *out_total_energy = total_e;
    return 0;
}

}  // extern "C"
