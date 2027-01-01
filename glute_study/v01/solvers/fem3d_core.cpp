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

        // 2. Volumetric contribution: Hex8-Fbar vs Hex8-Full
        double p_hyd_avg = 0.0;
        if (fbar_mode == 1) {
            const double J_bar = V_cur_e / V_ref_e;
            energy_e += V_ref_e * psi_vol_val(kappa, J_bar);
            const double p_bar = psi_vol_d1(kappa, J_bar);
            const double q_bar = psi_vol_d2(kappa, J_bar);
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

}  // extern "C"
