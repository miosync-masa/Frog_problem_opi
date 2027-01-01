"""Stage 2 Split-Interface 3D Gluteal Mesh with Fascia/Skin Membranes and Hip Kinematics."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from glute_study.v01.geometry.glute_geometry import (
    GlutealGeometryParams,
    classify_skeletal_attachment,
    classify_surface_region,
    evaluate_base_and_normal,
    evaluate_layer_thicknesses,
    evaluate_muscle_fiber_direction,
)
from glute_study.v01.meshes.mesh_generator import _orient_elements_positively


@dataclass
class SplitInterfaceGlutealMesh3D:
    nodes_ref: np.ndarray              # (N_total, 3) float64 reference positions in F_p [m]
    hex_elements: np.ndarray           # (N_hex, 8) int32 (muscle + fat Hex8-Fbar)
    elem_layer: np.ndarray             # (N_hex,) int32: 0 = muscle, 1 = subcutaneous fat
    elem_region: np.ndarray            # (N_hex,) int32: 0..4 anatomical region
    elem_fiber_dir: np.ndarray         # (N_hex, 3) float64 unit fiber direction a_0
    muscle_elem_ids: np.ndarray        # (N_hex_m,) int32 indices into hex_elements
    fat_elem_ids: np.ndarray           # (N_hex_f,) int32 indices into hex_elements

    fascia_tris: np.ndarray            # (N_tri, 3) int32 membrane triangles on fascia_muscle_node_ids
    fascia_tri_fiber: np.ndarray       # (N_tri, 3) float64 38-deg gluteal-ITB tract vector
    skin_tris: np.ndarray              # (N_tri, 3) int32 membrane triangles on skin_node_ids
    skin_tri_fiber: np.ndarray         # (N_tri, 3) float64 Langer-line / tangent vector

    interface_stencils: np.ndarray     # (N_surf, 6) int32 [fat_inner, fas_muscle, u1, u0, v1, v0]
    interface_area: np.ndarray         # (N_surf,) float64 tributary fascia area [m^2]

    base_node_ids: np.ndarray          # (N_surf,) int32 skeletal attachment nodes (w=0)
    base_attachment_id: np.ndarray     # (N_surf,) int32: 0 = pelvis, 1 = femur
    base_femur_weight: np.ndarray      # (N_surf,) float64 smooth peri-articular capsule rotation weight in [0,1]
    hip_center_m: np.ndarray           # (3,) float64 right hip joint center in F_p

    fascia_muscle_node_ids: np.ndarray # (N_surf,) int32 top of muscle / deep fascia nodes
    fat_inner_node_ids: np.ndarray     # (N_surf,) int32 bottom of subcutaneous fat nodes (co-located at ref!)
    skin_node_ids: np.ndarray          # (N_surf,) int32 outer skin surface nodes
    skin_normal_ref: np.ndarray        # (N_surf, 3) float64 outward unit surface normal at 0G
    skin_uv: np.ndarray                # (N_surf, 2) float64 parametric (u, v)
    skin_region_id: np.ndarray         # (N_surf,) int32 0..4 anatomical region
    skin_patch_area: np.ndarray        # (N_surf,) float64 tributary outer skin area [m^2]

    muscle_grid_node_ids: np.ndarray   # (nu+1, nv+1, nw_m+1) int32 node IDs for structured visualization
    fat_grid_node_ids: np.ndarray      # (nu+1, nv+1, nw_f+1) int32 node IDs for structured visualization


def _compute_surface_quad_areas_and_tris(
    surf_coords_grid: np.ndarray,
    surf_nid_grid: np.ndarray,
    params: GlutealGeometryParams,
    u_1d: np.ndarray,
    v_1d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build tributary nodal patch areas and oriented membrane triangles for a (nu+1, nv+1) surface."""
    nu = surf_nid_grid.shape[0] - 1
    nv = surf_nid_grid.shape[1] - 1
    area_grid = np.zeros((nu + 1, nv + 1), dtype=np.float64)
    tris = []
    tri_uc = []
    tri_vc = []

    for i in range(nu):
        uc = 0.5 * (u_1d[i] + u_1d[i + 1])
        for j in range(nv):
            vc = 0.5 * (v_1d[j] + v_1d[j + 1])
            p00 = surf_coords_grid[i, j]
            p10 = surf_coords_grid[i + 1, j]
            p11 = surf_coords_grid[i + 1, j + 1]
            p01 = surf_coords_grid[i, j + 1]
            a1 = 0.5 * np.linalg.norm(np.cross(p10 - p00, p11 - p00))
            a2 = 0.5 * np.linalg.norm(np.cross(p11 - p00, p01 - p00))
            qa = a1 + a2
            area_grid[i, j] += 0.25 * qa
            area_grid[i + 1, j] += 0.25 * qa
            area_grid[i + 1, j + 1] += 0.25 * qa
            area_grid[i, j + 1] += 0.25 * qa

            n00 = int(surf_nid_grid[i, j])
            n10 = int(surf_nid_grid[i + 1, j])
            n11 = int(surf_nid_grid[i + 1, j + 1])
            n01 = int(surf_nid_grid[i, j + 1])
            tris.append([n00, n10, n11])
            tri_uc.append(uc)
            tri_vc.append(vc)
            tris.append([n00, n11, n01])
            tri_uc.append(uc)
            tri_vc.append(vc)

    tri_fib = evaluate_muscle_fiber_direction(np.array(tri_uc), np.array(tri_vc), params)
    return area_grid.reshape(-1), np.array(tris, dtype=np.int32), tri_fib


def generate_split_interface_gluteal_mesh(
    params: GlutealGeometryParams,
    n_u: int = 12,
    n_v: int = 14,
    n_w_muscle: int = 3,
    n_w_fat: int = 3,
    hip_center_m: tuple[float, float, float] = (0.000, -0.085, -0.045),
    capsule_transition_dv: float = 0.14,
) -> SplitInterfaceGlutealMesh3D:
    """Generate 3D gluteal mesh with split fascia-fat interface nodes for L2/L3 sliding & membranes."""
    u_1d = np.linspace(-1.0, 1.0, n_u + 1)
    v_1d = np.linspace(-1.0, 1.0, n_v + 1)
    uu, vv = np.meshgrid(u_1d, v_1d, indexing="ij")

    x_bone, n_hat = evaluate_base_and_normal(uu, vv, params)
    h_m, h_f = evaluate_layer_thicknesses(uu, vv, params)

    # 1. Muscle domain nodes: (n_u+1, n_v+1, n_w_muscle+1)
    m_coords = np.zeros((n_u + 1, n_v + 1, n_w_muscle + 1, 3), dtype=np.float64)
    for km in range(n_w_muscle + 1):
        depth = (km / float(n_w_muscle)) * h_m
        m_coords[:, :, km, :] = x_bone + depth[..., None] * n_hat

    # 2. Fat domain nodes: (n_u+1, n_v+1, n_w_fat+1) — kf=0 is independent split-interface node!
    f_coords = np.zeros((n_u + 1, n_v + 1, n_w_fat + 1, 3), dtype=np.float64)
    for kf in range(n_w_fat + 1):
        depth = h_m + (kf / float(n_w_fat)) * h_f
        f_coords[:, :, kf, :] = x_bone + depth[..., None] * n_hat

    n_m_nodes = (n_u + 1) * (n_v + 1) * (n_w_muscle + 1)
    n_f_nodes = (n_u + 1) * (n_v + 1) * (n_w_fat + 1)
    nodes_ref = np.vstack([m_coords.reshape(-1, 3), f_coords.reshape(-1, 3)])

    m_grid_ids = np.arange(n_m_nodes, dtype=np.int32).reshape(n_u + 1, n_v + 1, n_w_muscle + 1)
    f_grid_ids = (n_m_nodes + np.arange(n_f_nodes, dtype=np.int32)).reshape(n_u + 1, n_v + 1, n_w_fat + 1)

    base_node_ids = m_grid_ids[:, :, 0].reshape(-1)
    fascia_muscle_node_ids = m_grid_ids[:, :, n_w_muscle].reshape(-1)
    fat_inner_node_ids = f_grid_ids[:, :, 0].reshape(-1)
    skin_node_ids = f_grid_ids[:, :, n_w_fat].reshape(-1)

    skin_uv = np.stack([uu.reshape(-1), vv.reshape(-1)], axis=-1)
    skin_normal_ref = n_hat.reshape(-1, 3)
    base_attachment_id = classify_skeletal_attachment(skin_uv[:, 0], skin_uv[:, 1], params)
    skin_region_id = classify_surface_region(skin_uv[:, 0], skin_uv[:, 1], params)

    # Smooth peri-articular joint-capsule weight for hip flexion/extension rotation on w=0
    v_bnd = params.femur_boundary_intercept_v + params.femur_boundary_slope_u * skin_uv[:, 0]
    base_femur_weight = 0.5 * (1.0 - np.tanh((skin_uv[:, 1] - v_bnd) / max(capsule_transition_dv, 1e-6)))

    # Surface areas & 3D membrane triangles on fascia and skin
    interface_area, fascia_tris, fascia_tri_fib = _compute_surface_quad_areas_and_tris(
        m_coords[:, :, n_w_muscle, :], m_grid_ids[:, :, n_w_muscle], params, u_1d, v_1d
    )
    skin_patch_area, skin_tris, skin_tri_fib = _compute_surface_quad_areas_and_tris(
        f_coords[:, :, n_w_fat, :], f_grid_ids[:, :, n_w_fat], params, u_1d, v_1d
    )

    # Build 6-node split-interface stencils [fat_inner, fas_muscle, u1, u0, v1, v0]
    # Check orientation so (x_u1 - x_u0) x (x_v1 - x_v0) aligns positively with outward normal n_hat!
    stencils = []
    for i in range(n_u + 1):
        iu0 = max(i - 1, 0)
        iu1 = min(i + 1, n_u)
        for j in range(n_v + 1):
            jv0 = max(j - 1, 0)
            jv1 = min(j + 1, n_v)
            nid_f = int(f_grid_ids[i, j, 0])
            nid_m = int(m_grid_ids[i, j, n_w_muscle])
            nu1 = int(m_grid_ids[iu1, j, n_w_muscle])
            nu0 = int(m_grid_ids[iu0, j, n_w_muscle])
            nv1 = int(m_grid_ids[i, jv1, n_w_muscle])
            nv0 = int(m_grid_ids[i, jv0, n_w_muscle])

            tu = nodes_ref[nu1] - nodes_ref[nu0]
            tv = nodes_ref[nv1] - nodes_ref[nv0]
            if np.dot(np.cross(tu, tv), n_hat[i, j]) < 0.0:
                # Swap u1 and u0 so cross(tu, tv) points strictly outward along +n_hat!
                nu1, nu0 = nu0, nu1
            stencils.append([nid_f, nid_m, nu1, nu0, nv1, nv0])
    interface_stencils = np.array(stencils, dtype=np.int32)

    # Build Hex8 elements for Muscle and Fat separately (no elements cross the split interface!)
    hex_elems = []
    elem_layer = []
    elem_region = []
    elem_uc = []
    elem_vc = []

    for i in range(n_u):
        uc = 0.5 * (u_1d[i] + u_1d[i + 1])
        for j in range(n_v):
            vc = 0.5 * (v_1d[j] + v_1d[j + 1])
            reg_c = int(classify_surface_region(np.array([uc]), np.array([vc]), params)[0])
            for km in range(n_w_muscle):
                hex_elems.append([
                    m_grid_ids[i, j, km], m_grid_ids[i + 1, j, km],
                    m_grid_ids[i + 1, j + 1, km], m_grid_ids[i, j + 1, km],
                    m_grid_ids[i, j, km + 1], m_grid_ids[i + 1, j, km + 1],
                    m_grid_ids[i + 1, j + 1, km + 1], m_grid_ids[i, j + 1, km + 1],
                ])
                elem_layer.append(0)
                elem_region.append(reg_c)
                elem_uc.append(uc)
                elem_vc.append(vc)
            for kf in range(n_w_fat):
                hex_elems.append([
                    f_grid_ids[i, j, kf], f_grid_ids[i + 1, j, kf],
                    f_grid_ids[i + 1, j + 1, kf], f_grid_ids[i, j + 1, kf],
                    f_grid_ids[i, j, kf + 1], f_grid_ids[i + 1, j, kf + 1],
                    f_grid_ids[i + 1, j + 1, kf + 1], f_grid_ids[i, j + 1, kf + 1],
                ])
                elem_layer.append(1)
                elem_region.append(reg_c)
                elem_uc.append(uc)
                elem_vc.append(vc)

    hex_arr = _orient_elements_positively(nodes_ref, np.array(hex_elems, dtype=np.int32), is_tet=False)
    layer_arr = np.array(elem_layer, dtype=np.int32)
    region_arr = np.array(elem_region, dtype=np.int32)
    fib_arr = evaluate_muscle_fiber_direction(np.array(elem_uc), np.array(elem_vc), params)

    m_eids = np.nonzero(layer_arr == 0)[0].astype(np.int32)
    f_eids = np.nonzero(layer_arr == 1)[0].astype(np.int32)

    return SplitInterfaceGlutealMesh3D(
        nodes_ref=nodes_ref,
        hex_elements=hex_arr,
        elem_layer=layer_arr,
        elem_region=region_arr,
        elem_fiber_dir=fib_arr,
        muscle_elem_ids=m_eids,
        fat_elem_ids=f_eids,
        fascia_tris=fascia_tris,
        fascia_tri_fiber=fascia_tri_fib,
        skin_tris=skin_tris,
        skin_tri_fiber=skin_tri_fib,
        interface_stencils=interface_stencils,
        interface_area=interface_area,
        base_node_ids=base_node_ids,
        base_attachment_id=base_attachment_id,
        base_femur_weight=base_femur_weight,
        hip_center_m=np.asarray(hip_center_m, dtype=np.float64),
        fascia_muscle_node_ids=fascia_muscle_node_ids,
        fat_inner_node_ids=fat_inner_node_ids,
        skin_node_ids=skin_node_ids,
        skin_normal_ref=skin_normal_ref,
        skin_uv=skin_uv,
        skin_region_id=skin_region_id,
        skin_patch_area=skin_patch_area,
        muscle_grid_node_ids=m_grid_ids,
        fat_grid_node_ids=f_grid_ids,
    )


def prescribe_hip_base_positions(mesh: SplitInterfaceGlutealMesh3D, q_hip_deg: float) -> np.ndarray:
    """Compute prescribed skeletal base node positions X_base(q_hip) in pelvis frame F_p.

    q_hip_deg > 0: hip flexion (distal thigh swings anteriorly +X, stretching posterior GMax)
    q_hip_deg < 0: hip extension (distal thigh swings posteriorly -X, shortening GMax)
    """
    x_base_0 = mesh.nodes_ref[mesh.base_node_ids]
    if abs(q_hip_deg) < 1e-12:
        return x_base_0.copy()

    angles = np.deg2rad(q_hip_deg) * mesh.base_femur_weight  # (N_base,)
    ca = np.cos(angles)
    sa = np.sin(angles)
    rel = x_base_0 - mesh.hip_center_m[None, :]

    out = np.empty_like(x_base_0)
    out[:, 0] = mesh.hip_center_m[0] + ca * rel[:, 0] - sa * rel[:, 2]
    out[:, 1] = mesh.hip_center_m[1] + rel[:, 1]
    out[:, 2] = mesh.hip_center_m[2] + sa * rel[:, 0] + ca * rel[:, 2]
    return out


def closest_point_on_triangles(
    query_pts: np.ndarray,
    surf_vertices: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized closest-point projection of query_pts (M, 3) onto triangulated surface (T, 3).

    Returns:
      proj_pts: (M, 3) closest 3D points on deformed triangulated surface
      best_tri: (M,) int32 index of closest triangle
      bary_coords: (M, 3) barycentric weights (w0, w1, w2) on best_tri
    """
    a = surf_vertices[tris[:, 0]]  # (T, 3)
    b = surf_vertices[tris[:, 1]]
    c = surf_vertices[tris[:, 2]]
    ab = b - a                     # (T, 3)
    ac = c - a                     # (T, 3)

    M = query_pts.shape[0]
    T = tris.shape[0]
    best_dist2 = np.full(M, np.inf, dtype=np.float64)
    proj_pts = np.zeros((M, 3), dtype=np.float64)
    best_tri = np.zeros(M, dtype=np.int32)
    bary_out = np.zeros((M, 3), dtype=np.float64)

    for m in range(M):
        p = query_pts[m]           # (3,)
        ap = p[None, :] - a        # (T, 3)
        d1 = np.einsum("ti,ti->t", ab, ap)
        d2 = np.einsum("ti,ti->t", ac, ap)

        bp = p[None, :] - b
        d3 = np.einsum("ti,ti->t", ab, bp)
        d4 = np.einsum("ti,ti->t", ac, bp)

        cp = p[None, :] - c
        d5 = np.einsum("ti,ti->t", ab, cp)
        d6 = np.einsum("ti,ti->t", ac, cp)

        # Standard Ericson Real-Time Collision Detection barycentric region test
        w0 = np.zeros(T)
        w1 = np.zeros(T)
        w2 = np.zeros(T)
        assigned = np.zeros(T, dtype=bool)

        m_a = (d1 <= 0.0) & (d2 <= 0.0)
        w0[m_a] = 1.0
        assigned |= m_a

        m_b = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
        w1[m_b] = 1.0
        assigned |= m_b

        vc = d1 * d4 - d3 * d2
        m_ab = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        denom_ab = np.maximum(d1 - d3, 1e-30)
        v_ab = d1 / denom_ab
        w0[m_ab] = 1.0 - v_ab[m_ab]
        w1[m_ab] = v_ab[m_ab]
        assigned |= m_ab

        m_c = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
        w2[m_c] = 1.0
        assigned |= m_c

        vb = d5 * d2 - d1 * d6
        m_ac = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        denom_ac = np.maximum(d2 - d6, 1e-30)
        w_ac = d2 / denom_ac
        w0[m_ac] = 1.0 - w_ac[m_ac]
        w2[m_ac] = w_ac[m_ac]
        assigned |= m_ac

        va = d3 * d6 - d5 * d4
        m_bc = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
        denom_bc = np.maximum((d4 - d3) + (d5 - d6), 1e-30)
        w_bc = (d4 - d3) / denom_bc
        w1[m_bc] = 1.0 - w_bc[m_bc]
        w2[m_bc] = w_bc[m_bc]
        assigned |= m_bc

        m_in = ~assigned
        if np.any(m_in):
            denom_in = np.maximum(va + vb + vc, 1e-30)
            v_in = vb / denom_in
            w_in = vc / denom_in
            w1[m_in] = v_in[m_in]
            w2[m_in] = w_in[m_in]
            w0[m_in] = 1.0 - v_in[m_in] - w_in[m_in]

        q = w0[:, None] * a + w1[:, None] * b + w2[:, None] * c
        dist2 = np.sum((q - p[None, :]) ** 2, axis=1)
        idx = int(np.argmin(dist2))
        best_dist2[m] = dist2[idx]
        proj_pts[m] = q[idx]
        best_tri[m] = idx
        bary_out[m] = [w0[idx], w1[idx], w2[idx]]

    return proj_pts, best_tri, bary_out
