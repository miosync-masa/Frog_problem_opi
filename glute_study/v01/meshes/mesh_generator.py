"""Structured 3D Hex8/Tet4 mesh generation for gluteal anatomy and validation benchmarks."""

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


@dataclass
class GlutealMesh3D:
    nodes_ref: np.ndarray            # (N_nodes, 3) float64 reference positions X_0 [m]
    elements: np.ndarray             # (N_elem, 8) or (N_elem, 4) int32 right-handed connectivity
    elem_type: str                   # 'hex8_fbar', 'hex8_full', or 'tet4'
    elem_layer: np.ndarray           # (N_elem,) int32: 0 = muscle, 1 = subcutaneous fat
    elem_region: np.ndarray          # (N_elem,) int32: 0..4 anatomical region
    elem_fiber_dir: np.ndarray       # (N_elem, 3) float64 unit fiber vector a_0
    base_node_ids: np.ndarray        # (N_base,) int32 nodes on w=0 rigid skeletal attachment
    base_attachment_id: np.ndarray   # (N_base,) int32: 0 = pelvis, 1 = femur
    fascia_node_ids: np.ndarray      # (N_surf,) int32 nodes on muscle-fascia interface
    skin_node_ids: np.ndarray        # (N_surf,) int32 nodes on outer skin surface (1-to-1 with fascia_node_ids!)
    skin_uv: np.ndarray              # (N_surf, 2) float64 parametric (u, v) of each skin/fascia pair
    skin_region_id: np.ndarray       # (N_surf,) int32 region ID 0..4 of each skin/fascia pair
    skin_patch_area: np.ndarray      # (N_surf,) float64 reference surface area weight [m^2]
    grid_shape: tuple[int, int, int] # (n_u+1, n_v+1, n_w+1)


def _orient_elements_positively(nodes: np.ndarray, elems: np.ndarray, is_tet: bool = False) -> np.ndarray:
    """Ensure every Hex8 or Tet4 element has positive reference Jacobian determinant."""
    out = elems.copy()
    if is_tet:
        v1 = nodes[out[:, 1]] - nodes[out[:, 0]]
        v2 = nodes[out[:, 2]] - nodes[out[:, 0]]
        v3 = nodes[out[:, 3]] - nodes[out[:, 0]]
        det = np.einsum("ij,ij->i", np.cross(v1, v2), v3)
        flip = det < 0.0
        if np.any(flip):
            out[flip, 1], out[flip, 2] = elems[flip, 2], elems[flip, 1]
    else:
        # Check centroid Jacobian of Hex8: (x1-x0 + x2-x3 + x5-x4 + x6-x7)/4 etc.
        dxi = (
            (nodes[out[:, 1]] - nodes[out[:, 0]])
            + (nodes[out[:, 2]] - nodes[out[:, 3]])
            + (nodes[out[:, 5]] - nodes[out[:, 4]])
            + (nodes[out[:, 6]] - nodes[out[:, 7]])
        )
        deta = (
            (nodes[out[:, 3]] - nodes[out[:, 0]])
            + (nodes[out[:, 2]] - nodes[out[:, 1]])
            + (nodes[out[:, 7]] - nodes[out[:, 4]])
            + (nodes[out[:, 6]] - nodes[out[:, 5]])
        )
        dzeta = (
            (nodes[out[:, 4]] - nodes[out[:, 0]])
            + (nodes[out[:, 5]] - nodes[out[:, 1]])
            + (nodes[out[:, 6]] - nodes[out[:, 2]])
            + (nodes[out[:, 7]] - nodes[out[:, 3]])
        )
        det = np.einsum("ij,ij->i", np.cross(dxi, deta), dzeta)
        flip = det < 0.0
        if np.any(flip):
            # Swap bottom (0,1,2,3) and top (4,5,6,7) faces to invert zeta orientation
            out[flip, 0:4] = elems[flip, 4:8]
            out[flip, 4:8] = elems[flip, 0:4]
    return out


def generate_gluteal_mesh(
    params: GlutealGeometryParams,
    n_u: int = 12,
    n_v: int = 14,
    n_w_muscle: int = 3,
    n_w_fat: int = 3,
    elem_type: str = "hex8_fbar",
) -> GlutealMesh3D:
    """Generate a structured 3D layered anatomical gluteal mesh with conforming fascia interface."""
    n_w = n_w_muscle + n_w_fat
    u_1d = np.linspace(-1.0, 1.0, n_u + 1)
    v_1d = np.linspace(-1.0, 1.0, n_v + 1)
    uu, vv = np.meshgrid(u_1d, v_1d, indexing="ij")  # (n_u+1, n_v+1)

    x_bone, n_hat = evaluate_base_and_normal(uu, vv, params)
    h_m, h_f = evaluate_layer_thicknesses(uu, vv, params)

    nodes = np.zeros((n_u + 1, n_v + 1, n_w + 1, 3), dtype=np.float64)
    for k in range(n_w + 1):
        if k <= n_w_muscle:
            frac = k / float(n_w_muscle)
            depth = frac * h_m
        else:
            frac = (k - n_w_muscle) / float(n_w_fat)
            depth = h_m + frac * h_f
        nodes[:, :, k, :] = x_bone + depth[..., None] * n_hat

    def nid(i: int, j: int, k: int) -> int:
        return (i * (n_v + 1) + j) * (n_w + 1) + k

    nodes_flat = nodes.reshape(-1, 3)

    # Surface correspondence pairs (i, j): base k=0, fascia k=n_w_muscle, skin k=n_w
    base_ids = []
    fascia_ids = []
    skin_ids = []
    skin_uv_list = []
    for i in range(n_u + 1):
        for j in range(n_v + 1):
            base_ids.append(nid(i, j, 0))
            fascia_ids.append(nid(i, j, n_w_muscle))
            skin_ids.append(nid(i, j, n_w))
            skin_uv_list.append([u_1d[i], v_1d[j]])

    base_node_ids = np.array(base_ids, dtype=np.int32)
    fascia_node_ids = np.array(fascia_ids, dtype=np.int32)
    skin_node_ids = np.array(skin_ids, dtype=np.int32)
    skin_uv = np.array(skin_uv_list, dtype=np.float64)

    base_attachment_id = classify_skeletal_attachment(skin_uv[:, 0], skin_uv[:, 1], params)
    skin_region_id = classify_surface_region(skin_uv[:, 0], skin_uv[:, 1], params)

    # Compute tributary reference skin patch area for area-weighted RMS integration
    skin_grid = nodes[:, :, n_w, :]
    skin_area_grid = np.zeros((n_u + 1, n_v + 1), dtype=np.float64)
    for i in range(n_u):
        for j in range(n_v):
            p00 = skin_grid[i, j]
            p10 = skin_grid[i + 1, j]
            p11 = skin_grid[i + 1, j + 1]
            p01 = skin_grid[i, j + 1]
            a1 = 0.5 * np.linalg.norm(np.cross(p10 - p00, p11 - p00))
            a2 = 0.5 * np.linalg.norm(np.cross(p11 - p00, p01 - p00))
            q_area = a1 + a2
            skin_area_grid[i, j] += 0.25 * q_area
            skin_area_grid[i + 1, j] += 0.25 * q_area
            skin_area_grid[i + 1, j + 1] += 0.25 * q_area
            skin_area_grid[i, j + 1] += 0.25 * q_area
    skin_patch_area = skin_area_grid.reshape(-1)

    # Build Hex8 cells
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
            for k in range(n_w):
                n0 = nid(i, j, k)
                n1 = nid(i + 1, j, k)
                n2 = nid(i + 1, j + 1, k)
                n3 = nid(i, j + 1, k)
                n4 = nid(i, j, k + 1)
                n5 = nid(i + 1, j, k + 1)
                n6 = nid(i + 1, j + 1, k + 1)
                n7 = nid(i, j + 1, k + 1)
                hex_elems.append([n0, n1, n2, n3, n4, n5, n6, n7])
                elem_layer.append(0 if k < n_w_muscle else 1)
                elem_region.append(reg_c)
                elem_uc.append(uc)
                elem_vc.append(vc)

    hex_arr = _orient_elements_positively(nodes_flat, np.array(hex_elems, dtype=np.int32), is_tet=False)
    layer_arr = np.array(elem_layer, dtype=np.int32)
    region_arr = np.array(elem_region, dtype=np.int32)
    fib_arr = evaluate_muscle_fiber_direction(np.array(elem_uc), np.array(elem_vc), params)

    if elem_type in ("hex8_fbar", "hex8_full"):
        return GlutealMesh3D(
            nodes_ref=nodes_flat,
            elements=hex_arr,
            elem_type=elem_type,
            elem_layer=layer_arr,
            elem_region=region_arr,
            elem_fiber_dir=fib_arr,
            base_node_ids=base_node_ids,
            base_attachment_id=base_attachment_id,
            fascia_node_ids=fascia_node_ids,
            skin_node_ids=skin_node_ids,
            skin_uv=skin_uv,
            skin_region_id=skin_region_id,
            skin_patch_area=skin_patch_area,
            grid_shape=(n_u + 1, n_v + 1, n_w + 1),
        )
    elif elem_type == "tet4":
        return hex8_mesh_to_tet4(
            GlutealMesh3D(
                nodes_ref=nodes_flat,
                elements=hex_arr,
                elem_type="hex8_full",
                elem_layer=layer_arr,
                elem_region=region_arr,
                elem_fiber_dir=fib_arr,
                base_node_ids=base_node_ids,
                base_attachment_id=base_attachment_id,
                fascia_node_ids=fascia_node_ids,
                skin_node_ids=skin_node_ids,
                skin_uv=skin_uv,
                skin_region_id=skin_region_id,
                skin_patch_area=skin_patch_area,
                grid_shape=(n_u + 1, n_v + 1, n_w + 1),
            )
        )
    else:
        raise ValueError(f"Unsupported elem_type: {elem_type}")


def hex8_mesh_to_tet4(mesh: GlutealMesh3D) -> GlutealMesh3D:
    """Split each Hex8 cell into 6 conforming Kuhn-triangulation Tet4 elements."""
    # 6-tet split along main diagonal 0 -> 6 (conforming across all structured grid faces!)
    sub_tets = (
        (0, 1, 2, 6),
        (0, 2, 3, 6),
        (0, 3, 7, 6),
        (0, 7, 4, 6),
        (0, 4, 5, 6),
        (0, 5, 1, 6),
    )
    tets = []
    layers = []
    regions = []
    fibs = []
    for e_idx, h in enumerate(mesh.elements):
        for st in sub_tets:
            tets.append([h[st[0]], h[st[1]], h[st[2]], h[st[3]]])
            layers.append(mesh.elem_layer[e_idx])
            regions.append(mesh.elem_region[e_idx])
            fibs.append(mesh.elem_fiber_dir[e_idx])
    tet_arr = _orient_elements_positively(mesh.nodes_ref, np.array(tets, dtype=np.int32), is_tet=True)
    return GlutealMesh3D(
        nodes_ref=mesh.nodes_ref.copy(),
        elements=tet_arr,
        elem_type="tet4",
        elem_layer=np.array(layers, dtype=np.int32),
        elem_region=np.array(regions, dtype=np.int32),
        elem_fiber_dir=np.array(fibs, dtype=np.float64),
        base_node_ids=mesh.base_node_ids.copy(),
        base_attachment_id=mesh.base_attachment_id.copy(),
        fascia_node_ids=mesh.fascia_node_ids.copy(),
        skin_node_ids=mesh.skin_node_ids.copy(),
        skin_uv=mesh.skin_uv.copy(),
        skin_region_id=mesh.skin_region_id.copy(),
        skin_patch_area=mesh.skin_patch_area.copy(),
        grid_shape=mesh.grid_shape,
    )


def generate_box_mesh(
    lx: float,
    ly: float,
    lz: float,
    nx: int,
    ny: int,
    nz: int,
    elem_type: str = "hex8_fbar",
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a rectilinear 3D box [0, lx] x [0, ly] x [0, lz] mesh for §9 analytical & locking tests."""
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    zs = np.linspace(0.0, lz, nz + 1)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    def nid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    hexes = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                hexes.append([
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ])
    hex_arr = _orient_elements_positively(nodes, np.array(hexes, dtype=np.int32), is_tet=False)
    if elem_type in ("hex8_fbar", "hex8_full"):
        return nodes, hex_arr
    elif elem_type == "tet4":
        sub_tets = (
            (0, 1, 2, 6),
            (0, 2, 3, 6),
            (0, 3, 7, 6),
            (0, 7, 4, 6),
            (0, 4, 5, 6),
            (0, 5, 1, 6),
        )
        tets = []
        for h in hex_arr:
            for st in sub_tets:
                tets.append([h[st[0]], h[st[1]], h[st[2]], h[st[3]]])
        return nodes, _orient_elements_positively(nodes, np.array(tets, dtype=np.int32), is_tet=True)
    else:
        raise ValueError(f"Unsupported elem_type: {elem_type}")
