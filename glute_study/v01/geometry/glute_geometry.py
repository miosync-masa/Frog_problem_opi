"""Parametric 3D unilateral anatomical gluteal geometry and 5-region surface classifier."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


REGION_NAMES = ("superior", "central", "inferior", "medial", "lateral")
REGION_ID_MAP = {name: idx for idx, name in enumerate(REGION_NAMES)}


@dataclass(frozen=True)
class GlutealGeometryParams:
    mediolateral_center_y: float = -0.082
    mediolateral_half_span: float = 0.070
    craniocaudal_center_z: float = -0.0025
    craniocaudal_half_span: float = 0.0875
    base_posterior_x0: float = -0.038
    base_dome_curvature_x: float = 0.024
    lateral_wrap_x: float = 0.018
    muscle_peak_h: float = 0.038
    muscle_rim_h: float = 0.011
    muscle_inf_lat_bias: float = 0.004
    fat_peak_h: float = 0.024
    fat_rim_h: float = 0.009
    fat_inf_fold_boost: float = 0.005
    femur_boundary_intercept_v: float = -0.22
    femur_boundary_slope_u: float = 0.42
    central_ru: float = 0.48
    central_rv: float = 0.48
    linear_scale: float = 1.0

    @classmethod
    def from_config(cls, cfg: dict, linear_scale: float = 1.0) -> "GlutealGeometryParams":
        g = cfg["geometry"]
        mt = g["muscle_thickness_m"]
        ft = g["fat_thickness_m"]
        sp = g["skeletal_partition"]
        sr = g["surface_regions"]
        return cls(
            mediolateral_center_y=float(g["mediolateral_center_y_m"]),
            mediolateral_half_span=float(g["mediolateral_half_span_m"]),
            craniocaudal_center_z=float(g["craniocaudal_center_z_m"]),
            craniocaudal_half_span=float(g["craniocaudal_half_span_m"]),
            base_posterior_x0=float(g["base_posterior_x0_m"]),
            base_dome_curvature_x=float(g["base_dome_curvature_x_m"]),
            lateral_wrap_x=float(g["lateral_wrap_x_m"]),
            muscle_peak_h=float(mt["peak_central"]),
            muscle_rim_h=float(mt["rim_minimum"]),
            muscle_inf_lat_bias=float(mt["inferior_lateral_bias"]),
            fat_peak_h=float(ft["peak_central"]),
            fat_rim_h=float(ft["rim_minimum"]),
            fat_inf_fold_boost=float(ft["inferior_gluteal_fold_boost"]),
            femur_boundary_intercept_v=float(sp["femur_boundary_intercept_v"]),
            femur_boundary_slope_u=float(sp["femur_boundary_slope_u"]),
            central_ru=float(sr["central_ellipse_ru"]),
            central_rv=float(sr["central_ellipse_rv"]),
            linear_scale=float(linear_scale),
        )


def classify_surface_region(u: np.ndarray, v: np.ndarray, params: GlutealGeometryParams) -> np.ndarray:
    """Classify (u, v) in [-1, 1]^2 into the 5 anatomical gluteal surface zones.

    u: -1 (medial/sacral) -> +1 (lateral/trochanteric)
    v: -1 (inferior/gluteal fold) -> +1 (superior/iliac crest)
    Returns integer array with IDs matching REGION_NAMES.
    """
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    reg = np.zeros(u_arr.shape, dtype=np.int32)

    in_central = (u_arr / params.central_ru) ** 2 + (v_arr / params.central_rv) ** 2 <= 1.0
    outside = ~in_central

    sup = outside & (v_arr > np.abs(u_arr))
    inf = outside & (v_arr < -np.abs(u_arr))
    med = outside & (~sup) & (~inf) & (u_arr < 0.0)
    lat = outside & (~sup) & (~inf) & (u_arr >= 0.0)

    reg[sup] = REGION_ID_MAP["superior"]
    reg[in_central] = REGION_ID_MAP["central"]
    reg[inf] = REGION_ID_MAP["inferior"]
    reg[med] = REGION_ID_MAP["medial"]
    reg[lat] = REGION_ID_MAP["lateral"]
    return reg


def classify_skeletal_attachment(u: np.ndarray, v: np.ndarray, params: GlutealGeometryParams) -> np.ndarray:
    """Partition deep attachment surface (w=0) into Pelvis (0) vs Proximal Femur (1)."""
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    is_femur = v_arr < (params.femur_boundary_intercept_v + params.femur_boundary_slope_u * u_arr)
    return is_femur.astype(np.int32)


def evaluate_base_and_normal(
    u: np.ndarray,
    v: np.ndarray,
    params: GlutealGeometryParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute deep skeletal surface X_bone(u, v) and outward unit normal n_hat(u, v) in F_p.

    Coordinate frame F_p:
      +X: Anterior (-X is posterior gluteal projection)
      +Y: Medial/Left (-Y is lateral/right; u=-1 is medial, u=+1 is lateral)
      +Z: Superior/Cranial (-Z is inferior/caudal; v=-1 is inferior, v=+1 is superior)
    """
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    s = params.linear_scale

    # Smooth rounded anatomical footprint in (Y, Z): mild superolateral flare
    flare = 1.0 - 0.10 * (v_arr ** 2)
    y0 = s * (params.mediolateral_center_y - params.mediolateral_half_span * u_arr * flare)
    z0 = s * (params.craniocaudal_center_z + params.craniocaudal_half_span * v_arr)

    # Posterior skeletal base shell X_bone(u, v): convex posteriorly (-X) over mid-ilium,
    # wrapping anteriorly (+X) laterally toward the greater trochanter (u -> +1).
    r2 = np.clip(0.5 * (u_arr ** 2 + v_arr ** 2), 0.0, 1.0)
    lateral_wrap = np.maximum(u_arr + 0.25, 0.0) ** 2 / (1.25 ** 2)
    x0 = s * (
        params.base_posterior_x0
        - params.base_dome_curvature_x * (1.0 - r2)
        + params.lateral_wrap_x * lateral_wrap
    )
    x_bone = np.stack([x0, y0, z0], axis=-1)

    # Smooth outward unit normal pointing posteriorly (-X) with gentle lateral (-Y) and vertical fanning
    nx = -1.0 * np.ones_like(u_arr)
    ny = -0.34 * u_arr - 0.08 * np.maximum(u_arr, 0.0)
    nz = 0.22 * v_arr
    n_vec = np.stack([nx, ny, nz], axis=-1)
    n_norm = np.linalg.norm(n_vec, axis=-1, keepdims=True)
    n_hat = n_vec / np.maximum(n_norm, 1e-12)
    return x_bone, n_hat


def evaluate_layer_thicknesses(
    u: np.ndarray,
    v: np.ndarray,
    params: GlutealGeometryParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (h_muscle, h_fat) [m] across (u, v) in [-1, 1]^2."""
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    s = params.linear_scale

    # Smooth bell dome profile (C^infty, positive everywhere, tapered toward edges)
    dome = np.maximum(1.0 - 0.52 * (u_arr ** 2) - 0.48 * (v_arr ** 2), 0.0)
    bell = dome ** 1.15

    # Gluteus maximus belly biases slightly inferolaterally along its 38-deg fascicle path
    gmax_skew = np.exp(-1.6 * ((u_arr - 0.15) ** 2 + (v_arr + 0.12) ** 2))
    h_muscle = s * (
        params.muscle_rim_h
        + (params.muscle_peak_h - params.muscle_rim_h) * bell
        + params.muscle_inf_lat_bias * gmax_skew
    )

    # Subcutaneous fat pad is fuller inferior-centrally near the gluteal fold (v ~ -0.35)
    fold_pad = np.exp(-2.2 * ((u_arr + 0.05) ** 2 + (v_arr + 0.38) ** 2))
    h_fat = s * (
        params.fat_rim_h
        + (params.fat_peak_h - params.fat_rim_h) * (dome ** 0.95)
        + params.fat_inf_fold_boost * fold_pad
    )
    return h_muscle, h_fat


def evaluate_muscle_fiber_direction(
    u: np.ndarray,
    v: np.ndarray,
    params: GlutealGeometryParams,
    angle_deg: float = 38.0,
) -> np.ndarray:
    """Compute anatomical gluteus maximus unit fascicle direction a_0(u, v) (Barker et al. 2014).

    Runs from superomedial sacral/iliac origin toward inferolateral femoral/ITB insertion
    at ~38 degrees below horizontal, projected tangent to the gluteal shell.
    """
    _, n_hat = evaluate_base_and_normal(u, v, params)
    theta = np.deg2rad(angle_deg)
    # Mediolateral lateral direction is -Y; inferior direction is -Z
    raw_dir = np.zeros_like(n_hat)
    raw_dir[..., 0] = 0.12  # slight anterior inclination toward femur/ITB laterally
    raw_dir[..., 1] = -np.cos(theta)
    raw_dir[..., 2] = -np.sin(theta)
    # Project orthogonal to transmural normal n_hat
    dot = np.sum(raw_dir * n_hat, axis=-1, keepdims=True)
    tang = raw_dir - dot * n_hat
    return tang / np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-12)
