"""Material database and constitutive parameter conversion for GluteStudy v0.1."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict
import yaml


@dataclass(frozen=True)
class LayerMaterial:
    name: str
    density: float          # [kg/m^3]
    mu_inf: float           # Long-term equilibrium shear modulus [Pa]
    mu_0: float             # Instantaneous shear modulus [Pa]
    kappa: float            # Bulk modulus [Pa]
    poisson_ratio: float    # Effective Poisson's ratio [-]
    eta_visco_s: float      # Kelvin-Voigt viscoelastic retardation time [s]
    provenance_tier: str    # 'A', 'B', 'C', or 'D'
    source_doi: str


@dataclass(frozen=True)
class ModelMaterialConfig:
    set_id: str
    description: str
    provenance_tier: str
    is_homogeneous_l0: bool
    muscle: LayerMaterial
    fat: LayerMaterial
    mass_scale_factor: float = 1.0  # Used only when iso-mass density scaling or noted explicitly


def shear_and_nu_to_kappa(mu: float, nu: float) -> float:
    """Convert initial shear modulus mu [Pa] and Poisson's ratio nu to bulk modulus kappa [Pa]."""
    if not (0.0 <= nu < 0.5):
        raise ValueError(f"Poisson ratio must satisfy 0 <= nu < 0.5, got {nu}")
    return 2.0 * mu * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))


def load_config(config_path: Path | None = None) -> dict:
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_material_configs(
    cfg: dict,
    muscle_vol_m3: float,
    fat_vol_m3: float,
) -> Dict[str, ModelMaterialConfig]:
    """Build coherent non-mixed L0 and L1 material configurations given reference layer volumes."""
    msets = cfg["material_sets"]
    total_vol = muscle_vol_m3 + fat_vol_m3
    if total_vol <= 0.0:
        raise ValueError("Reference tissue volumes must be strictly positive.")
    w_m = muscle_vol_m3 / total_vol
    w_f = fat_vol_m3 / total_vol

    out: Dict[str, ModelMaterialConfig] = {}

    # 1. Build primary two-layer sets (L1_SetA_Then2012, L1_SetB_SWE_Adipose)
    for key in ("L1_SetA_Then2012", "L1_SetB_SWE_Adipose"):
        spec = msets[key]
        nu = float(spec["poisson_ratio"])
        tier = str(spec["provenance_tier"])
        m_raw = spec["muscle"]
        f_raw = spec["fat"]

        m_mat = LayerMaterial(
            name=str(m_raw["name"]),
            density=float(m_raw["density_kg_m3"]),
            mu_inf=float(m_raw["shear_modulus_inf_pa"]),
            mu_0=float(m_raw["shear_modulus_0_pa"]),
            kappa=shear_and_nu_to_kappa(float(m_raw["shear_modulus_inf_pa"]), nu),
            poisson_ratio=nu,
            eta_visco_s=float(m_raw["eta_visco_s"]),
            provenance_tier=tier,
            source_doi=str(m_raw["source_doi"]),
        )
        f_mat = LayerMaterial(
            name=str(f_raw["name"]),
            density=float(f_raw["density_kg_m3"]),
            mu_inf=float(f_raw["shear_modulus_inf_pa"]),
            mu_0=float(f_raw["shear_modulus_0_pa"]),
            kappa=shear_and_nu_to_kappa(float(f_raw["shear_modulus_inf_pa"]), nu),
            poisson_ratio=nu,
            eta_visco_s=float(f_raw["eta_visco_s"]),
            provenance_tier=tier,
            source_doi=str(f_raw["source_doi"]),
        )
        out[key] = ModelMaterialConfig(
            set_id=key,
            description=str(spec["description"]),
            provenance_tier=tier,
            is_homogeneous_l0=False,
            muscle=m_mat,
            fat=f_mat,
        )

    # 2. Build volume-averaged single-layer L0 controls (exact same total mass and outer contour)
    for l0_key in ("L0_Homogeneous_SetA", "L0_Homogeneous_SetB"):
        spec = msets[l0_key]
        ref = out[str(spec["matched_to"])]
        nu = ref.muscle.poisson_ratio
        rho_avg = w_m * ref.muscle.density + w_f * ref.fat.density
        mu_inf_avg = w_m * ref.muscle.mu_inf + w_f * ref.fat.mu_inf
        mu_0_avg = w_m * ref.muscle.mu_0 + w_f * ref.fat.mu_0
        eta_avg = (
            w_m * ref.muscle.mu_inf * ref.muscle.eta_visco_s
            + w_f * ref.fat.mu_inf * ref.fat.eta_visco_s
        ) / mu_inf_avg
        hom_mat = LayerMaterial(
            name=f"Homogeneous volume-average of {ref.set_id}",
            density=rho_avg,
            mu_inf=mu_inf_avg,
            mu_0=mu_0_avg,
            kappa=shear_and_nu_to_kappa(mu_inf_avg, nu),
            poisson_ratio=nu,
            eta_visco_s=eta_avg,
            provenance_tier="C",
            source_doi=ref.muscle.source_doi,
        )
        out[l0_key] = ModelMaterialConfig(
            set_id=l0_key,
            description=str(spec["description"]),
            provenance_tier="C",
            is_homogeneous_l0=True,
            muscle=hom_mat,
            fat=hom_mat,
        )

    # 3. Build P1 comparative 0.50 kg unilateral mass benchmark (isometric spatial scaling factor stored)
    iso_spec = msets["L1_IsoMass_P1_0p50kg"]
    base_ref = out[str(iso_spec["base_material_set"])]
    ref_mass = muscle_vol_m3 * base_ref.muscle.density + fat_vol_m3 * base_ref.fat.density
    target_mass = float(iso_spec["target_total_mass_kg"])
    # Linear spatial scale s such that s^3 * ref_mass == target_mass (keeps true tissue densities & moduli!)
    linear_scale = (target_mass / ref_mass) ** (1.0 / 3.0)
    out["L1_IsoMass_P1_0p50kg"] = ModelMaterialConfig(
        set_id="L1_IsoMass_P1_0p50kg",
        description=str(iso_spec["description"]),
        provenance_tier="D",
        is_homogeneous_l0=False,
        muscle=base_ref.muscle,
        fat=base_ref.fat,
        mass_scale_factor=linear_scale,
    )

    return out
