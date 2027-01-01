"""P1.5-A Foot Contact Geometry & Ankle Pitch/Roll Drive Variant Generator (`B0`, `B1-L`, `S-A`, `B1`).

Aligns IDs with `ANKLE_DRIVE.md`:
  - `B0`  : Existing r = 75 mm spherical foot, fixed ankle (0 ankle DOFs) — unmodified P0/P0.5 baseline.
  - `B1-L`: Finite-area flat sole (220 x 90 x 40 mm box), locked neutral ankle (0 ankle DOFs).
  - `S-A` : Provisional P1.5 test variant — r = 75 mm spherical foot with Pitch/Roll ideal torque drive (2 DOFs/side).
  - `B1`  : Finite-area flat sole (identical to `B1-L`) with Pitch/Roll ideal torque drive (2 DOFs/side).
  - `B2`  : Reserved for future forefoot flexion / heel / footwear architecture (explicitly rejected in P1.5-A).

Strict experimental controls:
  1. `B0` returns the unmodified input XML string byte-for-byte.
  2. Explicit `<inertial>` on `{right,left}_foot` in `B1-L`, `S-A`, and `B1` locks single-foot mass
     (1.7671458676442586 kg), local CoM (0, 0, 0.100 m), and principal inertia (3.9760782e-3 kg*m^2)
     to `B0` despite `<compiler inertiafromgeom="auto"/>`.
  3. Sole bottom plane in `{right,left}_foot` local frame is fixed at z_foot = +0.0250 m across all 4 variants
     (75.0 mm below the ankle axis / sphere center at pos = (0, 0, 0.100) m).
  4. Floor-foot contact friction (1.0, 0.1, 0.1), condim=3, margin=0.001 m (pair includemargin=0.002 m),
     and RK4 / PGS(50) solver settings remain identical across all 4 variants.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from typing import Any

from body_variants import (
    AERIAL_FLOOR_MIN_CLEARANCE_M,
    FLOOR_PENETRATION_TOL_M,
    GEOM_PENETRATION_TOL_M,
    INITIAL_CHECK_STEPS,
    P1_RESET_KNEE_DEG,
    UPRIGHT_TOUCHDOWN_ROOT_Z_M,
    _assert_finite_and_no_warnings,
    _measure_bilateral_floor_contact,
    hip_width_advisory_warnings,
    scan_pose_geometry,
)

FOOT_VARIANT_IDS: tuple[str, ...] = ("B0", "B1-L", "S-A", "B1")
RESERVED_FOOT_VARIANT_IDS: dict[str, str] = {
    "B2": "Reserved for future forefoot flexion + heel + footwear study (out of P1.5-A scope).",
    "B1a": "Reserved for local motor mass relocation variant in ANKLE_DRIVE.md (out of P1.5-A scope).",
    "B1b": "Reserved for proximal motor + closed-loop linkage transmission (out of P1.5-A scope).",
    "B1c": "Reserved for proximal motor + cable/tendon transmission (out of P1.5-A scope).",
    "B1d": "Reserved for series elastic / clutch ankle mechanism (out of P1.5-A scope).",
}

REWARD_IDS: tuple[str, ...] = ("R0", "R1")
PHASE_A_DEFAULT_FLIGHT_LAMBDA: float = 1.0
GROUNDED_SOLE_TARGET_CLEARANCE_M: float = 0.00025  # +0.250 mm (matches B0 unperturbed reset sole clearance)

ANKLE_JOINT_NAMES: tuple[str, ...] = (
    "right_ankle_y",
    "right_ankle_x",
    "left_ankle_y",
    "left_ankle_x",
)
ANKLE_ACTUATOR_NAMES: tuple[str, ...] = (
    "right_ankle_y",
    "right_ankle_x",
    "left_ankle_y",
    "left_ankle_x",
)

# Exact analytical B0 spherical foot (r = 0.075 m, density = 1000 kg/m^3) inertial properties
B0_SPHERE_RADIUS_M: float = 0.075
B0_ANKLE_PIVOT_LOCAL_M: tuple[float, float, float] = (0.0, 0.0, 0.100)
B0_SOLE_BOTTOM_LOCAL_Z_M: float = 0.025
B0_SINGLE_FOOT_MASS_KG: float = (4.0 / 3.0) * math.pi * (B0_SPHERE_RADIUS_M**3) * 1000.0
B0_SINGLE_FOOT_INERTIA_KGM2: float = 0.4 * B0_SINGLE_FOOT_MASS_KG * (B0_SPHERE_RADIUS_M**2)

# Flat-sole box parameters (B1-L, B1): L = 0.220 m, W = 0.090 m, H = 0.040 m
FLAT_SOLE_LENGTH_M: float = 0.220
FLAT_SOLE_WIDTH_M: float = 0.090
FLAT_SOLE_THICKNESS_M: float = 0.040
FLAT_SOLE_HEEL_OVERHANG_M: float = 0.065      # x_min = -0.065 m posterior to ankle axis (x = 0)
FLAT_SOLE_FOREFOOT_OVERHANG_M: float = 0.155  # x_max = +0.155 m anterior to ankle axis (x = 0)
FLAT_SOLE_BOX_HALF_SIZE_M: tuple[float, float, float] = (
    0.5 * FLAT_SOLE_LENGTH_M,
    0.5 * FLAT_SOLE_WIDTH_M,
    0.5 * FLAT_SOLE_THICKNESS_M,
)
FLAT_SOLE_BOX_POS_LOCAL_M: tuple[float, float, float] = (
    0.5 * (FLAT_SOLE_FOREFOOT_OVERHANG_M - FLAT_SOLE_HEEL_OVERHANG_M),  # +0.045 m
    0.0,
    B0_SOLE_BOTTOM_LOCAL_Z_M + 0.5 * FLAT_SOLE_THICKNESS_M,             # +0.045 m (sole bottom = +0.025 m)
)

# Ankle Pitch/Roll actuation & impedance specification (S-A, B1)
DEFAULT_ANKLE_DRIVE_SPEC: dict[str, Any] = {
    "pivot_pos_foot_local_m": [0.0, 0.0, 0.100],
    "pitch_joint_suffix": "ankle_y",
    "pitch_axis_right": [0.0, 1.0, 0.0],
    "pitch_axis_left": [0.0, 1.0, 0.0],
    "pitch_sign_convention": "+q = plantarflexion (forefoot -Z down), -q = dorsiflexion (forefoot +Z up)",
    "pitch_range_deg": [-25.0, 45.0],
    "pitch_stiffness_nm_per_rad": 5.0,
    "pitch_damping_nms_per_rad": 2.0,
    "pitch_armature_kgm2": 0.0040,
    "pitch_motor_gear": 150.0,
    "pitch_ctrlrange": [-0.4, 0.4],
    "pitch_max_torque_nm": 60.0,
    "roll_joint_suffix": "ankle_x",
    "roll_axis_right": [1.0, 0.0, 0.0],
    "roll_axis_left": [-1.0, 0.0, 0.0],
    "roll_sign_convention": "+q = anatomical inversion (sole turns medially), -q = anatomical eversion (sole turns laterally)",
    "roll_range_deg": [-20.0, 20.0],
    "roll_stiffness_nm_per_rad": 5.0,
    "roll_damping_nms_per_rad": 1.5,
    "roll_armature_kgm2": 0.0040,
    "roll_motor_gear": 50.0,
    "roll_ctrlrange": [-0.4, 0.4],
    "roll_max_torque_nm": 20.0,
}

PRE_EXPERIMENT_FOOT_SPECS: dict[str, dict[str, Any]] = {
    "B0": {
        "foot_variant_id": "B0",
        "sole_shape": "sphere",
        "ankle_mode": "locked",
        "added_ankle_dofs_total": 0,
        "obs_dim": 62,
        "act_dim": 17,
        "sphere_radius_m": B0_SPHERE_RADIUS_M,
        "foot_length_m": 2.0 * B0_SPHERE_RADIUS_M,
        "foot_width_m": 2.0 * B0_SPHERE_RADIUS_M,
        "foot_thickness_m": 2.0 * B0_SPHERE_RADIUS_M,
        "heel_overhang_m": B0_SPHERE_RADIUS_M,
        "forefoot_overhang_m": B0_SPHERE_RADIUS_M,
        "sole_bottom_local_z_m": B0_SOLE_BOTTOM_LOCAL_Z_M,
        "ankle_axis_local_pos_m": None,
        "single_foot_mass_kg": B0_SINGLE_FOOT_MASS_KG,
        "single_foot_com_local_m": list(B0_ANKLE_PIVOT_LOCAL_M),
        "single_foot_diaginertia_kgm2": [B0_SINGLE_FOOT_INERTIA_KGM2] * 3,
        "inertial_control_mode": "B0_geom_density_1000_reference",
        "contact_condim_pair": 3,
        "contact_friction_pair": [1.0, 0.1, 0.1],
        "contact_includemargin_pair_m": 0.002,
        "contact_solver": "PGS (iterations=50, RK4, dt=0.001 s)",
        "initial_pose_policy": "fixed root_z=1.293 m, knee=-2.5 deg, ±0.01 rad uniform base-17 noise",
        "ankle_drive": None,
        "provenance": "Inherited verbatim from Gymnasium Humanoid-v5 / P0.1 Option C baseline (0 XML diff).",
    },
    "B1-L": {
        "foot_variant_id": "B1-L",
        "sole_shape": "flat_box",
        "ankle_mode": "locked",
        "added_ankle_dofs_total": 0,
        "obs_dim": 62,
        "act_dim": 17,
        "sphere_radius_m": None,
        "foot_length_m": FLAT_SOLE_LENGTH_M,
        "foot_width_m": FLAT_SOLE_WIDTH_M,
        "foot_thickness_m": FLAT_SOLE_THICKNESS_M,
        "heel_overhang_m": FLAT_SOLE_HEEL_OVERHANG_M,
        "forefoot_overhang_m": FLAT_SOLE_FOREFOOT_OVERHANG_M,
        "sole_bottom_local_z_m": B0_SOLE_BOTTOM_LOCAL_Z_M,
        "ankle_axis_local_pos_m": list(B0_ANKLE_PIVOT_LOCAL_M),
        "single_foot_mass_kg": B0_SINGLE_FOOT_MASS_KG,
        "single_foot_com_local_m": list(B0_ANKLE_PIVOT_LOCAL_M),
        "single_foot_diaginertia_kgm2": [B0_SINGLE_FOOT_INERTIA_KGM2] * 3,
        "inertial_control_mode": "explicit_<inertial>_locked_to_B0",
        "contact_condim_pair": 3,
        "contact_friction_pair": [1.0, 0.1, 0.1],
        "contact_includemargin_pair_m": 0.002,
        "contact_solver": "PGS (iterations=50, RK4, dt=0.001 s)",
        "initial_pose_policy": (
            "knee=-2.5 deg, ±0.01 rad uniform base-17 noise, root_z aligned so min sole-floor signed distance = +0.250 mm"
        ),
        "ankle_drive": None,
        "provenance": (
            "Flat box sole (220x90x40 mm; heel 65 mm, forefoot 155 mm) scaled to B0 0.853 m leg; "
            "sole bottom z_foot=+0.025 m and <inertial> strictly matched to B0."
        ),
    },
    "S-A": {
        "foot_variant_id": "S-A",
        "sole_shape": "sphere",
        "ankle_mode": "pitch_roll_ideal_torque",
        "added_ankle_dofs_total": 4,
        "obs_dim": 74,
        "act_dim": 21,
        "sphere_radius_m": B0_SPHERE_RADIUS_M,
        "foot_length_m": 2.0 * B0_SPHERE_RADIUS_M,
        "foot_width_m": 2.0 * B0_SPHERE_RADIUS_M,
        "foot_thickness_m": 2.0 * B0_SPHERE_RADIUS_M,
        "heel_overhang_m": B0_SPHERE_RADIUS_M,
        "forefoot_overhang_m": B0_SPHERE_RADIUS_M,
        "sole_bottom_local_z_m": B0_SOLE_BOTTOM_LOCAL_Z_M,
        "ankle_axis_local_pos_m": list(B0_ANKLE_PIVOT_LOCAL_M),
        "single_foot_mass_kg": B0_SINGLE_FOOT_MASS_KG,
        "single_foot_com_local_m": list(B0_ANKLE_PIVOT_LOCAL_M),
        "single_foot_diaginertia_kgm2": [B0_SINGLE_FOOT_INERTIA_KGM2] * 3,
        "inertial_control_mode": "explicit_<inertial>_locked_to_B0",
        "contact_condim_pair": 3,
        "contact_friction_pair": [1.0, 0.1, 0.1],
        "contact_includemargin_pair_m": 0.002,
        "contact_solver": "PGS (iterations=50, RK4, dt=0.001 s)",
        "initial_pose_policy": (
            "knee=-2.5 deg, ankle=0 deg, ±0.01 rad uniform base-17 + ankle-4 noise, "
            "root_z aligned so min sole-floor signed distance = +0.250 mm"
        ),
        "ankle_drive": copy.deepcopy(DEFAULT_ANKLE_DRIVE_SPEC),
        "provenance": (
            "Provisional P1.5 diagnostic cell: B0 r=75 mm sphere with concentric Pitch/Roll hinges at sphere center "
            "(0, 0, 0.100) m to test spherical-foot rotational symmetry and wheel-rolling shear vs lever-arm CoP shift."
        ),
    },
    "B1": {
        "foot_variant_id": "B1",
        "sole_shape": "flat_box",
        "ankle_mode": "pitch_roll_ideal_torque",
        "added_ankle_dofs_total": 4,
        "obs_dim": 74,
        "act_dim": 21,
        "sphere_radius_m": None,
        "foot_length_m": FLAT_SOLE_LENGTH_M,
        "foot_width_m": FLAT_SOLE_WIDTH_M,
        "foot_thickness_m": FLAT_SOLE_THICKNESS_M,
        "heel_overhang_m": FLAT_SOLE_HEEL_OVERHANG_M,
        "forefoot_overhang_m": FLAT_SOLE_FOREFOOT_OVERHANG_M,
        "sole_bottom_local_z_m": B0_SOLE_BOTTOM_LOCAL_Z_M,
        "ankle_axis_local_pos_m": list(B0_ANKLE_PIVOT_LOCAL_M),
        "single_foot_mass_kg": B0_SINGLE_FOOT_MASS_KG,
        "single_foot_com_local_m": list(B0_ANKLE_PIVOT_LOCAL_M),
        "single_foot_diaginertia_kgm2": [B0_SINGLE_FOOT_INERTIA_KGM2] * 3,
        "inertial_control_mode": "explicit_<inertial>_locked_to_B0",
        "contact_condim_pair": 3,
        "contact_friction_pair": [1.0, 0.1, 0.1],
        "contact_includemargin_pair_m": 0.002,
        "contact_solver": "PGS (iterations=50, RK4, dt=0.001 s)",
        "initial_pose_policy": (
            "knee=-2.5 deg, ankle=0 deg, ±0.01 rad uniform base-17 + ankle-4 noise, "
            "root_z aligned so min sole-floor signed distance = +0.250 mm"
        ),
        "ankle_drive": copy.deepcopy(DEFAULT_ANKLE_DRIVE_SPEC),
        "provenance": (
            "ANKLE_DRIVE.md B1 ideal-torque ankle Pitch/Roll (60 Nm pitch, 20 Nm roll) + finite-area flat sole "
            "(identical geometry, sole height, and <inertial> to B1-L)."
        ),
    },
}


def resolve_foot_variant(foot_variant_id: str | None = None) -> tuple[str, dict[str, Any]]:
    """Validate and resolve canonical (foot_variant_id, foot_spec_dict); defaults to ('B0', PRE_EXPERIMENT_FOOT_SPECS['B0'])."""
    if foot_variant_id is None:
        clean = "B0"
    else:
        if not isinstance(foot_variant_id, str) or not foot_variant_id.strip():
            raise ValueError(f"Invalid foot_variant_id: {foot_variant_id!r}")
        clean = foot_variant_id.strip()

    if clean in RESERVED_FOOT_VARIANT_IDS:
        raise ValueError(f"Foot variant {clean!r} is reserved and not active in P1.5-A: {RESERVED_FOOT_VARIANT_IDS[clean]}")
    if clean not in PRE_EXPERIMENT_FOOT_SPECS:
        raise ValueError(f"Unknown foot_variant_id {clean!r}; valid P1.5-A IDs: {list(FOOT_VARIANT_IDS)}")
    return clean, copy.deepcopy(PRE_EXPERIMENT_FOOT_SPECS[clean])


def canonical_foot_spec_json(foot_variant_id: str | None = None) -> str:
    _, spec = resolve_foot_variant(foot_variant_id)
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def resolve_reward_config(
    reward_id: str | None = None,
    flight_penalty_lambda: float | None = None,
) -> tuple[str, float, dict[str, Any]]:
    """Validate reward_id in ('R0', 'R1') and return (reward_id, effective_lambda, reward_spec)."""
    clean = "R0" if reward_id is None else (reward_id.strip() if isinstance(reward_id, str) else "")
    if clean not in REWARD_IDS:
        raise ValueError(f"Unknown reward_id {clean!r}; valid P1.5-A reward IDs: {list(REWARD_IDS)}")

    if clean == "R0":
        if flight_penalty_lambda is not None and float(flight_penalty_lambda) != 0.0:
            raise ValueError("R0 does not accept a nonzero flight_penalty_lambda; use reward_id='R1'.")
        lam = 0.0
    else:
        lam = PHASE_A_DEFAULT_FLIGHT_LAMBDA if flight_penalty_lambda is None else float(flight_penalty_lambda)
        if not math.isfinite(lam) or lam < 0.0:
            raise ValueError(f"flight_penalty_lambda must be finite and >= 0, got {flight_penalty_lambda!r}")

    spec = {
        "reward_id": clean,
        "flight_penalty_lambda": lam,
        "base_ctrl_weight_total_17": 0.05,
        "base_rate_weight_total_17": 0.02,
        "per_axis_ctrl_weight": 0.05 / 17.0,
        "per_axis_rate_weight": 0.02 / 17.0,
        "flight_low_load_bw_ratio": 0.02,
        "formula": (
            "r_R0 = r_vel + r_alive - (0.05/17)*sum_j(a_j^2) - (0.02/17)*sum_j((a_j - a_prev_j)^2)"
            if clean == "R0"
            else "r_R1 = r_R0 - lambda * phi_t, phi_t = (# substeps with Fz_L < 0.02 Mg and Fz_R < 0.02 Mg) / N_executed_substeps"
        ),
    }
    return clean, lam, spec


def apply_foot_variant(
    xml_str: str,
    foot_variant_id: str | None = "B0",
    *,
    include_explicit_inertial: bool = True,
    ankle_pivot_override_m: tuple[float, float, float] | None = None,
) -> str:
    """Transform `{right,left}_foot` geometry and ankle joints/motors for `B1-L`, `S-A`, or `B1`.

    When `foot_variant_id` is None or `'B0'` (with default options), returns `xml_str` byte-for-byte unchanged.
    """
    fid, spec = resolve_foot_variant(foot_variant_id)
    if fid == "B0" and include_explicit_inertial and ankle_pivot_override_m is None:
        return xml_str

    root = ET.fromstring(xml_str)
    compiler = root.find("compiler")
    if compiler is None or compiler.get("angle") != "degree":
        raise ValueError("Expected degree-based MJCF XML")

    model_attr = root.get("model", "gait-v01")
    if "-B0-" in model_attr and fid != "B0":
        root.set("model", model_attr.replace("-B0-", f"-{fid}-"))

    actuator_el = root.find("actuator")
    if actuator_el is None:
        raise ValueError("Missing <actuator> section in MJCF XML")

    pivot = B0_ANKLE_PIVOT_LOCAL_M if ankle_pivot_override_m is None else ankle_pivot_override_m
    pivot_str = f"{pivot[0]:.6g} {pivot[1]:.6g} {pivot[2]:.6g}"
    m_str = f"{B0_SINGLE_FOOT_MASS_KG:.16g}"
    i_val = f"{B0_SINGLE_FOOT_INERTIA_KGM2:.16g}"
    i_str = f"{i_val} {i_val} {i_val}"

    for side in ("right", "left"):
        foot_body = root.find(f".//body[@name='{side}_foot']")
        if foot_body is None:
            raise ValueError(f"Missing body '{side}_foot' in MJCF XML")

        # 1. Explicit <inertial> matching B0 spherical foot (prevents inertiafromgeom='auto' mass/CoM drift)
        existing_inertial = foot_body.find("inertial")
        if existing_inertial is not None:
            foot_body.remove(existing_inertial)
        if include_explicit_inertial:
            inertial_el = ET.Element(
                "inertial",
                {
                    "pos": "0 0 0.1",
                    "mass": m_str,
                    "diaginertia": i_str,
                },
            )
            foot_body.insert(0, inertial_el)

        # 2. Optional Pitch/Roll ankle hinge joints (inserted before geoms/sites on {side}_foot)
        for old_j in list(foot_body.findall("joint")):
            foot_body.remove(old_j)

        if spec["ankle_mode"] == "pitch_roll_ideal_torque":
            drv = spec["ankle_drive"]
            ax_pitch = drv["pitch_axis_right"] if side == "right" else drv["pitch_axis_left"]
            ax_roll = drv["roll_axis_right"] if side == "right" else drv["roll_axis_left"]

            j_pitch = ET.Element(
                "joint",
                {
                    "name": f"{side}_ankle_y",
                    "type": "hinge",
                    "pos": pivot_str,
                    "axis": f"{ax_pitch[0]:g} {ax_pitch[1]:g} {ax_pitch[2]:g}",
                    "range": f"{drv['pitch_range_deg'][0]:g} {drv['pitch_range_deg'][1]:g}",
                    "stiffness": f"{drv['pitch_stiffness_nm_per_rad']:g}",
                    "damping": f"{drv['pitch_damping_nms_per_rad']:g}",
                    "armature": f"{drv['pitch_armature_kgm2']:g}",
                },
            )
            j_roll = ET.Element(
                "joint",
                {
                    "name": f"{side}_ankle_x",
                    "type": "hinge",
                    "pos": pivot_str,
                    "axis": f"{ax_roll[0]:g} {ax_roll[1]:g} {ax_roll[2]:g}",
                    "range": f"{drv['roll_range_deg'][0]:g} {drv['roll_range_deg'][1]:g}",
                    "stiffness": f"{drv['roll_stiffness_nm_per_rad']:g}",
                    "damping": f"{drv['roll_damping_nms_per_rad']:g}",
                    "armature": f"{drv['roll_armature_kgm2']:g}",
                },
            )
            insert_idx = 1 if include_explicit_inertial else 0
            foot_body.insert(insert_idx, j_pitch)
            foot_body.insert(insert_idx + 1, j_roll)

        # 3. Sole collision geom (`{side}_foot`)
        foot_geom = foot_body.find(f"geom[@name='{side}_foot']")
        if foot_geom is None:
            raise ValueError(f"Missing geom '{side}_foot' in body '{side}_foot'")

        if spec["sole_shape"] == "flat_box":
            hx, hy, hz = FLAT_SOLE_BOX_HALF_SIZE_M
            px, py, pz = FLAT_SOLE_BOX_POS_LOCAL_M
            foot_geom.set("type", "box")
            foot_geom.set("size", f"{hx:.6g} {hy:.6g} {hz:.6g}")
            foot_geom.set("pos", f"{px:.6g} {py:.6g} {pz:.6g}")
        elif spec["sole_shape"] == "sphere":
            foot_geom.set("type", "sphere")
            foot_geom.set("size", f"{B0_SPHERE_RADIUS_M:.6g}")
            foot_geom.set("pos", "0 0 0.1")

        # Keep anterior reference site on anterior tip while keeping `{side}_foot_center` strictly at (0, 0, 0.1)
        ant_site = foot_body.find(f"site[@name='{side}_foot_anterior']")
        if ant_site is not None and spec["sole_shape"] == "flat_box":
            ant_site.set("pos", f"{FLAT_SOLE_FOREFOOT_OVERHANG_M:.6g} 0 {FLAT_SOLE_BOX_POS_LOCAL_M[2]:.6g}")

    # 4. Append 4 ankle ideal-torque motors in canonical order: right_ankle_y, right_ankle_x, left_ankle_y, left_ankle_x
    if spec["ankle_mode"] == "pitch_roll_ideal_torque":
        drv = spec["ankle_drive"]
        for side in ("right", "left"):
            for suffix, gear_key in (("ankle_y", "pitch_motor_gear"), ("ankle_x", "roll_motor_gear")):
                jname = f"{side}_{suffix}"
                if actuator_el.find(f"motor[@name='{jname}']") is None:
                    ET.SubElement(
                        actuator_el,
                        "motor",
                        {
                            "name": jname,
                            "joint": jname,
                            "gear": f"{drv[gear_key]:g}",
                        },
                    )

    return ET.tostring(root, encoding="unicode") + "\n"


def compute_min_sole_floor_signed_distance_m(model: Any, data: Any) -> tuple[float, dict[str, float]]:
    """Compute exact mj_geomDistance(floor, sole_geom) for left and right feet at current qpos."""
    import mujoco as mj
    import numpy as np

    floor_gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "floor")
    l_fbid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "left_foot")
    r_fbid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_foot")
    fromto = np.zeros(6, dtype=np.float64)

    dists = {"left_foot": math.inf, "right_foot": math.inf}
    for gid in range(model.ngeom):
        gname = model.geom(gid).name or ""
        if gname.endswith("_vis"):
            continue
        bid = int(model.geom_bodyid[gid])
        if bid == l_fbid:
            d = float(mj.mj_geomDistance(model, data, floor_gid, gid, 2.0, fromto))
            dists["left_foot"] = min(dists["left_foot"], d)
        elif bid == r_fbid:
            d = float(mj.mj_geomDistance(model, data, floor_gid, gid, 2.0, fromto))
            dists["right_foot"] = min(dists["right_foot"], d)
    return min(dists["left_foot"], dists["right_foot"]), dists


def align_grounded_root_z(
    model: Any,
    data: Any,
    *,
    target_min_clearance_m: float = GROUNDED_SOLE_TARGET_CLEARANCE_M,
) -> float:
    """Translate root_z (data.qpos[2]) vertically so min(dist(floor, left_foot), dist(floor, right_foot)) == target_min_clearance_m."""
    import mujoco as mj

    mj.mj_forward(model, data)
    min_d, _ = compute_min_sole_floor_signed_distance_m(model, data)
    # Since floor is horizontal plane z = 0 with unit upward normal +Z, shifting root_z by delta shifts signed distance by +delta
    delta_z = float(target_min_clearance_m) - float(min_d)
    data.qpos[2] = float(data.qpos[2]) + delta_z
    mj.mj_forward(model, data)
    return float(data.qpos[2])


def check_foot_variant_xml(
    xml_str: str,
    *,
    condition_id: str = "M1",
    foot_variant_id: str = "B0",
    body_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Contact-independent mj_geomDistance and 15-step grounded GRF check across aerial, upright-0deg, and reset-(-2.5deg) poses."""
    import mujoco as mj

    fid, _ = resolve_foot_variant(foot_variant_id)
    advisories = hip_width_advisory_warnings(body_spec)
    model = mj.MjModel.from_xml_string(xml_str)
    data = mj.MjData(model)

    def _run_pose(pose_name: str, grounded: bool, knee_deg: float | None) -> dict[str, Any]:
        mj.mj_resetData(model, data)
        if knee_deg is not None:
            for jn in ("right_knee", "left_knee"):
                jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, jn)
                data.qpos[int(model.jnt_qposadr[jid])] = math.radians(float(knee_deg))
        if grounded:
            data.qpos[2] = UPRIGHT_TOUCHDOWN_ROOT_Z_M
            if fid != "B0":
                align_grounded_root_z(model, data, target_min_clearance_m=GROUNDED_SOLE_TARGET_CLEARANCE_M)
            else:
                mj.mj_forward(model, data)
        else:
            mj.mj_forward(model, data)

        _assert_finite_and_no_warnings(model, data, condition_id=condition_id, pose_name=pose_name, step_idx=0)
        scan = scan_pose_geometry(
            model,
            data,
            pose_name=pose_name,
            condition_id=condition_id,
            geom_tol_m=GEOM_PENETRATION_TOL_M,
            floor_tol_m=FLOOR_PENETRATION_TOL_M,
            expect_floor_contact=grounded,
        )
        for key in ("body_violations", "active_contact_violations", "floor_violations"):
            if scan[key]:
                v = min(scan[key], key=lambda item: item["dist_m"])
                raise ValueError(
                    f"Initial penetration/clearance failure ({condition_id} / {fid} @ {pose_name}): "
                    f"{v['pair']} {v['dist_m']:.6f} m"
                )
        if (not grounded) and min(scan["foot_floor_dist_m"].values()) < AERIAL_FLOOR_MIN_CLEARANCE_M:
            raise ValueError(f"Aerial clearance too small on {fid}: {scan['foot_floor_dist_m']}")

        fl0 = _measure_bilateral_floor_contact(model, data)
        if fl0["non_foot_floor_contacts"]:
            raise ValueError(f"Unexpected non-foot floor contact at step 0: {fl0['non_foot_floor_contacts']}")
        seen = dict(fl0["has_contact"])
        max_f = dict(fl0["force_n"])

        for step_i in range(1, INITIAL_CHECK_STEPS + 1):
            mj.mj_step(model, data)
            _assert_finite_and_no_warnings(
                model, data, condition_id=condition_id, pose_name=pose_name, step_idx=step_i
            )
            fl = _measure_bilateral_floor_contact(model, data)
            if fl["non_foot_floor_contacts"]:
                raise ValueError(f"Unexpected non-foot floor contact at step {step_i}: {fl['non_foot_floor_contacts']}")
            for fn in ("left_foot", "right_foot"):
                seen[fn] = seen[fn] or fl["has_contact"][fn]
                max_f[fn] = max(max_f[fn], fl["force_n"][fn])

        if grounded:
            if not (seen["left_foot"] and seen["right_foot"]):
                raise ValueError(f"Missing bilateral floor contact on {fid} @ {pose_name}: {seen}")
            if not (max_f["left_foot"] > 0.0 and max_f["right_foot"] > 0.0):
                raise ValueError(f"Missing positive bilateral GRF on {fid} @ {pose_name}: {max_f}")
        else:
            if seen["left_foot"] or seen["right_foot"]:
                raise ValueError(f"Unexpected floor contact in aerial pose on {fid}: {seen}")

        return {
            "pose": pose_name,
            "foot_variant_id": fid,
            "condition_id": condition_id,
            "root_z_m": float(scan["root_z_m"]),
            "knee_deg": 0.0 if knee_deg is None else float(knee_deg),
            "foot_floor_dist_m": scan["foot_floor_dist_m"],
            "min_checked_pair": scan["min_checked_pair"],
            "min_checked_dist_m": float(scan["min_checked_dist_m"]),
            "min_non_foot_floor_dist_m": float(scan["min_non_foot_floor_dist_m"]),
            "floor_contact_confirmed": bool(seen["left_foot"] and seen["right_foot"]),
            "max_foot_floor_force_n": max_f,
        }

    return {
        "condition_id": condition_id,
        "foot_variant_id": fid,
        "xml_sha256": hashlib.sha256(xml_str.encode("utf-8")).hexdigest(),
        "advisory_warnings": advisories,
        "poses": {
            "aerial_qpos0": _run_pose("aerial_qpos0", grounded=False, knee_deg=None),
            "grounded_touchdown_0deg": _run_pose("grounded_touchdown_0deg", grounded=True, knee_deg=0.0),
            "p1_grounded_reset": _run_pose("p1_grounded_reset", grounded=True, knee_deg=P1_RESET_KNEE_DEG),
        },
    }
