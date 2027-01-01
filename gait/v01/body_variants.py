"""Bilateral variants of generated P0 MJCF with contact-independent geometric clearance checks.

Run with --help for CLI examples. Keep top-level imports restricted to the Python
standard library so `--xml-only` runs without MuJoCo or NumPy installed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import warnings
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

MODELS = Path(__file__).resolve().parent / "models"
FIELDS = {"range_deg", "stiffness", "damping", "gear"}

# Shared P1 grounded initialization constants (referenced by gait_env.py and check())
UPRIGHT_TOUCHDOWN_ROOT_Z_M: float = 1.293
P1_RESET_KNEE_DEG: float = -2.5
INITIAL_CHECK_STEPS: int = 15  # 15 * 0.001 s = 0.015 s (1 control period)

# Explicit geometric tolerances [m]
GEOM_PENETRATION_TOL_M: float = -1.0e-6          # -0.001 mm numerical guard for non-excluded body geoms
FLOOR_PENETRATION_TOL_M: float = -1.0e-4         # -0.100 mm tolerance for spherical feet at z_root = 1.293 m
NON_FOOT_FLOOR_MIN_CLEARANCE_M: float = 0.020    # +20.0 mm minimum floor clearance for non-foot geoms
AERIAL_FLOOR_MIN_CLEARANCE_M: float = 0.050      # +50.0 mm minimum floor clearance for all geoms at qpos0
DISTMAX_QUERY_M: float = 0.50                    # 500 mm exact signed-distance horizon for mj_geomDistance

# Advisory guideline for hip_width_m given fixed B0 pelvis capsule ('butt') and glute mount positions
HIP_WIDTH_ADVISORY_MIN_M: float = 0.17
HIP_WIDTH_ADVISORY_MAX_M: float = 0.32

# Canonical 4-variant factorial presets
PRESET_SPECS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "wide": {"hip_width_m": 0.22},
    "rom": {"hip_x": {"range_deg": [-25.0, 10.0]}},
    "both": {"hip_width_m": 0.22, "hip_x": {"range_deg": [-25.0, 10.0]}},
}

# Explicit named design-overlap exclusions (NO wildcard parent-child or same-body skipping).
# Every structurally overlapping collision-geom pair in B0 + P0.1 Option C is listed by exact
# geom names alongside its anatomical/mechanical reason.
_DESIGN_OVERLAP_ENTRIES: tuple[tuple[str, str, str], ...] = (
    # 1. Rigid multi-geom composites co-mounted on the same B0 body
    ("torso1", "uwaist", "B0 rigid torso composite: thorax and upper-waist capsules co-mounted on 'torso'"),
    ("right_larm", "right_hand", "B0 rigid right forearm-hand composite co-mounted on 'right_lower_arm'"),
    ("left_larm", "left_hand", "B0 rigid left forearm-hand composite co-mounted on 'left_lower_arm'"),
    # 2. B0 articulated spherical joint-center capsule overlaps
    ("butt", "right_thigh1", "B0 right hip ball-joint capsule overlap around right hip joint center"),
    ("butt", "left_thigh1", "B0 left hip ball-joint capsule overlap around left hip joint center"),
    ("right_thigh1", "right_shin1", "B0 right knee hinge capsule overlap around right knee joint center"),
    ("left_thigh1", "left_shin1", "B0 left knee hinge capsule overlap around left knee joint center"),
    ("right_shin1", "right_foot", "B0 right ankle fixed sphere-capsule attachment overlap"),
    ("left_shin1", "left_foot", "B0 left ankle fixed sphere-capsule attachment overlap"),
    ("right_uarm1", "right_larm", "B0 right elbow hinge capsule overlap around right elbow joint center"),
    ("left_uarm1", "left_larm", "B0 left elbow hinge capsule overlap around left elbow joint center"),
    # 3. P0 / P0.1 Option C soft-tissue load mounts anchored onto host trunk/pelvis capsules
    ("torso1", "left_chest_geom", "P0 left anterior chest load sphere mounted on host thorax capsule 'torso1'"),
    ("torso1", "right_chest_geom", "P0 right anterior chest load sphere mounted on host thorax capsule 'torso1'"),
    ("butt", "left_glute_geom", "P0.1 Option C left glute ellipsoid mounted on host pelvis capsule 'butt'"),
    ("butt", "right_glute_geom", "P0.1 Option C right glute ellipsoid mounted on host pelvis capsule 'butt'"),
)

DESIGN_OVERLAP_EXCLUSIONS: dict[frozenset[str], str] = {
    frozenset((a, b)): reason for a, b, reason in _DESIGN_OVERLAP_ENTRIES
}

TRACKED_NAMED_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("glute_thigh_left", "left_glute_geom", "left_thigh1"),
    ("glute_thigh_right", "right_glute_geom", "right_thigh1"),
    ("chest_uarm_left", "left_chest_geom", "left_uarm1"),
    ("chest_uarm_right", "right_chest_geom", "right_uarm1"),
    ("chest_larm_left", "left_chest_geom", "left_larm"),
    ("chest_larm_right", "right_chest_geom", "right_larm"),
    ("glute_lr", "left_glute_geom", "right_glute_geom"),
    ("chest_lr", "left_chest_geom", "right_chest_geom"),
    ("thigh_lr", "left_thigh1", "right_thigh1"),
    ("shin_lr", "left_shin1", "right_shin1"),
    ("foot_lr", "left_foot", "right_foot"),
)


def number(x: Any) -> float:
    if type(x) not in (float, int) or not math.isfinite(x):
        raise ValueError(f"Expected finite number, got {x!r}")
    return float(x)


def normalize_body_spec(spec: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and canonicalize a body variant specification dict ({} for baseline B0)."""
    if spec is None:
        return {}
    if not isinstance(spec, dict) or set(spec) - {"hip_width_m", "hip_x", "hip_y", "hip_z"}:
        raise ValueError("Unknown body field or invalid object")
    if not spec:
        return {}

    out: dict[str, Any] = {}
    if "hip_width_m" in spec:
        width = number(spec["hip_width_m"])
        if width <= 0:
            raise ValueError("Width must be positive")
        out["hip_width_m"] = width

    for axis in ("hip_x", "hip_y", "hip_z"):
        if axis not in spec:
            continue
        fields = spec[axis]
        if not isinstance(fields, dict) or not fields or set(fields) - FIELDS:
            raise ValueError(f"Invalid fields for {axis}")
        axis_out: dict[str, Any] = {}
        for key in sorted(fields):
            value = fields[key]
            if key == "range_deg":
                if not isinstance(value, (list, tuple)) or len(value) != 2:
                    raise ValueError("Expected [min, max]")
                lo, hi = map(number, value)
                if not lo <= 0 <= hi or lo == hi:
                    raise ValueError("Range must be ordered and include neutral")
                axis_out["range_deg"] = [lo, hi]
            else:
                v = number(value)
                if v < 0 or (key == "gear" and v == 0):
                    raise ValueError(f"Invalid {key}")
                axis_out[key] = v
        out[axis] = axis_out
    return out


def canonical_body_spec_json(spec: dict[str, Any] | None) -> str:
    """Deterministic compact JSON string for normalized body_spec."""
    return json.dumps(normalize_body_spec(spec), sort_keys=True, separators=(",", ":"))


def hip_width_advisory_warnings(spec: dict[str, Any] | None) -> list[str]:
    """Return non-fatal advisory messages when hip_width_m falls outside [0.17, 0.32] m."""
    norm = normalize_body_spec(spec)
    if "hip_width_m" not in norm:
        return []
    w = float(norm["hip_width_m"])
    if w < HIP_WIDTH_ADVISORY_MIN_M or w > HIP_WIDTH_ADVISORY_MAX_M:
        return [
            f"Advisory: hip_width_m={w:.4f} m is outside recommended [{HIP_WIDTH_ADVISORY_MIN_M:.2f}, "
            f"{HIP_WIDTH_ADVISORY_MAX_M:.2f}] m for fixed B0 pelvis/glute geometry."
        ]
    return []


def resolve_body_variant(
    spec: dict[str, Any] | None = None,
    body_variant_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve canonical (body_variant_id, normalized_body_spec) from optional ID and/or spec."""
    clean_id: str | None = None
    if body_variant_id is not None:
        if not isinstance(body_variant_id, str) or not body_variant_id.strip():
            raise ValueError(f"Invalid body_variant_id: {body_variant_id!r}")
        clean_id = body_variant_id.strip()

    if spec is None:
        if clean_id is None:
            return "baseline", {}
        if clean_id in PRESET_SPECS:
            return clean_id, normalize_body_spec(PRESET_SPECS[clean_id])
        raise ValueError(
            f"Unknown body_variant_id {clean_id!r} without explicit body_spec; "
            f"known presets: {sorted(PRESET_SPECS)}"
        )

    norm = normalize_body_spec(spec)
    if clean_id is not None:
        if clean_id in PRESET_SPECS and norm != normalize_body_spec(PRESET_SPECS[clean_id]):
            raise ValueError(
                f"Preset body_variant_id {clean_id!r} conflicts with explicit body_spec {norm}"
            )
        return clean_id, norm

    for preset_name, preset_spec in PRESET_SPECS.items():
        if norm == normalize_body_spec(preset_spec):
            return preset_name, norm

    digest = hashlib.sha256(canonical_body_spec_json(norm).encode("utf-8")).hexdigest()[:8]
    return f"custom_{digest}", norm


def variant(source: str, spec: dict[str, Any]) -> str:
    """Apply only explicit changes to both hips. Width is full joint spacing."""
    if not isinstance(spec, dict) or set(spec) - {"hip_width_m", "hip_x", "hip_y", "hip_z"}:
        raise ValueError("Unknown body field or invalid object")
    if not spec:
        return source
    root = ET.fromstring(source)
    if root.find("compiler").get("angle") != "degree":
        raise ValueError("Expected degree-based P0 XML")
    for side, sign in (("right", -1), ("left", 1)):
        thigh = root.find(f".//body[@name='pelvis']/body[@name='{side}_thigh']")
        if thigh is None:
            raise ValueError("Missing P0 thigh")
        if "hip_width_m" in spec:
            width = number(spec["hip_width_m"])
            if width <= 0:
                raise ValueError("Width must be positive")
            x, _, z = thigh.attrib["pos"].split()
            thigh.set("pos", f"{x} {sign * width / 2} {z}")
        for axis in sorted(set(spec) - {"hip_width_m"}):
            fields = spec[axis]
            if not isinstance(fields, dict) or not fields or set(fields) - FIELDS:
                raise ValueError(f"Invalid fields for {axis}")
            name = f"{side}_{axis}"
            joint = thigh.find(f"joint[@name='{name}']")
            motor = root.find(f"actuator/motor[@joint='{name}']")
            if joint is None or motor is None:
                raise ValueError(f"Missing P0 joint or motor: {name}")
            for key, value in fields.items():
                if key == "range_deg":
                    if not isinstance(value, list) or len(value) != 2:
                        raise ValueError("Expected [min, max]")
                    lo, hi = map(number, value)
                    if not lo <= 0 <= hi or lo == hi:
                        raise ValueError("Range must be ordered and include neutral")
                    joint.set("range", f"{lo} {hi}")
                else:
                    v = number(value)
                    if v < 0 or (key == "gear" and v == 0):
                        raise ValueError(f"Invalid {key}")
                    (motor if key == "gear" else joint).set(key, str(v))
    return ET.tostring(root, encoding="unicode") + "\n"


def _is_visual_only_geom(name: str) -> bool:
    """Option C Layer 2 visual-only reference spheres carry suffix '_vis'."""
    return name.endswith("_vis")


def scan_pose_geometry(
    model: Any,
    data: Any,
    *,
    pose_name: str = "unspecified",
    condition_id: str = "unknown",
    geom_tol_m: float = GEOM_PENETRATION_TOL_M,
    floor_tol_m: float = FLOOR_PENETRATION_TOL_M,
    expect_floor_contact: bool = False,
) -> dict[str, Any]:
    """Evaluate contact-independent signed geom distances via mj_geomDistance at current data state."""
    import mujoco as mj
    import numpy as np

    fromto = np.zeros(6, dtype=np.float64)
    geom_names = [model.geom(g).name for g in range(model.ngeom)]
    name_to_gid = {n: g for g, n in enumerate(geom_names) if n}

    excluded_present: list[dict[str, Any]] = []
    body_violations: list[dict[str, Any]] = []
    floor_violations: list[dict[str, Any]] = []

    min_checked_dist_m = math.inf
    min_checked_pair: list[str] | None = None

    foot_floor_dist_m: dict[str, float] = {}
    min_non_foot_floor_dist_m = math.inf
    min_non_foot_floor_geom: str | None = None

    for g1 in range(model.ngeom):
        n1 = geom_names[g1]
        if _is_visual_only_geom(n1):
            continue
        for g2 in range(g1 + 1, model.ngeom):
            n2 = geom_names[g2]
            if _is_visual_only_geom(n2):
                continue

            if n1 == "floor" or n2 == "floor":
                other = n2 if n1 == "floor" else n1
                other_gid = g2 if n1 == "floor" else g1
                floor_gid = g1 if n1 == "floor" else g2
                d_fl = float(mj.mj_geomDistance(model, data, floor_gid, other_gid, DISTMAX_QUERY_M, fromto))
                if other in ("left_foot", "right_foot"):
                    foot_floor_dist_m[other] = d_fl
                    if expect_floor_contact:
                        if d_fl < floor_tol_m:
                            floor_violations.append(
                                {
                                    "condition_id": condition_id,
                                    "pose": pose_name,
                                    "pair": ["floor", other],
                                    "dist_m": d_fl,
                                    "reason": f"foot-floor penetration < {floor_tol_m} m",
                                }
                            )
                    else:
                        if d_fl < AERIAL_FLOOR_MIN_CLEARANCE_M:
                            floor_violations.append(
                                {
                                    "condition_id": condition_id,
                                    "pose": pose_name,
                                    "pair": ["floor", other],
                                    "dist_m": d_fl,
                                    "reason": f"aerial foot-floor clearance < {AERIAL_FLOOR_MIN_CLEARANCE_M} m",
                                }
                            )
                else:
                    if d_fl < min_non_foot_floor_dist_m:
                        min_non_foot_floor_dist_m = d_fl
                        min_non_foot_floor_geom = other
                    min_req = NON_FOOT_FLOOR_MIN_CLEARANCE_M if expect_floor_contact else AERIAL_FLOOR_MIN_CLEARANCE_M
                    if d_fl < min_req:
                        floor_violations.append(
                            {
                                "condition_id": condition_id,
                                "pose": pose_name,
                                "pair": ["floor", other],
                                "dist_m": d_fl,
                                "reason": f"non-foot floor clearance < {min_req} m",
                            }
                        )
                continue

            pair_key = frozenset((n1, n2))
            if pair_key in DESIGN_OVERLAP_EXCLUSIONS:
                d_ex = float(mj.mj_geomDistance(model, data, g1, g2, DISTMAX_QUERY_M, fromto))
                excluded_present.append(
                    {
                        "pair": [n1, n2],
                        "dist_m": d_ex,
                        "reason": DESIGN_OVERLAP_EXCLUSIONS[pair_key],
                    }
                )
                continue

            d = float(mj.mj_geomDistance(model, data, g1, g2, DISTMAX_QUERY_M, fromto))
            if d < min_checked_dist_m:
                min_checked_dist_m = d
                min_checked_pair = [n1, n2]
            if d < geom_tol_m:
                body_violations.append(
                    {
                        "condition_id": condition_id,
                        "pose": pose_name,
                        "pair": [n1, n2],
                        "dist_m": d,
                    }
                )

    # Also cross-check active MuJoCo contacts (for any custom contact pairs)
    active_nonfloor_penetrations: list[dict[str, Any]] = []
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        names = [model.geom(int(i)).name for i in c.geom]
        if float(c.dist) < geom_tol_m and "floor" not in names:
            active_nonfloor_penetrations.append(
                {
                    "condition_id": condition_id,
                    "pose": pose_name,
                    "pair": names,
                    "dist_m": float(c.dist),
                }
            )

    tracked_pairs_m: dict[str, dict[str, Any]] = {}
    for label, ga, gb in TRACKED_NAMED_PAIRS:
        if ga in name_to_gid and gb in name_to_gid:
            d_named = float(
                mj.mj_geomDistance(model, data, name_to_gid[ga], name_to_gid[gb], DISTMAX_QUERY_M, fromto)
            )
            tracked_pairs_m[label] = {"pair": [ga, gb], "dist_m": d_named}

    return {
        "condition_id": condition_id,
        "pose": pose_name,
        "root_z_m": float(data.qpos[2]),
        "min_checked_pair": min_checked_pair,
        "min_checked_dist_m": float(min_checked_dist_m),
        "tracked_pairs_m": tracked_pairs_m,
        "foot_floor_dist_m": foot_floor_dist_m,
        "min_non_foot_floor_geom": min_non_foot_floor_geom,
        "min_non_foot_floor_dist_m": float(min_non_foot_floor_dist_m),
        "excluded_design_overlaps": excluded_present,
        "body_violations": body_violations,
        "active_contact_violations": active_nonfloor_penetrations,
        "floor_violations": floor_violations,
    }


def is_pose_penetration_free(
    model: Any,
    data: Any,
    *,
    pose_name: str = "direct_init",
    condition_id: str = "unknown",
    expect_floor_contact: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Return (True, scan) iff current data state has zero unintended geometric or floor penetrations."""
    scan = scan_pose_geometry(
        model,
        data,
        pose_name=pose_name,
        condition_id=condition_id,
        expect_floor_contact=expect_floor_contact,
    )
    ok = (
        not scan["body_violations"]
        and not scan["active_contact_violations"]
        and not scan["floor_violations"]
    )
    return ok, scan


def _assert_finite_and_no_warnings(model: Any, data: Any, *, condition_id: str, pose_name: str, step_idx: int) -> None:
    if (
        not all(map(math.isfinite, data.qpos))
        or not all(map(math.isfinite, data.qvel))
        or not all(map(math.isfinite, data.qacc))
    ):
        raise ValueError(
            f"Non-finite state/acceleration at condition={condition_id} pose={pose_name} step={step_idx}"
        )
    if any(int(w) > 0 for w in data.warning.number):
        counts = [int(w) for w in data.warning.number]
        raise ValueError(
            f"MuJoCo warning triggered at condition={condition_id} pose={pose_name} step={step_idx}: {counts}"
        )


def _measure_bilateral_floor_contact(model: Any, data: Any) -> dict[str, Any]:
    """Inspect active floor contacts and normal/3D contact forces on left_foot and right_foot."""
    import mujoco as mj
    import numpy as np

    wrench = np.zeros(6, dtype=np.float64)
    has_contact = {"left_foot": False, "right_foot": False}
    force_n = {"left_foot": 0.0, "right_foot": 0.0}
    non_foot_floor_contacts: list[str] = []

    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        n0 = model.geom(int(c.geom[0])).name
        n1 = model.geom(int(c.geom[1])).name
        if n0 != "floor" and n1 != "floor":
            continue
        other = n1 if n0 == "floor" else n0
        if other in has_contact:
            has_contact[other] = True
            mj.mj_contactForce(model, data, ci, wrench)
            force_n[other] += float(np.linalg.norm(wrench[:3]))
        else:
            non_foot_floor_contacts.append(other)

    return {
        "has_contact": has_contact,
        "force_n": force_n,
        "non_foot_floor_contacts": non_foot_floor_contacts,
    }


def _check_single_initial_pose(
    model: Any,
    data: Any,
    *,
    condition_id: str,
    pose_name: str,
    root_z_m: float | None,
    knee_deg: float | None,
    expect_floor_contact: bool,
    n_steps: int = INITIAL_CHECK_STEPS,
) -> dict[str, Any]:
    import mujoco as mj

    mj.mj_resetData(model, data)
    if root_z_m is not None:
        data.qpos[2] = float(root_z_m)
    if knee_deg is not None:
        for jn in ("right_knee", "left_knee"):
            jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, jn)
            if jid < 0:
                raise ValueError(f"Missing B0 knee joint {jn!r}")
            data.qpos[int(model.jnt_qposadr[jid])] = math.radians(float(knee_deg))

    mj.mj_forward(model, data)
    _assert_finite_and_no_warnings(model, data, condition_id=condition_id, pose_name=pose_name, step_idx=0)

    if expect_floor_contact:
        if abs(UPRIGHT_TOUCHDOWN_ROOT_Z_M - 1.293) > 1.0e-12:
            raise ValueError(
                f"Expected UPRIGHT_TOUCHDOWN_ROOT_Z_M == 1.293 m, got {UPRIGHT_TOUCHDOWN_ROOT_Z_M}"
            )
        if abs(float(data.qpos[2]) - UPRIGHT_TOUCHDOWN_ROOT_Z_M) > 1.0e-12:
            raise ValueError(
                f"Grounded check root_z mismatch: expected {UPRIGHT_TOUCHDOWN_ROOT_Z_M}, got {data.qpos[2]}"
            )

    # 1. Contact-independent body-geom penetration check FIRST (reports exact negative distance & pair)
    scan = scan_pose_geometry(
        model,
        data,
        pose_name=pose_name,
        condition_id=condition_id,
        expect_floor_contact=expect_floor_contact,
    )
    if scan["body_violations"]:
        v = min(scan["body_violations"], key=lambda item: item["dist_m"])
        raise ValueError(
            f"Initial penetration ({condition_id} @ {pose_name}): {v['pair']} {v['dist_m']:.6f} m "
            f"(contact-independent mj_geomDistance, tol={GEOM_PENETRATION_TOL_M} m)"
        )
    if scan["active_contact_violations"]:
        v = min(scan["active_contact_violations"], key=lambda item: item["dist_m"])
        raise ValueError(
            f"Initial penetration ({condition_id} @ {pose_name}): {v['pair']} {v['dist_m']:.6f} m"
        )
    if scan["floor_violations"]:
        v = min(scan["floor_violations"], key=lambda item: item["dist_m"])
        raise ValueError(
            f"Floor clearance violation ({condition_id} @ {pose_name}): {v['pair']} {v['dist_m']:.6f} m ({v['reason']})"
        )

    # 2. Step unactuated dynamics and verify stability + actual floor contact when grounded
    fl0 = _measure_bilateral_floor_contact(model, data)
    if fl0["non_foot_floor_contacts"]:
        raise ValueError(
            f"Unexpected non-foot floor contact ({condition_id} @ {pose_name} step 0): "
            f"{fl0['non_foot_floor_contacts']}"
        )
    seen_contact = dict(fl0["has_contact"])
    max_foot_force_n = dict(fl0["force_n"])

    for step_i in range(1, n_steps + 1):
        mj.mj_step(model, data)
        _assert_finite_and_no_warnings(
            model, data, condition_id=condition_id, pose_name=pose_name, step_idx=step_i
        )
        fl = _measure_bilateral_floor_contact(model, data)
        if fl["non_foot_floor_contacts"]:
            raise ValueError(
                f"Unexpected non-foot floor contact ({condition_id} @ {pose_name} step {step_i}): "
                f"{fl['non_foot_floor_contacts']}"
            )
        for foot_name in ("left_foot", "right_foot"):
            seen_contact[foot_name] = seen_contact[foot_name] or fl["has_contact"][foot_name]
            max_foot_force_n[foot_name] = max(max_foot_force_n[foot_name], fl["force_n"][foot_name])

    if expect_floor_contact:
        if not (seen_contact["left_foot"] and seen_contact["right_foot"]):
            raise ValueError(
                f"Expected bilateral floor contact at z_root={UPRIGHT_TOUCHDOWN_ROOT_Z_M} m "
                f"({condition_id} @ {pose_name}), observed={seen_contact}"
            )
        if not (max_foot_force_n["left_foot"] > 0.0 and max_foot_force_n["right_foot"] > 0.0):
            raise ValueError(
                f"Expected positive bilateral floor reaction force at z_root={UPRIGHT_TOUCHDOWN_ROOT_Z_M} m "
                f"({condition_id} @ {pose_name}), max_force_n={max_foot_force_n}"
            )
    else:
        if seen_contact["left_foot"] or seen_contact["right_foot"]:
            raise ValueError(
                f"Unexpected floor contact during aerial check ({condition_id} @ {pose_name}): {seen_contact}"
            )

    return {
        "pose": pose_name,
        "condition_id": condition_id,
        "root_z_m": scan["root_z_m"],
        "knee_deg": 0.0 if knee_deg is None else float(knee_deg),
        "min_checked_pair": scan["min_checked_pair"],
        "min_checked_dist_m": scan["min_checked_dist_m"],
        "tracked_pairs_m": scan["tracked_pairs_m"],
        "foot_floor_dist_m": scan["foot_floor_dist_m"],
        "min_non_foot_floor_geom": scan["min_non_foot_floor_geom"],
        "min_non_foot_floor_dist_m": scan["min_non_foot_floor_dist_m"],
        "floor_contact_confirmed": bool(seen_contact["left_foot"] and seen_contact["right_foot"]),
        "max_foot_floor_force_n": max_foot_force_n,
        "steps_checked": int(n_steps),
    }


def check(
    xml: str,
    *,
    condition_id: str = "unknown",
    spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile XML and run contact-independent geometric & stability checks at aerial and P1 grounded poses."""
    import mujoco as mj

    advisories = hip_width_advisory_warnings(spec)
    for msg in advisories:
        warnings.warn(msg, UserWarning, stacklevel=2)

    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)

    # Pose 1: Existing aerial reference pose (qpos0, z_root = 1.40 m)
    aerial_report = _check_single_initial_pose(
        model,
        data,
        condition_id=condition_id,
        pose_name="aerial_qpos0",
        root_z_m=None,
        knee_deg=None,
        expect_floor_contact=False,
        n_steps=INITIAL_CHECK_STEPS,
    )

    # Pose 2a: P1 grounded reference touchdown pose (z_root = UPRIGHT_TOUCHDOWN_ROOT_Z_M = 1.293 m, neutral knees)
    grounded_touchdown_report = _check_single_initial_pose(
        model,
        data,
        condition_id=condition_id,
        pose_name="p1_grounded_touchdown",
        root_z_m=UPRIGHT_TOUCHDOWN_ROOT_Z_M,
        knee_deg=None,
        expect_floor_contact=True,
        n_steps=INITIAL_CHECK_STEPS,
    )

    # Pose 2b: P1 grounded episode-start base pose (z_root = UPRIGHT_TOUCHDOWN_ROOT_Z_M = 1.293 m, knees = -2.5 deg)
    grounded_reset_report = _check_single_initial_pose(
        model,
        data,
        condition_id=condition_id,
        pose_name="p1_grounded_reset",
        root_z_m=UPRIGHT_TOUCHDOWN_ROOT_Z_M,
        knee_deg=P1_RESET_KNEE_DEG,
        expect_floor_contact=True,
        n_steps=INITIAL_CHECK_STEPS,
    )

    # Record active excluded structural overlaps present in this condition
    mj.mj_resetData(model, data)
    mj.mj_forward(model, data)
    scan0 = scan_pose_geometry(model, data, pose_name="aerial_qpos0", condition_id=condition_id)

    return {
        "mujoco": mj.__version__,
        "condition_id": condition_id,
        "mass_kg": float(model.body_mass.sum()),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "reference_touchdown_root_z_m": UPRIGHT_TOUCHDOWN_ROOT_Z_M,
        "tolerances_m": {
            "geom_penetration_tol_m": GEOM_PENETRATION_TOL_M,
            "floor_penetration_tol_m": FLOOR_PENETRATION_TOL_M,
            "non_foot_floor_min_clearance_m": NON_FOOT_FLOOR_MIN_CLEARANCE_M,
            "aerial_floor_min_clearance_m": AERIAL_FLOOR_MIN_CLEARANCE_M,
        },
        "advisory_warnings": advisories,
        "excluded_design_overlaps": scan0["excluded_design_overlaps"],
        "poses": {
            "aerial_qpos0": aerial_report,
            "p1_grounded_touchdown": grounded_touchdown_report,
            "p1_grounded_reset": grounded_reset_report,
        },
    }


class DynamicOverlapTracker:
    """Track t > 0 dynamic geometric overlap separately from t = 0 initial clearance.

    Used to compare contact-disabled vs contact-enabled motion without conflating dynamic
    in-motion tissue/limb overlap with initial pose penetration.
    """

    CATEGORIES: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
        ("glute_thigh", (("left_glute_geom", "left_thigh1"), ("right_glute_geom", "right_thigh1"))),
        (
            "chest_arm",
            (
                ("left_chest_geom", "left_uarm1"),
                ("right_chest_geom", "right_uarm1"),
                ("left_chest_geom", "left_larm"),
                ("right_chest_geom", "right_larm"),
            ),
        ),
        ("load_lr", (("left_glute_geom", "right_glute_geom"), ("left_chest_geom", "right_chest_geom"))),
        (
            "lower_limb_lr",
            (
                ("left_thigh1", "right_thigh1"),
                ("left_shin1", "right_shin1"),
                ("left_foot", "right_foot"),
                ("left_foot", "right_shin1"),
                ("right_foot", "left_shin1"),
            ),
        ),
    )

    def __init__(self, model: Any) -> None:
        import numpy as np

        self.model = model
        self._fromto = np.zeros(6, dtype=np.float64)
        geom_names = [model.geom(g).name for g in range(model.ngeom)]
        self._name_to_gid = {n: g for g, n in enumerate(geom_names) if n}
        self._cat_gids: dict[str, list[tuple[int, int, str, str]]] = {}
        for cat, pairs in self.CATEGORIES:
            active: list[tuple[int, int, str, str]] = []
            for ga, gb in pairs:
                if ga in self._name_to_gid and gb in self._name_to_gid:
                    active.append((self._name_to_gid[ga], self._name_to_gid[gb], ga, gb))
            self._cat_gids[cat] = active

        self.initial_t0: dict[str, dict[str, Any]] = {}
        self.dynamic_min: dict[str, dict[str, Any]] = {
            cat: {"min_dist_m": math.inf, "min_time_s": math.nan, "pair": None, "overlap_occurred": False}
            for cat, _ in self.CATEGORIES
        }

    def record_initial(self, data: Any) -> None:
        import mujoco as mj

        for cat, entries in self._cat_gids.items():
            if not entries:
                self.initial_t0[cat] = {"dist_m": math.nan, "pair": None, "initial_penetration": False}
                continue
            best_d = math.inf
            best_pair: list[str] | None = None
            for g1, g2, n1, n2 in entries:
                d = float(mj.mj_geomDistance(self.model, data, g1, g2, DISTMAX_QUERY_M, self._fromto))
                if d < best_d:
                    best_d = d
                    best_pair = [n1, n2]
            self.initial_t0[cat] = {
                "dist_m": best_d,
                "pair": best_pair,
                "initial_penetration": bool(best_d < GEOM_PENETRATION_TOL_M),
            }

    def record_step(self, data: Any) -> None:
        import mujoco as mj

        t_now = float(data.time)
        for cat, entries in self._cat_gids.items():
            if not entries:
                continue
            rec = self.dynamic_min[cat]
            for g1, g2, n1, n2 in entries:
                d = float(mj.mj_geomDistance(self.model, data, g1, g2, DISTMAX_QUERY_M, self._fromto))
                if d < rec["min_dist_m"]:
                    rec["min_dist_m"] = d
                    rec["min_time_s"] = t_now
                    rec["pair"] = [n1, n2]
                    rec["overlap_occurred"] = bool(d < 0.0)

    def summarize(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cat, _ in self.CATEGORIES:
            dyn = copy.deepcopy(self.dynamic_min[cat])
            if not math.isfinite(dyn["min_dist_m"]):
                dyn["min_dist_m"] = math.nan
            out[cat] = {
                "initial_t0": copy.deepcopy(self.initial_t0.get(cat, {})),
                "dynamic_motion": dyn,
            }
        return out


def generate(models: Path, out: Path, spec: dict[str, Any], xml_only: bool = False) -> None:
    norm_spec = normalize_body_spec(spec)
    advisories = hip_width_advisory_warnings(norm_spec)
    if xml_only:
        for msg in advisories:
            warnings.warn(msg, UserWarning, stacklevel=2)

    outputs: dict[str, bytes] = {}
    report: dict[str, Any] = {
        "parameters": spec,
        "normalized_parameters": norm_spec,
        "advisory_warnings": advisories,
        "xml_only": xml_only,
        "models": {},
    }
    for i in range(6):
        cond_id = f"M{i}"
        name = f"{cond_id}.xml"
        src = (models / name).read_bytes()
        xml = variant(src.decode(), spec)
        outputs[name] = xml.encode()
        row = {} if xml_only else check(xml, condition_id=cond_id, spec=norm_spec)
        row["source_sha256"] = hashlib.sha256(src).hexdigest()
        row["output_sha256"] = hashlib.sha256(outputs[name]).hexdigest()
        report["models"][name] = row
    out.mkdir(parents=True, exist_ok=False)
    for name, raw_bytes in outputs.items():
        (out / name).write_bytes(raw_bytes)
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument(
        "--spec",
        type=json.loads,
        default={},
        help='JSON e.g. {"hip_width_m":0.22,"hip_x":{"range_deg":[-25,10]}}',
    )
    parser.add_argument("--xml-only", action="store_true", help="skip MuJoCo checks")
    args = parser.parse_args()
    generate(args.models, args.out, args.spec, args.xml_only)
