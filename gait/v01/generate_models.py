"""Model generation and base Humanoid-v5 inspection for gait-v01 (M0-M5)."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import platform
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import yaml

V01_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = V01_DIR / "config.yaml"

AXIS_VECTORS: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
}


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_base_humanoid_xml_path(cfg: dict[str, Any]) -> Path:
    env = gym.make(cfg["base_model"]["gym_env_id"])
    try:
        xml_path = Path(env.unwrapped.fullpath).resolve()
    finally:
        env.close()
    return xml_path


def read_and_verify_base_xml(cfg: dict[str, Any]) -> tuple[str, str]:
    xml_path = resolve_base_humanoid_xml_path(cfg)
    raw = xml_path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    expected = cfg["base_model"].get("expected_sha256")
    if expected and sha256 != expected:
        raise ValueError(
            f"Base humanoid.xml SHA-256 mismatch: expected {expected}, got {sha256}"
        )
    return raw.decode("utf-8"), sha256


def compute_upright_parent_gravity_local(base_xml_str: str) -> dict[str, np.ndarray]:
    """Return g_local = R_parent^T @ g_world at upright reference pose qpos0."""
    model = mujoco.MjModel.from_xml_string(base_xml_str)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    g_world = np.array(model.opt.gravity, dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    for bid in range(model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if bname:
            rot = data.xmat[bid].reshape(3, 3)
            out[bname] = rot.T @ g_world
    return out


def compute_axis_parameters(
    mass_kg: float,
    base_freq_hz: float,
    zeta: float,
    stiffness_scale: float,
    g_local_axis_mps2: float,
) -> dict[str, float]:
    """Compute (f_eff, omega, k, c, q_ref) per SPEC §1-§2.

    For M5 (stiffness_scale = 2.0): k is scaled by 2x while mass and damping
    ratio zeta are held constant, so omega_eff = sqrt(2) * omega_base,
    c = 2 * zeta * m * omega_eff, and q_ref = -m * g_local_axis / k.
    """
    omega_base = 2.0 * math.pi * base_freq_hz
    k_base = mass_kg * (omega_base**2)
    k = stiffness_scale * k_base
    omega = math.sqrt(k / mass_kg)
    f_eff = omega / (2.0 * math.pi)
    c = 2.0 * zeta * mass_kg * omega
    q_ref = -mass_kg * g_local_axis_mps2 / k
    return {
        "freq_hz": f_eff,
        "omega_rad_s": omega,
        "stiffness_n_m": k,
        "damping_ns_m": c,
        "springref_m": q_ref,
    }


def _configure_selective_contact_pairs(
    root: ET.Element,
    cfg: dict[str, Any],
    cond: dict[str, Any],
    chest_arm_contact: bool,
    glute_thigh_contact: bool,
) -> None:
    """Register explicit <contact><pair> entries when chest-arm or glute-thigh contact is enabled.

    Why explicit <pair> instead of contype/conaffinity bitmasks alone:
    - Added spheres keep contype="0" conaffinity="0", making non-target contact leakage
      (torso1, butt, floor, chest-chest, glute-glute, cross-region) strictly impossible.
    - In fixed conditions (M1/M2-glute/M3-chest, 0-joint child bodies), MuJoCo merges the
      fixed sphere into the parent's weld body (torso or pelvis) and default filterparent
      would silently drop contype collisions against direct child limbs (upper_arm, thigh).
      Explicit <contact><pair> bypasses filterparent so fixed (M1) and movable (M2-M5)
      conditions exhibit identical contact geometry (SPEC §1: 同じ形状の固定条件も再測定、接触漏れ検査).
    """
    if not (chest_arm_contact or glute_thigh_contact):
        return

    contact_el = root.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(root, "contact")

    c_cfg = cfg["contacts"]
    if chest_arm_contact and cond["chest_mode"] != "none":
        chest_geoms = [
            cfg["loads"]["chest"]["sides"][s]["geom_name"] for s in ("left", "right")
        ]
        for cg in chest_geoms:
            for ag in c_cfg["arm_geoms"]:
                ET.SubElement(
                    contact_el,
                    "pair",
                    {"name": f"pair_{cg}__{ag}", "geom1": cg, "geom2": ag, "condim": "3"},
                )

    if glute_thigh_contact and cond["glute_mode"] != "none":
        glute_geoms = [
            cfg["loads"]["glute"]["sides"][s]["geom_name"] for s in ("left", "right")
        ]
        for gg in glute_geoms:
            for tg in c_cfg["thigh_geoms"]:
                ET.SubElement(
                    contact_el,
                    "pair",
                    {"name": f"pair_{gg}__{tg}", "geom1": gg, "geom2": tg, "condim": "3"},
                )


def _add_foot_heading_sites(root: ET.Element, cfg: dict[str, Any]) -> None:
    """Attach explicit local reference sites on left_foot and right_foot."""
    fwd = cfg["base_model"]["foot_forward_local_axis"]
    tip_str = f"{0.075 * fwd[0]:.6g} {0.075 * fwd[1]:.6g} {0.1 + 0.075 * fwd[2]:.6g}"
    for side in ("right", "left"):
        foot_body = root.find(f".//body[@name='{side}_foot']")
        if foot_body is None:
            raise ValueError(f"Missing body '{side}_foot' in base humanoid XML.")
        ET.SubElement(
            foot_body,
            "site",
            {
                "name": f"{side}_foot_center",
                "pos": "0 0 0.1",
                "size": "0.008",
                "rgba": "0.1 0.1 0.1 0.5",
            },
        )
        ET.SubElement(
            foot_body,
            "site",
            {
                "name": f"{side}_foot_anterior",
                "pos": tip_str,
                "size": "0.008",
                "rgba": "0.85 0.25 0.15 0.8",
            },
        )


def build_condition_xml(
    condition_id: str,
    cfg: dict[str, Any] | None = None,
    *,
    timestep_s: float | None = None,
    chest_arm_contact: bool | None = None,
    glute_thigh_contact: bool | None = None,
    fix_parent_for_unit_test: bool = False,
    zero_gravity_floating_test: bool = False,
) -> str:
    """Generate MuJoCo XML string for condition M0..M5.

    IMPORTANT:
    - Full-body gait models ALWAYS have fix_parent_for_unit_test=False (floating base preserved).
    - fix_parent_for_unit_test=True is strictly for P0 parent-fixed preload & free-decay checks.
    - zero_gravity_floating_test=True is strictly for P0 floating-base zero-G reaction checks.
    """
    if cfg is None:
        cfg = load_config()
    if condition_id not in cfg["conditions"]:
        raise KeyError(f"Unknown condition_id: {condition_id}")

    cond = cfg["conditions"][condition_id]
    base_xml_str, _ = read_and_verify_base_xml(cfg)
    g_local_map = compute_upright_parent_gravity_local(base_xml_str)

    root = ET.fromstring(base_xml_str)
    series_id = cfg["series_id"]
    suffix = ""
    if fix_parent_for_unit_test:
        suffix += "-parentfixed"
    if zero_gravity_floating_test:
        suffix += "-zerog"
    root.set("model", f"{series_id}-{condition_id}{suffix}")

    option_el = root.find("option")
    if option_el is None:
        option_el = ET.SubElement(root, "option")
    dt = timestep_s if timestep_s is not None else float(cfg["base_model"]["default_timestep_s"])
    option_el.set("timestep", f"{dt:.10g}")

    if zero_gravity_floating_test:
        option_el.set("gravity", "0 0 0")

    if fix_parent_for_unit_test:
        # Weld base skeleton rigidly at its exact upright qpos0 pose by stripping base joints/tendons/actuators.
        for parent in root.findall(".//worldbody//*"):
            for child in list(parent):
                if child.tag == "joint":
                    parent.remove(child)
        for tag in ("tendon", "actuator"):
            sec = root.find(tag)
            if sec is not None:
                root.remove(sec)

    use_chest_con = (
        cfg["contacts"]["main_chest_arm_contact"]
        if chest_arm_contact is None
        else chest_arm_contact
    )
    use_glute_con = (
        cfg["contacts"]["main_glute_thigh_contact"]
        if glute_thigh_contact is None
        else glute_thigh_contact
    )

    if zero_gravity_floating_test:
        for geom in root.findall(".//worldbody//geom"):
            geom.set("contype", "0")
            geom.set("conaffinity", "0")

    _add_foot_heading_sites(root, cfg)

    radius = float(cfg["loads"]["sphere_radius_m"])
    stiff_scale = float(cond["stiffness_scale"])

    part_specs = [
        ("chest", cond["chest_mode"]),
        ("glute", cond["glute_mode"]),
    ]

    for part_key, mode in part_specs:
        if mode == "none":
            continue
        if mode not in ("fixed", "movable"):
            raise ValueError(f"Unsupported mode {mode!r} for {part_key}")

        p_cfg = cfg["loads"][part_key]
        parent_name = p_cfg["parent_body"]
        parent_el = root.find(f".//body[@name='{parent_name}']")
        if parent_el is None:
            raise ValueError(f"Parent body {parent_name!r} not found in XML")

        mass_kg = float(p_cfg["mass_per_side_kg"])
        zeta = float(p_cfg["damping_ratio"])
        g_local = g_local_map[parent_name]

        for side_key in ("left", "right"):
            s_cfg = p_cfg["sides"][side_key]
            pos_str = " ".join(f"{float(v):.10g}" for v in s_cfg["pos_local_m"])
            rgba_str = " ".join(f"{float(v):.4g}" for v in s_cfg["rgba"])

            body_el = ET.SubElement(
                parent_el,
                "body",
                {
                    "name": s_cfg["body_name"],
                    "pos": pos_str,
                },
            )

            if mode == "movable":
                for axis_name, axis_vec in AXIS_VECTORS.items():
                    g_axis = (
                        0.0
                        if zero_gravity_floating_test
                        else float(np.dot(g_local, np.array(axis_vec, dtype=np.float64)))
                    )
                    params = compute_axis_parameters(
                        mass_kg=mass_kg,
                        base_freq_hz=float(p_cfg["freq_hz"][axis_name]),
                        zeta=zeta,
                        stiffness_scale=stiff_scale,
                        g_local_axis_mps2=g_axis,
                    )
                    axis_str = " ".join(str(int(v)) for v in axis_vec)
                    # Explicitly override ALL top-level <default><joint .../> attributes
                    # so armature="1", damping="1", limited="true" are NEVER inherited.
                    ET.SubElement(
                        body_el,
                        "joint",
                        {
                            "name": f"{s_cfg['body_name']}_{axis_name}",
                            "type": "slide",
                            "axis": axis_str,
                            "pos": "0 0 0",
                            "ref": "0",
                            "springref": f"{params['springref_m']:.16g}",
                            "stiffness": f"{params['stiffness_n_m']:.16g}",
                            "damping": f"{params['damping_ns_m']:.16g}",
                            "armature": "0",
                            "frictionloss": "0",
                            "limited": "false",
                        },
                    )

            # Identical sphere geometry and mass for both fixed and movable conditions.
            ET.SubElement(
                body_el,
                "geom",
                {
                    "name": s_cfg["geom_name"],
                    "type": "sphere",
                    "size": f"{radius:.10g}",
                    "pos": "0 0 0",
                    "mass": f"{mass_kg:.16g}",
                    "contype": "0",
                    "conaffinity": "0",
                    "condim": "3",
                    "margin": "0.001",
                    "rgba": rgba_str,
                },
            )

    if not zero_gravity_floating_test:
        _configure_selective_contact_pairs(root, cfg, cond, use_chest_con, use_glute_con)

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def extract_base_humanoid_metadata(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Collect reproducible metadata, SHA-256, joints, actuators, and axis analysis for Humanoid-v5."""
    if cfg is None:
        cfg = load_config()
    base_xml_str, sha256 = read_and_verify_base_xml(cfg)
    model = mujoco.MjModel.from_xml_string(base_xml_str)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    pkg_versions = {}
    for pkg in ("gymnasium", "mujoco", "numpy", "scipy", "pandas", "matplotlib", "PyYAML"):
        try:
            pkg_versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            pkg_versions[pkg] = "not_installed"

    bodies = []
    for bid in range(model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        pid = int(model.body_parentid[bid])
        pname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, pid) if bid > 0 else None
        rot = data.xmat[bid].reshape(3, 3)
        g_local = rot.T @ model.opt.gravity
        bodies.append(
            {
                "id": bid,
                "name": bname,
                "parent": pname,
                "mass_kg": float(model.body_mass[bid]),
                "local_pos_m": [float(x) for x in model.body_pos[bid]],
                "local_quat_wxyz": [float(x) for x in model.body_quat[bid]],
                "upright_world_pos_m": [float(x) for x in data.xpos[bid]],
                "upright_world_com_m": [float(x) for x in data.xipos[bid]],
                "principal_inertia_kgm2": [float(x) for x in model.body_inertia[bid]],
                "upright_g_local_mps2": [float(x) for x in g_local],
            }
        )

    joints = []
    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        bid = int(model.jnt_bodyid[jid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        dof = int(model.jnt_dofadr[jid])
        jtype_map = {
            int(mujoco.mjtJoint.mjJNT_FREE): "free",
            int(mujoco.mjtJoint.mjJNT_BALL): "ball",
            int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
            int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
        }
        rng_rad = [float(x) for x in model.jnt_range[jid]]
        joints.append(
            {
                "id": jid,
                "name": jname,
                "body": bname,
                "type": jtype_map.get(int(model.jnt_type[jid]), str(int(model.jnt_type[jid]))),
                "qpos_adr": int(model.jnt_qposadr[jid]),
                "dof_adr": dof,
                "axis_local": [float(x) for x in model.jnt_axis[jid]],
                "pos_local_m": [float(x) for x in model.jnt_pos[jid]],
                "limited": bool(model.jnt_limited[jid]),
                "range_rad": rng_rad,
                "range_deg": [float(math.degrees(x)) for x in rng_rad],
                "stiffness": float(model.jnt_stiffness[jid]),
                "damping": float(model.dof_damping[dof]),
                "armature": float(model.dof_armature[dof]),
                "frictionloss": float(model.dof_frictionloss[dof]),
            }
        )

    actuators = []
    for aid in range(model.nu):
        aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
        jid = int(model.actuator_trnid[aid, 0])
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        actuators.append(
            {
                "id": aid,
                "name": aname,
                "joint": jname,
                "gear": float(model.actuator_gear[aid, 0]),
                "ctrl_limited": bool(model.actuator_ctrllimited[aid]),
                "ctrl_range": [float(x) for x in model.actuator_ctrlrange[aid]],
            }
        )

    anatomical_axis_report = {
        "shoulder_abduction": {
            "summary": (
                "Humanoid-v5 の肩関節は片側2軸の斜交ヒンジ（shoulder1, shoulder2）であり、純粋な解剖学的前後軸（x軸）単体ヒンジを持たない。"
                "基準姿勢 q=0 で上腕カプセルは胸郭座標 (±0.16, ∓0.16, -0.16) m の斜め45°（前額面投影で外転45°）を向く。"
                "q=0 近傍で前額面（y-z面）の外転方向の運動を担う主軸は shoulder1（右 axis=[2,1,1]/√6 で -q が外転、左 axis=[2,-1,1]/√6 で +q が外転）であり、"
                "shoulder1=0 のとき shoulder2（axis=[0,∓1,1]/√2）は前額面外転角を45°のまま不変に保ち矢状面振りのみを変える。"
                "有限回転角では内因性オイラー結合が生じるため、関節角指標（右 -q_right_shoulder1, 左 +q_left_shoulder1）と、"
                "胸郭局所座標での上腕ベクトル v = R_torso^T (x_elbow - x_shoulder) による幾何学的前額面外転角 atan2(∓v_y, -v_z) を併用可能とした。"
            ),
            "right_joint_primary": "right_shoulder1 (sign: -1 for abduction, range [-85, +60] deg)",
            "left_joint_primary": "left_shoulder1 (sign: +1 for abduction, range [-60, +85] deg)",
            "rest_frontal_abduction_deg": 45.0,
        },
        "hip_external_rotation": {
            "summary": (
                "股関節は thigh 上の3連続ヒンジ（hip_x -> hip_z -> hip_y の順）で構成され、第2ヒンジ hip_z が長軸回旋を表現する。"
                "right_hip_z は axis=[0,0,1]、left_hip_z は鏡像の axis=[0,0,-1] で定義されているため、"
                "左右とも負の関節角（-q < 0 -> 外旋角 -q > 0、可動域は外旋側 60°・内旋側 35°、すなわち q ∈ [-60°, +35°]）が外旋に対応する。"
                "足部（right_foot, left_foot）は脛（shin）に対して関節を持たない剛結球（0自由度）であるため足関節自体の内外旋は拘束されているが、"
                "歩行中の水平面足先角は骨盤回旋・股関節外転・屈曲・膝屈曲との三次元姿勢合成で股関節内因性外旋角（-q_hip_z）と乖離し得る。"
            ),
            "right_joint": "right_hip_z (axis=[0,0,1], external_rotation_rad = -q, max_ext_deg = 60.0)",
            "left_joint": "left_hip_z (axis=[0,0,-1], external_rotation_rad = -q, max_ext_deg = 60.0)",
        },
        "foot_forward_axis": {
            "summary": (
                "right_foot / left_foot の局所前方軸を e_fwd_local = [1, 0, 0]（補助サイト *_foot_center -> *_foot_anterior と一致）と定義。"
                "進行方向単位水平ベクトル u_prog と左直交水平ベクトル u_left = [-u_prog_y, u_prog_x] に対し、"
                "世界座標の足前方軸 f = R_foot @ e_fwd_local の水平投影から、左足は +atan2(f·u_left, f·u_prog)、右足は -atan2(f·u_left, f·u_prog) で外向き正の足先角を算出する。"
            ),
            "local_axis": [1.0, 0.0, 0.0],
            "upright_toe_out_deg": {"left": 0.0, "right": 0.0},
        },
        "default_contact_penalty_check": {
            "humanoid_v5_default_contact_cost_weight": 5.0e-7,
            "note": "Gymnasium Humanoid-v5 の既定値では contact_cost_weight=5e-7 が有効であるため、P1/P2 の環境生成時は contact_cost_weight=0.0 を明示指定して既定の接触罰を除去する必要がある。",
        },
    }

    return {
        "series_id": cfg["series_id"],
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": pkg_versions,
        "base_xml_filename": cfg["base_model"]["xml_filename"],
        "base_xml_sha256": sha256,
        "base_original_timestep_s": float(model.opt.timestep),
        "base_integrator": int(model.opt.integrator),
        "base_gravity_mps2": [float(x) for x in model.opt.gravity],
        "base_total_mass_kg": float(mujoco.mj_getTotalmass(model)),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "bodies": bodies,
        "joints": joints,
        "actuators": actuators,
        "anatomical_axis_report": anatomical_axis_report,
    }


def write_all_models_and_metadata(cfg_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Path]:
    cfg = load_config(cfg_path)
    models_dir = V01_DIR / "models"
    results_dir = V01_DIR / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for cond_id in cfg["conditions"]:
        xml_str = build_condition_xml(cond_id, cfg)
        out_path = models_dir / f"{cond_id}.xml"
        out_path.write_text(xml_str, encoding="utf-8")
        # Compile immediately to confirm validity
        _ = mujoco.MjModel.from_xml_path(str(out_path))
        written[cond_id] = out_path

    meta = extract_base_humanoid_metadata(cfg)
    meta_path = results_dir / "base_humanoid_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    written["metadata"] = meta_path
    return written


if __name__ == "__main__":
    outputs = write_all_models_and_metadata()
    for key, path in outputs.items():
        rel = path.relative_to(V01_DIR)
        print(f"[gait-v01] generated {key}: {rel}")
