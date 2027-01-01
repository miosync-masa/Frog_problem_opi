"""Bilateral variants of generated P0 MJCF. Run with --help for examples."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

MODELS = Path(__file__).resolve().parent / "models"
FIELDS = {"range_deg", "stiffness", "damping", "gear"}


def number(x):
    if type(x) not in (float, int) or not math.isfinite(x):
        raise ValueError(f"Expected finite number, got {x!r}")
    return float(x)


def variant(source, spec):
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


def check(xml):
    import mujoco as mj
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    for contact in data.contact:
        names = [model.geom(int(i)).name for i in contact.geom]
        if contact.dist < 0 and "floor" not in names:
            raise ValueError(f"Initial penetration: {names} {contact.dist} m")
    for _ in range(15):
        mj.mj_step(model, data)
        if not all(map(math.isfinite, data.qacc)) or any(data.warning.number):
            raise ValueError("Unstable initial simulation")
    return {"mujoco": mj.__version__, "mass_kg": float(model.body_mass.sum()),
            "nq": model.nq, "nv": model.nv, "nu": model.nu}


def generate(models, out, spec, xml_only=False):
    outputs = {}
    report = {"parameters": spec, "xml_only": xml_only, "models": {}}
    for i in range(6):
        name = f"M{i}.xml"
        src = (models / name).read_bytes()
        xml = variant(src.decode(), spec)
        outputs[name] = xml.encode()
        row = {} if xml_only else check(xml)
        row["source_sha256"] = hashlib.sha256(src).hexdigest()
        row["output_sha256"] = hashlib.sha256(outputs[name]).hexdigest()
        report["models"][name] = row
    out.mkdir(parents=True, exist_ok=False)
    for name, data in outputs.items():
        (out / name).write_bytes(data)
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--spec", type=json.loads, default={},
                        help='JSON e.g. {"hip_width_m":0.22,"hip_x":{"range_deg":[-25,10]}}')
    parser.add_argument("--xml-only", action="store_true", help="skip MuJoCo checks")
    args = parser.parse_args()
    generate(args.models, args.out, args.spec, args.xml_only)
