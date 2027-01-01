import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

from body_variants import MODELS, variant, generate


class TestBodies(unittest.TestCase):
    def test_independence(self):
        for i in range(6):
            xml = (MODELS / f"M{i}.xml").read_text()
            self.assertEqual(variant(xml, {}), xml)
            cases = [({"hip_width_m": 0.22}, "body", "thigh", "pos", None)]
            for axis in ("hip_x", "hip_y", "hip_z"):
                for key, value in (("range_deg", [-23, 12]), ("stiffness", 8),
                                   ("damping", 3), ("gear", 120)):
                    cases.append(({axis: {key: value}}, "motor" if key == "gear" else "joint",
                                  axis, "range" if key == "range_deg" else key,
                                  value if isinstance(value, list) else [value]))
            for spec, tag, suffix, field, target in cases:
                with self.subTest(model=i, spec=spec):
                    expected = ET.fromstring(xml)
                    actual = ET.fromstring(variant(xml, spec))
                    for side, sign in (("left", 1), ("right", -1)):
                        path = f".//{tag}[@name='{side}_{suffix}']"
                        changed = actual.find(path).get(field)
                        self.assertEqual(list(map(float, changed.split())),
                                         target or [0, sign * 0.11, -0.04])
                        expected.find(path).set(field, changed)
                    self.assertEqual(ET.tostring(expected), ET.tostring(actual))

    def test_factorial(self):
        for i in range(6):
            xml = (MODELS / f"M{i}.xml").read_text()
            for width in (0.18, 0.20, 0.22, 0.24):
                for angle in (5, 10):
                    a = {"hip_width_m": width}
                    b = {"hip_x": {"range_deg": [-25, angle]}}
                    self.assertEqual(variant(xml, {**a, **b}), variant(variant(xml, b), a))

    def test_reject(self):
        xml = (MODELS / "M0.xml").read_text()
        for spec in ({"width": 1}, {"hip_width_m": -1}, {"hip_width_m": float("nan")},
                     {"hip_z": {"range_deg": [10, -5]}}, {"hip_y": {"stiffness": -1}},
                     {"hip_x": {"gear": False}}, {"hip_x": {"damp": 1}}):
            with self.assertRaises(ValueError):
                variant(xml, spec)

    def test_output(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baseline"
            generate(MODELS, out, {}, True)
            for i in range(6):
                name = f"M{i}.xml"
                self.assertEqual((out / name).read_bytes(), (MODELS / name).read_bytes())
            with self.assertRaises(FileExistsError):
                generate(MODELS, out, {}, True)


if __name__ == "__main__":
    unittest.main()
