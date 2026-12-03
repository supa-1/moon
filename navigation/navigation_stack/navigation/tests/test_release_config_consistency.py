"""Release-level checks for the canonical runtime configuration files."""

import importlib.util
from pathlib import Path
import re
import tempfile
import unittest


NAVIGATION = Path(__file__).resolve().parents[1]
RELEASE = NAVIGATION.parent


class ReleaseConfigConsistencyTests(unittest.TestCase):
    def test_packaged_continuous_profiles_are_exact_canonical_copies(self):
        for name in ("continuous_explore.yaml", "continuous_course.yaml"):
            with self.subTest(profile=name):
                canonical = RELEASE / "profiles" / name
                packaged = NAVIGATION / "src/navi_intent_ros/config" / name
                self.assertEqual(packaged.read_bytes(), canonical.read_bytes())

    def test_canonical_profiles_keep_the_reviewed_speed_limit(self):
        from mission.config import motion_overrides

        self.assertEqual(motion_overrides()["NAV_MAX_VX_MPS"], 0.10)
        for name, expected in (("continuous_explore.yaml", "0.10"),
                               ("continuous_course.yaml", "0.05")):
            with self.subTest(profile=name):
                text = (RELEASE / "profiles" / name).read_text(encoding="utf-8")
                values = re.findall(
                    r"^\s*max_speed_mps:\s*([^#\s]+)\s*$", text, re.MULTILINE
                )
                self.assertEqual(values, [expected])

    def test_fastlio_release_config_uses_the_effective_quality_key(self):
        text = (NAVIGATION / "config/fastlio_hallway.yaml").read_text(
            encoding="utf-8"
        )
        self.assertIsNone(re.search(r"^\s*min_effect_points\s*:", text, re.MULTILINE))
        self.assertIsNotNone(re.search(r"^\s*quality\s*:\s*$", text, re.MULTILINE))
        self.assertIsNotNone(re.search(
            r"^\s*min_effective_points\s*:\s*20\s*$", text, re.MULTILINE
        ))
        self.assertIsNotNone(re.search(
            r"^\s*runtime_pos_log_enable\s*:\s*false\s*$", text, re.MULTILINE
        ))

    def test_startup_validates_and_identifies_the_selected_config(self):
        text = (NAVIGATION / "start_fastlio.sh").read_text(encoding="utf-8")
        self.assertIn('tools/validate_fastlio_config.py', text)
        self.assertIn('readlink -f "$NAVI_FASTLIO_SELECTED"', text)
        self.assertIn('sha256sum "$NAVI_FASTLIO_SELECTED"', text)


class FastlioConfigValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = NAVIGATION / "tools/validate_fastlio_config.py"
        spec = importlib.util.spec_from_file_location("validate_fastlio_config", path)
        cls.validator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.validator)

    def validate(self, content):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fastlio.yaml"
            path.write_text(content, encoding="utf-8")
            return self.validator.validate_config(path)

    def test_accepts_positive_effective_point_threshold(self):
        self.assertEqual(self.validate("/**:\n  ros__parameters:\n    quality:\n      min_effective_points: 20\n"), 20)

    def test_rejects_deprecated_ignored_key(self):
        with self.assertRaisesRegex(ValueError, "deprecated FAST-LIO key"):
            self.validate("/**:\n  ros__parameters:\n    mapping:\n      min_effect_points: 1\n")

    def test_rejects_non_positive_or_boolean_threshold(self):
        for value in ("0", "-1", "true"):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "positive integer"
            ):
                self.validate(
                    "/**:\n  ros__parameters:\n    quality:\n"
                    f"      min_effective_points: {value}\n"
                )


if __name__ == "__main__":
    unittest.main()
