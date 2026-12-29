import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_trader import MODEL_CONFIG
from model_presets import delete_preset, load_presets, save_preset


class TestModelPresets(unittest.TestCase):
    def test_missing_profile_file_starts_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.json"
            self.assertEqual(load_presets(path).presets, {})

    def test_roundtrip_and_delete_with_temperatures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            models = {role: dict(selection) for role, selection in MODEL_CONFIG.items()}
            models["front_desk"]["temperature"] = 0.7
            save_preset("Prudent", models, path)
            self.assertEqual(load_presets(path).presets["Prudent"].models["front_desk"].temperature, 0.7)
            with self.assertRaisesRegex(ValueError, "existe déjà"):
                save_preset("Prudent", models, path)
            delete_preset("Prudent", path)
            self.assertEqual(load_presets(path).presets, {})
            with self.assertRaisesRegex(ValueError, "introuvable"):
                delete_preset("Prudent", path)

    def test_rejects_secret_extra_fields_and_invalid_file_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            models = {role: dict(selection) for role, selection in MODEL_CONFIG.items()}
            for value in ("sk-fakeSecret123456789", "private-credential-value"):
                with self.subTest(value=value), patch.dict("os.environ", {"TEST_API_KEY": value}):
                    bad = {role: dict(selection) for role, selection in models.items()}
                    bad["front_desk"]["model"] = value
                    with self.assertRaises(ValueError):
                        save_preset("Test", bad, path)
                    self.assertFalse(path.exists())
            bad = {role: dict(selection) for role, selection in models.items()}
            bad["front_desk"]["api_key"] = "secret"
            with self.assertRaises(ValueError):
                save_preset("Test", bad, path)
            self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                save_preset("sk-fakeSecret123456789", models, path)
            self.assertFalse(path.exists())
            path.write_text(json.dumps({"version": 1, "presets": {"bad": {"models": {}}}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalide"):
                load_presets(path)

    def test_rejects_invalid_temperatures_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            for temperature in (-0.1, 2.1, float("nan"), True):
                with self.subTest(temperature=temperature):
                    models = {role: dict(selection) for role, selection in MODEL_CONFIG.items()}
                    models["front_desk"]["temperature"] = temperature
                    with self.assertRaises(ValueError):
                        save_preset("Test", models, path)
                    self.assertFalse(path.exists())

    def test_local_endpoint_is_not_saved_in_a_model_profile(self):
        endpoint = "http://127.0.0.1:11434/v1"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            models = {role: dict(selection) for role, selection in MODEL_CONFIG.items()}
            models["front_desk"].update({
                "provider": "local",
                "model": "llama3.2",
                "base_url": endpoint,
            })
            with self.assertRaises(ValueError):
                save_preset("Local", models, path)
            self.assertFalse(path.exists())

            models["front_desk"].pop("base_url")
            save_preset("Local", models, path)
            contents = path.read_text(encoding="utf-8")

        self.assertNotIn(endpoint, contents)
        self.assertNotIn("base_url", contents)
        self.assertNotIn("api_key", contents.lower())


if __name__ == "__main__":
    unittest.main()
