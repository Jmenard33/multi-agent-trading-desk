import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dotenv import dotenv_values

from api_credentials import (
    CredentialStoreError,
    remove_env_values,
    session_override_context,
    validate_credential_values,
    write_env_values,
)


def local_url_validator(value: str) -> str:
    if value not in {
        "http://localhost:11434/v1",
        "http://127.0.0.1:8000/v1",
        "https://[::1]:8000/v1",
    }:
        raise ValueError("invalid private endpoint")
    return value


class TestCredentialValues(unittest.TestCase):
    def test_only_whitelisted_control_free_values_are_accepted(self):
        validated = validate_credential_values(
            {
                "OPENAI_API_KEY": "  test-key  ",
                "LOCAL_LLM_BASE_URL": "http://localhost:11434/v1",
            },
            local_url_validator=local_url_validator,
        )
        self.assertEqual(validated, {
            "OPENAI_API_KEY": "test-key",
            "LOCAL_LLM_BASE_URL": "http://localhost:11434/v1",
        })

        for invalid in (
            "OPENAI_API_KEY\nOTHER=value",
            "bad\rvalue",
            "bad\x00value",
            "value\u2028NEXT=value",
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(CredentialStoreError):
                    validate_credential_values(
                        {"OPENAI_API_KEY": invalid},
                        local_url_validator=local_url_validator,
                    )

        with self.assertRaises(CredentialStoreError):
            validate_credential_values(
                {"UNAPPROVED_SETTING": "value"},
                local_url_validator=local_url_validator,
            )

    def test_local_endpoint_must_pass_the_loopback_validator(self):
        for endpoint in (
            "https://example.com/v1",
            "http://localhost:11434/v1?secret=private",
            "http://127.0.0.1:8000/v1/not-endpoint",
        ):
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(CredentialStoreError) as raised:
                    validate_credential_values(
                        {"LOCAL_LLM_BASE_URL": endpoint},
                        local_url_validator=local_url_validator,
                    )
                self.assertNotIn(endpoint, str(raised.exception))
                self.assertNotIn("private", str(raised.exception))

    def test_session_override_context_is_scoped_and_does_not_change_environment(self):
        secret = "session-only-test-secret"
        with patch.dict(os.environ, {"OPENAI_API_KEY": "environment-secret"}):
            with session_override_context(
                {"OPENAI_API_KEY": secret},
                local_url_validator=local_url_validator,
            ):
                from api_credentials import get_session_override

                self.assertEqual(get_session_override("OPENAI_API_KEY"), secret)
                self.assertEqual(os.environ["OPENAI_API_KEY"], "environment-secret")
            self.assertIsNone(get_session_override("OPENAI_API_KEY"))


class TestEnvFileStorage(unittest.TestCase):
    def test_atomic_update_preserves_unrelated_lines_and_other_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            original = (
                "KEEP_THIS=value\n"
                "GOOGLE_API_KEY=existing-google\n"
                "OPENAI_API_KEY=old-openai\n"
                "# preserve this comment\n"
            )
            path.write_text(original, encoding="utf-8")

            write_env_values(
                {"OPENAI_API_KEY": 'new-"quoted"\\key'},
                path=path,
                local_url_validator=local_url_validator,
            )

            updated = path.read_text(encoding="utf-8")
            self.assertIn("KEEP_THIS=value\n", updated)
            self.assertIn("GOOGLE_API_KEY=existing-google\n", updated)
            self.assertIn("# preserve this comment\n", updated)
            self.assertIn('OPENAI_API_KEY="new-\\"quoted\\"\\\\key"\n', updated)
            self.assertEqual(
                dotenv_values(path).get("OPENAI_API_KEY"),
                'new-"quoted"\\key',
            )
            if os.name != "nt":
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_injected_values_and_symlink_targets_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("KEEP=value\n", encoding="utf-8")
            with self.assertRaises(CredentialStoreError):
                write_env_values(
                    {"OPENAI_API_KEY": "safe\nINJECTED=value"},
                    path=path,
                    local_url_validator=local_url_validator,
                )
            self.assertEqual(path.read_text(encoding="utf-8"), "KEEP=value\n")

            target = Path(directory) / "target.env"
            target.write_text("KEEP=value\n", encoding="utf-8")
            link = Path(directory) / "linked.env"
            try:
                link.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("Création de liens symboliques non autorisée sur cet hôte.")
            with self.assertRaises(CredentialStoreError):
                write_env_values(
                    {"OPENAI_API_KEY": "safe"},
                    path=link,
                    local_url_validator=local_url_validator,
                )
            self.assertEqual(target.read_text(encoding="utf-8"), "KEEP=value\n")

    def test_remove_deletes_only_whitelisted_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(
                "KEEP=value\nOPENAI_API_KEY=private\n# retain\n",
                encoding="utf-8",
            )
            self.assertTrue(remove_env_values(path=path))
            self.assertEqual(path.read_text(encoding="utf-8"), "KEEP=value\n# retain\n")
            self.assertFalse(remove_env_values(path=path))

    def test_serialized_env_size_is_bounded_before_replacing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            with patch("api_credentials.MAX_ENV_FILE_BYTES", 24):
                with self.assertRaises(CredentialStoreError):
                    write_env_values(
                        {"OPENAI_API_KEY": "x" * 24},
                        path=path,
                        local_url_validator=local_url_validator,
                    )
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
