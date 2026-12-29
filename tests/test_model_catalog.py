import os
import socket
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai

from model_catalog import (
    FALLBACK_MODELS,
    FALLBACK_MODELS_BY_PROVIDER,
    _fetch_models,
    discover_models,
    discover_openai_models,
)


def fake_google_sdk():
    google = ModuleType("google")
    genai = ModuleType("google.genai")
    errors = ModuleType("google.genai.errors")
    errors.APIError = type("APIError", (Exception,), {})
    genai.Client = MagicMock()
    genai.errors = errors
    google.genai = genai
    return google, genai, errors


def fake_anthropic_sdk():
    anthropic = ModuleType("anthropic")
    anthropic.AnthropicError = type("AnthropicError", (Exception,), {})
    anthropic.Anthropic = MagicMock()
    return anthropic


class TestModelCatalog(unittest.TestCase):
    def setUp(self):
        _fetch_models.clear()
        network = patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden"))
        network.start()
        self.addCleanup(network.stop)

    def tearDown(self):
        _fetch_models.clear()

    def test_api_filter_sort_cache_refresh_and_key_isolation(self):
        values = ["gpt-4o-mini", "whisper-1", "text-embedding-3-small",
                  "gpt-4o", "gpt-4o", "gpt-4o-audio", "dall-e-3",
                  "omni-moderation", "sora-1", "babbage-002"]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False), \
             patch("model_catalog.openai.OpenAI") as factory:
            client = factory.return_value.__enter__.return_value
            client.models.list.return_value = [SimpleNamespace(id=value) for value in values]
            result = discover_openai_models()
            self.assertEqual(result.models, ("gpt-4o", "gpt-4o-mini"))
            self.assertEqual(result.source, "openai")
            self.assertEqual(discover_openai_models(), result)
            self.assertEqual(client.models.list.call_count, 1)
            discover_openai_models(force_refresh=True)
            self.assertEqual(client.models.list.call_count, 2)
            factory.assert_called_with(api_key="test-key", timeout=5.0, max_retries=0)
            with patch.dict(os.environ, {"OPENAI_API_KEY": "different-key"}):
                discover_openai_models()
            self.assertEqual(client.models.list.call_count, 3)

    def test_fallback_is_explicit_and_never_exposes_api_error(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}), patch("model_catalog.openai.OpenAI") as factory:
            absent = discover_openai_models()
            self.assertEqual(absent.models, FALLBACK_MODELS)
            self.assertEqual(absent.source, "fallback")
            factory.assert_not_called()
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-secret"}), \
             patch("model_catalog.openai.OpenAI") as factory:
            client = factory.return_value.__enter__.return_value
            client.models.list.side_effect = openai.APIError(
                "test-secret", request=object(), body=None,
            )
            result = discover_openai_models()
            self.assertEqual(result.models, FALLBACK_MODELS)
            self.assertNotIn("test-secret", result.message)
            client.models.list.side_effect = None
            client.models.list.return_value = [SimpleNamespace(id="whisper-1")]
            result = discover_openai_models(force_refresh=True)
            self.assertEqual(result.source, "fallback")
            self.assertIn("vide", result.message)

    def test_provider_fallbacks_are_editable_suggestions(self):
        self.assertEqual(FALLBACK_MODELS_BY_PROVIDER["openai"], FALLBACK_MODELS)
        for provider in ("anthropic", "google", "local"):
            with self.subTest(provider=provider):
                self.assertTrue(FALLBACK_MODELS_BY_PROVIDER[provider])
                self.assertTrue(
                    all(isinstance(model, str) for model in FALLBACK_MODELS_BY_PROVIDER[provider])
                )

    def test_google_filters_actions_and_caches_by_session_key(self):
        google, genai, errors = fake_google_sdk()

        with patch.dict(sys.modules, {"google": google, "google.genai": genai, "google.genai.errors": errors}), \
             patch.dict(os.environ, {"GOOGLE_API_KEY": "env-key", "GEMINI_API_KEY": ""}), \
             patch("model_catalog.get_session_override", return_value="session-secret"):
            factory = genai.Client
            client = factory.return_value.__enter__.return_value
            client.models.list.return_value = [
                SimpleNamespace(name="models/gemini-b", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-a", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-a", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/embedding", supported_actions=["embedContent"]),
                SimpleNamespace(name="models/gemini-image", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/session-secret", supported_actions=["generateContent"]),
                SimpleNamespace(name=None, supported_actions=["generateContent"]),
            ]
            result = discover_models("google")
            self.assertEqual(result.models, ("gemini-a", "gemini-b"))
            self.assertEqual(result.source, "google")
            self.assertEqual(discover_models("google"), result)
            self.assertEqual(client.models.list.call_count, 1)
            factory.assert_called_with(
                api_key="session-secret", vertexai=False,
                http_options={"timeout": 5000, "retry_options": {"attempts": 1}},
            )
            discover_models("google", force_refresh=True)
            self.assertEqual(client.models.list.call_count, 2)
            with patch("model_catalog.get_session_override", return_value="another-secret"):
                discover_models("google")
            self.assertEqual(client.models.list.call_count, 3)

    def test_anthropic_discovery_and_fallbacks_do_not_leak_secrets(self):
        anthropic = fake_anthropic_sdk()

        with patch.dict(sys.modules, {"anthropic": anthropic}), \
             patch.dict(os.environ, {"ANTHROPIC_API_KEY": "anthropic-secret"}), \
             patch("model_catalog.get_session_override", return_value=None):
            factory = anthropic.Anthropic
            client = factory.return_value.__enter__.return_value
            client.models.list.return_value = [
                SimpleNamespace(id="claude-b"), SimpleNamespace(id="claude-a"),
                SimpleNamespace(id="claude-a"), SimpleNamespace(id="anthropic-secret"),
            ]
            result = discover_models("anthropic")
            self.assertEqual(result.models, ("claude-a", "claude-b"))
            factory.assert_called_with(api_key="anthropic-secret", timeout=5.0, max_retries=0)
            client.models.list.side_effect = anthropic.AnthropicError("anthropic-secret")
            result = discover_models("anthropic", force_refresh=True)
            self.assertEqual(result.source, "fallback")
            self.assertNotIn("anthropic-secret", repr(result))
            client.models.list.side_effect = None
            client.models.list.return_value = []
            self.assertIn("vide", discover_models("anthropic", force_refresh=True).message)
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}), \
             patch("model_catalog.get_session_override", return_value=None):
            self.assertIn("absente", discover_models("anthropic").message)

    def test_google_errors_missing_sdk_and_empty_list_fall_back(self):
        google, genai, errors = fake_google_sdk()

        with patch.dict(sys.modules, {"google": google, "google.genai": genai, "google.genai.errors": errors}), \
             patch.dict(os.environ, {"GOOGLE_API_KEY": "google-secret", "GEMINI_API_KEY": ""}), \
             patch("model_catalog.get_session_override", return_value=None):
            factory = genai.Client
            client = factory.return_value.__enter__.return_value
            client.models.list.side_effect = ValueError("google-secret")
            result = discover_models("google")
            self.assertEqual(result.source, "fallback")
            self.assertNotIn("google-secret", repr(result))
            client.models.list.side_effect = httpx.ConnectError("google-secret")
            self.assertEqual(discover_models("google", force_refresh=True).source, "fallback")
            client.models.list.side_effect = errors.APIError("google-secret")
            self.assertNotIn("google-secret", repr(discover_models("google", force_refresh=True)))
            client.models.list.side_effect = None
            client.models.list.return_value = []
            self.assertIn("vide", discover_models("google", force_refresh=True).message)
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "", "GEMINI_API_KEY": ""}), \
             patch("model_catalog.get_session_override", return_value=None):
            self.assertIn("absente", discover_models("google").message)
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "key"}), \
             patch("model_catalog.get_session_override", return_value=None), \
             patch.dict(sys.modules, {"google": ModuleType("google"), "google.genai": None}):
            self.assertIn("indisponible", discover_models("google", force_refresh=True).message)
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "key"}), \
             patch("model_catalog.get_session_override", return_value=None), \
             patch.dict(sys.modules, {"anthropic": None}):
            self.assertIn("indisponible", discover_models("anthropic", force_refresh=True).message)

    def test_local_validates_endpoint_and_disables_proxy_redirects_and_identity_headers(self):
        with patch.dict(os.environ, {"LOCAL_LLM_BASE_URL": "http://127.0.0.1:1234/v1"}), \
             patch("model_catalog.get_session_override", return_value=None), \
             patch("model_catalog.openai.OpenAI") as factory, \
             patch("model_catalog.openai.DefaultHttpxClient") as transport:
            client = factory.return_value.__enter__.return_value
            client.models.list.return_value = [
                SimpleNamespace(id="qwen"), SimpleNamespace(id="qwen"),
                SimpleNamespace(id="embedding-model"),
                SimpleNamespace(id="http://127.0.0.1:1234/v1"),
            ]
            self.assertEqual(discover_models("local").models, ("qwen",))
            kwargs = factory.call_args.kwargs
            self.assertEqual(kwargs["base_url"], "http://127.0.0.1:1234/v1")
            self.assertEqual((kwargs["timeout"], kwargs["max_retries"]), (5.0, 0))
            self.assertFalse(transport.call_args.kwargs["trust_env"])
            self.assertFalse(transport.call_args.kwargs["follow_redirects"])
            hook = transport.call_args.kwargs["event_hooks"]["request"][0]
            request = SimpleNamespace(headers={"OpenAI-Organization": "org", "OpenAI-Project": "project"})
            hook(request)
            self.assertEqual(request.headers, {})
            client.models.list.side_effect = openai.OpenAIError("secret http://127.0.0.1:1234/v1")
            result = discover_models("local", force_refresh=True)
            self.assertEqual(result.source, "fallback")
            self.assertNotIn("http://", repr(result))
            with patch.dict(os.environ, {"LOCAL_LLM_BASE_URL": "http://example.com/v1"}):
                factory.reset_mock()
                self.assertEqual(discover_models("local").source, "fallback")
                factory.assert_not_called()
            client.models.list.side_effect = None
            self.assertEqual(discover_models("local_openai").source, "local_openai")
            self.assertEqual(factory.call_args.kwargs["base_url"], "http://localhost:1234/v1")
            with patch.dict(os.environ, {"LOCAL_LLM_BASE_URL": "http://127.0.0.1:5555/v1"}):
                self.assertEqual(discover_models("local").source, "local")
                self.assertEqual(factory.call_args.kwargs["base_url"], "http://127.0.0.1:5555/v1")


if __name__ == "__main__":
    unittest.main()
