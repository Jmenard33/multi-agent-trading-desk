import asyncio
import json
import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import openai
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda, RunnableParallel
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from api_credentials import (
    CredentialStoreError,
    session_override_context,
    validate_credential_values,
)
from agent_trader import (
    MODEL_CONFIG,
    AssetChoice,
    ModelConfigurationError,
    ModelExecutionError,
    ModelSelection,
    _provider_api_key,
    _validated_local_base_url,
    _create_llm_cached,
    bind_structured_output,
    asset_selector_node,
    build_initial_state,
    checkpointer,
    create_llm,
    get_available_model_providers,
    get_model_provider_configuration_error,
    model_use_record,
    normalize_model_config,
    resolve_model_config,
    run_model_call,
)


def module_with_attributes(name, **attributes):
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def mocked_structured_pipeline(raw, parser):
    return RunnableParallel(raw=RunnableLambda(lambda _: raw)) | RunnableLambda(lambda _: parser())


class ProviderTestOutput(BaseModel):
    """Structured output for the provider integration tests."""

    action: int


class TestModelConfiguration(unittest.TestCase):
    def tearDown(self):
        _create_llm_cached.cache_clear()

    def test_anthropic_and_google_tool_and_structured_calls_are_checked(self):
        from langchain_anthropic import ChatAnthropic
        from langchain_google_genai import ChatGoogleGenerativeAI

        secret = "PRIVATE-PROVIDER-SECRET"
        cases = (
            ("anthropic", ChatAnthropic, "ANTHROPIC_API_KEY", {"stop_reason": "max_tokens"}),
            ("google", ChatGoogleGenerativeAI, "GOOGLE_API_KEY", {"finish_reason": "MAX_TOKENS"}),
        )
        for provider, client_type, key_name, truncation in cases:
            with self.subTest(provider=provider), patch.dict(os.environ, {key_name: secret}):
                selection = ModelSelection(provider=provider, model="test-model", temperature=0)

                def response(value, metadata=None):
                    if provider == "anthropic":
                        message = AIMessage(
                            content="",
                            tool_calls=[{
                                "name": "ProviderTestOutput",
                                "args": {"action": value},
                                "id": "test-call",
                                "type": "tool_call",
                            }],
                            response_metadata=metadata or {},
                        )
                    else:
                        message = AIMessage(
                            content=json.dumps({"action": value}),
                            response_metadata=metadata or {},
                        )
                    return ChatResult(generations=[ChatGeneration(message=message)])

                with patch.object(client_type, "_generate") as generate:
                    model = create_llm(provider, "test-model", 0)
                    tools = model.bind_tools([ProviderTestOutput])
                    generate.return_value = ChatResult(generations=[ChatGeneration(
                        message=AIMessage(content="", tool_calls=[{
                            "name": "ProviderTestOutput",
                            "args": {"action": 1},
                            "id": "test-call",
                            "type": "tool_call",
                        }]),
                    )])
                    tool_result = run_model_call(
                        "risk_manager", selection, lambda: tools.invoke("test"),
                    )
                    self.assertEqual(tool_result.tool_calls[0]["args"], {"action": 1})
                    generate.return_value = response(secret, truncation)
                    with self.assertRaises(ModelExecutionError) as raised:
                        run_model_call("risk_manager", selection, lambda: tools.invoke("test"))
                    self.assertIn("tronquée", str(raised.exception))
                    self.assertNotIn(secret, str(raised.exception))
                    generate.side_effect = RuntimeError(secret)
                    with self.assertRaises(ModelExecutionError) as raised:
                        run_model_call("risk_manager", selection, lambda: tools.invoke("test"))
                    self.assertNotIn(secret, str(raised.exception))
                    generate.side_effect = None
                    structured = bind_structured_output(
                        model, ProviderTestOutput, "risk_manager", selection,
                    )
                    generate.return_value = response(1)
                    decision = run_model_call(
                        "risk_manager", selection, lambda: structured.invoke("test"),
                        validation_schema=ProviderTestOutput,
                    )
                    self.assertEqual(decision.action, 1)

                    for value, metadata, expected in (
                        (secret, {}, "ValidationError"),
                        (secret, truncation, "tronquée"),
                    ):
                        generate.return_value = response(value, metadata)
                        with self.assertNoLogs("langchain_core.output_parsers.openai_tools", level="ERROR"):
                            with self.assertRaises(ModelExecutionError) as raised:
                                run_model_call(
                                    "risk_manager", selection, lambda: structured.invoke("test"),
                                    validation_schema=ProviderTestOutput,
                                )
                        self.assertIn(expected, str(raised.exception))
                        self.assertNotIn(secret, str(raised.exception))
                    with self.assertRaises(ModelExecutionError) as raised:
                        run_model_call(
                            "risk_manager", selection,
                            Mock(side_effect=ModelExecutionError(secret)),
                        )
                    self.assertNotIn(secret, str(raised.exception))

                state = build_initial_state()
                state["models_used"] = [model_use_record("risk_manager", selection)]
                serialized = checkpointer.serde.dumps_typed(state)
                self.assertNotIn(secret, str(checkpointer.serde.loads_typed(serialized)))

    def test_structured_missing_output_and_retry_preserve_safety(self):
        from portfolio_manager import _invoke_pm_structured

        for provider in ("anthropic", "google"):
            with self.subTest(provider=provider):
                selection = ModelSelection(provider=provider, model="test-model", temperature=0)
                client = Mock()
                raw = AIMessage(content="private content")
                parser = Mock()
                client.with_structured_output.return_value = mocked_structured_pipeline(raw, parser)
                model = bind_structured_output(
                    client, ProviderTestOutput, "portfolio_manager", selection,
                )
                client.with_structured_output.assert_called_once_with(
                    ProviderTestOutput, include_raw=True,
                )
                parser.return_value = {"raw": raw, "parsed": None, "parsing_error": None}
                with self.assertRaises(ModelExecutionError) as raised:
                    run_model_call("portfolio_manager", selection, lambda: model.invoke("test"))
                self.assertIn("aucun résultat retourné", str(raised.exception))
                self.assertNotIn("private content", str(raised.exception))

                try:
                    ProviderTestOutput.model_validate({"action": "PRIVATE-INVALID"})
                except ValidationError as error:
                    invalid = error
                parser.side_effect = [
                    {"raw": raw, "parsed": None, "parsing_error": invalid},
                    {"raw": raw, "parsed": ProviderTestOutput(action=2), "parsing_error": None},
                ]
                decision = run_model_call(
                    "portfolio_manager", selection,
                    lambda: _invoke_pm_structured(model, ProviderTestOutput, [], {}),
                    validation_schema=ProviderTestOutput,
                )
                self.assertEqual(decision.action, 2)
                self.assertNotIn("PRIVATE-INVALID", str(parser.call_args))

    def test_incompatible_structured_pipeline_fails_closed(self):
        selection = ModelSelection(provider="anthropic", model="test-model", temperature=0)
        with self.assertRaises(ModelExecutionError) as raised:
            run_model_call(
                "risk_manager", selection,
                lambda: bind_structured_output(Mock(), ProviderTestOutput, "risk_manager", selection),
            )
        self.assertIn("avant son décodage", str(raised.exception))

    def test_asset_selector_binds_per_node_without_persisting_raw_response(self):
        private = "PRIVATE-RAW-RESPONSE"
        for provider in ("anthropic", "google"):
            with self.subTest(provider=provider):
                selection = ModelSelection(provider=provider, model="test-model", temperature=0)
                client = Mock()
                raw = AIMessage(content=private)
                parser = Mock(return_value={
                    "raw": raw,
                    "parsed": AssetChoice(nom_actif="Test", ticker_symbol="TEST", raison="Test"),
                    "parsing_error": None,
                })
                client.with_structured_output.return_value = mocked_structured_pipeline(raw, parser)
                with patch("agent_trader.create_llm", return_value=client), \
                     patch("agent_trader.resolve_model_config", return_value=selection):
                    updates = asset_selector_node(build_initial_state(), {})
                client.with_structured_output.assert_called_once_with(AssetChoice, include_raw=True)
                self.assertEqual(updates["ticker_symbol"], "TEST")
                self.assertNotIn(private, str(updates))
                restored = checkpointer.serde.loads_typed(checkpointer.serde.dumps_typed(updates))
                self.assertNotIn(private, str(restored))

    def test_portfolio_manager_model_can_be_selected(self):
        config = {
            "configurable": {
                "model_config": {
                    "portfolio_manager": {
                        "provider": "openai",
                        "model": "pm-model",
                        "temperature": 0.1,
                    }
                }
            }
        }
        with patch("agent_trader._provider_integration_installed", return_value=True):
            selection = resolve_model_config("portfolio_manager", config)
        self.assertEqual(selection.model, "pm-model")

    def test_missing_override_uses_role_default(self):
        with patch("agent_trader._provider_integration_installed", return_value=True):
            selection = resolve_model_config("risk_manager")

        self.assertEqual(selection.model_dump(), MODEL_CONFIG["risk_manager"])

    def test_asset_selector_preserves_legacy_specialist_override(self):
        specialist = {"provider": "openai", "model": "legacy-model", "temperature": 0.1}
        config = {"configurable": {"model_config": {"investment_specialist": specialist}}}
        with patch("agent_trader._provider_integration_installed", return_value=True):
            self.assertEqual(resolve_model_config("asset_selector", config).model, "legacy-model")
            self.assertEqual(normalize_model_config(config["configurable"]["model_config"])["asset_selector"], specialist)

    def test_model_errors_include_role_without_leaking_provider_message(self):
        selection = ModelSelection(provider="openai", model="model-x", temperature=0)
        operation = Mock(side_effect=ValueError("incompatible; test-secret"))
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-secret"}):
            with self.assertRaises(ModelExecutionError) as raised:
                run_model_call("risk_manager", selection, operation)
        self.assertIn("risk_manager", str(raised.exception))
        self.assertIn("model-x", str(raised.exception))
        self.assertIn("ValueError", str(raised.exception))
        self.assertNotIn("test-secret", str(raised.exception))
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-secret"}):
            with self.assertRaises(ValueError) as rejected:
                normalize_model_config({"risk_manager": {
                    "provider": "openai", "model": "test-secret", "temperature": 0.0,
                }})
        self.assertNotIn("test-secret", str(rejected.exception))

    def test_session_credentials_override_environment_and_partition_client_cache(self):
        factory = Mock(side_effect=lambda **kwargs: object())
        with patch.dict(os.environ, {"OPENAI_API_KEY": "environment-secret"}), \
             patch("agent_trader._provider_integration_installed", return_value=True), \
             patch.dict(sys.modules, {
                 "langchain_openai": module_with_attributes(
                     "langchain_openai",
                     ChatOpenAI=factory,
                 )
             }):
            with session_override_context(
                {"OPENAI_API_KEY": "session-secret-one"},
                local_url_validator=_validated_local_base_url,
            ):
                first = create_llm("openai", "test-model")
                self.assertEqual(_provider_api_key("openai"), "session-secret-one")
            with session_override_context(
                {"OPENAI_API_KEY": "session-secret-two"},
                local_url_validator=_validated_local_base_url,
            ):
                second = create_llm("openai", "test-model")
                self.assertEqual(_provider_api_key("openai"), "session-secret-two")

        self.assertIsNot(first, second)
        self.assertEqual(factory.call_count, 2)

    def test_session_local_endpoint_partitions_client_cache(self):
        factory = Mock(side_effect=lambda **kwargs: object())
        endpoints = (
            "http://127.0.0.1:8001/v1",
            "http://127.0.0.1:8002/v1",
        )
        with patch("agent_trader._provider_integration_installed", return_value=True), \
             patch.dict(sys.modules, {
                 "langchain_openai": module_with_attributes(
                     "langchain_openai",
                     ChatOpenAI=factory,
                 )
             }), patch(
                 "openai.DefaultHttpxClient",
                 return_value=object(),
             ), patch(
                 "openai.DefaultAsyncHttpxClient",
                 return_value=object(),
             ):
            clients = []
            for endpoint in endpoints:
                with session_override_context(
                    {"LOCAL_LLM_BASE_URL": endpoint},
                    local_url_validator=_validated_local_base_url,
                ):
                    clients.append(create_llm("local", "local-model"))

        self.assertIsNot(clients[0], clients[1])
        self.assertEqual(factory.call_count, 2)

    def test_local_endpoint_override_uses_runtime_loopback_validation(self):
        private_endpoint = "https://private.example/v1"
        with self.assertRaises(CredentialStoreError) as raised:
            validate_credential_values(
                {"LOCAL_LLM_BASE_URL": private_endpoint},
                local_url_validator=_validated_local_base_url,
            )
        self.assertNotIn(private_endpoint, str(raised.exception))

    def test_session_secrets_and_endpoint_are_absent_from_diagnostics_and_usage(self):
        secret = "session-private-api-token"
        endpoint = "http://127.0.0.1:11434/v1"
        selection = ModelSelection(provider="local", model="llama3.2", temperature=0.0)
        with session_override_context(
            {
                "OPENAI_API_KEY": secret,
                "LOCAL_LLM_BASE_URL": endpoint,
            },
            local_url_validator=_validated_local_base_url,
        ):
            with self.assertRaises(ModelExecutionError) as raised:
                run_model_call(
                    "risk_manager",
                    selection,
                    Mock(side_effect=RuntimeError(f"{secret} {endpoint}")),
                )
            usage = model_use_record("risk_manager", selection)

        self.assertNotIn(secret, str(raised.exception))
        self.assertNotIn(endpoint, str(raised.exception))
        self.assertNotIn(secret, str(usage))
        self.assertNotIn(endpoint, str(usage))

    def test_empty_results_and_malformed_provider_errors_are_sanitized(self):
        selection = ModelSelection(provider="openai", model="model-x", temperature=0)
        for error in (
            AttributeError("private response"),
            KeyError("private field"),
            IndexError("private index"),
        ):
            with self.subTest(error=type(error).__name__):
                with self.assertRaises(ModelExecutionError) as raised:
                    run_model_call("risk_manager", selection, Mock(side_effect=error))
                self.assertIn(type(error).__name__, str(raised.exception))
                self.assertNotIn("private", str(raised.exception))
        with self.assertRaises(ModelExecutionError) as raised:
            run_model_call("risk_manager", selection, lambda: None)
        self.assertIn("aucun résultat retourné", str(raised.exception))

    def test_validation_diagnostic_masks_inputs_unknown_locations_and_custom_messages(self):
        secret = "PRIVATE-SECRET"

        class Output(BaseModel):
            model_config = ConfigDict(extra="forbid")
            action: str

            @field_validator("action")
            @classmethod
            def validate_action(cls, value):
                raise ValueError(f"Entrée privée : {value}")

        try:
            Output.model_validate({"action": secret, secret: secret})
        except ValidationError as error:
            validation = error
        selection = ModelSelection(provider="openai", model="model-x", temperature=0)
        with self.assertRaises(ModelExecutionError) as raised:
            run_model_call("portfolio_manager", selection, Mock(side_effect=validation), validation_schema=Output)
        diagnostic = str(raised.exception)
        for expected in ("portfolio_manager", "openai/model-x", "ValidationError", "Output",
                         "action", "value_error", "<champ_non_reconnu>", "extra_forbidden"):
            self.assertIn(expected, diagnostic)
        self.assertNotIn(secret, diagnostic)
        self.assertNotIn("Entrée privée", diagnostic)

    def test_length_error_reports_only_safe_numeric_usage(self):
        secret = "PRIVATE-COMPLETION-SECRET"
        selection = ModelSelection(provider="openai", model="model-x", temperature=0)
        usages = (
            (SimpleNamespace(prompt_tokens=123, completion_tokens=456, total_tokens=579),
             ("prompt_tokens=123", "completion_tokens=456", "total_tokens=579")),
            (None, ()),
            (SimpleNamespace(prompt_tokens=secret, completion_tokens=True, total_tokens=-1), ()),
        )
        for usage, expected in usages:
            with self.subTest(usage=usage):
                completion = SimpleNamespace(usage=usage, content=secret)
                error = openai.LengthFinishReasonError(completion=completion)
                error.args = (secret,)
                for wrapped in (False, True):
                    if wrapped:
                        outer = OutputParserException(secret, llm_output=secret)
                        outer.__cause__ = error
                        failure = outer
                    else:
                        failure = error
                    with patch.dict("os.environ", {"OPENAI_API_KEY": secret}), \
                         self.assertRaises(ModelExecutionError) as raised:
                        run_model_call("investment_specialist", selection, Mock(side_effect=failure))
                    text = str(raised.exception)
                    for part in ("investment_specialist", "openai/model-x", "LengthFinishReasonError",
                                 "tronquée", *expected):
                        self.assertIn(part, text)
                    self.assertNotIn(secret, text)
                    if not expected:
                        self.assertNotIn("prompt_tokens=", text)
                        self.assertNotIn("completion_tokens=", text)
                        self.assertNotIn("total_tokens=", text)

    def test_length_finish_reason_on_raw_message_is_not_treated_as_success(self):
        selection = ModelSelection(provider="openai", model="model-x", temperature=0)
        message = AIMessage(
            content="PRIVATE-COMPLETION-SECRET",
            response_metadata={"finish_reason": "length",
                               "token_usage": {"prompt_tokens": 40, "completion_tokens": 60,
                                               "total_tokens": 100}},
        )
        with self.assertRaises(ModelExecutionError) as raised:
            run_model_call("investment_specialist", selection, lambda: message)
        text = str(raised.exception)
        self.assertIn("tronquée", text)
        self.assertIn("finish_reason=length", text)
        self.assertIn("completion_tokens=60", text)
        self.assertNotIn(message.content, text)
        usage_only = AIMessage(
            content="private",
            response_metadata={"finish_reason": "length"},
            usage_metadata={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        )
        with self.assertRaises(ModelExecutionError) as raised:
            run_model_call("investment_specialist", selection, lambda: usage_only)
        self.assertIn("prompt_tokens=1", str(raised.exception))
        self.assertIn("completion_tokens=2", str(raised.exception))
        complete = AIMessage(content="ok", response_metadata={"finish_reason": "stop"})
        self.assertIs(run_model_call("investment_specialist", selection, lambda: complete), complete)
        for metadata, reason in (
            ({"stop_reason": "max_tokens"}, "stop_reason=max_tokens"),
            ({"finish_reason": "MAX_TOKENS"}, "finish_reason=MAX_TOKENS"),
            ({"normalized_finish_reason": "length"}, "finish_reason=length"),
        ):
            with self.subTest(metadata=metadata):
                truncated = AIMessage(
                    content="PRIVATE-TRUNCATED-CONTENT",
                    response_metadata=metadata,
                )
                with self.assertRaises(ModelExecutionError) as raised:
                    run_model_call("investment_specialist", selection, lambda: truncated)
                self.assertIn(reason, str(raised.exception))
                self.assertNotIn(truncated.content, str(raised.exception))

    def test_per_role_override_accepts_new_model_id_and_normalizes_provider(self):
        config = {
            "configurable": {
                "model_config": {
                    "risk_manager": {
                        "provider": " OPENAI ",
                        "model": "future-model-id",
                        "temperature": 0.3,
                    }
                }
            }
        }
        with patch("agent_trader._provider_integration_installed", return_value=True):
            selection = resolve_model_config("risk_manager", config)

        self.assertEqual(
            selection.model_dump(),
            {
                "provider": "openai",
                "model": "future-model-id",
                "temperature": 0.3,
            },
        )

    def test_explicit_unavailable_provider_does_not_fall_back(self):
        config = {
            "configurable": {
                "model_config": {
                    "risk_manager": {
                        "provider": "google",
                        "model": "future-model",
                        "temperature": 0.0,
                    }
                }
            }
        }
        with patch("agent_trader._provider_integration_installed", return_value=False):
            with self.assertRaisesRegex(ValueError, "n'est pas installée"):
                resolve_model_config("risk_manager", config)

    def test_invalid_roles_and_extra_model_settings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Rôles LLM"):
            normalize_model_config({"unknown_agent": {}})

        config = {
            "risk_manager": {
                **MODEL_CONFIG["risk_manager"],
                "api_key": "must-not-be-accepted",
            }
        }
        with patch("agent_trader._provider_integration_installed", return_value=True):
            with self.assertRaises(ValueError):
                normalize_model_config(config)

    def test_ui_provider_list_only_contains_installed_integrations(self):
        with patch(
            "agent_trader._provider_integration_installed",
            side_effect=lambda provider: provider in {"openai", "google", "local"},
        ):
            providers = get_available_model_providers()

        self.assertEqual(providers, ("openai", "google", "local"))

    def test_new_provider_factories_use_explicit_timeout_and_disable_retries(self):
        openai_factory = Mock(side_effect=lambda **kwargs: object())
        anthropic_factory = Mock(side_effect=lambda **kwargs: object())
        google_factory = Mock(side_effect=lambda **kwargs: object())
        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "test-openai-key",
            "ANTHROPIC_API_KEY": "test-anthropic-key",
            "GOOGLE_API_KEY": "test-google-key",
            "LOCAL_LLM_BASE_URL": "http://127.0.0.1:11434/v1/",
        }, clear=False), patch(
            "agent_trader._provider_integration_installed", return_value=True,
        ), patch.dict(sys.modules, {
            "langchain_openai": module_with_attributes(
                "langchain_openai", ChatOpenAI=openai_factory,
            ),
            "langchain_anthropic": module_with_attributes(
                "langchain_anthropic", ChatAnthropic=anthropic_factory,
            ),
            "langchain_google_genai": module_with_attributes(
                "langchain_google_genai", ChatGoogleGenerativeAI=google_factory,
            ),
        }), patch(
            "openai.DefaultHttpxClient", return_value=object(),
        ) as sync_http_factory, patch(
            "openai.DefaultAsyncHttpxClient", return_value=object(),
        ) as async_http_factory:
            create_llm("openai", "gpt-4o-mini", 0.1)
            create_llm("anthropic", "claude-haiku-4-5", 0.2)
            create_llm("google", "gemini-flash", 0.3)
            create_llm("local", "llama3.2", 0.4)
            create_llm("local_openai", "local-model", 0.4)

        self.assertEqual(openai_factory.call_args_list[0].kwargs, {
            "model": "gpt-4o-mini", "temperature": 0.1,
            "api_key": "test-openai-key", "timeout": 30.0, "max_retries": 0,
        })
        self.assertEqual(anthropic_factory.call_args.kwargs, {
            "model": "claude-haiku-4-5", "temperature": 0.2,
            "api_key": "test-anthropic-key", "timeout": 30.0, "max_retries": 0,
        })
        self.assertEqual(google_factory.call_args.kwargs, {
            "model": "gemini-flash", "temperature": 0.3,
            "google_api_key": "test-google-key", "timeout": 30.0, "max_retries": 1,
        })
        self.assertEqual(openai_factory.call_args_list[1].kwargs, {
            "model": "llama3.2", "temperature": 0.4,
            "base_url": "http://127.0.0.1:11434/v1",
            "api_key": "local-no-key-needed", "timeout": 30.0, "max_retries": 0,
            "http_client": sync_http_factory.return_value,
            "http_async_client": async_http_factory.return_value,
            "openai_proxy": None, "organization": None,
        })
        self.assertEqual(openai_factory.call_args_list[2].kwargs, {
            "model": "local-model", "temperature": 0.4,
            "base_url": "http://localhost:1234/v1",
            "api_key": "local-no-key-needed", "timeout": 30.0, "max_retries": 0,
            "http_client": sync_http_factory.return_value,
            "http_async_client": async_http_factory.return_value,
            "openai_proxy": None, "organization": None,
        })
        for call in sync_http_factory.call_args_list:
            self.assertFalse(call.kwargs["follow_redirects"])
            self.assertFalse(call.kwargs["trust_env"])
            headers = {
                "OpenAI-Organization": "inherited-org",
                "OpenAI-Project": "inherited-project",
                "Other": "preserved",
            }
            call.kwargs["event_hooks"]["request"][0](SimpleNamespace(headers=headers))
            self.assertEqual(headers, {"Other": "preserved"})
        for call in async_http_factory.call_args_list:
            self.assertFalse(call.kwargs["follow_redirects"])
            self.assertFalse(call.kwargs["trust_env"])
            self.assertEqual(len(call.kwargs["event_hooks"]["request"]), 1)
            headers = {
                "OpenAI-Organization": "inherited-org",
                "OpenAI-Project": "inherited-project",
            }
            asyncio.run(call.kwargs["event_hooks"]["request"][0](
                SimpleNamespace(headers=headers)
            ))
            self.assertEqual(headers, {})

    def test_ollama_uses_native_url_validation_and_explicit_timeout(self):
        captured = {}

        def ollama_factory(*, model, temperature, base_url, client_kwargs):
            captured.update(
                model=model,
                temperature=temperature,
                base_url=base_url,
                client_kwargs=client_kwargs,
            )
            return object()

        with patch(
            "agent_trader._provider_integration_installed", return_value=True,
        ), patch.dict(sys.modules, {
            "langchain_ollama": module_with_attributes(
                "langchain_ollama", ChatOllama=ollama_factory,
            ),
        }):
            create_llm("ollama", "llama3.2")
            self.assertIsNone(get_model_provider_configuration_error(
                "ollama", base_url="http://localhost:11434",
            ))
            self.assertIn("sans chemin", get_model_provider_configuration_error(
                "ollama", base_url="http://localhost:11434/v1",
            ))

        self.assertEqual(captured["base_url"], "http://localhost:11434")
        self.assertEqual(captured["client_kwargs"], {"timeout": 30.0})

    def test_ollama_without_timeout_support_reports_issue_without_hiding_provider(self):
        class OllamaWithoutTimeout:
            pass

        with patch(
            "agent_trader._provider_integration_installed",
            side_effect=lambda provider: provider == "ollama",
        ), patch.dict(sys.modules, {
            "langchain_ollama": module_with_attributes(
                "langchain_ollama", ChatOllama=OllamaWithoutTimeout,
            ),
        }):
            configuration_error = get_model_provider_configuration_error("ollama")
            providers = get_available_model_providers()

        self.assertIn("délai d'attente explicite", configuration_error)
        self.assertEqual(providers, ("ollama",))

    def test_provider_setup_failures_are_explicit_without_revealing_secrets_or_urls(self):
        endpoint = "http://user:private-pass@203.0.113.8/v1?token=private-token"
        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "",
            "ANTHROPIC_API_KEY": "",
            "GOOGLE_API_KEY": "",
            "GEMINI_API_KEY": "",
            "LOCAL_LLM_BASE_URL": endpoint,
        }, clear=False), patch(
            "agent_trader._provider_integration_installed", return_value=True,
        ):
            for provider in ("openai", "anthropic", "google", "local"):
                with self.subTest(provider=provider):
                    with self.assertRaises(ModelConfigurationError) as raised:
                        create_llm(provider, "model-x")
                    self.assertNotIn(endpoint, str(raised.exception))
                    self.assertNotIn("private-pass", str(raised.exception))
                    self.assertNotIn("private-token", str(raised.exception))
            self.assertIn("LOCAL_LLM_BASE_URL", get_model_provider_configuration_error("local"))
            self.assertIsNone(get_model_provider_configuration_error(
                "local", base_url="http://localhost:11434/v1",
            ))

        with patch.dict(os.environ, {"LOCAL_LLM_BASE_URL": ""}, clear=False), patch(
            "agent_trader._provider_integration_installed", return_value=True,
        ):
            with self.assertRaisesRegex(ModelConfigurationError, "absente"):
                create_llm("local", "llama3.2")

        with patch("agent_trader._provider_integration_installed", return_value=False):
            with self.assertRaisesRegex(ModelConfigurationError, "n'est pas installée"):
                create_llm("anthropic", "model-x")

    def test_models_used_keeps_local_endpoint_out_of_msgpack_state(self):
        endpoint = "http://127.0.0.1:11434/v1"
        secret = "session-private-local-key"
        with session_override_context(
            {
                "LOCAL_LLM_BASE_URL": endpoint,
                "OPENAI_API_KEY": secret,
            },
            local_url_validator=_validated_local_base_url,
        ):
            state = build_initial_state()
            state["models_used"] = [
                model_use_record(
                    "risk_manager",
                    ModelSelection(provider="local", model="llama3.2", temperature=0.0),
                )
            ]
            restored = checkpointer.serde.loads_typed(
                checkpointer.serde.dumps_typed(state)
            )

        self.assertEqual(restored["models_used"][0]["provider"], "local")
        self.assertNotIn(endpoint, str(restored["models_used"]))
        self.assertNotIn(secret, str(restored["models_used"]))
        self.assertNotIn("base_url", restored["models_used"][0])

    def test_provider_sdk_diagnostic_redacts_error_text_and_endpoint(self):
        endpoint = "http://127.0.0.1:11434/v1"
        secret = "private-provider-token"
        selection = ModelSelection(
            provider="anthropic", model="claude-haiku-4-5", temperature=0.0,
        )
        with self.assertRaises(ModelExecutionError) as raised:
            run_model_call(
                "risk_manager",
                selection,
                Mock(side_effect=httpx.ConnectError(f"failed at {endpoint}: {secret}")),
            )
        self.assertIn("ConnectError", str(raised.exception))
        self.assertNotIn(endpoint, str(raised.exception))
        self.assertNotIn(secret, str(raised.exception))

    def test_model_client_cache_reuses_only_identical_settings(self):
        _create_llm_cached.cache_clear()
        settings = {
            "OPENAI_API_KEY": "test-key",
            "OPENAI_BASE_URL": "https://api-a.example",
            "OPENAI_ORG_ID": "org-a",
            "OPENAI_PROJECT_ID": "project-a",
            "HTTPS_PROXY": "http://proxy-a.example:8080",
        }
        with patch.dict(os.environ, settings, clear=False), patch(
            "agent_trader._provider_integration_installed", return_value=True,
        ):
            with patch("langchain_openai.ChatOpenAI") as factory:
                from agent_trader import create_llm

                factory.side_effect = lambda **kwargs: object()
                first = create_llm("openai", "model-a", 0.2)
                same_settings = create_llm("openai", "model-a", 0.2)
                different_temperature = create_llm("openai", "model-a", 0.1)
                for changed_setting, value in (
                    ("OPENAI_BASE_URL", "https://api-b.example"),
                    ("OPENAI_ORG_ID", "org-b"),
                    ("OPENAI_PROJECT_ID", "project-b"),
                    ("HTTPS_PROXY", "http://proxy-b.example:8080"),
                ):
                    with patch.dict(os.environ, {changed_setting: value}):
                        create_llm("openai", "model-a", 0.2)

        self.assertIs(first, same_settings)
        self.assertIsNot(first, different_temperature)
        self.assertEqual(factory.call_count, 6)

    def test_model_usage_metadata_is_msgpack_serializable(self):
        state = build_initial_state()
        usage = [
            {
                "role": "risk_manager",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "temperature": 0.0,
            }
        ]
        state["models_used"] = usage
        self.assertNotIn("model_config", state)
        serialized = checkpointer.serde.dumps_typed(state)
        restored = checkpointer.serde.loads_typed(serialized)

        self.assertEqual(restored["models_used"], usage)


if __name__ == "__main__":
    unittest.main(verbosity=2)
