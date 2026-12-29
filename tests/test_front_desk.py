import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_core.messages import AIMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from agent_trader import MODEL_CONFIG, build_asset_context, build_initial_state, normalize_model_config
from economic_assumptions import EconomicAssumptions, load_economic_assumptions
from front_desk import (
    FrontDeskDecision,
    apply_confirmed_strategy_changes,
    format_paper_state,
    get_strategy_overview,
    interpret_front_desk_request,
    preview_strategy_changes,
)
from portfolio_manager import (
    InvestmentPolicy,
    PortfolioMandateDecision,
    PortfolioManagerDecision,
    PortfolioSnapshot,
    build_pm_prompt,
    load_investment_policy,
    run_pm_mandate,
)


class TestFrontDeskContracts(unittest.TestCase):
    def test_openai_tool_schema_has_typed_values_and_required_closed_objects(self):
        tool = convert_to_openai_tool(FrontDeskDecision, strict=True)
        schema = tool["function"]["parameters"]

        def verify(node):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    properties = node.get("properties")
                    self.assertIsInstance(properties, dict)
                    self.assertTrue(properties)
                    self.assertFalse(node.get("additionalProperties", True))
                    self.assertEqual(set(node.get("required", [])), set(properties))
                for value in node.values():
                    verify(value)
            elif isinstance(node, list):
                for value in node:
                    verify(value)

        verify(schema)
        change = schema["properties"]["strategy_changes"]["items"]
        for field in ("before", "after"):
            self.assertEqual(
                {item["type"] for item in change["properties"][field]["anyOf"]},
                {"string", "integer", "number", "null"},
            )
        self.assertTrue(tool["function"]["strict"])

    def test_strategy_change_supports_scalars_but_not_free_objects_or_booleans(self):
        for value in ("Prudent", 3, 0.02, None):
            with self.subTest(value=value):
                decision = FrontDeskDecision(
                    intent="MODIFIER_STRATEGIE", response="Modification proposée.",
                    strategy_changes=[{
                        "scope": "policy", "field": "max_open_positions",
                        "before": value, "after": value,
                    }],
                )
                self.assertEqual(decision.strategy_changes[0].before, value)
        for value in ({"untrusted": "object"}, True):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                FrontDeskDecision(
                    intent="MODIFIER_STRATEGIE", response="Modification proposée.",
                    strategy_changes=[{
                        "scope": "policy", "field": "max_open_positions",
                        "before": value, "after": 1,
                    }],
                )

    def test_strategy_variants_normalize_and_keep_confirmation_and_stale_checks(self):
        variants = (
            {"policy_changes": {"max_candidates": {"before": 3, "after": 2}}},
            {"policy_changes": [{"key": "max_candidates", "before": 3, "value": 2}]},
            {"strategy_changes": [{"key": "max_candidates", "before": 3, "value": 2}]},
        )
        with tempfile.TemporaryDirectory() as directory:
            policy_path = Path(directory) / "policy.json"
            original = load_investment_policy().model_dump(mode="json")
            original["max_candidates_per_mandate"] = 3
            policy_path.write_text(InvestmentPolicy.model_validate(original).model_dump_json(), encoding="utf-8")
            for variant in variants:
                with self.subTest(variant=variant):
                    decision = FrontDeskDecision.model_validate({
                        "intent": "MODIFIER_STRATEGIE", "response": "À confirmer.",
                        "user_guidance": "Limiter les candidats à deux.", **variant,
                    })
                    self.assertEqual(len(decision.strategy_changes), 1)
                    self.assertEqual(decision.strategy_changes[0].field, "max_candidates_per_mandate")
                    self.assertEqual(decision.policy_changes, [])
                    preview = preview_strategy_changes(decision.strategy_changes, policy_path=policy_path)
                    self.assertEqual((preview["diff"][0]["before"], preview["diff"][0]["after"]), (3, 2))
                    with self.assertRaisesRegex(ValueError, "confirmation humaine"):
                        apply_confirmed_strategy_changes(decision.strategy_changes, confirmed=False, policy_path=policy_path)
                    self.assertEqual(load_investment_policy(policy_path).max_candidates_per_mandate, 3)
            apply_confirmed_strategy_changes(decision.strategy_changes, confirmed=True, policy_path=policy_path)
            self.assertEqual(load_investment_policy(policy_path).max_candidates_per_mandate, 2)
            with self.assertRaisesRegex(ValueError, "ne correspond plus"):
                apply_confirmed_strategy_changes(decision.strategy_changes, confirmed=True, policy_path=policy_path)

    def test_strategy_economic_variants_and_unknown_or_empty_changes(self):
        decision = FrontDeskDecision.model_validate({
            "intent": "MODIFIER_STRATEGIE", "response": "À confirmer.",
            "user_guidance": "Ajuster les frais.",
            "strategy_changes": [{"key": "fixed_fee_per_execution", "before": 0.0, "value": 2.0}],
        })
        self.assertEqual(decision.strategy_changes[0].scope, "economic")
        with tempfile.TemporaryDirectory() as directory:
            economic_path = Path(directory) / "economic.json"
            economic_path.write_text(EconomicAssumptions().model_dump_json(), encoding="utf-8")
            preview = preview_strategy_changes(decision.strategy_changes, economic_path=economic_path)
            self.assertEqual(preview["diff"][0]["after"], 2.0)
            with self.assertRaisesRegex(ValueError, "confirmation humaine"):
                apply_confirmed_strategy_changes(decision.strategy_changes, confirmed=False, economic_path=economic_path)
            self.assertEqual(load_economic_assumptions(economic_path).fixed_fee_per_execution, 0)
        invalid = (
            {"policy_changes": {}},
            {"policy_changes": {"unknown": {"before": 3, "after": 2}}},
            {"strategy_changes": [{"scope": "economic", "field": "unknown", "before": 0, "after": 2}]},
            {"policy_changes": [{"scope": "economic", "field": "fixed_fee_per_execution", "before": 0, "after": 2}]},
            {"policy_changes": {"unknown": {"field": "max_candidates", "before": 3, "after": 2}}},
            {"policy_changes": {"max_candidates": 2}},
        )
        for variant in invalid:
            with self.subTest(variant=variant), self.assertRaises(ValidationError):
                FrontDeskDecision.model_validate({
                    "intent": "MODIFIER_STRATEGIE", "response": "À confirmer.", **variant,
                })

    def test_gpt4o_policy_change_tool_call_accepts_guidance(self):
        args = {
            "intent": "MODIFIER_STRATEGIE", "response": "Modification proposée.",
            "target": None, "ticker": None, "proposal_id": None,
            "user_guidance": "Limiter les candidats à deux.", "strategy_changes": [],
            "policy_changes": [{
                "scope": "policy", "field": "max_candidates_per_mandate", "before": 3, "after": 2,
            }],
        }
        message = AIMessage(content="", tool_calls=[{
            "name": "FrontDeskDecision", "args": args, "id": "call_1", "type": "tool_call",
        }])
        parser = PydanticToolsParser(tools=[FrontDeskDecision], first_tool_only=True)
        model = Mock()
        model.with_structured_output.return_value.invoke.side_effect = lambda *a, **k: parser.invoke(message)
        config = {"configurable": {"model_config": {
            "front_desk": {"provider": "openai", "model": "gpt-4o", "temperature": 0.0},
        }}}
        with patch("agent_trader.create_llm", return_value=model):
            decision, record = interpret_front_desk_request("Limiter les candidats à deux.", config)
        self.assertEqual(decision.strategy_changes[0].after, 2)
        self.assertEqual(decision.user_guidance, args["user_guidance"])
        self.assertEqual(record["model"], "gpt-4o")
        model.with_structured_output.assert_called_once_with(
            FrontDeskDecision, method="function_calling", strict=True,
        )

    def test_confirmable_economic_assumptions_are_loaded_into_workflow_context(self):
        assumptions = EconomicAssumptions(
            fixed_fee_per_execution=2.0,
            minimum_trade_notional=50.0,
        )
        snapshot = {
            "initial_capital": 500.0,
            "equity": 500.0,
            "cash_available": 500.0,
            "base_currency": "EUR",
        }
        with patch("agent_trader.get_snapshot", return_value=snapshot), patch(
            "agent_trader.risk_allocations_from_snapshot", return_value={"LOW": 0.0, "MEDIUM": 0.0, "HIGH": 0.0},
        ), patch("agent_trader.load_economic_assumptions", return_value=assumptions):
            context = build_asset_context()
        self.assertEqual(context["fixed_fee_per_execution"], 2.0)
        self.assertEqual(context["minimum_trade_notional"], 50.0)

    def test_decision_intents_and_required_routing_fields(self):
        consultation = FrontDeskDecision(intent="CONSULTER_ETAT", response="Voici la stratégie.")
        analysis = FrontDeskDecision(
            intent="ANALYSER_ACTIF", response="Analyse proposée.", ticker="aapl",
            user_guidance="Examiner les risques de liquidité.",
        )
        pm_route = FrontDeskDecision(
            intent="ORIENTER_REPROPOSITION", response="Revue proposée.", target="PM", proposal_id=4,
        )
        strategy_change = FrontDeskDecision(
            intent="MODIFIER_STRATEGIE", response="Aperçu à confirmer.",
            strategy_changes=[{
                "scope": "policy", "field": "strategy_bias",
                "before": "Rendement / Trading", "after": "Préservation du capital",
            }],
        )
        self.assertEqual(consultation.intent, "CONSULTER_ETAT")
        self.assertEqual(analysis.ticker, "AAPL")
        self.assertEqual(pm_route.proposal_id, 4)
        self.assertEqual(strategy_change.strategy_changes[0].field, "strategy_bias")
        for invalid in (
            {"intent": "ANALYSER_ACTIF", "response": "Analyse"},
            {"intent": "ORIENTER_REPROPOSITION", "response": "Revue"},
            {"intent": "CONSULTER_ETAT", "response": "État", "target": "PM"},
            {"intent": "MODIFIER_STRATEGIE", "response": "Change", "strategy_changes": []},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                FrontDeskDecision.model_validate(invalid)

    def test_reproposal_accepts_identifiers_infers_target_and_parses_gpt4o_tool_call(self):
        for values, expected in (
            ({"proposal_id": 4}, "PM"),
            ({"ticker": "aapl"}, "SPECIALIST"),
            ({"target_role": "PM", "ticker": "aapl", "proposal_id": 4}, "PM"),
        ):
            with self.subTest(values=values):
                decision = FrontDeskDecision.model_validate({
                    "intent": "ORIENTER_REPROPOSITION", "response": "À confirmer.",
                    "user_guidance": "Réévaluer.", **values,
                })
                self.assertEqual(decision.target, expected)
        tool_args = {
            "intent": "ORIENTER_REPROPOSITION", "response": "Revue proposée.",
            "target": "PM", "ticker": "AAPL", "proposal_id": 4,
            "user_guidance": "Réévaluer.", "strategy_changes": [],
        }
        message = AIMessage(content="", tool_calls=[{
            "name": "FrontDeskDecision", "args": tool_args, "id": "call_1", "type": "tool_call",
        }])
        parser = PydanticToolsParser(tools=[FrontDeskDecision], first_tool_only=True)
        model = Mock()
        model.with_structured_output.return_value.invoke.side_effect = lambda *args, **kwargs: parser.invoke(message)
        config = {"configurable": {"model_config": {
            "front_desk": {"provider": "openai", "model": "gpt-4o", "temperature": 0.0},
        }}}
        with patch("agent_trader.create_llm", return_value=model):
            decision, record = interpret_front_desk_request("Réévalue AAPL, proposition 4.", config)
        self.assertEqual((decision.target, decision.ticker, decision.proposal_id), ("PM", "AAPL", 4))
        self.assertEqual(decision.user_guidance, "Réévalue AAPL, proposition 4.")
        self.assertEqual(record["model"], "gpt-4o")
        model.with_structured_output.assert_called_once_with(
            FrontDeskDecision, method="function_calling", strict=True,
        )

    def test_empty_paper_state_does_not_invent_currency(self):
        snapshot = PortfolioSnapshot(
            cash_available=0, base_currency=None, equity=500, total_capital=500,
            realized_pnl=0, portfolio_allocations={"LOW": 0, "MEDIUM": 0, "HIGH": 0},
            open_positions=[],
        )
        text = format_paper_state(snapshot, [])
        self.assertIn("0.00 non renseigné", text)
        self.assertIn("Positions ouvertes (0) :\nAucune.", text)
        self.assertIn("File PENDING non expirée (0) :\nAucune.", text)

    def test_strategy_overview_and_atomic_confirmed_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            policy_path = Path(directory) / "policy.json"
            economic_path = Path(directory) / "economic.json"
            policy_path.write_text(load_investment_policy().model_dump_json(), encoding="utf-8")
            economic_path.write_text(EconomicAssumptions().model_dump_json(), encoding="utf-8")
            overview = get_strategy_overview(policy_path=policy_path, economic_path=economic_path)
            self.assertIn("LOW", overview["risk_pocket_limits"])
            self.assertEqual(overview["non_weakening_controls"]["minimum_risk_reward"], 1.5)
            changes = [{
                "scope": "economic", "field": "fixed_fee_per_execution",
                "before": 0.0, "after": 2.5,
            }]
            preview = preview_strategy_changes(
                changes, policy_path=policy_path, economic_path=economic_path,
            )
            self.assertEqual(preview["diff"][0]["before"], 0.0)
            self.assertEqual(preview["diff"][0]["after"], 2.5)
            with self.assertRaisesRegex(ValueError, "confirmation humaine"):
                apply_confirmed_strategy_changes(
                    changes, confirmed=False, policy_path=policy_path, economic_path=economic_path,
                )
            self.assertEqual(load_economic_assumptions(economic_path).fixed_fee_per_execution, 0)
            apply_confirmed_strategy_changes(
                changes, confirmed=True, policy_path=policy_path, economic_path=economic_path,
            )
            self.assertEqual(load_economic_assumptions(economic_path).fixed_fee_per_execution, 2.5)

    def test_strategy_diff_is_current_strict_and_cannot_weaken_risk(self):
        with tempfile.TemporaryDirectory() as directory:
            policy_path = Path(directory) / "policy.json"
            economic_path = Path(directory) / "economic.json"
            policy_path.write_text(load_investment_policy().model_dump_json(), encoding="utf-8")
            economic_path.write_text(EconomicAssumptions().model_dump_json(), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ne correspond plus"):
                preview_strategy_changes([{
                    "scope": "policy", "field": "strategy_bias",
                    "before": "autre valeur", "after": "Prudent",
                }], policy_path=policy_path, economic_path=economic_path)
            with self.assertRaises(ValidationError):
                preview_strategy_changes([{
                    "scope": "economic", "field": "max_trade_loss_pct",
                    "before": 0.02, "after": 0.03,
                }], policy_path=policy_path, economic_path=economic_path)
            with self.assertRaisesRegex(ValueError, "qu'un fichier"):
                preview_strategy_changes([
                    {"scope": "policy", "field": "strategy_bias", "before": "Rendement / Trading", "after": "Prudent"},
                    {"scope": "economic", "field": "fixed_fee_per_execution", "before": 0.0, "after": 1.0},
                ], policy_path=policy_path, economic_path=economic_path)

    def test_guidance_is_json_evidence_and_model_config_is_legacy_compatible(self):
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = FrontDeskDecision(
            intent="ANALYSER_ACTIF", response="Je peux lancer l'analyse.", ticker="AAPL",
            user_guidance="Évaluer les risques de change.",
        )
        old_model_config = {
            "portfolio_manager": MODEL_CONFIG["portfolio_manager"],
        }
        normalized = normalize_model_config(old_model_config)
        self.assertEqual(normalized["front_desk"]["model"], "gpt-4o-mini")
        with patch("agent_trader.create_llm", return_value=model):
            decision, record = interpret_front_desk_request(
                "Analyse AAPL, surtout les risques de change.", {"configurable": {"model_config": old_model_config}},
            )
        model.with_structured_output.assert_called_once_with(
            FrontDeskDecision, method="function_calling", strict=True,
        )
        messages = model.with_structured_output.return_value.invoke.call_args.args[0]
        payload = json.loads(messages[1].content)
        self.assertEqual(payload["user_message"], "Analyse AAPL, surtout les risques de change.")
        self.assertIn("ne lances jamais d'agent", messages[0].content)
        self.assertEqual(decision.ticker, "AAPL")
        self.assertEqual(decision.user_guidance, payload["user_message"])
        self.assertEqual(record["role"], "front_desk")

    def test_guidance_reaches_pm_as_separate_json_and_legacy_state_roundtrips(self):
        snapshot = PortfolioSnapshot(
            cash_available=500, base_currency="EUR", equity=500, total_capital=500,
            realized_pnl=0, portfolio_allocations={"LOW": 0, "MEDIUM": 0, "HIGH": 0},
            open_positions=[],
        )
        guidance = "Prioriser la diversification hors technologie."
        messages = build_pm_prompt(snapshot, [], user_guidance=guidance)
        payload = json.loads(messages[1].content)
        self.assertEqual(payload["user_guidance"], guidance)
        self.assertIn("user_guidance est un objectif", messages[0].content)
        serializer = JsonPlusSerializer()
        old_state = {"ticker_symbol": "AAPL", "investment_plan": ""}
        restored = serializer.loads_typed(serializer.dumps_typed(old_state))
        new_state = build_initial_state()
        new_state.update(restored)
        self.assertEqual(new_state["user_guidance"], "")

    def test_user_guidance_reaches_upstream_pm_mandate(self):
        snapshot = PortfolioSnapshot(
            cash_available=500, base_currency="EUR", equity=500, total_capital=500,
            realized_pnl=0, portfolio_allocations={"LOW": 0, "MEDIUM": 0, "HIGH": 0},
            open_positions=[],
        )
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = PortfolioMandateDecision(
            action="NE_RIEN_LANCER", justification="Aucun candidat nécessaire.",
        )
        guidance = "Éviter le secteur technologique."
        with patch("agent_trader.create_llm", return_value=model), patch(
            "portfolio_manager._pm_lessons", return_value=[],
        ):
            run_pm_mandate(
                snapshot, [], {"configurable": {}}, user_guidance=guidance,
            )
        messages = model.with_structured_output.return_value.invoke.call_args.args[0]
        self.assertEqual(json.loads(messages[1].content)["user_guidance"], guidance)
        self.assertIn("user_guidance est un objectif utilisateur", messages[0].content)


class TestFrontDeskUI(unittest.TestCase):
    def test_consultation_displays_actual_paper_state_in_chat(self):
        project_dir = Path(__file__).resolve().parent.parent
        decision = FrontDeskDecision(intent="CONSULTER_ETAT", response="Cash imaginaire 999999.")
        snapshot = PortfolioSnapshot(
            cash_available=123.45, base_currency="EUR", equity=500, total_capital=500,
            realized_pnl=0, portfolio_allocations={"LOW": 0, "MEDIUM": 0, "HIGH": 0},
            open_positions=[{"id": 8, "ticker": "AAPL", "side": "LONG", "quantity": 1.5}],
        )
        proposal = {
            "id": 4, "ticker": "MSFT", "side": "LONG", "allocation_pct": .05,
            "expires_at": "2099-01-01T00:00:00+00:00", "thesis": "thèse",
        }
        with patch("front_desk.interpret_front_desk_request", return_value=(decision, {
            "role": "front_desk", "provider": "openai", "model": "gpt-4o", "temperature": 0.0,
        })), patch("memory_manager.get_pending_proposals", return_value=[proposal]), patch(
            "portfolio_manager.get_portfolio_snapshot", return_value=snapshot,
        ):
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            app_test.chat_input[0].set_value("État du portefeuille").run()
            self.assertFalse(app_test.exception)
            answer = app_test.chat_message[-1].markdown[0].value
            for expected in ("123.45 EUR", "AAPL", "position 8", "1\\.5", "MSFT",
                             "proposition 4", "stratégie et les hypothèses"):
                self.assertIn(expected, answer)
            self.assertNotIn("999999", answer)

    def test_consultation_reports_unavailable_snapshot(self):
        project_dir = Path(__file__).resolve().parent.parent
        decision = FrontDeskDecision(intent="CONSULTER_ETAT", response="État.")
        with patch("front_desk.interpret_front_desk_request", return_value=(decision, {
            "role": "front_desk", "provider": "openai", "model": "gpt-4o", "temperature": 0.0,
        })), patch("portfolio_manager.get_portfolio_snapshot", side_effect=sqlite3.OperationalError("lecture impossible")):
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            app_test.chat_input[0].set_value("État du portefeuille").run()
            self.assertFalse(app_test.exception)
            self.assertIn("indisponible : lecture impossible", app_test.chat_message[-1].markdown[0].value)

    def test_pm_reproposal_with_ticker_selects_only_target_after_confirmation(self):
        project_dir = Path(__file__).resolve().parent.parent
        decision = FrontDeskDecision(
            intent="ORIENTER_REPROPOSITION", response="Revue proposée.",
            target="PM", ticker="aapl", proposal_id=4,
        )
        snapshot = PortfolioSnapshot(
            cash_available=75, base_currency="EUR", equity=500, total_capital=500,
            realized_pnl=0, portfolio_allocations={"LOW": 0, "MEDIUM": 0, "HIGH": 0},
            open_positions=[],
        )
        proposal = {
            "id": 4, "ticker": "AAPL", "side": "LONG", "allocation_pct": .05,
            "expires_at": "2099-01-01T00:00:00+00:00", "thesis": "thèse",
        }
        other = {**proposal, "id": 5, "ticker": "MSFT"}
        result = PortfolioManagerDecision(
            action="NE_RIEN_ACHETER", portfolio_summary="Attente.", proposal_evaluations=[],
        )
        with patch("front_desk.interpret_front_desk_request", return_value=(decision, {
            "role": "front_desk", "provider": "openai", "model": "gpt-4o", "temperature": 0.0,
        })), patch("memory_manager.get_pending_proposals", return_value=[proposal, other]), patch(
            "portfolio_manager.get_portfolio_snapshot", return_value=snapshot,
        ), patch("portfolio_manager.run_portfolio_review", return_value=(
            result, {}, {"role": "portfolio_manager"},
        )) as review:
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            app_test.chat_input[0].set_value("Réévalue AAPL, proposition 4").run()
            self.assertFalse(app_test.exception)
            self.assertTrue(any("Cible : PM" in item.value and "Ticker : AAPL" in item.value
                                for item in app_test.caption))
            review.assert_not_called()
            app_test.get_by_key("frontdesk_confirm_action").click().run()
            self.assertFalse(app_test.exception)
            self.assertEqual(review.call_args.args[0], [proposal])
            self.assertFalse(review.call_args.kwargs["obsidian_consent"])

    def test_reproposal_forwards_liquidity_and_obsidian_requires_separate_consent(self):
        project_dir = Path(__file__).resolve().parent.parent
        decision = FrontDeskDecision(
            intent="ORIENTER_REPROPOSITION", response="Reproposition suggérée.",
            target="SPECIALIST", proposal_id=4, user_guidance="Dimensionner au cash.",
        )
        snapshot = PortfolioSnapshot(
            cash_available=75, base_currency="EUR", equity=500, total_capital=500,
            realized_pnl=0, portfolio_allocations={"LOW": 0, "MEDIUM": 0, "HIGH": 0},
            open_positions=[],
        )
        proposal = {
            "id": 4, "ticker": "AAPL", "side": "LONG", "allocation_pct": .2,
            "expires_at": "2099-01-01T00:00:00+00:00", "thesis": "thèse",
        }
        metrics = {
            "status": "AVAILABLE", "cash_available": 75,
            "max_affordable_allocation_pct": .15, "max_bucket_allocation_pct": .1,
        }
        import agent_trader
        with patch("front_desk.interpret_front_desk_request", return_value=(decision, {
            "role": "front_desk", "provider": "openai", "model": "gpt-4o-mini", "temperature": 0.0,
        })), patch("memory_manager.get_pending_proposals", return_value=[proposal]), patch(
            "portfolio_manager.get_portfolio_snapshot", return_value=snapshot,
        ), patch("portfolio_manager.proposal_liquidity_metrics", return_value=metrics), patch.object(
            agent_trader.app, "stream", return_value=iter([]),
        ) as workflow:
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            app_test.chat_input[0].set_value("Repropose AAPL avec Obsidian").run()
            self.assertFalse(app_test.exception)
            self.assertTrue(any("Obsidian mentionné" in item.value for item in app_test.caption))
            self.assertFalse(app_test.get_by_key("frontdesk_obsidian_1").value)
            workflow.assert_not_called()
            app_test.get_by_key("frontdesk_confirm_action").click().run()
            self.assertFalse(app_test.exception)
            self.assertEqual(workflow.call_args.args[0]["reproposal_liquidity"], metrics)
            self.assertFalse(workflow.call_args.args[0]["obsidian_opt_in"])

    def test_strategy_panel_and_agent_action_require_confirmation(self):
        project_dir = Path(__file__).resolve().parent.parent
        decision = FrontDeskDecision(
            intent="ANALYSER_ACTIF", response="Analyse AAPL proposée.",
            ticker="AAPL", user_guidance="Évaluer les risques de change.",
        )
        import agent_trader

        with patch("front_desk.interpret_front_desk_request", return_value=(decision, {
            "role": "front_desk", "provider": "openai", "model": "gpt-4o-mini", "temperature": 0.0,
        })), patch.object(agent_trader.app, "stream", return_value=iter([])) as workflow_stream:
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            self.assertFalse(app_test.exception)
            self.assertTrue(any("Front-Desk" in item.value for item in app_test.subheader))
            self.assertTrue(any("Hypothèses économiques et risque actives" in item.value for item in app_test.markdown))
            overview = get_strategy_overview()
            tables = [
                item.value for item in app_test.dataframe
                if {"Paramètre", "Valeur"}.issubset(item.value.columns)
            ]
            policy_table = next(
                table for table in tables if "holding_horizon" in table["Paramètre"].values
            )
            displayed = dict(zip(policy_table["Paramètre"], policy_table["Valeur"]))
            self.assertEqual(
                displayed,
                {key: str(value) for key, value in overview["investment_policy"].items()},
            )
            self.assertTrue(all(isinstance(value, str) for value in policy_table["Valeur"]))
            app_test.chat_input[0].set_value("Analyse AAPL").run()
            self.assertFalse(app_test.exception)
            workflow_stream.assert_not_called()
            consent = app_test.get_by_key("frontdesk_obsidian_1")
            self.assertFalse(consent.value)
            app_test.get_by_key("frontdesk_confirm_action").click().run()
            self.assertFalse(app_test.exception)
            workflow_stream.assert_called_once()

    def test_strategy_changes_are_previewed_and_not_applied_before_confirmation(self):
        project_dir = Path(__file__).resolve().parent.parent
        decision = FrontDeskDecision(
            intent="MODIFIER_STRATEGIE", response="Je propose une hypothèse fixe plus élevée.",
            strategy_changes=[{
                "scope": "economic", "field": "fixed_fee_per_execution",
                "before": 0.0, "after": 2.0,
            }],
        )
        with patch("front_desk.interpret_front_desk_request", return_value=(decision, {
            "role": "front_desk", "provider": "openai", "model": "gpt-4o-mini", "temperature": 0.0,
        })), patch("front_desk.apply_confirmed_strategy_changes") as apply_changes:
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            app_test.chat_input[0].set_value("Augmenter les frais fixes à 2 EUR").run()
            self.assertFalse(app_test.exception)
            apply_changes.assert_not_called()
            self.assertTrue(any("Aperçu de la stratégie" in item.value for item in app_test.markdown))
            app_test.get_by_key("frontdesk_confirm_action").click().run()
            self.assertFalse(app_test.exception)
            apply_changes.assert_called_once()

    def test_topdown_agent_is_not_started_until_explicit_confirmation(self):
        project_dir = Path(__file__).resolve().parent.parent
        decision = FrontDeskDecision(
            intent="LANCER_SESSION_PM", response="Session Top-Down proposée.",
            user_guidance="Démarre une session de sélection diversifiée",
        )
        snapshot = PortfolioSnapshot(
            cash_available=500, base_currency="EUR", equity=500, total_capital=500,
            realized_pnl=0, portfolio_allocations={"LOW": 0, "MEDIUM": 0, "HIGH": 0},
            open_positions=[],
        )
        mandate = PortfolioMandateDecision(
            action="NE_RIEN_LANCER", justification="Aucun candidat nécessaire.",
        )
        with patch("front_desk.interpret_front_desk_request", return_value=(decision, {
            "role": "front_desk", "provider": "openai", "model": "gpt-4o-mini", "temperature": 0.0,
        })), patch("portfolio_manager.run_pm_mandate", return_value=(
            mandate, {"role": "portfolio_manager"},
        )) as run_mandate, patch(
            "portfolio_manager.get_portfolio_snapshot", return_value=snapshot,
        ), patch("memory_manager.get_pending_proposals", return_value=[]):
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            app_test.chat_input[0].set_value("Démarre une session avec Obsidian").run()
            run_mandate.assert_not_called()
            self.assertTrue(any("Obsidian mentionné" in item.value for item in app_test.caption))
            self.assertFalse(app_test.get_by_key("frontdesk_obsidian_1").value)
            app_test.get_by_key("frontdesk_obsidian_1").check().run()
            app_test.chat_input[0].set_value("Démarre une autre session avec Obsidian").run()
            self.assertFalse(app_test.get_by_key("frontdesk_obsidian_2").value)
            app_test.get_by_key("frontdesk_confirm_action").click().run()
            self.assertFalse(app_test.exception)
            run_mandate.assert_called_once()
            self.assertEqual(
                run_mandate.call_args.kwargs["user_guidance"],
                "Démarre une session de sélection diversifiée",
            )
            self.assertFalse(run_mandate.call_args.kwargs["obsidian_consent"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
