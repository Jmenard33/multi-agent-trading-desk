import json
import os
import unittest
import sqlite3
import tempfile
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import openai
from streamlit.testing.v1 import AppTest

from agent_trader import ModelSelection, get_available_model_providers, run_model_call
from model_catalog import ModelCatalog
from portfolio_manager import (
    PortfolioMandateDecision, PortfolioManagerDecision, PortfolioSnapshot, PositionEvaluation, ProposalEvaluation,
    get_portfolio_snapshot,
)


class TestModelSelectionUI(unittest.TestCase):
    def test_api_credential_panel_masks_fields_and_requires_explicit_persistence(self):
        project_dir = Path(__file__).resolve().parent.parent
        secret = "dummy-session-api-key-for-tests"
        environment_secret = "dummy-environment-api-key"
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            with patch.dict(os.environ, {
                "OPENAI_API_KEY": "",
                "ANTHROPIC_API_KEY": "dummy-environment-api-key",
                "GOOGLE_API_KEY": "",
                "GEMINI_API_KEY": "",
                "LOCAL_LLM_BASE_URL": "",
            }), patch("api_credentials.DEFAULT_ENV_PATH", env_path), \
                 patch("model_catalog.discover_openai_models", return_value=ModelCatalog(
                     ("gpt-4o-mini",), "openai", "Catalogue simulé.",
                 )), \
                 patch("model_catalog.discover_models", return_value=ModelCatalog(
                     ("test-model",), "fallback", "Catalogue simulé.",
                 )):
                at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
                self.assertFalse(at.exception)
                password_input = at.get_by_key("model_api_input_OPENAI_API_KEY")
                self.assertEqual(
                    password_input.proto.Type.Name(password_input.proto.type),
                    "PASSWORD",
                )
                at.get_by_key("model_api_input_OPENAI_API_KEY").set_value(secret)
                at.get_by_key("model_api_apply").click().run()
                self.assertFalse(at.exception)
                self.assertFalse(env_path.exists())
                self.assertEqual(at.get_by_key("model_api_input_OPENAI_API_KEY").value, "")
                rendered = "\n".join(
                    str(element.value)
                    for collection in (at.text, at.caption, at.markdown)
                    for element in collection
                )
                self.assertNotIn(secret, rendered)
                self.assertNotIn(environment_secret, rendered)
                self.assertTrue(any(
                    "Clé OpenAI : configurée (session)" in element.value
                    for element in at.caption
                ))
                self.assertTrue(any(
                    "Clé Anthropic : configurée (env)" in element.value
                    for element in at.caption
                ))

                at.get_by_key("model_api_clear_session").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(any(
                    "Clé OpenAI : absente" in element.value
                    for element in at.caption
                ))

                at.get_by_key("model_api_save_to_env").check().run()
                at.get_by_key("model_api_input_OPENAI_API_KEY").set_value(secret)
                at.get_by_key("model_api_apply").click().run()
                self.assertFalse(at.exception)
                self.assertIn(secret, env_path.read_text(encoding="utf-8"))
                at.get_by_key("model_api_remove_env").click().run()
                self.assertFalse(at.exception)
                self.assertNotIn(secret, env_path.read_text(encoding="utf-8"))

    def test_tabs_contain_expected_sections_and_architecture_roles(self):
        project_dir = Path(__file__).resolve().parent.parent
        at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
        self.assertFalse(at.exception)
        self.assertEqual([tab.label for tab in at.tabs], [
            "💬 Front-Desk & Pilotage", "📋 Session Top-Down & Analyse",
            "💼 Portefeuille & Performance", "🔬 Post-Mortem & Architecture",
        ])
        self.assertTrue(any("Front-Desk" in element.value for element in at.tabs[0].subheader))
        self.assertTrue(any("Architecture et rôles" in element.value for element in at.tabs[3].subheader))
        diagram = next(
            element.value for element in at.tabs[3].markdown
            if "%% stAlt: Architecture complète des parcours" in element.value
        )
        for expected in (
            'subgraph pilotage["Pilotage Global (Top-Down) — hors graphe"]',
            'front_desk["Front-Desk"] -->|"Session confirmée"| pm_amont',
            'mandat -->|"NE_RIEN_LANCER"| pm_aval',
            'mandat -->|"LANCER_RECHERCHE (1..N candidats)"| start',
            'unitaire["Analyse unitaire directe"] --> start',
            'subgraph qualification["Graphe LangGraph : qualification et analyse unitaire"]',
            'start([Début]) --> asset_selector',
            'start --> quant_analyst & news_analyst & obsidian_analyst',
            'human_review --> save_decision & queue_proposal & investment_specialist',
            'queue_proposal --> pending[("File PENDING")]',
            'pending -.->|"Revue dans la session Top-Down"| pm_aval',
            'finish -.->|"Batch terminé, y compris rejets"| pm_aval',
            'pm_aval --> bulletin["Bulletin de Gestion (HITL)"]',
            'bulletin -->|"Sélection confirmée"| execution',
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, diagram)
        self.assertTrue(any(
            "%% stAlt: Graphe LangGraph compilé réel." in element.value
            for element in at.tabs[3].markdown
        ))
        tables = [table.value for table in at.tabs[3].dataframe]
        roles = next(table for table in tables if "Nœud / rôle" in table.columns)
        self.assertEqual(set(roles["Nœud / rôle"]), {
            "asset_selector", "quant_analyst", "news_analyst", "obsidian_analyst",
            "investment_specialist", "risk_manager", "human_recruitment", "dynamic_analyst",
            "batch_recruitment_refused", "human_review", "queue_proposal", "save_decision",
        })

    def test_model_presets_save_apply_and_delete(self):
        project_dir = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.json"
            with patch("model_presets.DEFAULT_PRESETS_PATH", path):
                at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
                at.get_by_key("model_id_front_desk").select("gpt-4o").run()
                at.get_by_key("model_temperature_front_desk").set_value(0.7).run()
                at.get_by_key("model_preset_name").set_value("Prudent").run()
                at.get_by_key("model_preset_save").click().run()
                self.assertFalse(at.exception)
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(data["presets"]["Prudent"]["models"]["front_desk"]["temperature"], 0.7)
                self.assertNotIn("api_key", path.read_text(encoding="utf-8").lower())
                at.get_by_key("model_id_front_desk").select("gpt-4o-mini").run()
                at.get_by_key("model_temperature_front_desk").set_value(0.0).run()
                at.get_by_key("model_preset_apply").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.get_by_key("model_id_front_desk").value, "gpt-4o")
                self.assertEqual(at.get_by_key("model_temperature_front_desk").value, 0.7)
                at.get_by_key("model_preset_delete").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["presets"], {})

    def test_onboarding_summary_and_postmortem_counts(self):
        project_dir = Path(__file__).resolve().parent.parent
        overview = {
            "investment_policy": {
                "holding_horizon": "Moyen terme", "strategy_bias": "Diversifié",
                "max_open_positions": None,
            },
            "risk_pocket_limits": {"LOW": 0.5, "HIGH": 0.2},
            "economic_assumptions": {},
        }
        base = {
            "position_id": 1, "ticker": "AAPL", "side": "LONG",
            "realized_pnl_base": -1.0, "status": "NO_LESSON",
            "closed_at": "2026-01-01", "market_sector": "Technology",
            "summary": "Analyse.", "evidence_refs": [],
        }
        items = [
            {**base, "postmortem_id": 1, "classification": "MARKET_NOISE", "active": False},
            {**base, "postmortem_id": 2, "position_id": 2,
             "classification": "PROCESS_ERROR", "active": True},
        ]
        with patch("front_desk.get_strategy_overview", return_value=overview), \
             patch("lesson_manager.list_postmortems", return_value=items):
            at = AppTest.from_file(str(project_dir / "app_ui.py"))
            at.session_state["topdown_report"] = ["Compte rendu simulé"]
            at.run()
        self.assertFalse(at.exception)
        front = at.tabs[0]
        self.assertTrue({"Moyen terme", "Diversifié", "Non défini"} <= {item.value for item in front.text})
        self.assertTrue(any("LOW 50 %" in item.value and "HIGH 20 %" in item.value for item in front.caption))
        headings = [item.value for item in at.tabs[1].subheader]
        self.assertTrue(all(any(label in heading for heading in headings) for label in (
            "1. Analyse unitaire", "2. Session Top-Down complète", "3. Revue Portfolio Manager seule",
        )))
        session = at.tabs[1]
        self.assertTrue(any(
            "Mandat PM → Qualification → Arbitrage aval → Bulletin HITL" in item.value
            for item in session.markdown
        ))
        self.assertTrue(any(
            "Rôle clé du Portfolio Manager" in item.value and "En amont" in item.value
            and "En aval" in item.value and "aucune exécution n'est automatique" in item.value
            for item in session.info
        ))
        self.assertTrue(any(
            "file PENDING" in item.value and "durée de validité réglable" in item.value
            and "sans ouvrir de position" in item.value
            for item in session.caption
        ))
        self.assertTrue(any(
            "Aucune position Paper n'est ouverte" in item.value and "validation humaine" in item.value
            for item in session.caption
        ))
        self.assertTrue(any(expander.label == "Compte rendu du bulletin" for expander in at.tabs[1].expander))
        self.assertTrue(any(
            "2 clôtures" in item.value and "Bruit de marché (MARKET_NOISE) : 1" in item.value
            and "Erreurs de processus (PROCESS_ERROR) : 1" in item.value and "Leçons actives : 1" in item.value
            and "20 clôtures affichées au maximum" in item.value
            for item in at.tabs[3].caption
        ))

    def test_postmortem_delete_requires_confirmation(self):
        project_dir = Path(__file__).resolve().parent.parent
        item = {
            "postmortem_id": 55, "position_id": 1, "ticker": "AAPL", "side": "LONG",
            "realized_pnl_base": -1.0, "status": "NO_LESSON", "closed_at": "2026-01-01",
            "market_sector": "Technology", "summary": "Analyse.", "evidence_refs": [],
        }
        with patch("lesson_manager.list_postmortems", return_value=[item]), patch(
            "paper_trading.delete_post_mortem",
        ) as delete:
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            self.assertFalse(at.exception)
            self.assertTrue(at.get_by_key("delete_postmortem_55").disabled)
            delete.assert_not_called()
            at.get_by_key("confirm_delete_postmortem_55").check().run()
            self.assertFalse(at.get_by_key("delete_postmortem_55").disabled)
            delete.assert_not_called()
            at.get_by_key("delete_postmortem_55").click().run()
            self.assertFalse(at.exception)
            delete.assert_called_once_with(55)

    def test_postmortem_evidence_renders_text_json_and_absent_values(self):
        project_dir = Path(__file__).resolve().parent.parent
        snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        cases = [
            ("thesis", "Thèse archivée", "Tesla, Inc est une entreprise.", "text"),
            ("object", "Objet", {"ticker": "TSLA"}, "json"),
            ("list", "Liste", [1, 2], "json"),
            ("json_object", "Objet JSON", '{"ticker": "TSLA"}', "json"),
            ("json_list", "Liste JSON", '[1, 2]', "json"),
            ("scalar", "Scalaire JSON", '"Tesla"', "text"),
            ("malformed", "JSON invalide", '{"titre":', "text"),
            ("none", "Absent", None, "absent"),
            ("empty", "Vide", "  ", "absent"),
        ]
        item = {
            "ticker": "TSLA", "realized_pnl_base": -1.0, "position_id": 1, "postmortem_id": 1,
            "side": "LONG", "status": "COMPLETED", "closed_at": "2026-01-01",
            "market_sector": "Automobile", "summary": "Analyse.",
            "evidence_refs": [case[0] for case in cases],
        }
        context = {"evidence_sources": [
            {"id": ref, "label": label, "content": value} for ref, label, value, _ in cases
        ]}
        with patch("paper_trading.get_snapshot", return_value=snapshot), \
             patch("lesson_manager.list_postmortems", return_value=[item]), \
             patch("lesson_manager.load_postmortem_context", return_value=context):
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
        self.assertFalse(at.exception)
        texts = [element.value for element in at.text]
        for _, _, value, kind in cases:
            if kind == "text":
                self.assertIn(value, texts)
        self.assertEqual(sum(element.value == "Contenu indisponible." for element in at.caption), 2)
        rendered_json = [json.loads(element.value) for element in at.json]
        self.assertEqual(rendered_json, [{"ticker": "TSLA"}, [1, 2], {"ticker": "TSLA"}, [1, 2]])

    def test_topdown_rotation_is_indicative_and_keeps_blocked_purchase_unselectable(self):
        project_dir = Path(__file__).resolve().parent.parent
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        paper_snapshot = {
            "initial_capital": 1000.0, "base_currency": "EUR", "equity": 1000.0,
            "cash_available": 10.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        position = {
            "id": 3, "ticker": "OLD", "side": "LONG", "threshold_status": "NONE",
            "quantity": 2.0, "current_price": 100.0, "current_fx_rate": 1.0,
            "round_trip_fee_pct": .02, "slippage_per_execution_pct": .01,
            "current_market_timestamp": "2026-01-01", "current_fx_timestamp": "2026-01-01",
        }
        proposal = {
            "id": 1, "ticker": "BUY", "status": "PENDING", "side": "LONG",
            "entry_price": 100.0, "stop_loss": 90.0, "take_profit": 120.0,
            "allocation_pct": .1, "round_trip_fee_pct": .02, "slippage_per_execution_pct": .01,
            "expires_at": "2099-01-01T00:00:00+00:00", "thesis": "Test",
        }
        snapshot = PortfolioSnapshot(
            cash_available=10, equity=1000, total_capital=1000, realized_pnl=0,
            portfolio_allocations={"LOW": 0, "MEDIUM": 0, "HIGH": 0}, open_positions=[position],
        )
        mandate = PortfolioMandateDecision(action="NE_RIEN_LANCER", justification="Attendre.")
        decision = PortfolioManagerDecision(
            action="APPROUVER_PLANS",
            portfolio_summary="Liquidité limitée : préserver une réserve de cash.",
            proposal_evaluations=[ProposalEvaluation(
                proposal_id=1, ticker="BUY", decision="VALIDER", justification="Cash insuffisant sans clôture.",
            )],
            position_evaluations=[PositionEvaluation(
                position_id=3, ticker="OLD", action="CLÔTURER",
                reason="INVALIDATION_THESE", justification="Thèse invalidée.",
            )],
            rotation_recommendations=[{
                "position_id": 3, "proposal_id": 1, "justification": "Diversification après revue.",
            }],
        )
        with patch("agent_trader.app", graph), \
             patch("paper_trading.get_snapshot", return_value=paper_snapshot), \
             patch("lesson_manager.list_postmortems", return_value=[]), \
             patch("memory_manager.get_pending_proposals", return_value=[proposal]), \
             patch("portfolio_manager.get_portfolio_snapshot", return_value=snapshot), \
             patch("portfolio_manager.run_pm_mandate", return_value=(mandate, {})), \
             patch("portfolio_manager.run_portfolio_review", return_value=(
                 decision, {1: "Le cash disponible est insuffisant."}, {"role": "portfolio_manager"},
             )), \
             patch("portfolio_manager.proposal_market_session", return_value={
                 "status": "CLOSED_WEEKEND_OR_HOLIDAY",
                 "warning": "Marché fermé : cotation indicative.",
             }), \
             patch("paper_trading.close_position") as close, \
             patch("portfolio_manager.approve_proposal_and_open_paper") as buy:
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            at.get_by_key("topdown_launch").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Clôture OLD #3 → achat BUY #1" in item.value for item in at.text))
            self.assertTrue(any("Liquidité limitée : préserver une réserve de cash." in item.value for item in at.text))
            self.assertTrue(any("Cash insuffisant sans clôture." in item.value for item in at.text))
            self.assertTrue(any("friction sortie + entrée" in item.value for item in at.caption))
            self.assertTrue(any("Ni espérance ni autorisation" in item.value for item in at.caption))
            self.assertTrue(any("BUY : Marché fermé : cotation indicative." in item.value for item in at.warning))
            bulletin_id = at.session_state["topdown_bulletin"]["id"]
            self.assertTrue(at.get_by_key(f"bulletin_close_{bulletin_id}_3").value)
            self.assertNotIn(f"bulletin_buy_{bulletin_id}_1", [item.key for item in at.checkbox])
            at.get_by_key("bulletin_accept").click().run()
            self.assertFalse(at.exception)
            close.assert_called_once()
            buy.assert_not_called()

    def test_paper_series_and_benchmark_available_and_unavailable(self):
        from paper_trading import BenchmarkComparison, calculate_series_metrics

        project_dir = Path(__file__).resolve().parent.parent
        series = calculate_series_metrics([
            {"id": 1, "opened_at": "2026-01-01T10:00:00+00:00",
             "closed_at": "2026-01-05T12:00:00+00:00", "realized_pnl_base": 10},
            {"id": 2, "opened_at": "2026-01-02T10:00:00+00:00",
             "closed_at": "2026-01-06T12:00:00+00:00", "realized_pnl_base": -5},
        ], 500)
        snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 505.0,
            "cash_available": 505.0, "realized_pnl": 5.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        results = [
            BenchmarkComparison("SPY", "success", "ok", 1, 10, date(2026, 1, 2), date(2026, 1, 6)),
            BenchmarkComparison("SPY", "error", "Aucune cotation benchmark disponible."),
        ]
        with patch("paper_trading.get_snapshot", return_value=snapshot), \
             patch("paper_trading.get_series_metrics", return_value=series), \
             patch("paper_trading.compare_benchmark", side_effect=results) as compare, \
             patch("lesson_manager.list_postmortems", return_value=[]):
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            self.assertFalse(at.exception)
            table = at.tabs[2].dataframe[0].value.set_index("Métrique")
            self.assertEqual(table.loc["Win rate", "Valeur"], "50.00 %")
            self.assertEqual(table.loc["Profit factor", "Valeur"], "2.00")
            self.assertTrue(any("SPY" in item.value and "indisponible" in item.value for item in at.info))
            compare.assert_not_called()
            at.get_by_key("paper_compare_benchmark").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("SPY" in item.value and "+10.00 %" in item.value for item in at.markdown))
            self.assertTrue(any("sans conversion FX" in item.value and "2026-01-02" in item.value for item in at.caption))
            at.get_by_key("paper_benchmark_ticker").set_value("CW8.PA").run()
            self.assertTrue(any("CW8.PA" in item.value and "indisponible" in item.value for item in at.info))
            at.get_by_key("paper_benchmark_ticker").set_value("SPY").run()
            at.get_by_key("paper_compare_benchmark").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("SPY" in item.value and "indisponible" in item.value for item in at.warning))

    def test_paper_series_without_closures_has_no_benchmark_request(self):
        from paper_trading import calculate_series_metrics

        project_dir = Path(__file__).resolve().parent.parent
        snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        with patch("paper_trading.get_snapshot", return_value=snapshot), \
             patch("paper_trading.get_series_metrics", return_value=calculate_series_metrics([], 500)), \
             patch("paper_trading.compare_benchmark") as compare, \
             patch("lesson_manager.list_postmortems", return_value=[]):
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            self.assertFalse(at.exception)
            table = at.tabs[2].dataframe[0].value.set_index("Métrique")
            self.assertEqual(table.loc["Win rate", "Valeur"], "Non défini")
            self.assertEqual(table.loc["Profit factor", "Valeur"], "Non défini")
            self.assertTrue(at.get_by_key("paper_compare_benchmark").disabled)
            compare.assert_not_called()

    def test_sidebar_exposes_installed_providers_for_each_agent(self):
        project_dir = Path(__file__).resolve().parent.parent
        app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()

        self.assertEqual(len(app_test.exception), 0)
        expected_providers = list(get_available_model_providers())
        self.assertTrue(expected_providers)
        for role in (
            "asset_selector",
            "quant_analyst",
            "news_analyst",
            "obsidian_analyst",
            "dynamic_analyst",
            "investment_specialist",
            "risk_manager",
            "portfolio_manager",
            "post_mortem",
        ):
            provider = app_test.get_by_key(f"model_provider_{role}")
            model_id = app_test.get_by_key(f"model_id_{role}")
            self.assertEqual(provider.options, expected_providers)
            self.assertTrue(model_id.value)
        if "local" in expected_providers:
            app_test.get_by_key("model_provider_front_desk").select("local").run()
            local_models = app_test.get_by_key("model_id_front_desk").options
            self.assertIn("llama3.2", local_models)
            self.assertIn("qwen2.5:7b", local_models)

    def test_openai_models_preserve_default_and_refresh_selection(self):
        project_dir = Path(__file__).resolve().parent.parent
        initial = ModelCatalog(("new-model",), "openai", "Catalogue API.")
        refreshed = ModelCatalog(("other-model",), "openai", "Catalogue API.")
        with patch("model_catalog.discover_openai_models", side_effect=[initial, initial, refreshed]) as discover:
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            self.assertFalse(app_test.exception)
            selector = app_test.get_by_key("model_id_asset_selector")
            self.assertIn("gpt-4o-mini", selector.options)
            self.assertIn("new-model", selector.options)
            selector.select("new-model").run()
            app_test.get_by_key("refresh_openai_models").click().run()
            self.assertFalse(app_test.exception)
            selector = app_test.get_by_key("model_id_asset_selector")
            self.assertEqual(selector.value, "new-model")
            self.assertIn("other-model", selector.options)
            self.assertTrue(discover.call_args.kwargs["force_refresh"])

    def test_google_catalog_refresh_preserves_custom_selection(self):
        project_dir = Path(__file__).resolve().parent.parent
        initial = ModelCatalog(("gemini-first",), "google", "Catalogue Google API.")
        refreshed = ModelCatalog(("gemini-second",), "google", "Catalogue Google actualisé.")
        with patch("agent_trader.get_available_model_providers", return_value=["openai", "google"]), \
             patch("model_catalog.discover_openai_models", return_value=ModelCatalog(
                 ("gpt-4o-mini",), "openai", "Catalogue OpenAI API.",
             )), \
             patch("model_catalog.discover_models", side_effect=[initial, initial, refreshed, refreshed]) as discover:
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            app_test.get_by_key("model_provider_front_desk").select("google").run()
            selector = app_test.get_by_key("model_id_front_desk")
            self.assertIn("gemini-first", selector.options)
            selector.select("gemini-first")
            app_test.get_by_key("refresh_openai_models").click().run()
            self.assertFalse(app_test.exception)
            selector = app_test.get_by_key("model_id_front_desk")
            self.assertEqual(selector.value, "gemini-first")
            self.assertIn("gemini-second", selector.options)
            self.assertTrue(discover.call_args.kwargs["force_refresh"])
            self.assertTrue(any("Catalogue Google actualisé" in c.value for c in app_test.caption))
            custom_test = AppTest.from_file(str(project_dir / "app_ui.py"))
            custom_test.session_state["model_provider_front_desk"] = "google"
            custom_test.session_state["model_id_front_desk"] = "custom-model"
            custom_test.run()
            self.assertFalse(custom_test.exception)
            self.assertEqual(custom_test.get_by_key("model_id_front_desk").value, "custom-model")

    def test_model_selector_filters_invalid_values_and_normalizes_session(self):
        project_dir = Path(__file__).resolve().parent.parent
        catalog = SimpleNamespace(
            models=(None, "", "  ", 42, "catalog-model"),
            source="fallback",
            message="Catalogue simulé.",
        )
        with patch("model_catalog.discover_openai_models", return_value=catalog):
            app_test = AppTest.from_file(str(project_dir / "app_ui.py"))
            app_test.session_state["model_id_front_desk"] = None
            app_test.run()
            self.assertFalse(app_test.exception)
            selector = app_test.get_by_key("model_id_front_desk")
            self.assertEqual(selector.value, "gpt-4o-mini")
            self.assertEqual(selector.options, ["catalog-model", "gpt-4o-mini"])

    def test_model_selector_handles_missing_default_and_empty_options(self):
        from agent_trader import MODEL_CONFIG

        project_dir = Path(__file__).resolve().parent.parent
        defaults = {**MODEL_CONFIG["front_desk"], "model": None}
        catalog = SimpleNamespace(models=(None, "", " ", 42), source="fallback", message="Test.")
        with patch.dict(MODEL_CONFIG, {"front_desk": defaults}), \
             patch("model_catalog.discover_openai_models", return_value=catalog):
            app_test = AppTest.from_file(str(project_dir / "app_ui.py"))
            app_test.session_state["model_id_front_desk"] = None
            app_test.run()
            self.assertFalse(app_test.exception)
            input_field = app_test.get_by_key("model_id_front_desk")
            self.assertEqual(input_field.type, "text_input")
            self.assertIsNone(input_field.value)
            self.assertTrue(any("saisissez un identifiant" in warning.value for warning in app_test.warning))
            input_field.set_value("custom-model").run()
            self.assertFalse(app_test.exception)
            self.assertEqual(app_test.get_by_key("model_id_front_desk").value, "custom-model")

    def test_workflow_model_error_displays_role_without_secret(self):
        from agent_trader import ModelExecutionError

        project_dir = Path(__file__).resolve().parent.parent
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        graph.stream.side_effect = ModelExecutionError("Rôle risk_manager, modèle model-x : ValueError")
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        with patch("agent_trader.app", graph), \
             patch("paper_trading.get_snapshot", return_value=paper_snapshot), \
             patch("lesson_manager.list_postmortems", return_value=[]):
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            next(button for button in app_test.button if "Démarrer une analyse" in button.label).click().run()
            self.assertFalse(app_test.exception)
            self.assertTrue(any("risk_manager" in element.value and "model-x" in element.value
                                for element in app_test.error))

    def test_topdown_length_error_displays_safe_counters(self):
        project_dir = Path(__file__).resolve().parent.parent
        secret = "PRIVATE-COMPLETION-SECRET"
        usage = SimpleNamespace(prompt_tokens=123, completion_tokens=456, total_tokens=579)
        failure = openai.LengthFinishReasonError(completion=SimpleNamespace(usage=usage, content=secret))
        failure.args = (secret,)
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        selection = ModelSelection(provider="openai", model="model-x", temperature=0)
        mandate = PortfolioMandateDecision(
            action="LANCER_RECHERCHE", justification="Test",
            candidates=[{"ticker": "TEST", "risk_category": "LOW", "justification": "Test"}],
        )
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        with patch("agent_trader.app", graph), \
             patch("paper_trading.get_snapshot", return_value=paper_snapshot), \
             patch("lesson_manager.list_postmortems", return_value=[]), \
             patch("memory_manager.get_pending_proposals", return_value=[]), \
             patch("portfolio_manager.get_portfolio_snapshot", return_value=SimpleNamespace(open_positions=[])), \
             patch("portfolio_manager.run_pm_mandate", return_value=(mandate, {})), \
             patch("portfolio_manager.qualify_mandate", side_effect=lambda *args, **kwargs: run_model_call(
                 "investment_specialist", selection, Mock(side_effect=failure)
             )):
            at = AppTest.from_file(str(project_dir / "app_ui.py"), default_timeout=15).run()
            at.get_by_key("topdown_launch").click().run()
            self.assertFalse(at.exception)
            errors = " ".join(element.value for element in at.error)
            for expected in ("investment_specialist", "model-x", "tronquée",
                             "prompt_tokens=123", "completion_tokens=456", "total_tokens=579"):
                self.assertIn(expected, errors)
            self.assertNotIn(secret, errors)

    def test_human_review_displays_audit_history_without_resuming_workflow(self):
        project_dir = Path(__file__).resolve().parent.parent
        snapshot = SimpleNamespace(
            next=("human_review",),
            values={
                "ticker_symbol": "AAPL",
                "nom_actif": "Apple",
                "risk_decision": "REJETÉ",
                "investment_plan": "Plan simulé",
                "risk_audit_history": ["Rejet déterministe", "Rejet qualitatif"],
            },
        )
        graph = Mock()
        graph.get_state.return_value = snapshot
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        with patch("agent_trader.app", graph), patch(
            "paper_trading.get_snapshot", return_value=paper_snapshot
        ), patch("lesson_manager.list_postmortems", return_value=[]):
            app_test = AppTest.from_file(str(project_dir / "app_ui.py"))
            app_test.session_state["thread_id"] = "simulated-review"
            app_test.run()
        self.assertEqual(len(app_test.exception), 0)
        texts = [element.value for element in app_test.text]
        self.assertIn("1. Rejet déterministe", texts)
        self.assertIn("2. Rejet qualitatif", texts)
        graph.stream.assert_not_called()

    def test_obsidian_consent_is_off_by_default_and_resets_per_workflow(self):
        project_dir = Path(__file__).resolve().parent.parent
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        graph.get_state.return_value = SimpleNamespace(next=(), values={})
        graph.stream.side_effect = lambda *args, **kwargs: iter(())
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        with patch("agent_trader.app", graph), patch(
            "paper_trading.get_snapshot", return_value=paper_snapshot
        ), patch("lesson_manager.list_postmortems", return_value=[]):
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            self.assertFalse(app_test.get_by_key("obsidian_opt_in_0").value)
            app_test.get_by_key("obsidian_opt_in_0").set_value(True).run()
            start = next(button for button in app_test.button if "Démarrer une analyse" in button.label)
            start.click().run()
            self.assertEqual(len(app_test.exception), 0)
            self.assertTrue(graph.stream.call_args.args[0]["obsidian_opt_in"])
            self.assertFalse(app_test.get_by_key("obsidian_opt_in_1").value)

    def test_pm_review_and_approval_require_separate_clicks(self):
        project_dir = Path(__file__).resolve().parent.parent
        proposal = {
            "id": 1, "ticker": "AAPL", "side": "LONG", "allocation_pct": 0.05,
            "expires_at": "2099-01-01T00:00:00+00:00", "thesis": "Thèse test.",
        }
        evaluation = ProposalEvaluation(
            proposal_id=1, ticker="AAPL", decision="VALIDER", justification="Test.",
        )
        decision = PortfolioManagerDecision(
            action="APPROUVER_PLANS", proposal_evaluations=[evaluation], portfolio_summary="Test.",
        )
        model = {"role": "portfolio_manager", "provider": "ollama", "model": "test"}
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        with patch("agent_trader.app", graph), \
             patch("paper_trading.get_snapshot", return_value=paper_snapshot), \
             patch("lesson_manager.list_postmortems", return_value=[]), \
             patch("memory_manager.get_pending_proposals", return_value=[proposal]), \
             patch("portfolio_manager.get_portfolio_snapshot", return_value=SimpleNamespace(open_positions=[])), \
             patch("portfolio_manager.run_portfolio_review", return_value=(decision, {1: "VALIDÉ"}, model)) as run_review, \
             patch("portfolio_manager.approve_proposal_and_open_paper") as approve:
            app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            self.assertEqual(len(app_test.exception), 0)
            self.assertFalse(app_test.get_by_key("pm_obsidian_consent_0").value)
            run_review.assert_not_called()
            approve.assert_not_called()
            button = next(item for item in app_test.button if item.label == "Lancer une revue Portfolio Manager")
            button.click().run()
            self.assertEqual(len(app_test.exception), 0)
            self.assertFalse(run_review.call_args.kwargs["obsidian_consent"])
            approve.assert_not_called()
            button = next(item for item in app_test.button if item.label == "Approuver humainement et ouvrir en Paper")
            button.click().run()
            self.assertEqual(len(app_test.exception), 0)
            self.assertIs(approve.call_args.kwargs["human_approval"], True)

    def test_pm_closure_requires_click_and_creates_postmortem(self):
        import memory_manager
        import paper_trading
        from data_contracts import TradeLogEntry

        project_dir = Path(__file__).resolve().parent.parent
        now = datetime.now(timezone.utc)
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "memory.sqlite"
            with patch("memory_manager.chemin_db", db):
                memory_manager.init_db()
                entry = TradeLogEntry(
                    ticker="TEST", plan_status="structured", thesis="Thèse initiale.",
                    portfolio_currency="EUR", risk_decision="VALIDÉ", human_decision="APPROUVÉ",
                    human_override=False, market_sector="Finance",
                )
                request = paper_trading.PaperTradeRequest(
                    ticker="TEST", side="LONG", risk_category="LOW", quote_currency="EUR",
                    base_currency="EUR", entry_price=100, allocation_pct=0.1,
                    stop_loss=90, take_profit=120, round_trip_fee_pct=0.002,
                    slippage_per_execution_pct=0.0005, market_data_timestamp=now,
                    market_data_fetched_at=now, market_data_source="test",
                    fx_quote=paper_trading.FxQuote(1, now, now, "test"),
                )
                memory_manager.sauvegarder_decision("TEST", "Test", entry, paper_trade_request=request)
                get_snapshot = paper_trading.get_snapshot
                close = paper_trading.close_position
                refresh = paper_trading.refresh_positions
                pm_snapshot = get_portfolio_snapshot()
                position = pm_snapshot.open_positions[0]
                decision = PortfolioManagerDecision(
                    action="NE_RIEN_ACHETER", proposal_evaluations=[], portfolio_summary="Test.",
                    position_evaluations=[PositionEvaluation(
                        position_id=position["id"], ticker="TEST", action="CLÔTURER",
                        reason="INVALIDATION_THESE", justification="La thèse est invalidée.",
                    )],
                )
                with patch("agent_trader.app", graph), \
                     patch("paper_trading.get_snapshot", side_effect=lambda: get_snapshot(db)), \
                     patch("paper_trading.refresh_positions", side_effect=lambda: refresh(db)), \
                     patch("paper_trading.close_position", side_effect=lambda position_id, **kwargs: close(position_id, db, **kwargs)) as close_mock, \
                     patch("paper_trading._fresh_market_quote", return_value=(89, "EUR", now, now, "test")), \
                     patch("paper_trading.get_fx_quote", return_value=paper_trading.FxQuote(1, now, now, "test")), \
                     patch("lesson_manager.list_postmortems", return_value=[]), \
                     patch("portfolio_manager.run_portfolio_review", return_value=(decision, {}, {})) as run_review:
                    app_test = AppTest.from_file(str(project_dir / "app_ui.py")).run()
                    self.assertFalse(app_test.exception)
                    next(item for item in app_test.button if item.label == "Actualiser les valorisations marché et FX").click().run()
                    self.assertFalse(app_test.exception)
                    self.assertTrue(any("SL_HIT" in item.value for item in app_test.warning))
                    run_review.assert_not_called()
                    close_mock.assert_not_called()
                    next(item for item in app_test.button if item.label == "Lancer une revue Portfolio Manager").click().run()
                    self.assertFalse(app_test.exception)
                    close_mock.assert_not_called()
                    app_test.get_by_key(f"pm_close_reject_{position['id']}").click().run()
                    self.assertFalse(app_test.exception)
                    close_mock.assert_not_called()
                    self.assertTrue(any("rejetée par l'utilisateur" in item.value for item in app_test.caption))
                    next(item for item in app_test.button if item.label == "Lancer une revue Portfolio Manager").click().run()
                    self.assertFalse(app_test.exception)
                    with closing(sqlite3.connect(db)) as connection, connection:
                        connection.execute("UPDATE paper_positions SET current_price = 101 WHERE id = ?", (position["id"],))
                    app_test.get_by_key(f"pm_close_approve_{position['id']}").click().run()
                    self.assertFalse(app_test.exception)
                    self.assertTrue(any("Position modifiée" in item.value for item in app_test.error))
                    close_mock.assert_not_called()
                    next(item for item in app_test.button if item.label == "Lancer une revue Portfolio Manager").click().run()
                    app_test.get_by_key(f"pm_close_approve_{position['id']}").click().run()
                    self.assertFalse(app_test.exception)
                    close_mock.assert_called_once()
                with closing(sqlite3.connect(db)) as connection:
                    row = connection.execute(
                        "SELECT status, close_note FROM paper_positions WHERE id = ?", (position["id"],)
                    ).fetchone()
                    postmortem = connection.execute(
                        "SELECT status FROM paper_postmortems WHERE position_id = ?", (position["id"],)
                    ).fetchone()
                self.assertEqual(row[0], "CLOSED")
                self.assertIn("INVALIDATION_THESE", row[1])
                self.assertEqual(postmortem, ("PENDING",))

    def test_risk_approval_note_is_visible_at_review_and_at_completion(self):
        project_dir = Path(__file__).resolve().parent.parent
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        cases = (
            (("human_review",), "VALIDÉ", "Réserve RSS.", True),
            ((), "VALIDÉ", "Réserve RSS.", True),
            (("human_review",), "REJETÉ", "Ancienne note", False),
            (("human_review",), "VALIDÉ", None, False),
        )
        for next_nodes, decision, note, visible in cases:
            with self.subTest(next_nodes=next_nodes, decision=decision, note=note):
                graph.get_state.return_value = SimpleNamespace(
                    next=next_nodes,
                    values={
                        "ticker_symbol": "AAPL",
                        "nom_actif": "Apple",
                        "risk_decision": decision,
                        "risk_approval_note": note,
                        "human_decision": "APPROUVÉ" if not next_nodes else "",
                        "investment_plan": "Plan simulé",
                    },
                )
                with patch("agent_trader.app", graph), patch(
                    "paper_trading.get_snapshot", return_value=paper_snapshot
                ), patch("lesson_manager.list_postmortems", return_value=[]):
                    app_test = AppTest.from_file(str(project_dir / "app_ui.py"))
                    app_test.session_state["thread_id"] = "simulated-review"
                    app_test.run()
                self.assertEqual(len(app_test.exception), 0)
                texts = [element.value for element in app_test.text]
                if visible:
                    self.assertIn(note, texts)
                elif note:
                    self.assertNotIn(note, texts)
                else:
                    self.assertTrue(any(
                        "Justification de validation indisponible" in element.value
                        for element in app_test.caption
                    ))
        graph.stream.assert_not_called()

    def test_topdown_noop_produces_bulletin_without_downstream_call(self):
        project_dir = Path(__file__).resolve().parent.parent
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        mandate = PortfolioMandateDecision(action="NE_RIEN_LANCER", justification="Attendre.")
        with patch("agent_trader.app", graph), \
             patch("paper_trading.get_snapshot", return_value=paper_snapshot), \
             patch("lesson_manager.list_postmortems", return_value=[]), \
             patch("memory_manager.get_pending_proposals", return_value=[]), \
             patch("portfolio_manager.get_portfolio_snapshot", return_value=SimpleNamespace(open_positions=[])), \
             patch("portfolio_manager.run_pm_mandate", return_value=(mandate, {})) as upstream, \
             patch("portfolio_manager.qualify_mandate") as qualify, \
             patch("portfolio_manager.run_portfolio_review") as review:
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            self.assertFalse(at.get_by_key("topdown_obsidian_0").value)
            at.get_by_key("topdown_launch").click().run()
            self.assertFalse(at.exception)
            self.assertFalse(upstream.call_args.kwargs["obsidian_consent"])
            self.assertIsNone(upstream.call_args.kwargs["obsidian_context"])
            qualify.assert_not_called()
            review.assert_not_called()
            self.assertTrue(any("NE_RIEN_LANCER" in x.value for x in at.markdown))
            self.assertTrue(any("statu quo" in x.value for x in at.text))
            self.assertFalse(at.get_by_key("topdown_obsidian_1").value)

    def test_topdown_validation_error_shows_safe_field_diagnostic(self):
        project_dir = Path(__file__).resolve().parent.parent
        secret = "PRIVATE-RESPONSE-SECRET"
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = {
            "action": secret, "justification": secret, secret: secret,
        }
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        pm_snapshot = PortfolioSnapshot(
            cash_available=500, realized_pnl=0, equity=500, total_capital=500,
            portfolio_allocations={"LOW": 0, "MEDIUM": 0, "HIGH": 0}, open_positions=[],
        )
        with patch("agent_trader.app", graph), \
             patch("agent_trader.create_llm", return_value=model), \
             patch("paper_trading.get_snapshot", return_value=paper_snapshot), \
             patch("lesson_manager.list_postmortems", return_value=[]), \
             patch("memory_manager.get_pending_proposals", return_value=[]), \
             patch("portfolio_manager.get_portfolio_snapshot", return_value=pm_snapshot), \
             patch("portfolio_manager._pm_lessons", return_value=[]):
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            at.get_by_key("topdown_launch").click().run()
            self.assertFalse(at.exception)
            errors = " ".join(element.value for element in at.error)
            for expected in ("portfolio_manager", "ValidationError", "PortfolioMandateDecision", "action"):
                self.assertIn(expected, errors)
            self.assertNotIn(secret, errors)
            self.assertEqual(model.with_structured_output.return_value.invoke.call_count, 2)

    def test_topdown_position_retry_failure_shows_safe_diagnostic(self):
        project_dir = Path(__file__).resolve().parent.parent
        secret = "PRIVATE-RESPONSE-SECRET"
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = PortfolioManagerDecision(
            action="NE_RIEN_ACHETER", proposal_evaluations=[], portfolio_summary=secret,
        )
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        snapshot = PortfolioSnapshot(
            cash_available=500, realized_pnl=0, equity=500, total_capital=500,
            portfolio_allocations={"LOW": 0, "MEDIUM": 0, "HIGH": 0},
            open_positions=[{"id": 1, "ticker": "AAPL"}],
        )
        mandate = PortfolioMandateDecision(action="NE_RIEN_LANCER", justification="Attendre.")
        with patch("agent_trader.app", graph), \
             patch("agent_trader.create_llm", return_value=model), \
             patch("paper_trading.get_snapshot", return_value=paper_snapshot), \
             patch("lesson_manager.list_postmortems", return_value=[]), \
             patch("memory_manager.get_pending_proposals", return_value=[]), \
             patch("portfolio_manager.get_portfolio_snapshot", return_value=snapshot), \
             patch("portfolio_manager.run_pm_mandate", return_value=(mandate, {})), \
             patch("portfolio_manager._pm_lessons", return_value=[]):
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            at.get_by_key("topdown_launch").click().run()
            self.assertFalse(at.exception)
            error = " ".join(x.value for x in at.error)
            self.assertIn("exactement une fois chaque position", error)
            self.assertIn("position_id", error)
            self.assertNotIn(secret, error)
            self.assertEqual(model.with_structured_output.return_value.invoke.call_count, 2)

    def test_topdown_selective_actions_close_first_and_show_rejections(self):
        project_dir = Path(__file__).resolve().parent.parent
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 100.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        proposals = [
            {"id": 1, "ticker": "BUY", "side": "LONG", "allocation_pct": .05,
             "expires_at": "2099-01-01T00:00:00+00:00", "thesis": "Test"},
            {"id": 2, "ticker": "BLOCK", "side": "LONG", "allocation_pct": .05,
             "expires_at": "2099-01-01T00:00:00+00:00", "thesis": "Test"},
        ]
        positions = [
            {"id": 3, "ticker": "OLD", "threshold_status": "SL_HIT"},
            {"id": 4, "ticker": "KEEP", "threshold_status": "NONE"},
        ]
        mandate = PortfolioMandateDecision(
            action="LANCER_RECHERCHE", justification="Test",
            candidates=[{"ticker": "BUY", "risk_category": "LOW", "justification": "Test"},
                        {"ticker": "BAD", "risk_category": "LOW", "justification": "Test"}],
        )
        decision = PortfolioManagerDecision(
            action="APPROUVER_PLANS", portfolio_summary="Synthèse.",
            proposal_evaluations=[
                ProposalEvaluation(proposal_id=1, ticker="BUY", decision="VALIDER", justification="OK"),
                ProposalEvaluation(proposal_id=2, ticker="BLOCK", decision="VALIDER", justification="OK"),
            ],
            position_evaluations=[
                PositionEvaluation(position_id=3, ticker="OLD", action="CLÔTURER",
                                   reason="SL_OU_TP_ATTEINT", justification="Stop atteint."),
                PositionEvaluation(position_id=4, ticker="KEEP", action="CLÔTURER",
                                   reason="INVALIDATION_THESE", justification="Thèse invalidée."),
            ],
        )
        events = []
        with patch("agent_trader.app", graph), \
             patch("paper_trading.get_snapshot", return_value=paper_snapshot), \
             patch("lesson_manager.list_postmortems", return_value=[]), \
             patch("memory_manager.get_pending_proposals", return_value=proposals), \
             patch("portfolio_manager.get_portfolio_snapshot", return_value=SimpleNamespace(open_positions=positions)), \
             patch("portfolio_manager.run_pm_mandate", return_value=(mandate, {})) as upstream, \
             patch("portfolio_manager.qualify_mandate", return_value={
                 "proposals": [proposals[0]],
                 "rejected": [{"ticker": "BAD", "status": "ÉCARTÉ", "reasons": ["Trois refus"]}],
             }) as qualify, \
             patch("portfolio_manager.run_portfolio_review", return_value=(
                 decision, {1: "VALIDÉ", 2: "Cash insuffisant"}, {"role": "portfolio_manager"},
             )) as review, \
             patch("paper_trading.close_position", side_effect=lambda *a, **k: events.append(("close", a, k))), \
             patch("portfolio_manager.approve_proposal_and_open_paper",
                   side_effect=lambda *a, **k: events.append(("buy", a, k))), \
             patch("portfolio_manager.reject_reviewed_proposal",
                   side_effect=lambda *a, **k: events.append(("reject", a, k))):
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            at.get_by_key("topdown_launch").click().run()
            self.assertFalse(at.exception)
            self.assertFalse(upstream.call_args.kwargs["obsidian_consent"])
            self.assertFalse(qualify.call_args.kwargs["obsidian_consent"])
            self.assertFalse(review.call_args.kwargs["obsidian_consent"])
            self.assertTrue(any("Trois refus" in x.value for x in at.text))
            self.assertTrue(any("Cash insuffisant" in x.value for x in at.caption))
            bulletin_id = at.session_state["topdown_bulletin"]["id"]
            at.get_by_key(f"bulletin_close_{bulletin_id}_4").uncheck().run()
            at.get_by_key(f"bulletin_reject_unchecked_{bulletin_id}").check().run()
            at.get_by_key("bulletin_accept").click().run()
            self.assertFalse(at.exception)
            self.assertEqual([event[0] for event in events], ["close", "buy", "reject"])
            self.assertEqual(events[0][1][0], 3)
            self.assertEqual(events[0][2]["expected_position"], positions[0])
            self.assertTrue(events[1][2]["human_approval"])
            self.assertEqual(events[2][1][0], 2)
            self.assertTrue(any("exécutée" in x.value for x in at.text))
            events.clear()
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            at.get_by_key("topdown_launch").click().run()
            at.get_by_key("bulletin_reject_all").click().run()
            self.assertFalse(at.exception)
            self.assertEqual([event[0] for event in events], ["reject", "reject"])
            self.assertTrue(any("Clôture OLD" in x.value and "rejetée" in x.value for x in at.text))

    def test_topdown_consent_and_retry_preserve_mandate(self):
        project_dir = Path(__file__).resolve().parent.parent
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        mandate = PortfolioMandateDecision(
            action="LANCER_RECHERCHE", justification="Test",
            candidates=[{"ticker": "BUY", "risk_category": "LOW", "justification": "Test"}],
        )
        with patch("agent_trader.app", graph), \
             patch("paper_trading.get_snapshot", return_value=paper_snapshot), \
             patch("lesson_manager.list_postmortems", return_value=[]), \
             patch("memory_manager.get_pending_proposals", return_value=[]), \
             patch("portfolio_manager.get_portfolio_snapshot", return_value=SimpleNamespace(open_positions=[])), \
             patch("portfolio_manager.proposal_obsidian_context", return_value="Notes") as context, \
             patch("portfolio_manager.run_pm_mandate", return_value=(mandate, {})) as upstream, \
             patch("portfolio_manager.qualify_mandate", side_effect=[
                 ValueError("Échec simulé"), {"proposals": [], "rejected": []},
             ]) as qualify:
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            at.get_by_key("topdown_obsidian_0").check().run()
            at.get_by_key("topdown_launch").click().run()
            self.assertTrue(any("Échec simulé" in x.value for x in at.error))
            job_id = at.session_state["topdown_job"]["id"]
            at.run()
            at.get_by_key("topdown_retry").click().run()
            self.assertFalse(at.exception)
            context.assert_called_once()
            upstream.assert_called_once()
            self.assertEqual(upstream.call_args.kwargs["obsidian_context"], "Notes")
            self.assertTrue(qualify.call_args.kwargs["obsidian_consent"])
            self.assertEqual(qualify.call_args.kwargs["mandate_id"], job_id)

    def test_topdown_oversized_warning_survives_interrupted_review(self):
        project_dir = Path(__file__).resolve().parent.parent
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        paper_snapshot = {
            "initial_capital": 500.0, "base_currency": "EUR", "equity": 500.0,
            "cash_available": 500.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "max_drawdown_pct": 0.0, "positions": [],
        }
        mandate = PortfolioMandateDecision(
            action="LANCER_RECHERCHE", justification="Test",
            candidates=[{"ticker": "AAPL", "risk_category": "LOW", "justification": "Test"}],
        )
        qualification = {
            "proposals": [], "rejected": [],
            "obsidian_warnings": [{"ticker": "AAPL", "files": ["oversized.md"]}],
        }
        decision = PortfolioManagerDecision(
            action="NE_RIEN_ACHETER", proposal_evaluations=[], portfolio_summary="Attendre.",
        )
        snapshot = SimpleNamespace(open_positions=[{"id": 1}])
        with patch("agent_trader.app", graph), \
             patch("paper_trading.get_snapshot", return_value=paper_snapshot), \
             patch("lesson_manager.list_postmortems", return_value=[]), \
             patch("memory_manager.get_pending_proposals", return_value=[]), \
             patch("portfolio_manager.get_portfolio_snapshot", return_value=snapshot), \
             patch("portfolio_manager.run_pm_mandate", return_value=(mandate, {})), \
             patch("portfolio_manager.qualify_mandate", return_value=qualification), \
             patch("portfolio_manager.run_portfolio_review", side_effect=[
                 ValueError("Échec simulé"), (decision, {}, {}),
             ]):
            at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
            at.get_by_key("topdown_launch").click().run()
            self.assertTrue(any("64 Kio" in x.value and "AAPL" in x.value for x in at.warning))
            self.assertTrue(any(x.value == "oversized.md" for x in at.text))
            at.run()
            at.get_by_key("topdown_retry").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("64 Kio" in x.value and "AAPL" in x.value for x in at.warning))
            self.assertTrue(any(x.value == "oversized.md" for x in at.text))

    def test_topdown_real_transactions_close_then_open_and_queue_postmortem(self):
        import memory_manager
        import paper_trading
        from agent_trader import SpecialistDecision, build_initial_state, queue_proposal_node
        from data_contracts import MarketDataPayload, MarketDataResult, TradeLogEntry
        from portfolio_manager import approve_proposal_and_open_paper

        project_dir = Path(__file__).resolve().parent.parent
        graph = Mock()
        graph.get_graph.return_value.draw_mermaid.return_value = "graph TD\n    A --> B"
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "memory.sqlite"
            with patch("memory_manager.chemin_db", db):
                memory_manager.init_db()
                entry = TradeLogEntry(
                    ticker="OLD", plan_status="structured", thesis="Thèse initiale.",
                    portfolio_currency="EUR", risk_decision="VALIDÉ", human_decision="APPROUVÉ",
                    human_override=False, market_sector="Finance",
                )
                request = paper_trading.PaperTradeRequest(
                    ticker="OLD", side="LONG", risk_category="LOW", quote_currency="EUR",
                    base_currency="EUR", entry_price=100, allocation_pct=0.1,
                    stop_loss=90, take_profit=120, round_trip_fee_pct=0.002,
                    slippage_per_execution_pct=0.0005, market_data_timestamp=now,
                    market_data_fetched_at=now, market_data_source="test",
                    fx_quote=paper_trading.FxQuote(1, now, now, "test"),
                )
                memory_manager.sauvegarder_decision("OLD", "Test", entry, paper_trade_request=request)
                market = MarketDataResult(
                    status="success", data=MarketDataPayload(
                        actif="AAPL", nom_entreprise="Apple", secteur="Technology",
                        prix_cloture_jour=100, volume_jour=1000, plus_haut_52_semaines=120,
                        plus_bas_52_semaines=80, ratio_pe=20, data_timestamp=now, currency="EUR",
                    ), fetched_at=now,
                )
                state = build_initial_state()
                state.update({
                    "ticker_symbol": "AAPL", "risk_decision": "VALIDÉ", "human_decision": "EN_FILE",
                    "risk_approval_note": "Test", "investment_plan": "Plan.",
                    "market_data_results": {"AAPL": market.model_dump(mode="json")},
                    "last_specialist_decision": SpecialistDecision(
                        action="PLAN_FINAL", investment_thesis="Thèse qualitative.",
                        side="LONG", entry_price=100, stop_loss=95, take_profit=110,
                        allocation_pct=0.05, risk_category="LOW",
                    ),
                })
                queue_proposal_node(state, {"configurable": {"thread_id": "bulletin-test"}})
                proposal = memory_manager.get_pending_proposals()[0]
                position = get_portfolio_snapshot().open_positions[0]
                mandate = PortfolioMandateDecision(
                    action="LANCER_RECHERCHE", justification="Test",
                    candidates=[{"ticker": "AAPL", "risk_category": "LOW", "justification": "Test"}],
                )
                decision = PortfolioManagerDecision(
                    action="APPROUVER_PLANS", portfolio_summary="Test",
                    proposal_evaluations=[ProposalEvaluation(
                        proposal_id=proposal["id"], ticker="AAPL", decision="VALIDER", justification="Test",
                    )],
                    position_evaluations=[PositionEvaluation(
                        position_id=position["id"], ticker="OLD", action="CLÔTURER",
                        reason="INVALIDATION_THESE", justification="Thèse invalidée.",
                    )],
                )
                model = Mock()
                model.with_structured_output.return_value.invoke.return_value = decision
                get_paper_snapshot = paper_trading.get_snapshot
                close = paper_trading.close_position
                events = []

                def close_real(position_id, **kwargs):
                    events.append("close")
                    return close(position_id, db, **kwargs)

                def approve_real(*args, **kwargs):
                    events.append("buy")
                    return approve_proposal_and_open_paper(*args, **kwargs)

                with patch("agent_trader.app", graph), \
                     patch("paper_trading.get_snapshot", side_effect=lambda: get_paper_snapshot(db)), \
                     patch("paper_trading.close_position", side_effect=close_real), \
                     patch("paper_trading._fresh_market_quote", return_value=(100, "EUR", now, now, "test")), \
                     patch("paper_trading.get_fx_quote", return_value=paper_trading.FxQuote(1, now, now, "test")), \
                     patch("lesson_manager.list_postmortems", return_value=[]), \
                     patch("portfolio_manager.run_pm_mandate", return_value=(mandate, {})), \
                     patch("portfolio_manager.qualify_mandate", return_value={
                         "proposals": [proposal],
                         "rejected": [{"ticker": "BAD", "status": "ÉCARTÉ", "reasons": ["Refus"]}],
                     }), \
                     patch("agent_trader.create_llm", return_value=model), \
                     patch("portfolio_manager.approve_proposal_and_open_paper", side_effect=approve_real):
                    at = AppTest.from_file(str(project_dir / "app_ui.py")).run()
                    at.get_by_key("topdown_launch").click().run()
                    self.assertFalse(at.exception)
                    self.assertEqual(at.session_state["topdown_bulletin"]["controls"][proposal["id"]], "VALIDÉ")
                    self.assertEqual(events, [])
                    at.get_by_key("bulletin_accept").click().run()
                    self.assertFalse(at.exception)
                    self.assertEqual(events, ["close", "buy"])
                    self.assertTrue(any("exécuté" in x.value for x in at.text))
                with closing(sqlite3.connect(db)) as connection:
                    self.assertEqual(connection.execute(
                        "SELECT ticker, status FROM paper_positions ORDER BY id"
                    ).fetchall(), [("OLD", "CLOSED"), ("AAPL", "OPEN")])
                    self.assertEqual(connection.execute(
                        "SELECT status FROM paper_postmortems WHERE position_id = ?", (position["id"],)
                    ).fetchone(), ("PENDING",))
                    self.assertEqual(connection.execute(
                        "SELECT status FROM trade_proposals WHERE id = ?", (proposal["id"],)
                    ).fetchone(), ("APPROVED",))


if __name__ == "__main__":
    unittest.main(verbosity=2)
