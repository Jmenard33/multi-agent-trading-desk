import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

import scenario_portfolios
from scenario_portfolios import (
    MAX_SCENARIOS,
    MAX_STORE_BYTES,
    ScenarioCollection,
    ScenarioHolding,
    ScenarioPMReview,
    ScenarioPortfolio,
    analyze_scenario,
    load_scenarios,
    parse_holdings_import,
    run_scenario_pm_review,
    save_scenario,
    validate_holdings,
)
from economic_assumptions import write_json_atomically


def sample_scenario(**updates):
    values = {
        "name": "Allocation test",
        "base_currency": "EUR",
        "initial_cash": "1000.00",
        "holdings": [
            {
                "ticker": "AAPL",
                "quantity": "2",
                "average_cost": "100",
                "sector": "Technology",
                "risk_pocket": "MEDIUM",
            },
        ],
    }
    values.update(updates)
    return ScenarioPortfolio(**values)


class TestScenarioPortfolioStorage(unittest.TestCase):
    def test_scenario_round_trip_and_update_use_only_the_dedicated_json_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenarios.json"
            precise = sample_scenario(holdings=[{
                "ticker": "AAPL",
                "quantity": "1.123456789012345678",
                "average_cost": "2.123456789012345678",
            }])
            original = save_scenario(precise, path)
            self.assertTrue(path.exists())
            loaded = load_scenarios(path)
            self.assertEqual(len(loaded.portfolios), 1)
            self.assertEqual(loaded.portfolios[0].scenario_id, original.scenario_id)
            self.assertEqual(loaded.portfolios[0].holdings[0].ticker, "AAPL")
            self.assertEqual(
                str(loaded.portfolios[0].holdings[0].quantity),
                "1.123456789012345678",
            )

            edited = ScenarioPortfolio(
                scenario_id=original.scenario_id,
                name="Allocation révisée",
                base_currency="USD",
                initial_cash="1250.50",
                holdings=[],
            )
            save_scenario(edited, path)
            saved = load_scenarios(path).portfolios[0]
            self.assertEqual(saved.name, "Allocation révisée")
            self.assertEqual(saved.base_currency, "USD")
            self.assertEqual(str(saved.initial_cash), "1250.50")

    def test_model_and_import_validation_reject_invalid_or_unbounded_values(self):
        with self.assertRaises(ValidationError):
            sample_scenario(base_currency="EU")
        with self.assertRaises(ValueError):
            validate_holdings([{"ticker": "AAPL", "quantity": 0}])
        with self.assertRaises(ValueError):
            validate_holdings([{"ticker": "AAPL", "secret": "not allowed"}])
        with self.assertRaises(ValueError):
            validate_holdings([{"ticker": "AAPL"}] * 251)
        with self.assertRaises(ValidationError):
            sample_scenario(initial_cash="1e100")
        with self.assertRaises(ValueError):
            validate_holdings([{"ticker": "AAPL", "quantity": "1e-100"}])
        with self.assertRaises(ValueError):
            validate_holdings([{"ticker": "AAPL", "quantity": "9" * 65}])
        with self.assertRaises(ValueError):
            parse_holdings_import("portfolio.csv", b"x" * 1_000_001)

    def test_formula_sectors_and_non_text_risk_pockets_are_rejected(self):
        for prefix in ("=", "+", "-", "@"):
            with self.subTest(prefix=prefix), self.assertRaises(ValidationError):
                ScenarioHolding(ticker="AAPL", sector=f"{prefix}formula")
        with self.assertRaises(ValidationError):
            ScenarioHolding(ticker="AAPL", risk_pocket=5)
        self.assertIsNone(ScenarioHolding(ticker="AAPL", risk_pocket="").risk_pocket)

    def test_scenario_count_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenarios.json"
            for index in range(MAX_SCENARIOS):
                save_scenario(
                    ScenarioPortfolio(
                        name=f"Scenario {index}",
                        base_currency="EUR",
                        initial_cash=0,
                    ),
                    path,
                )
            with self.assertRaises(ValueError):
                save_scenario(
                    ScenarioPortfolio(
                        name="One too many",
                        base_currency="EUR",
                        initial_cash=0,
                    ),
                    path,
                )

    def test_concurrent_saves_do_not_drop_scenarios(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenarios.json"
            scenarios = [
                ScenarioPortfolio(
                    name=f"Concurrent {index}",
                    base_currency="EUR",
                    initial_cash=index,
                )
                for index in range(8)
            ]
            with ThreadPoolExecutor(max_workers=len(scenarios)) as executor:
                list(executor.map(lambda item: save_scenario(item, path), scenarios))
            self.assertEqual(len(load_scenarios(path).portfolios), len(scenarios))

    def test_store_limit_uses_written_bytes_and_reads_legacy_over_one_mib_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenarios.json"
            holdings = [
                ScenarioHolding(
                    ticker="A" * 32,
                    quantity="1.123456789012345678",
                    average_cost="123456789.123456789012345678",
                    sector="S" * 64,
                    risk_pocket="HIGH",
                )
                for _ in range(250)
            ]
            portfolios = [
                ScenarioPortfolio(
                    name=f"Portfolio {index}",
                    base_currency="EUR",
                    initial_cash="1000000.00",
                    holdings=holdings,
                )
                for index in range(MAX_SCENARIOS)
            ]
            write_json_atomically(
                path,
                ScenarioCollection(portfolios=portfolios).model_dump(mode="json"),
            )
            previous_size = path.stat().st_size
            self.assertGreater(previous_size, 1_000_000)
            self.assertLessEqual(previous_size, MAX_STORE_BYTES)
            self.assertEqual(len(load_scenarios(path).portfolios), MAX_SCENARIOS)

            edited = portfolios[0].model_copy(update={"name": "Portfolio updated"})
            save_scenario(edited, path)
            written_size = path.stat().st_size
            self.assertGreater(written_size, 1_000_000)
            self.assertLessEqual(written_size, MAX_STORE_BYTES)
            saved_portfolio = next(
                item for item in load_scenarios(path).portfolios
                if item.scenario_id == edited.scenario_id
            )
            self.assertEqual(saved_portfolio.name, "Portfolio updated")
            self.assertEqual(path.with_name("scenarios.json.bak").stat().st_size, previous_size)

    def test_corruption_and_write_failures_preserve_backup_with_distinct_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenarios.json"
            corrupted = b'{"version":'
            path.write_bytes(corrupted)
            with self.assertRaisesRegex(ValueError, "JSON ou schéma"):
                load_scenarios(path)
            self.assertEqual(path.with_name("scenarios.json.bak").read_bytes(), corrupted)

            path.unlink()
            path.with_name("scenarios.json.bak").unlink()
            saved = save_scenario(sample_scenario(), path)
            original_bytes = path.read_bytes()
            with patch(
                "scenario_portfolios.write_json_atomically",
                side_effect=ValueError("disk unavailable"),
            ):
                with self.assertRaisesRegex(ValueError, "Écriture.*impossible"):
                    save_scenario(
                        saved.model_copy(update={"name": "Updated scenario"}),
                        path,
                    )
            self.assertEqual(path.read_bytes(), original_bytes)
            self.assertEqual(path.with_name("scenarios.json.bak").read_bytes(), original_bytes)

    def test_recursive_json_import_and_store_fail_safely(self):
        nested = ("[" * 1500 + "0" + "]" * 1500).encode("ascii")
        with self.assertRaisesRegex(ValueError, "Import invalide"):
            parse_holdings_import("nested.json", nested)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenarios.json"
            path.write_bytes(nested)
            with self.assertRaisesRegex(ValueError, "JSON ou schéma"):
                load_scenarios(path)
            self.assertEqual(path.with_name("scenarios.json.bak").read_bytes(), nested)

    def test_csv_and_json_import_normalize_allowed_holding_fields(self):
        csv_rows = parse_holdings_import(
            "holdings.csv",
            b"ticker,quantity,pru,sector,risk_pocket\n aapl ,2,100,Technology,medium\n",
        )
        self.assertEqual(len(csv_rows), 1)
        self.assertEqual(csv_rows[0].ticker, "AAPL")
        self.assertEqual(csv_rows[0].average_cost, 100)
        self.assertEqual(csv_rows[0].risk_pocket, "MEDIUM")

        json_rows = parse_holdings_import(
            "holdings.json",
            b'[{"ticker":"MSFT","quantity":"1.5","average_cost":"250"}]',
        )
        self.assertEqual(json_rows[0].ticker, "MSFT")
        self.assertEqual(json_rows[0].quantity, 1.5)

    def test_deterministic_analysis_flags_duplicates_and_unpriced_exposure(self):
        scenario = sample_scenario(holdings=[
            {
                "ticker": "AAPL", "quantity": "2", "average_cost": "100",
                "sector": "Technology", "risk_pocket": "MEDIUM",
            },
            {"ticker": "AAPL"},
            {
                "ticker": "MSFT", "quantity": "1", "average_cost": "200",
                "sector": "technology", "risk_pocket": "LOW",
            },
        ])
        analysis = analyze_scenario(scenario)
        self.assertEqual(analysis["known_cost_basis"], 400)
        self.assertEqual(analysis["equity_at_cost"], 1400)
        self.assertFalse(analysis["basis_complete"])
        self.assertEqual(analysis["duplicate_tickers"], ["AAPL"])
        self.assertEqual(analysis["unknown_basis_tickers"], ["AAPL"])
        self.assertEqual(len(analysis["sector_exposure"]), 1)
        self.assertEqual(analysis["sector_exposure"][0]["known_basis"], 400)

    def test_pm_review_uses_one_mocked_read_only_structured_call(self):
        scenario = sample_scenario()
        selection = Mock()
        selection.model_dump.return_value = {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "temperature": 0.0,
        }
        model = Mock()
        structured_model = Mock()
        model.with_structured_output.return_value = structured_model
        structured_model.invoke.return_value = {
            "summary": "Concentration technologique à surveiller.",
            "findings": [{"category": "SECTEUR", "observation": "Étiquette saisie manuellement."}],
        }
        with patch("agent_trader.resolve_model_config", return_value=selection), patch(
            "agent_trader.create_llm", return_value=model,
        ):
            review = run_scenario_pm_review(
                scenario,
                {"configurable": {"model_config": {"portfolio_manager": {}}}},
            )

        self.assertIsInstance(review, ScenarioPMReview)
        self.assertEqual(review.findings[0].category, "SECTEUR")
        self.assertEqual(structured_model.invoke.call_count, 1)


class TestScenarioPortfolioUI(unittest.TestCase):
    def test_scenario_context_creates_portfolio_and_never_renders_paper_actions(self):
        project_dir = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenarios.json"
            with patch.object(scenario_portfolios, "DEFAULT_SCENARIOS_PATH", path), \
                 patch("paper_trading.get_snapshot") as get_snapshot, \
                 patch("paper_trading.close_position") as close_position, \
                 patch("paper_trading.refresh_positions") as refresh_positions, \
                 patch("paper_trading.delete_post_mortem") as delete_post_mortem, \
                 patch("memory_manager.sauvegarder_decision") as save_trade, \
                 patch("memory_manager.insert_proposal_to_queue") as queue_proposal, \
                 patch("portfolio_manager.approve_proposal_and_open_paper") as open_paper, \
                 patch("post_mortem.analyze_closed_position") as analyze_post_mortem:
                app_test = AppTest.from_file(str(project_dir / "app_ui.py"))
                app_test.session_state["portfolio_context"] = "Scénario manuel"
                app_test.run()
                self.assertFalse(app_test.exception)
                self.assertEqual(
                    app_test.get_by_key("portfolio_context").value,
                    "Scénario manuel",
                )
                self.assertTrue(any("Portefeuilles scénarios" in item.value for item in app_test.title))
                self.assertTrue(app_test.get_by_key("scenario_save"))
                self.assertEqual(len(app_test.tabs), 0)

                app_test.session_state["scenario_name_input"] = "Scénario UI"
                app_test.session_state["scenario_currency_input"] = "USD"
                app_test.session_state["scenario_cash_input"] = "2500.50"
                app_test.run()
                app_test.get_by_key("scenario_save").click().run()
                self.assertFalse(app_test.exception)
                saved = load_scenarios(path).portfolios
                self.assertEqual(len(saved), 1)
                self.assertEqual(saved[0].name, "Scénario UI")
                self.assertEqual(saved[0].base_currency, "USD")
                self.assertEqual(str(saved[0].initial_cash), "2500.50")
                for operation in (
                    get_snapshot, close_position, refresh_positions, delete_post_mortem,
                    save_trade, queue_proposal, open_paper, analyze_post_mortem,
                ):
                    operation.assert_not_called()

    def test_imported_rows_remain_until_scenario_is_saved(self):
        project_dir = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenarios.json"
            scenario = save_scenario(sample_scenario(), path)
            with patch.object(scenario_portfolios, "DEFAULT_SCENARIOS_PATH", path), \
                 patch("paper_trading.get_snapshot") as get_snapshot, \
                 patch("paper_trading.close_position") as close_position, \
                 patch("memory_manager.sauvegarder_decision") as save_trade:
                app_test = AppTest.from_file(str(project_dir / "app_ui.py"))
                app_test.session_state["portfolio_context"] = "Scénario manuel"
                app_test.session_state["scenario_selected_id"] = scenario.scenario_id
                app_test.run()
                app_test.get_by_key("scenario_holdings_upload").upload(
                    "holdings.csv",
                    b"ticker,quantity,average_cost,sector,risk_pocket\nMSFT,2,100,Technology,LOW\n",
                ).run()
                app_test.get_by_key("scenario_apply_import").click().run()
                self.assertIn("MSFT", str(app_test.data_editor[0].value))
                app_test.get_by_key("scenario_save").click().run()
                self.assertFalse(app_test.exception)
                saved = load_scenarios(path).portfolios[0]
                self.assertEqual([holding.ticker for holding in saved.holdings], ["MSFT"])
                get_snapshot.assert_not_called()
                close_position.assert_not_called()
                save_trade.assert_not_called()

    def test_consent_is_bound_to_scenario_provider_model_and_reset_after_review(self):
        project_dir = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenarios.json"
            first = save_scenario(sample_scenario(name="First scenario"), path)
            second = save_scenario(
                sample_scenario(name="Second scenario"),
                path,
            )
            result = ScenarioPMReview(summary="Mock review.", findings=[])
            with patch.object(scenario_portfolios, "DEFAULT_SCENARIOS_PATH", path), \
                 patch("agent_trader.get_available_model_providers", return_value=["openai", "anthropic"]), \
                 patch("agent_trader.get_model_provider_configuration_error", return_value=None), \
                 patch("scenario_portfolios.run_scenario_pm_review", return_value=result) as run_review:
                app_test = AppTest.from_file(str(project_dir / "app_ui.py"))
                app_test.session_state["portfolio_context"] = "Scénario manuel"
                app_test.session_state["scenario_selected_id"] = first.scenario_id
                app_test.run()

                first_consent = app_test.session_state["_scenario_pm_active_consent_key"]
                app_test.get_by_key(first_consent).check().run()
                self.assertTrue(app_test.get_by_key(first_consent).value)

                app_test.get_by_key("scenario_pm_model").set_value("gpt-test-other").run()
                model_consent = app_test.session_state["_scenario_pm_active_consent_key"]
                self.assertNotEqual(model_consent, first_consent)
                self.assertFalse(app_test.get_by_key(model_consent).value)
                app_test.get_by_key(model_consent).check().run()

                app_test.get_by_key("scenario_pm_provider").select("anthropic").run()
                provider_consent = app_test.session_state["_scenario_pm_active_consent_key"]
                self.assertNotEqual(provider_consent, model_consent)
                self.assertFalse(app_test.get_by_key(provider_consent).value)
                app_test.get_by_key(provider_consent).check().run()

                app_test.get_by_key("scenario_selected_id").select(second.scenario_id).run()
                scenario_consent = app_test.session_state["_scenario_pm_active_consent_key"]
                self.assertNotEqual(scenario_consent, provider_consent)
                self.assertFalse(app_test.get_by_key(scenario_consent).value)
                app_test.get_by_key(scenario_consent).check().run()
                app_test.get_by_key(f"scenario_pm_review_{second.scenario_id}").click().run()
                self.assertFalse(app_test.exception)
                run_review.assert_called_once()
                self.assertFalse(app_test.get_by_key(scenario_consent).value)

    def test_scenario_csv_import_is_bounded_and_pm_requires_explicit_consent(self):
        project_dir = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenarios.json"
            scenario = save_scenario(
                sample_scenario(holdings=[{
                    "ticker": "AAPL",
                    "quantity": "1.123456789012345678",
                    "average_cost": "2.123456789012345678",
                }]),
                path,
            )
            review = ScenarioPMReview(summary="Revue simulée.", findings=[])
            with patch.dict(os.environ, {"LANGSMITH_TRACING": "true"}), \
                 patch.object(scenario_portfolios, "DEFAULT_SCENARIOS_PATH", path), \
                 patch("agent_trader.get_model_provider_configuration_error", return_value=None), \
                 patch("scenario_portfolios.run_scenario_pm_review", return_value=review) as run_review, \
                 patch("paper_trading.get_snapshot") as get_snapshot, \
                 patch("paper_trading.close_position") as close_position, \
                 patch("paper_trading.refresh_positions") as refresh_positions, \
                 patch("paper_trading.delete_post_mortem") as delete_post_mortem, \
                 patch("memory_manager.sauvegarder_decision") as save_trade, \
                 patch("memory_manager.insert_proposal_to_queue") as queue_proposal, \
                 patch("portfolio_manager.approve_proposal_and_open_paper") as open_paper, \
                 patch("post_mortem.analyze_closed_position") as analyze_post_mortem:
                app_test = AppTest.from_file(str(project_dir / "app_ui.py"))
                app_test.session_state["portfolio_context"] = "Scénario manuel"
                app_test.session_state["scenario_selected_id"] = scenario.scenario_id
                app_test.run()
                self.assertFalse(app_test.exception)
                self.assertTrue(any(
                    "Le traçage LangSmith est actif" in item.value
                    for item in app_test.warning
                ))
                self.assertIn(
                    "1.123456789012345678",
                    str(app_test.data_editor[0].value),
                )
                run_review.assert_not_called()

                app_test.get_by_key("scenario_holdings_upload").upload(
                    "holdings.csv",
                    b"ticker,quantity,average_cost,sector,risk_pocket\nMSFT,2,100,Technology,LOW\n",
                ).run()
                self.assertFalse(app_test.exception)
                app_test.get_by_key("scenario_apply_import").click().run()
                self.assertFalse(app_test.exception)
                self.assertIn("MSFT", str(app_test.data_editor[0].value))

                consent_key = app_test.session_state["_scenario_pm_active_consent_key"]
                app_test.get_by_key(consent_key).check().run()
                app_test.get_by_key(f"scenario_pm_review_{scenario.scenario_id}").click().run()
                self.assertFalse(app_test.exception)
                run_review.assert_called_once()
                self.assertFalse(app_test.get_by_key(consent_key).value)
                self.assertTrue(any("Revue simulée." in item.value for item in app_test.text))
                for operation in (
                    get_snapshot, close_position, refresh_positions, delete_post_mortem,
                    save_trade, queue_proposal, open_paper, analyze_post_mortem,
                ):
                    operation.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
