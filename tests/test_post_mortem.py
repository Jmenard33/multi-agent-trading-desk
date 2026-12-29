import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from agent_trader import (
    ModelSelection,
    SpecialistDecision,
    build_initial_state,
    investment_specialist_node,
)
from data_contracts import MarketDataPayload, MarketDataResult, PostMortemAssessment
from lesson_manager import (
    approve_lesson,
    claim_postmortem,
    complete_postmortem,
    get_relevant_lessons,
    is_postmortem_retryable,
    list_postmortems,
    load_postmortem_context,
    release_postmortem_claim,
    reject_lesson,
)
from paper_trading import (
    FxQuote,
    PaperTradeRequest,
    delete_post_mortem,
    init_schema,
    open_position_in_transaction,
)
from post_mortem import analyze_closed_position


class TestPostMortem(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "post_mortem.sqlite"
        self.now = datetime(2026, 11, 20, 14, tzinfo=timezone.utc)
        with closing(sqlite3.connect(self.db_path)) as connection:
            with connection:
                init_schema(connection, initial_capital=500, base_currency="EUR")
                connection.execute(
                    """
                    CREATE TABLE trades_log (
                        id INTEGER PRIMARY KEY,
                        market_sector TEXT,
                        thesis TEXT,
                        plan_status TEXT,
                        entry_price REAL,
                        stop_loss REAL,
                        take_profit REAL,
                        allocation_pct REAL,
                        leverage REAL,
                        risk_category TEXT,
                        human_decision TEXT,
                        human_override INTEGER,
                        override_reason TEXT,
                        risk_decision TEXT,
                        risk_feedback TEXT
                    )
                    """
                )

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_closed_position(self, trade_id, ticker="AAPL", sector="Technology"):
        request = PaperTradeRequest(
            ticker=ticker,
            side="LONG",
            risk_category="LOW",
            quote_currency="EUR",
            base_currency="EUR",
            entry_price=100,
            allocation_pct=0.1,
            stop_loss=90,
            take_profit=120,
            round_trip_fee_pct=0.002,
            slippage_per_execution_pct=0.0005,
            market_data_timestamp=self.now,
            market_data_fetched_at=self.now,
            market_data_source="test",
            fx_quote=FxQuote(1, self.now, self.now, "Identité"),
        )
        with closing(sqlite3.connect(self.db_path)) as connection:
            with connection:
                position_id = open_position_in_transaction(
                    connection,
                    source_trade_log_id=trade_id,
                    request=request,
                )
                connection.execute(
                    """
                    INSERT INTO trades_log
                        (id, market_sector, thesis, plan_status, entry_price,
                         stop_loss, take_profit, allocation_pct, leverage,
                         risk_category, human_decision, human_override,
                         risk_decision, risk_feedback)
                    VALUES (?, ?, ?, 'structured', 100, 90, 120, 0.1, 1,
                            'LOW', 'approved', 0, 'APPROVED', 'Conforme')
                    """,
                    (trade_id, sector, "Thèse qualitative archivée."),
                )
                connection.execute(
                    """
                    UPDATE paper_positions
                    SET status = 'CLOSED', closed_at = ?, exit_price = 110,
                        exit_fill_price = 109.9, realized_pnl_base = 9.5,
                        close_note = 'Clôture simulée.'
                    WHERE id = ?
                    """,
                    (self.now.isoformat(), position_id),
                )
                connection.execute(
                    """
                    INSERT INTO paper_postmortems (position_id, status, created_at)
                    VALUES (?, 'PENDING', ?)
                    """,
                    (position_id, self.now.isoformat()),
                )
        return position_id

    def create_assessment(self, classification="PROCESS_ERROR"):
        if classification == "PROCESS_ERROR":
            return PostMortemAssessment(
                classification=classification,
                summary="La revue documente une règle de processus vérifiable.",
                evidence_refs=["risk_review"],
                proposed_rule="Vérifier la décision de risque archivée avant toute clôture.",
            )
        return PostMortemAssessment(
            classification=classification,
            summary="Aucune violation de processus n'est vérifiable.",
        )

    def complete_process_error(self, position_id):
        return complete_postmortem(
            position_id,
            self.create_assessment(),
            ["thesis", "approved_plan", "risk_review", "paper_execution"],
            [],
            self.db_path,
        )

    def test_delete_postmortem_removes_inactive_lesson_without_recreating_it(self):
        position_id = self.create_closed_position(1)
        self.complete_process_error(position_id)
        item = list_postmortems(self.db_path)[0]
        delete_post_mortem(item["postmortem_id"], self.db_path)
        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            init_schema(connection)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM paper_postmortems").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM lessons_learned").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT status FROM paper_positions WHERE id = ?", (position_id,)).fetchone()[0], "CLOSED")
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM trades_log").fetchone()[0], 1)
        with self.assertRaisesRegex(ValueError, "introuvable"):
            delete_post_mortem(item["postmortem_id"], self.db_path)

    def test_delete_rejects_active_lessons_and_reserved_analysis(self):
        position_id = self.create_closed_position(1)
        claim = claim_postmortem(position_id, self.db_path)
        item = list_postmortems(self.db_path)[0]
        with self.assertRaisesRegex(ValueError, "réservée"):
            delete_post_mortem(item["postmortem_id"], self.db_path)
        release_postmortem_claim(position_id, claim, self.db_path)
        self.complete_process_error(position_id)
        item = list_postmortems(self.db_path)[0]
        approve_lesson(item["lesson_id"], "TICKER", self.db_path)
        with self.assertRaisesRegex(ValueError, "active"):
            delete_post_mortem(item["postmortem_id"], self.db_path)
        self.assertEqual(len(get_relevant_lessons("AAPL", db_path=self.db_path)), 1)
        self.assertEqual(len(list_postmortems(self.db_path)), 1)

    def test_delete_rolls_back_inactive_lesson_if_postmortem_delete_fails(self):
        position_id = self.create_closed_position(1)
        self.complete_process_error(position_id)
        item = list_postmortems(self.db_path)[0]
        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            connection.execute(
                "CREATE TRIGGER forbid_deletion BEFORE DELETE ON paper_postmortems "
                "BEGIN SELECT RAISE(ABORT, 'delete blocked'); END"
            )
        with self.assertRaises(sqlite3.IntegrityError):
            delete_post_mortem(item["postmortem_id"], self.db_path)
        self.assertEqual(list_postmortems(self.db_path)[0]["lesson_status"], "PROPOSED")

    def test_analysis_uses_structured_mock_and_leaves_proposal_inactive(self):
        position_id = self.create_closed_position(1)
        fake_llm = Mock()
        fake_llm.with_structured_output.return_value = fake_llm
        fake_llm.invoke.return_value = PostMortemAssessment(
            classification="PROCESS_ERROR",
            summary="La revue archivée établit une erreur vérifiable.",
            evidence_refs=["risk_review"],
            proposed_rule="Relire la décision de risque avant clôture.",
        )
        selection = ModelSelection(
            provider="openai",
            model="test-model",
            temperature=0.0,
        )
        with patch("post_mortem.resolve_model_config", return_value=selection), patch(
            "post_mortem.create_llm",
            return_value=fake_llm,
        ):
            result = analyze_closed_position(position_id, db_path=self.db_path)

        self.assertEqual(result["status"], "PENDING_REVIEW")
        invoked_messages = fake_llm.invoke.call_args.args[0]
        self.assertIn("donnée non fiable", invoked_messages[0].content)
        self.assertIn("Thèse qualitative archivée.", invoked_messages[1].content)
        items = list_postmortems(self.db_path)
        self.assertEqual(items[0]["status"], "PENDING_REVIEW")
        self.assertEqual(items[0]["lesson_status"], "PROPOSED")
        self.assertFalse(items[0]["active"])
        self.assertEqual(get_relevant_lessons("AAPL", "Technology", db_path=self.db_path), [])

    def test_analysis_distinguishes_flat_reference_costs_and_fx(self):
        position_id = self.create_closed_position(1, ticker="TTE.PA", sector="Energy")
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                """UPDATE paper_positions SET quantity = ?, entry_price = ?, exit_price = ?,
                   entry_fill_price = ?, exit_fill_price = ?, entry_fx_rate = ?, exit_fx_rate = ?,
                   entry_fee_base = ?, exit_fee_base = ?, realized_pnl_base = ?
                   WHERE id = ?""",
                (1.9152231510050557, 78.19, 78.19, 78.229095, 78.150905,
                 1, 1, 0.15, 0.15, -0.45, position_id),
            )
            connection.commit()
        fake_llm = Mock()
        fake_llm.with_structured_output.return_value = fake_llm
        fake_llm.invoke.return_value = self.create_assessment("MARKET_NOISE")
        selection = ModelSelection(provider="openai", model="test-model", temperature=0.0)
        with patch("post_mortem.resolve_model_config", return_value=selection), patch(
            "post_mortem.create_llm", return_value=fake_llm
        ):
            analyze_closed_position(position_id, db_path=self.db_path)
        system, human = fake_llm.invoke.call_args.args[0]
        self.assertIn("n'attribue pas la perte à une variation entre ces deux prix", system.content)
        self.assertIn("Une variation du FX reste possible", system.content)
        payload = json.loads(human.content.split("\n\n", 1)[1])
        execution = next(item["content"] for item in payload["evidence"] if item["id"] == "paper_execution")
        breakdown = execution["decomposition_pnl"]
        self.assertEqual(breakdown["prix_ref_entree"], 78.19)
        self.assertEqual(breakdown["prix_ref_sortie"], 78.19)
        self.assertEqual(breakdown["variation_marche_pct"], 0)
        self.assertEqual(breakdown["impact_marche_base"], 0)
        self.assertEqual(breakdown["impact_fx_base"], 0)
        self.assertAlmostEqual(breakdown["frais_totaux_base"], 0.30)
        self.assertAlmostEqual(breakdown["impact_slippage_base"], -0.149749, places=5)
        self.assertAlmostEqual(
            breakdown["impact_marche_base"] + breakdown["impact_fx_base"]
            + breakdown["impact_slippage_base"] - breakdown["frais_totaux_base"]
            + breakdown["ecart_reconciliation_base"], -0.45
        )

    def test_execution_breakdown_short_fx_and_missing_values(self):
        position_id = self.create_closed_position(1)
        context = load_postmortem_context(position_id, self.db_path)
        execution = next(item["content"] for item in context["evidence_sources"] if item["id"] == "paper_execution")
        self.assertEqual(execution["decomposition_pnl"]["statut"], "indisponible")
        self.assertIn("exit_fx_rate", execution["decomposition_pnl"]["champs_manquants"])
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                """UPDATE paper_positions SET side = 'SHORT', quantity = 2,
                   entry_price = 100, exit_price = 90, entry_fill_price = 99,
                   exit_fill_price = 91, entry_fx_rate = 0.9, exit_fx_rate = 1,
                   entry_fee_base = 1, exit_fee_base = 1, realized_pnl_base = -5.8
                   WHERE id = ?""", (position_id,)
            )
            connection.commit()
        context = load_postmortem_context(position_id, self.db_path)
        execution = next(item["content"] for item in context["evidence_sources"] if item["id"] == "paper_execution")
        breakdown = execution["decomposition_pnl"]
        self.assertAlmostEqual(breakdown["variation_marche_pct"], -10)
        self.assertAlmostEqual(breakdown["impact_marche_base"], 18)
        self.assertAlmostEqual(breakdown["impact_fx_base"], -18)
        self.assertAlmostEqual(breakdown["impact_slippage_base"], -3.8)
        self.assertAlmostEqual(breakdown["frais_totaux_base"], 2)
        self.assertAlmostEqual(breakdown["ecart_reconciliation_base"], 0)

    def test_model_failure_leaves_analysis_retryable(self):
        position_id = self.create_closed_position(1)
        fake_llm = Mock()
        fake_llm.with_structured_output.return_value = fake_llm
        fake_llm.invoke.side_effect = RuntimeError("provider unavailable")
        selection = ModelSelection(
            provider="openai",
            model="test-model",
            temperature=0.0,
        )
        with patch("post_mortem.resolve_model_config", return_value=selection), patch(
            "post_mortem.create_llm",
            return_value=fake_llm,
        ):
            with self.assertRaisesRegex(RuntimeError, "post_mortem.*test-model.*RuntimeError"):
                analyze_closed_position(position_id, db_path=self.db_path)

        self.assertEqual(list_postmortems(self.db_path)[0]["status"], "PENDING")

    def test_analysis_claim_prevents_concurrent_calls_and_allows_stale_retry(self):
        position_id = self.create_closed_position(1)
        claim_token = claim_postmortem(position_id, self.db_path)
        item = list_postmortems(self.db_path)[0]
        self.assertEqual(item["status"], "PROCESSING")
        self.assertFalse(is_postmortem_retryable(item))
        with self.assertRaisesRegex(ValueError, "déjà en cours"):
            claim_postmortem(position_id, self.db_path)

        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                """
                UPDATE paper_postmortem_claims
                SET started_at = '2020-01-01T00:00:00+00:00'
                WHERE position_id = ?
                """,
                (position_id,),
            )
            connection.commit()
        stale_item = list_postmortems(self.db_path)[0]
        self.assertTrue(is_postmortem_retryable(stale_item))
        retry_token = claim_postmortem(position_id, self.db_path)
        self.assertNotEqual(retry_token, claim_token)
        release_postmortem_claim(position_id, retry_token, self.db_path)
        self.assertEqual(list_postmortems(self.db_path)[0]["status"], "PENDING")

    def test_only_human_approval_activates_and_scopes_lessons(self):
        position_id = self.create_closed_position(1)
        self.complete_process_error(position_id)
        item = list_postmortems(self.db_path)[0]
        approve_lesson(item["lesson_id"], "SECTOR", self.db_path)

        lesson = get_relevant_lessons(
            "MSFT",
            "technology",
            db_path=self.db_path,
        )[0]
        self.assertEqual(lesson["scope"], "SECTOR")
        self.assertTrue(list_postmortems(self.db_path)[0]["active"])
        with self.assertRaises(ValueError):
            approve_lesson(item["lesson_id"], "GLOBAL", self.db_path)

    def test_relevance_is_deterministic_scoped_and_limited_to_five(self):
        scenarios = [
            ("AAPL", "Technology", "TICKER"),
            ("MSFT", "Technology", "SECTOR"),
            ("TSLA", "Automotive", "GLOBAL"),
            ("IBM", "Industrials", "GLOBAL"),
            ("AMZN", "Retail", "GLOBAL"),
            ("NVDA", "Technology", "GLOBAL"),
        ]
        for trade_id, (ticker, sector, scope) in enumerate(scenarios, start=1):
            position_id = self.create_closed_position(
                trade_id,
                ticker=ticker,
                sector=sector,
            )
            self.complete_process_error(position_id)
            item = next(
                item
                for item in list_postmortems(self.db_path)
                if item["position_id"] == position_id
            )
            approve_lesson(item["lesson_id"], scope, self.db_path)

        lessons = get_relevant_lessons(
            "AAPL",
            "Technology",
            limit=2,
            db_path=self.db_path,
        )
        self.assertEqual([lesson["scope"] for lesson in lessons], ["TICKER", "SECTOR"])
        all_relevant = get_relevant_lessons(
            "AAPL",
            "Technology",
            db_path=self.db_path,
        )
        self.assertEqual(len(all_relevant), 5)
        self.assertEqual(
            [lesson["scope"] for lesson in all_relevant[:2]],
            ["TICKER", "SECTOR"],
        )
        self.assertTrue(all(lesson["scope"] == "GLOBAL" for lesson in all_relevant[2:]))
        with self.assertRaises(ValueError):
            get_relevant_lessons("AAPL", limit=6, db_path=self.db_path)

    def test_market_noise_creates_no_lesson_and_rejection_stays_inactive(self):
        noise_position = self.create_closed_position(1)
        status = complete_postmortem(
            noise_position,
            self.create_assessment("MARKET_NOISE"),
            ["paper_execution"],
            [],
            self.db_path,
        )
        self.assertEqual(status, "NO_LESSON")
        self.assertEqual(list_postmortems(self.db_path)[0]["lesson_id"], None)

        error_position = self.create_closed_position(2)
        self.complete_process_error(error_position)
        proposal = next(
            item
            for item in list_postmortems(self.db_path)
            if item["position_id"] == error_position
        )
        reject_lesson(proposal["lesson_id"], self.db_path)
        rejected = next(
            item
            for item in list_postmortems(self.db_path)
            if item["position_id"] == error_position
        )
        self.assertEqual(rejected["status"], "REJECTED")
        self.assertFalse(rejected["active"])
        with self.assertRaises(ValueError):
            self.complete_process_error(error_position)

    def test_context_contains_only_available_evidence_references(self):
        position_id = self.create_closed_position(1)
        context = load_postmortem_context(position_id, self.db_path)

        self.assertEqual(
            context["available_evidence_refs"],
            ["thesis", "approved_plan", "risk_review", "paper_execution"],
        )
        with self.assertRaises(ValueError):
            complete_postmortem(
                position_id,
                PostMortemAssessment(
                    classification="PROCESS_ERROR",
                    summary="Référence absente.",
                    evidence_refs=["thesis"],
                    proposed_rule="Règle fondée sur une référence absente.",
                ),
                ["paper_execution"],
                [],
                self.db_path,
            )
        self.assertEqual(list_postmortems(self.db_path)[0]["status"], "PENDING")

    def test_specialist_receives_only_selected_human_approved_lessons(self):
        state = build_initial_state()
        state.update(
            {
                "ticker_symbol": "AAPL",
                "nom_actif": "Apple",
                "quant_report": "Données quant simulées.",
                "news_report": "Actualités simulées.",
            }
        )
        market_result = MarketDataResult(
            status="success",
            data=MarketDataPayload(
                actif="AAPL",
                nom_entreprise="Apple",
                secteur="Technology",
                prix_cloture_jour=100,
                volume_jour=1000,
                plus_haut_52_semaines=120,
                plus_bas_52_semaines=80,
                ratio_pe=20,
                data_timestamp=self.now,
                currency="USD",
            ),
        )
        fake_llm = Mock()
        fake_llm.with_structured_output.return_value = fake_llm
        fake_llm.invoke.return_value = SpecialistDecision(
            action="DEMANDER_ANALYSTES",
            quant_request="Vérifier la tendance.",
        )
        selection = ModelSelection(
            provider="openai",
            model="test-model",
            temperature=0.2,
        )
        lessons = [
            {"scope": "TICKER", "rule": "Règle validée par l'humain."}
        ]
        with patch("agent_trader.market_data_block_reason", return_value=None), patch(
            "agent_trader.trusted_market_data_result",
            return_value=market_result,
        ), patch(
            "agent_trader.get_relevant_lessons",
            return_value=lessons,
        ), patch(
            "agent_trader.recuperer_anciens_rapports",
            return_value="",
        ), patch(
            "agent_trader.resolve_model_config",
            return_value=selection,
        ), patch(
            "agent_trader.create_llm",
            return_value=fake_llm,
        ):
            updates = investment_specialist_node(state, config={})

        user_prompt = fake_llm.invoke.call_args.args[0][1].content
        self.assertIn("Règle validée par l'humain.", user_prompt)
        self.assertNotIn("active_human_approved_lessons", state)
        self.assertNotIn("lessons", updates)


if __name__ == "__main__":
    unittest.main(verbosity=2)
