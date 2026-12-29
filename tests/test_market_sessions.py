import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from agent_trader import (
    SpecialistDecision, build_initial_state, market_data_block_reason, validate_trade_maths,
)
from data_contracts import MarketDataPayload, MarketDataResult
from freshness import competitor_freshness, market_session_status
from paper_trading import FxQuote, PaperTradeRequest, close_position, get_snapshot, init_schema, open_position_in_transaction
from portfolio_manager import PortfolioSnapshot, apply_strict_risk_controls


UTC = timezone.utc


def quote(observed, fetched, exchange="NMS", ticker="AAPL"):
    return MarketDataResult(
        status="success", fetched_at=fetched, source="Test",
        data=MarketDataPayload(
            actif=ticker, nom_entreprise=ticker, secteur="Technology",
            prix_cloture_jour=100, volume_jour=1000,
            plus_haut_52_semaines=120, plus_bas_52_semaines=80, ratio_pe=20,
            data_timestamp=observed, currency="EUR", exchange=exchange,
        ),
    )


class TestMarketSessions(unittest.TestCase):
    def test_open_session(self):
        now = datetime(2026, 7, 2, 15, tzinfo=UTC)
        result = quote(now - timedelta(minutes=5), now)
        status = market_session_status(result, 72, now=now)
        self.assertEqual(status["status"], "OPEN")
        self.assertTrue(status["is_market_open"])
        self.assertIsNone(market_data_block_reason("AAPL", {"AAPL": result.model_dump(mode="json")}, 72, now))

    def test_weekend_and_us_long_weekend_do_not_block_recent_last_session(self):
        friday = datetime(2026, 11, 20, 21, tzinfo=UTC)
        weekend = datetime(2026, 11, 22, 16, tzinfo=UTC)
        thursday = datetime(2026, 7, 2, 20, tzinfo=UTC)
        monday = datetime(2026, 7, 6, 12, tzinfo=UTC)
        for observed, now in ((friday, weekend), (thursday, monday)):
            with self.subTest(now=now):
                result = quote(observed, now)
                status = market_session_status(result, 72, now=now)
                self.assertEqual(status["status"], "CLOSED_WEEKEND_OR_HOLIDAY")
                self.assertFalse(status["is_market_open"])
                self.assertTrue(status["warning"])
                self.assertIsNone(market_data_block_reason("AAPL", {"AAPL": result.model_dump(mode="json")}, 72, now))
                if now == monday:
                    competitors = competitor_freshness(
                        "MAIN", {"AAPL": result.model_dump(mode="json")}, [], 72, now=now,
                    )
                    self.assertEqual(competitors["comparisons"][0]["status"], "FRESH")
                    self.assertTrue(competitors["warnings"])

    def test_paris_good_friday_and_dst(self):
        now = datetime(2026, 4, 3, 12, tzinfo=UTC)
        result = quote(datetime(2026, 4, 2, 15, 30, tzinfo=UTC), now, "PAR")
        status = market_session_status(result, 72, now=now)
        self.assertEqual(status["latest_session_date"], "2026-04-02")
        self.assertEqual(status["status"], "CLOSED_WEEKEND_OR_HOLIDAY")
        self.assertIsNone(market_data_block_reason("AAPL", {"AAPL": result.model_dump(mode="json")}, 72, now))

    def test_before_open_and_early_close(self):
        cases = (
            (datetime(2026, 11, 27, 14, 0, tzinfo=UTC), datetime(2026, 11, 25, 21, tzinfo=UTC), "CLOSED_WEEKEND_OR_HOLIDAY"),
            (datetime(2026, 11, 27, 17, 30, tzinfo=UTC), datetime(2026, 11, 27, 17, tzinfo=UTC), "OPEN"),
            (datetime(2026, 11, 27, 18, 30, tzinfo=UTC), datetime(2026, 11, 27, 18, tzinfo=UTC), "CLOSED_WEEKEND_OR_HOLIDAY"),
        )
        for now, observed, expected in cases:
            with self.subTest(now=now):
                result = quote(observed, now)
                self.assertEqual(market_session_status(result, 72, now=now)["status"], expected)
                self.assertIsNone(market_data_block_reason("AAPL", {"AAPL": result.model_dump(mode="json")}, 72, now))

    def test_stale_observation_or_collection_still_blocks(self):
        now = datetime(2026, 7, 6, 12, tzinfo=UTC)
        for observed, fetched in (
            (datetime(2026, 7, 1, 20, tzinfo=UTC), now),
            (datetime(2026, 7, 2, 20, tzinfo=UTC), now - timedelta(hours=73)),
        ):
            result = quote(observed, fetched)
            self.assertEqual(market_session_status(result, 72, now=now)["status"], "STALE")
            self.assertIsNotNone(market_data_block_reason("AAPL", {"AAPL": result.model_dump(mode="json")}, 72, now))

    def test_future_collection_or_observation_blocks(self):
        now = datetime(2026, 7, 6, 12, tzinfo=UTC)
        for observed, fetched in ((now + timedelta(seconds=1), now), (now, now + timedelta(seconds=1))):
            result = quote(observed, fetched)
            self.assertEqual(market_session_status(result, 72, now=now)["status"], "STALE")
            self.assertIsNotNone(market_data_block_reason("AAPL", {"AAPL": result.model_dump(mode="json")}, 72, now))

    def test_unknown_exchange_preserves_72_hour_limit_and_old_msgpack(self):
        now = datetime(2026, 7, 6, 12, tzinfo=UTC)
        result = quote(datetime(2026, 7, 2, 20, tzinfo=UTC), now, None)
        data = result.model_dump(mode="json")
        data["data"].pop("exchange")
        restored = JsonPlusSerializer().loads_typed(JsonPlusSerializer().dumps_typed(data))
        self.assertEqual(market_session_status(MarketDataResult.model_validate(restored), 72, now=now)["market_session_status"], "UNKNOWN")
        self.assertIsNotNone(market_data_block_reason("AAPL", {"AAPL": restored}, 72, now))


class TestFixedFees(unittest.TestCase):
    def test_existing_position_schema_migrates_with_zero_fixed_fee(self):
        now = datetime.now(UTC)
        request = PaperTradeRequest(
            ticker="TEST", side="LONG", risk_category="LOW", quote_currency="EUR",
            base_currency="EUR", entry_price=100, allocation_pct=.1, stop_loss=90,
            take_profit=120, round_trip_fee_pct=0, slippage_per_execution_pct=0,
            market_data_timestamp=now, market_data_fetched_at=now,
            market_data_source="Test", fx_quote=FxQuote(1, now, now, "Identité"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.sqlite"
            with closing(sqlite3.connect(path)) as connection, connection:
                init_schema(connection)
                position_id = open_position_in_transaction(connection, 1, request)
                connection.execute("ALTER TABLE paper_positions DROP COLUMN fixed_fee_per_execution")
                init_schema(connection)
                fee = connection.execute(
                    "SELECT fixed_fee_per_execution FROM paper_positions WHERE id = ?", (position_id,),
                ).fetchone()[0]
            self.assertEqual(fee, 0)
            self.assertEqual(get_snapshot(path)["equity"], 500)

    def test_fees_apply_to_open_and_close_and_minimum_is_enforced(self):
        now = datetime.now(UTC)
        request = PaperTradeRequest(
            ticker="TEST", side="LONG", risk_category="LOW", quote_currency="EUR",
            base_currency="EUR", entry_price=100, allocation_pct=.1, stop_loss=90,
            take_profit=120, round_trip_fee_pct=0, slippage_per_execution_pct=0,
            market_data_timestamp=now, market_data_fetched_at=now,
            market_data_source="Test", fx_quote=FxQuote(1, now, now, "Identité"),
            fixed_fee_per_execution=1, minimum_trade_notional=49,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.sqlite"
            with closing(sqlite3.connect(path)) as connection, connection:
                init_schema(connection)
                with self.assertRaisesRegex(ValueError, "taille minimale"):
                    open_position_in_transaction(connection, 1, replace(request, minimum_trade_notional=50))
                position_id = open_position_in_transaction(connection, 1, request)
            snapshot = get_snapshot(path)
            self.assertAlmostEqual(snapshot["cash_available"], 450)
            self.assertAlmostEqual(snapshot["equity"], 498)
            with patch("paper_trading._fresh_market_quote", return_value=(100.0, "EUR", now, now, "Test")), patch(
                "paper_trading.get_fx_quote", return_value=FxQuote(1, now, now, "Identité"),
            ):
                closed = close_position(position_id, path)
            self.assertAlmostEqual(closed["cash_available"], 498)
            self.assertAlmostEqual(closed["realized_pnl"], -2)

    def test_exit_fee_larger_than_sale_proceeds_debits_cash(self):
        now = datetime.now(UTC)
        request = PaperTradeRequest(
            ticker="TEST", side="LONG", risk_category="LOW", quote_currency="EUR",
            base_currency="EUR", entry_price=100, allocation_pct=.1, stop_loss=90,
            take_profit=120, round_trip_fee_pct=0, slippage_per_execution_pct=0,
            market_data_timestamp=now, market_data_fetched_at=now,
            market_data_source="Test", fx_quote=FxQuote(1, now, now, "Identité"),
            fixed_fee_per_execution=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.sqlite"
            with closing(sqlite3.connect(path)) as connection, connection:
                init_schema(connection)
                position_id = open_position_in_transaction(connection, 1, request)
            with patch("paper_trading._fresh_market_quote", return_value=(1.0, "EUR", now, now, "Test")), patch(
                "paper_trading.get_fx_quote", return_value=FxQuote(1, now, now, "Identité"),
            ):
                closed = close_position(position_id, path)
            self.assertAlmostEqual(closed["cash_available"], 449.49)
            self.assertAlmostEqual(closed["realized_pnl"], -50.51)

    def test_fixed_fees_increase_stress_and_minimum_blocks_pm(self):
        now = datetime.now(UTC)
        state = build_initial_state()
        state.update({
            "ticker_symbol": "AAPL", "portfolio_equity": 500.0,
            "market_data_results": {"AAPL": quote(now, now, None).model_dump(mode="json")},
            "fixed_fee_per_execution": 4.0, "minimum_trade_notional": 0.0,
        })
        decision = SpecialistDecision(
            action="PLAN_FINAL", side="LONG", entry_price=100, stop_loss=90,
            take_profit=120, allocation_pct=.05, risk_category="LOW",
        )
        valid, reason = validate_trade_maths(decision, state)
        self.assertFalse(valid)
        self.assertIn("Perte de stress", reason)
        state["fixed_fee_per_execution"] = 1.0
        state["minimum_trade_notional"] = 25.0
        snapshot = PortfolioSnapshot(
            cash_available=500, base_currency="EUR", equity=500, total_capital=500,
            realized_pnl=0, portfolio_allocations={"LOW": 0, "MEDIUM": 0, "HIGH": 0}, open_positions=[],
        )
        proposal = {
            "ticker": "AAPL", "side": "LONG", "entry_price": 100, "stop_loss": 90,
            "take_profit": 120, "allocation_pct": .05, "leverage": 1,
            "risk_category": "LOW", "market_sector": "Technology",
        }
        with self.assertRaisesRegex(ValueError, "taille minimale"):
            apply_strict_risk_controls(proposal, snapshot, state)


if __name__ == "__main__":
    unittest.main(verbosity=2)
