import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from paper_trading import (
    FxQuote,
    PaperTradeRequest,
    calculate_series_metrics,
    close_position,
    compare_benchmark,
    get_fx_quote,
    get_risk_allocations,
    get_series_metrics,
    get_snapshot,
    init_schema,
    open_position_in_transaction,
    position_threshold_status,
    refresh_positions,
)


class TestPaperTrading(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "paper.sqlite"
        self.now = datetime.now(timezone.utc)
        with closing(sqlite3.connect(self.db_path)) as connection:
            with connection:
                init_schema(connection, initial_capital=500, base_currency="EUR")
        self.request = PaperTradeRequest(
            ticker="TEST",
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

    def tearDown(self):
        self.temp_dir.cleanup()

    def open_position(self, trade_id=1, request=None):
        with closing(sqlite3.connect(self.db_path)) as connection:
            with connection:
                return open_position_in_transaction(
                    connection,
                    source_trade_log_id=trade_id,
                    request=request or self.request,
                )

    def test_open_applies_entry_costs_and_is_idempotent(self):
        position_id = self.open_position()
        duplicate_id = self.open_position()

        self.assertEqual(duplicate_id, position_id)
        snapshot = get_snapshot(self.db_path)
        self.assertEqual(snapshot["cash_available"], 450)
        self.assertEqual(len(snapshot["positions"]), 1)
        self.assertLess(snapshot["equity"], snapshot["initial_capital"])
        self.assertGreater(get_risk_allocations(self.db_path)["LOW"], 0)

    def test_schema_upgrade_adds_close_note_and_queues_legacy_closed_positions(self):
        legacy_path = Path(self.temp_dir.name) / "legacy.sqlite"
        with closing(sqlite3.connect(legacy_path)) as connection:
            connection.execute(
                """
                CREATE TABLE paper_positions (
                    id INTEGER PRIMARY KEY,
                    status TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE paper_postmortems (
                    id INTEGER PRIMARY KEY,
                    position_id INTEGER NOT NULL UNIQUE,
                    status TEXT NOT NULL CHECK (
                        status IN ('PENDING', 'PROCESSING', 'NO_LESSON',
                                   'PENDING_REVIEW', 'APPROVED', 'REJECTED')
                    ),
                    classification TEXT,
                    evidence_refs_json TEXT NOT NULL DEFAULT '[]',
                    model_config_json TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    reviewed_at TEXT,
                    processing_started_at TEXT,
                    processing_token TEXT
                )
                """
            )
            connection.execute(
                """
                INSERT INTO paper_positions (id, status, opened_at, closed_at)
                VALUES (1, 'CLOSED', ?, ?)
                """,
                (self.now.isoformat(), self.now.isoformat()),
            )
            connection.execute(
                """
                INSERT INTO paper_postmortems
                    (id, position_id, status, created_at,
                     processing_started_at, processing_token)
                VALUES (1, 1, 'PROCESSING', ?, ?, 'abandoned-token')
                """,
                (self.now.isoformat(), self.now.isoformat()),
            )
            init_schema(connection, initial_capital=500, base_currency="EUR")
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(paper_positions)")
            }
            postmortem = connection.execute(
                "SELECT position_id, status FROM paper_postmortems"
            ).fetchone()

        self.assertIn("close_note", columns)
        self.assertEqual(postmortem, (1, "PENDING"))

    def test_refresh_tracks_drawdown_and_close_realizes_pnl(self):
        position_id = self.open_position()
        self.assertEqual(get_snapshot(self.db_path)["positions"][0]["threshold_status"], "UNAVAILABLE")
        with patch(
            "paper_trading._fresh_market_quote",
            return_value=(90.0, "EUR", self.now, self.now, "test"),
        ):
            refreshed = refresh_positions(self.db_path)
        self.assertGreater(refreshed["max_drawdown_pct"], 0)
        self.assertEqual(refreshed["positions"][0]["threshold_status"], "SL_HIT")
        self.assertEqual(len(refreshed["positions"]), 1)

        with patch(
            "paper_trading._fresh_market_quote",
            return_value=(90.0, "EUR", self.now, self.now, "test"),
        ), patch(
            "paper_trading.get_fx_quote",
            return_value=FxQuote(1, self.now, self.now, "Identité"),
        ):
            closed = close_position(
                position_id,
                self.db_path,
                close_note="Clôture selon le plan simulé.",
            )

        self.assertLess(closed["closed_realized_pnl"], 0)
        self.assertEqual(closed["positions"], [])
        self.assertEqual(closed["cash_available"], 500 + closed["realized_pnl"])
        with closing(sqlite3.connect(self.db_path)) as connection:
            position = connection.execute(
                "SELECT close_note FROM paper_positions WHERE id = ?",
                (position_id,),
            ).fetchone()
            postmortem_count, status = connection.execute(
                "SELECT COUNT(*), MAX(status) FROM paper_postmortems WHERE position_id = ?",
                (position_id,),
            ).fetchone()
        self.assertEqual(position[0], "Clôture selon le plan simulé.")
        self.assertEqual((postmortem_count, status), (1, "PENDING"))
        series = get_series_metrics(self.db_path)
        self.assertEqual(series["closed_count"], 1)
        self.assertEqual(series["realized_pnl"], closed["closed_realized_pnl"])
        self.assertEqual(series["losses"], 1)

    def test_thresholds_are_directional_and_require_valid_refreshed_data(self):
        base = {"side": "LONG", "current_price": 100.0, "stop_loss": 90.0,
                "take_profit": 120.0, "last_refreshed_at": self.now.isoformat()}
        for side, stop, target, price, expected in (
            ("LONG", 90, 120, 90, "SL_HIT"),
            ("LONG", 90, 120, 120, "TP_HIT"),
            ("LONG", 90, 120, 100, "NONE"),
            ("SHORT", 110, 80, 110, "SL_HIT"),
            ("SHORT", 110, 80, 80, "TP_HIT"),
            ("SHORT", 110, 80, 100, "NONE"),
        ):
            with self.subTest(side=side, price=price):
                self.assertEqual(position_threshold_status({
                    **base, "side": side, "stop_loss": stop,
                    "take_profit": target, "current_price": price,
                }), expected)
        for changes in ({"last_refreshed_at": None}, {"current_price": None},
                        {"stop_loss": None}, {"take_profit": float("nan")},
                        {"side": "SHORT"}, {"current_price": True}):
            with self.subTest(changes=changes):
                self.assertEqual(position_threshold_status({**base, **changes}), "UNAVAILABLE")

    def test_reviewed_close_rechecks_position_under_lock_after_quote(self):
        position_id = self.open_position()
        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            connection.execute("CREATE TABLE trades_log (id INTEGER PRIMARY KEY, market_sector TEXT, thesis TEXT)")
            connection.execute("INSERT INTO trades_log VALUES (1, 'Finance', 'Thèse')")
        expected = {
            **get_snapshot(self.db_path)["positions"][0],
            "market_sector": "Finance", "entry_thesis": "Thèse",
        }

        def mutate_during_quote(ticker):
            with closing(sqlite3.connect(self.db_path)) as connection, connection:
                connection.execute("UPDATE paper_positions SET current_price = 101 WHERE id = ?", (position_id,))
            return (100, "EUR", self.now, self.now, "test")

        with patch("paper_trading._fresh_market_quote", side_effect=mutate_during_quote), \
             patch("paper_trading.get_fx_quote", return_value=FxQuote(1, self.now, self.now, "test")):
            with self.assertRaisesRegex(ValueError, "Position modifiée"):
                close_position(position_id, self.db_path, expected_position=expected)
        with closing(sqlite3.connect(self.db_path)) as connection:
            self.assertEqual(connection.execute("SELECT status FROM paper_positions").fetchone()[0], "OPEN")
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM paper_postmortems").fetchone()[0], 0)

    def test_short_position_reserves_cash_and_can_be_closed(self):
        request = PaperTradeRequest(
            **{
                **self.request.__dict__,
                "side": "SHORT",
                "risk_category": "HIGH",
            }
        )
        position_id = self.open_position(request=request)
        self.assertEqual(get_snapshot(self.db_path)["cash_available"], 450)

        with patch(
            "paper_trading._fresh_market_quote",
            return_value=(90.0, "EUR", self.now, self.now, "test"),
        ), patch(
            "paper_trading.get_fx_quote",
            return_value=FxQuote(1, self.now, self.now, "Identité"),
        ):
            closed = close_position(position_id, self.db_path)

        self.assertGreater(closed["closed_realized_pnl"], 0)
        self.assertGreater(closed["cash_available"], 500)

    def test_rejects_allocation_above_one_and_insufficient_cash(self):
        with self.assertRaises(ValueError):
            self.open_position(
                request=PaperTradeRequest(
                    **{**self.request.__dict__, "allocation_pct": 1.1}
                )
            )

        self.open_position()
        with self.assertRaises(ValueError):
            self.open_position(
                trade_id=2,
                request=PaperTradeRequest(
                    **{
                        **self.request.__dict__,
                        "allocation_pct": 0.95,
                    }
                ),
            )

    def test_fx_quote_inverts_reverse_pair_and_preserves_provenance(self):
        history = pd.DataFrame(
            {"Close": [1.1]},
            index=pd.DatetimeIndex([self.now]),
        )
        ticker = Mock()
        ticker.history.side_effect = [pd.DataFrame(), history]
        with patch("paper_trading.yf.Ticker", return_value=ticker):
            quote = get_fx_quote("USD", "EUR")

        self.assertAlmostEqual(quote.rate, 1 / 1.1)
        self.assertEqual(quote.source, "Yahoo Finance (EURUSD=X)")
        self.assertEqual(quote.data_timestamp, self.now)
        self.assertIsNotNone(quote.fetched_at)


class TestSeriesMetrics(unittest.TestCase):
    def position(self, identifier, pnl, closed_day):
        return {
            "id": identifier, "realized_pnl_base": pnl,
            "opened_at": "2026-01-01T10:00:00+00:00",
            "closed_at": f"2026-01-{closed_day:02d}T12:00:00+00:00",
        }

    def test_mixed_series_and_realized_drawdown_use_closure_order(self):
        positions = [self.position(3, -5, 3), self.position(1, 10, 1),
                     self.position(4, 0, 4), self.position(2, -15, 2)]
        result = calculate_series_metrics(positions, 100)
        self.assertEqual((result["closed_count"], result["wins"], result["losses"],
                          result["breakeven"]), (4, 1, 2, 1))
        self.assertEqual(result["win_rate_pct"], 25)
        self.assertEqual(result["profit_factor"], 0.5)
        self.assertEqual((result["average_gain"], result["average_loss"],
                          result["expectancy"], result["realized_pnl"]), (10, -10, -2.5, -10))
        self.assertEqual(result["max_drawdown"], 20)
        self.assertAlmostEqual(result["max_drawdown_pct"], 20 / 110 * 100)

    def test_no_losses_no_closures_and_zero_only(self):
        winners = calculate_series_metrics([self.position(1, 10, 1)], 100)
        self.assertEqual(winners["profit_factor"], float("inf"))
        self.assertIsNone(winners["average_loss"])
        for positions in ([], [self.position(1, 0, 1)]):
            with self.subTest(positions=positions):
                result = calculate_series_metrics(positions, 100)
                self.assertIsNone(result["profit_factor"])
                self.assertIsNone(result["average_gain"])
                self.assertIsNone(result["average_loss"])
        self.assertIsNone(calculate_series_metrics([], 100)["win_rate_pct"])
        self.assertEqual(calculate_series_metrics([self.position(1, 0, 1)], 100)["win_rate_pct"], 0)

    def test_invalid_pnl_is_not_silently_discarded(self):
        with self.assertRaises(ValueError):
            calculate_series_metrics([self.position(1, float("nan"), 1)], 100)

    def test_benchmark_uses_adjusted_prices_and_reports_real_dates(self):
        history = pd.DataFrame(
            {"Close": [100.0, 110.0]},
            index=pd.DatetimeIndex(["2026-01-02", "2026-01-05"]),
        )
        ticker = Mock()
        ticker.history.return_value = history
        with patch("paper_trading.yf.Ticker", return_value=ticker) as factory:
            result = compare_benchmark(" spy ", date(2026, 1, 1), date(2026, 1, 6), 2)
        factory.assert_called_once_with("SPY")
        self.assertEqual(result.status, "success")
        self.assertAlmostEqual(result.benchmark_return_pct, 10)
        self.assertEqual((result.first_date, result.last_date), (date(2026, 1, 2), date(2026, 1, 5)))
        self.assertEqual(result.paper_return_pct, 2)
        self.assertTrue(ticker.history.call_args.kwargs["auto_adjust"])
        self.assertEqual(ticker.history.call_args.kwargs["end"], "2026-01-07")

    def test_benchmark_unavailable_or_invalid_is_explicit(self):
        ticker = Mock()
        for response in (pd.DataFrame(), pd.DataFrame(
            {"Close": [100]}, index=pd.DatetimeIndex(["2026-01-02"])
        )):
            ticker.history.return_value = response
            with patch("paper_trading.yf.Ticker", return_value=ticker):
                self.assertEqual(compare_benchmark("SPY", date(2026, 1, 1), date(2026, 1, 6), 0).status, "error")
        ticker.history.side_effect = OSError("network")
        with patch("paper_trading.yf.Ticker", return_value=ticker):
            result = compare_benchmark("SPY", date(2026, 1, 1), date(2026, 1, 6), 0)
        self.assertEqual(result.status, "error")
        self.assertIn("OSError", result.message)


if __name__ == "__main__":
    unittest.main()
