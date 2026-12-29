import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from agent_trader import (
    build_initial_state,
    investment_specialist_node,
    market_data_block_reason,
    route_specialist,
)
from data_contracts import DataError, MarketDataPayload, MarketDataResult
from langgraph.graph import END


class TestMarketDataFreshness(unittest.TestCase):
    now = datetime(2026, 11, 20, 15, tzinfo=timezone.utc)

    def market_result(self, data_timestamp, fetched_at=None):
        return MarketDataResult(
            status="success",
            fetched_at=fetched_at or self.now,
            data=MarketDataPayload(
                actif="AAPL",
                nom_entreprise="Apple",
                secteur="Technologie",
                prix_cloture_jour=100.0,
                volume_jour=1000,
                plus_haut_52_semaines=120.0,
                plus_bas_52_semaines=80.0,
                ratio_pe=20.0,
                data_timestamp=data_timestamp,
                currency="USD",
            ),
        ).model_dump(mode="json")

    def test_missing_market_result_blocks(self):
        reason = market_data_block_reason("AAPL", {}, 72, self.now)
        self.assertIn("Aucun résultat structuré", reason)

    def test_recent_market_result_passes(self):
        results = {"AAPL": self.market_result(datetime(2026, 11, 19, 15, tzinfo=timezone.utc))}
        reason = market_data_block_reason("AAPL", results, 72, self.now)
        self.assertIsNone(reason)

    def test_market_result_at_max_age_passes(self):
        results = {"AAPL": self.market_result(datetime(2026, 11, 17, 15, tzinfo=timezone.utc))}
        reason = market_data_block_reason("AAPL", results, 72, self.now)
        self.assertIsNone(reason)

    def test_old_market_result_blocks(self):
        results = {"AAPL": self.market_result(datetime(2026, 11, 17, 14, 59, tzinfo=timezone.utc))}
        reason = market_data_block_reason("AAPL", results, 72, self.now)
        self.assertIn("au-delà du seuil de 72 h", reason)

    def test_old_collection_timestamp_blocks_even_if_quote_is_fresh(self):
        results = {
            "AAPL": self.market_result(
                datetime(2026, 11, 20, 14, tzinfo=timezone.utc),
                fetched_at=datetime(2026, 11, 17, 14, tzinfo=timezone.utc),
            )
        }
        reason = market_data_block_reason("AAPL", results, 72, self.now)
        self.assertIn("ont été collectées il y a", reason)

    def test_future_market_timestamp_blocks(self):
        results = {"AAPL": self.market_result(datetime(2026, 11, 20, 15, 1, tzinfo=timezone.utc))}
        reason = market_data_block_reason("AAPL", results, 72, self.now)
        self.assertIn("dans le futur", reason)

    def test_invalid_freshness_configuration_blocks(self):
        results = {"AAPL": self.market_result(datetime(2026, 11, 20, 14, tzinfo=timezone.utc))}
        reason = market_data_block_reason("AAPL", results, float("nan"), self.now)
        self.assertIn("configuration de fraîcheur", reason)

    def test_error_market_result_blocks(self):
        result = MarketDataResult(
            status="error",
            error=DataError(
                code="MARKET_DATA_UNAVAILABLE",
                message="Aucune donnée trouvée.",
            ),
        ).model_dump(mode="json")
        reason = market_data_block_reason("AAPL", {"AAPL": result}, 72, self.now)
        self.assertIn("Aucune donnée trouvée", reason)

    def test_specialist_does_not_invoke_llm_without_market_result(self):
        state = build_initial_state()
        state["ticker_symbol"] = "AAPL"
        state["nom_actif"] = "Apple"

        with patch("agent_trader.create_llm") as specialist_llm:
            updates = investment_specialist_node(state, config={})

        specialist_llm.invoke.assert_not_called()
        self.assertEqual(updates["specialist_action"], "DATA_BLOCKED")
        self.assertEqual(updates["investment_plan"], "")
        self.assertEqual(route_specialist({**state, **updates}), END)


if __name__ == "__main__":
    unittest.main(verbosity=2)
