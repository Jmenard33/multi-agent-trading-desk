import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from agent_trader import (
    RiskEvaluation,
    SpecialistDecision,
    build_initial_state,
    collect_market_data_requests,
    collect_market_data_results,
    collect_news_sources,
    fetch_financial_news,
    fetch_market_data,
    investment_specialist_node,
    risk_manager_node,
)
from data_contracts import (
    MarketDataPayload,
    MarketDataResult,
    NewsArticle,
    NewsResult,
    NewsSourceAudit,
)
from freshness import (
    DEFAULT_NEWS_MAX_AGE_DAYS,
    competitor_freshness,
    configured_news_max_age_days,
    news_freshness,
)


class TestFreshnessHelpers(unittest.TestCase):
    now = datetime(2026, 11, 20, 15, tzinfo=timezone.utc)

    def market_result(self, ticker, data_timestamp, fetched_at=None):
        return MarketDataResult(
            status="success",
            source="TestProvider",
            fetched_at=fetched_at or self.now,
            data=MarketDataPayload(
                actif=ticker,
                nom_entreprise=ticker,
                secteur="Test",
                prix_cloture_jour=100,
                volume_jour=1000,
                plus_haut_52_semaines=120,
                plus_bas_52_semaines=80,
                ratio_pe=20,
                data_timestamp=data_timestamp,
                currency="USD",
            ),
        ).model_dump(mode="json")

    def test_news_window_defaults_to_seven_days_and_can_be_configured(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(configured_news_max_age_days(), DEFAULT_NEWS_MAX_AGE_DAYS)
        with patch.dict(os.environ, {"NEWS_MAX_AGE_DAYS": "3.5"}):
            self.assertEqual(configured_news_max_age_days(), 3.5)
        with patch.dict(os.environ, {"NEWS_MAX_AGE_DAYS": "invalid"}):
            self.assertIsNone(configured_news_max_age_days())

    def test_news_freshness_classifies_recent_stale_missing_invalid_and_future_dates(self):
        articles = [
            {"date": "2026-11-18T15:00:00Z"},
            {"date": "2026-11-12T14:59:59Z"},
            {"date": ""},
            {"date": "not-a-date"},
            {"date": "2026-11-21T15:00:00Z"},
        ]

        result = news_freshness(articles, now=self.now)

        self.assertEqual(result["max_age_days"], 7)
        self.assertEqual(result["counts"], {
            "recent": 1, "stale": 1, "invalid_date": 3, "unavailable": 0,
        })
        self.assertEqual(
            [article["status"] for article in result["articles"]],
            ["recent", "stale", "invalid_date", "invalid_date", "invalid_date"],
        )
        self.assertEqual(len(result["warnings"]), 2)

    def test_news_freshness_custom_window_and_invalid_configuration_are_non_blocking(self):
        articles = [{"date": "2026-11-18T15:00:00Z"}]
        self.assertEqual(news_freshness(articles, 2, now=self.now)["counts"]["recent"], 1)

        unavailable = news_freshness(articles, None, now=self.now)

        self.assertEqual(unavailable["counts"]["unavailable"], 1)
        self.assertTrue(unavailable["warnings"])

    def test_competitor_freshness_reports_fresh_stale_untimestamped_and_missing(self):
        fresh = self.market_result(
            "MSFT", self.now - timedelta(hours=12),
        )
        stale = self.market_result(
            "NVDA", self.now - timedelta(hours=73),
        )
        untimestamped = self.market_result(
            "GOOG", self.now - timedelta(hours=1),
        )
        untimestamped["data"]["data_timestamp"] = None

        result = competitor_freshness(
            "AAPL",
            {"MSFT": fresh, "NVDA": stale, "GOOG": untimestamped},
            ["AMZN"],
            72,
            now=self.now,
        )

        by_ticker = {item["ticker"]: item for item in result["comparisons"]}
        self.assertEqual(by_ticker["MSFT"]["status"], "FRESH")
        self.assertEqual(by_ticker["MSFT"]["source"], "TestProvider")
        self.assertEqual(by_ticker["NVDA"]["status"], "STALE")
        self.assertEqual(by_ticker["GOOG"]["status"], "UNAVAILABLE")
        self.assertIn("horodatage", by_ticker["GOOG"]["warning"])
        self.assertEqual(by_ticker["AMZN"]["status"], "UNAVAILABLE")
        self.assertTrue(result["warnings"])

    def test_market_tool_requests_and_results_are_retained_as_structured_data(self):
        market_result = self.market_result(
            "MSFT", self.now - timedelta(hours=1),
        )
        messages = [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": fetch_market_data.name,
                    "args": {"ticker_symbol": "MSFT"},
                    "id": "market-call",
                    "type": "tool_call",
                }],
            ),
            ToolMessage(
                content=json.dumps(market_result),
                name=fetch_market_data.name,
                tool_call_id="market-call",
            ),
        ]

        self.assertEqual(collect_market_data_requests(messages), ["MSFT"])
        retained = collect_market_data_results(messages, {}, "AAPL")
        self.assertEqual(retained["MSFT"]["source"], "TestProvider")
        self.assertEqual(retained["MSFT"]["data"]["data_timestamp"], "2026-11-20T14:00:00Z")

    def test_news_tool_result_is_archived_with_freshness_metadata(self):
        article = NewsArticle(
            titre="Titre test",
            date=(datetime.now(timezone.utc) - timedelta(days=2)).isoformat(),
            source="Publisher",
            lien="https://example.test/article",
        )
        result = NewsResult(
            status="success",
            data={"requete": "AAPL", "actualites": [article]},
            fetched_at=self.now,
        )
        messages = [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": fetch_financial_news.name,
                    "args": {"query": "AAPL"},
                    "id": "news-call",
                    "type": "tool_call",
                }],
            ),
            ToolMessage(
                content=result.model_dump_json(),
                name=fetch_financial_news.name,
                tool_call_id="news-call",
            ),
        ]

        audit = collect_news_sources(messages, [], 7)[0]

        self.assertEqual(audit["freshness"]["counts"]["recent"], 1)
        self.assertEqual(audit["freshness"]["articles"][0]["status"], "recent")

    def test_old_state_and_strict_msgpack_keep_optional_freshness_compatible(self):
        old_audit = {
            "status": "success",
            "source": "Google News RSS",
            "query": "AAPL",
            "fetched_at": self.now.isoformat(),
            "articles": [],
            "error_code": None,
        }

        validated = NewsSourceAudit.model_validate(old_audit)
        serializer = JsonPlusSerializer(
            allowed_msgpack_modules=[("data_contracts", "NewsSourceAudit")],
        )
        serialized = serializer.dumps_typed({
            "news_sources": [validated.model_dump(mode="json")],
            "market_data_results": {},
        })

        restored = serializer.loads_typed(serialized)
        self.assertIsNone(validated.freshness)
        self.assertEqual(restored["news_sources"][0]["articles"], [])
        self.assertEqual(
            competitor_freshness("AAPL", {}, None, 72, now=self.now)["comparisons"],
            [],
        )


class TestFreshnessRiskIntegration(unittest.TestCase):
    def test_specialist_receives_competitor_metadata_and_retains_requested_ticker(self):
        now = datetime.now(timezone.utc)
        state = build_initial_state()
        state.update({
            "ticker_symbol": "AAPL",
            "nom_actif": "Apple",
            "competitor_tickers": ["MSFT"],
            "market_data_results": {
                ticker: MarketDataResult(
                    status="success",
                    source="TestProvider",
                    data=MarketDataPayload(
                        actif=ticker,
                        nom_entreprise=ticker,
                        secteur="Technology",
                        prix_cloture_jour=100,
                        volume_jour=1000,
                        plus_haut_52_semaines=120,
                        plus_bas_52_semaines=80,
                        ratio_pe=20,
                        data_timestamp=now,
                        currency="USD",
                    ),
                    fetched_at=now,
                ).model_dump(mode="json")
                for ticker in ("AAPL", "MSFT")
            },
        })
        decision = SpecialistDecision(
            action="DEMANDER_ANALYSTES",
            quant_request="Comparer les fondamentaux.",
            target_nom_actif="Alphabet",
            target_ticker="GOOG",
        )
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = decision

        with patch("agent_trader.create_llm", return_value=model), patch(
            "agent_trader.recuperer_anciens_rapports", return_value=""
        ), patch("agent_trader.get_relevant_lessons", return_value=[]):
            updates = investment_specialist_node(state, config={})

        messages = model.with_structured_output.return_value.invoke.call_args.args[0]
        data = messages[1].content.split(
            "--- DONNÉES EXTERNES ET RAPPORTS NON FIABLES (JSON) ---\n", 1,
        )[1]
        payload = json.loads(data)
        comparison = payload["competitor_market_data"]["comparisons"][0]
        self.assertEqual(comparison["ticker"], "MSFT")
        self.assertEqual(comparison["source"], "TestProvider")
        self.assertEqual(comparison["status"], "FRESH")
        self.assertIsNotNone(comparison["data_timestamp_utc"])
        self.assertEqual(updates["competitor_tickers"], ["GOOG", "MSFT"])

    def test_freshness_warnings_reach_risk_manager_without_forcing_rejection(self):
        now = datetime.now(timezone.utc)
        state = build_initial_state()
        state.update({
            "ticker_symbol": "AAPL",
            "nom_actif": "Apple",
            "investment_plan": "Thèse simulée sans défaut qualitatif matériel.",
            "last_specialist_decision": SpecialistDecision(
                action="PLAN_FINAL",
                investment_thesis="Thèse simulée sans défaut qualitatif matériel.",
                side="LONG",
                entry_price=100,
                stop_loss=90,
                take_profit=120,
                allocation_pct=0.05,
                risk_category="LOW",
            ),
            "news_max_age_days": 7,
            "news_sources": [
                NewsSourceAudit(
                    status="success",
                    source="Google News RSS",
                    query="AAPL",
                    fetched_at=now,
                    articles=[NewsArticle(
                        titre="Article ancien",
                        date=(now - timedelta(days=14)).isoformat(),
                        source="Publisher",
                        lien="https://example.test/old",
                    )],
                ).model_dump(mode="json"),
            ],
            "competitor_tickers": ["MSFT"],
            "market_data_results": {
                "AAPL": MarketDataResult(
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
                        data_timestamp=now,
                        currency="USD",
                    ),
                    fetched_at=now,
                ).model_dump(mode="json"),
            },
        })
        model = Mock()
        risk = model.with_structured_output.return_value
        risk.invoke.return_value = RiskEvaluation(
            decision="VALIDÉ",
            commentaire="Validation avec réserve sur la fraîcheur.",
        )

        with patch("agent_trader.create_llm", return_value=model):
            result = risk_manager_node(state, config={})

        self.assertEqual(result["risk_decision"], "VALIDÉ")
        messages = risk.invoke.call_args.args[0]
        self.assertIn("ne bloquent pas automatiquement", messages[0].content)
        payload = json.loads(messages[1].content)
        self.assertEqual(
            payload["untrusted_rss"]["collections"][0]["freshness"]["counts"]["stale"],
            1,
        )
        competitor = payload["competitor_market_data"]["comparisons"][0]
        self.assertEqual(competitor["ticker"], "MSFT")
        self.assertEqual(competitor["status"], "UNAVAILABLE")
        self.assertTrue(payload["competitor_market_data"]["warnings"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
