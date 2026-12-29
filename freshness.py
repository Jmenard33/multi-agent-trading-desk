from datetime import date, datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
import math
import os
from typing import Any
from zoneinfo import ZoneInfo

from dateutil.easter import easter

from pydantic import ValidationError

from data_contracts import MarketDataResult


DEFAULT_NEWS_MAX_AGE_DAYS = 7.0
_MARKETS = {
    "NMS": ("US", "America/New_York"), "NGM": ("US", "America/New_York"),
    "NCM": ("US", "America/New_York"), "NYQ": ("US", "America/New_York"),
    "PCX": ("US", "America/New_York"),
    "PAR": ("PARIS", "Europe/Paris"),
}


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (nth - 1))


def _observed(day: date) -> date:
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def _holidays(market: str, year: int) -> set[date]:
    easter_sunday = easter(year)
    if market == "PARIS":
        return {
            date(year, 1, 1), easter_sunday - timedelta(days=2),
            easter_sunday + timedelta(days=1), date(year, 5, 1),
            date(year, 12, 25), date(year, 12, 26),
        }
    new_year = date(year, 1, 1)
    if new_year.weekday() == 6:
        new_year += timedelta(days=1)
    holidays = {
        new_year, _nth_weekday(year, 1, 0, 3), _nth_weekday(year, 2, 0, 3),
        easter_sunday - timedelta(days=2),
        date(year, 5, 31) - timedelta(days=(date(year, 5, 31).weekday()) % 7),
        _observed(date(year, 7, 4)), _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4), _observed(date(year, 12, 25)),
    }
    if year >= 2022:
        holidays.add(_observed(date(year, 6, 19)))
    return holidays


def _trading_day(day: date, market: str) -> bool:
    return day.weekday() < 5 and day not in _holidays(market, day.year)


def _session_times(day: date, market: str) -> tuple[time, time]:
    if market == "PARIS":
        close = time(14, 5) if (day.month, day.day) in ((12, 24), (12, 31)) else time(17, 30)
        return time(9), close
    close = time(16)
    thanksgiving = _nth_weekday(day.year, 11, 3, 4)
    if day == thanksgiving + timedelta(days=1) or (day.month, day.day) in ((7, 3), (12, 24)):
        close = time(13)
    return time(9, 30), close


def market_session_status(
    result: MarketDataResult, max_age_hours: object, *, now: datetime | None = None,
) -> dict[str, Any]:
    reference = now if now is not None else datetime.now(timezone.utc)
    if reference.tzinfo is None or reference.utcoffset() is None:
        raise ValueError("La référence de marché doit inclure son fuseau horaire.")
    reference = reference.astimezone(timezone.utc)
    exchange = result.data.exchange.strip().upper() if result.data and result.data.exchange else None
    market = _MARKETS.get(exchange)
    session = "UNKNOWN"
    is_open = None
    latest_session = None
    if market:
        local = reference.astimezone(ZoneInfo(market[1]))
        day = local.date()
        start, end = _session_times(day, market[0])
        is_open = _trading_day(day, market[0]) and start <= local.time().replace(tzinfo=None) < end
        session = "OPEN" if is_open else "CLOSED_WEEKEND_OR_HOLIDAY"
        latest_session = day if _trading_day(day, market[0]) and local.time().replace(tzinfo=None) >= start else day - timedelta(days=1)
        while not _trading_day(latest_session, market[0]):
            latest_session -= timedelta(days=1)
    status = "ERROR"
    warning = None
    window = _valid_window(max_age_hours)
    if result.status == "success" and result.data is not None and window is not None:
        observed = result.data.data_timestamp
        fetched = result.fetched_at
        if observed <= reference and fetched <= reference and reference - fetched <= timedelta(hours=window):
            recent = reference - observed <= timedelta(hours=window)
            if market and session == "CLOSED_WEEKEND_OR_HOLIDAY":
                observation_day = observed.astimezone(ZoneInfo(market[1])).date()
                recent = observation_day == latest_session
            status = session if recent else "STALE"
        else:
            status = "STALE"
    if status == "CLOSED_WEEKEND_OR_HOLIDAY":
        warning = "Marché fermé : dernière séance connue et collecte récente ; cotation indicative."
    elif status == "UNKNOWN":
        warning = "Place ou calendrier inconnu : statut de séance indisponible."
    return {
        "status": status, "market_session_status": session, "is_market_open": is_open,
        "exchange": exchange, "latest_session_date": latest_session.isoformat() if latest_session else None,
        "warning": warning,
    }


def configured_news_max_age_days() -> float | None:
    raw = os.environ.get("NEWS_MAX_AGE_DAYS")
    if raw is None:
        return DEFAULT_NEWS_MAX_AGE_DAYS
    try:
        return _valid_window(float(raw))
    except (TypeError, ValueError, OverflowError):
        return None


def _utc_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        timestamp = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        try:
            timestamp = parsedate_to_datetime(value.strip())
        except (TypeError, ValueError, OverflowError):
            return None
    if timestamp is None or timestamp.tzinfo is None or timestamp.utcoffset() is None:
        return None
    return timestamp.astimezone(timezone.utc)


def _valid_window(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def news_freshness(
    articles: list[dict], max_age_days: object = 7, *, now: datetime | None = None,
) -> dict[str, Any]:
    reference = now if now is not None else datetime.now(timezone.utc)
    if reference.tzinfo is None or reference.utcoffset() is None:
        raise ValueError("La référence de fraîcheur doit inclure son fuseau horaire.")
    reference = reference.astimezone(timezone.utc)
    window = _valid_window(max_age_days)
    counts = {"recent": 0, "stale": 0, "invalid_date": 0, "unavailable": 0}
    classified = []
    for index, article in enumerate(articles):
        timestamp = _utc_timestamp(article.get("date"))
        if timestamp is None or timestamp > reference:
            status = "invalid_date"
        elif window is None:
            status = "unavailable"
        elif (reference - timestamp).total_seconds() / 86400 > window:
            status = "stale"
        else:
            status = "recent"
        counts[status] += 1
        classified.append({
            "index": index,
            "status": status,
            "published_at_utc": timestamp.isoformat() if timestamp is not None else None,
        })
    warnings = []
    if window is None:
        warnings.append("Configuration de fraîcheur RSS invalide : classement indisponible.")
    if counts["stale"]:
        warnings.append("Des articles RSS dépassent la fenêtre de fraîcheur.")
    if counts["invalid_date"]:
        warnings.append("Des articles RSS ont une date absente, invalide ou future.")
    return {
        "reference_utc": reference.isoformat(),
        "max_age_days": window,
        "counts": counts,
        "articles": classified,
        "warnings": warnings,
    }


def competitor_freshness(
    main_ticker: str, results: object, requests: object, max_age_hours: object,
    *, now: datetime | None = None,
) -> dict[str, Any]:
    reference = now if now is not None else datetime.now(timezone.utc)
    if reference.tzinfo is None or reference.utcoffset() is None:
        raise ValueError("La référence de fraîcheur doit inclure son fuseau horaire.")
    reference = reference.astimezone(timezone.utc)
    window = _valid_window(max_age_hours)
    records = results if isinstance(results, dict) else {}
    normalized_records = {
        ticker.strip().upper(): value for ticker, value in records.items()
        if isinstance(ticker, str) and ticker.strip()
    }
    tickers = set(normalized_records)
    if isinstance(requests, list):
        tickers.update(
            ticker.strip().upper() for ticker in requests
            if isinstance(ticker, str) and ticker.strip()
        )
    tickers.discard(main_ticker.strip().upper())
    comparisons = []
    for ticker in sorted(tickers):
        raw = normalized_records.get(ticker)
        item = {
            "ticker": ticker, "status": "UNAVAILABLE", "source": None,
            "data_timestamp_utc": None, "fetched_at_utc": None, "warning": None,
        }
        if not isinstance(raw, dict):
            item["warning"] = "Données concurrentielles absentes ou invalides."
        else:
            source = raw.get("source")
            data = raw.get("data")
            observed = _utc_timestamp(data.get("data_timestamp") if isinstance(data, dict) else None)
            fetched = _utc_timestamp(raw.get("fetched_at"))
            item["source"] = source if isinstance(source, str) and source.strip() else None
            item["data_timestamp_utc"] = observed.isoformat() if observed else None
            item["fetched_at_utc"] = fetched.isoformat() if fetched else None
            try:
                result = MarketDataResult.model_validate(raw)
            except (ValidationError, TypeError, ValueError):
                result = None
            if not item["source"] or observed is None or fetched is None:
                item["warning"] = "Source ou horodatage concurrentiel absent ou invalide."
            elif (result is None or result.status != "success" or result.data is None
                    or result.data.actif.strip().upper() != ticker):
                item["warning"] = "Données concurrentielles absentes, erronées ou invalides."
            elif window is None:
                item["warning"] = "Configuration de fraîcheur marché invalide."
            elif observed > reference or fetched > reference:
                item["warning"] = "Horodatage concurrentiel dans le futur."
            elif market_session_status(result, window, now=reference)["status"] == "STALE":
                item["status"] = "STALE"
                item["warning"] = "Données ou collecte concurrentielles périmées."
            else:
                item["status"] = "FRESH"
                session = market_session_status(result, window, now=reference)
                item["market_session_status"] = session["market_session_status"]
                item["is_market_open"] = session["is_market_open"]
                if session["warning"]:
                    item["warning"] = session["warning"]
        comparisons.append(item)
    return {
        "reference_utc": reference.isoformat(),
        "max_age_hours": window,
        "comparisons": comparisons,
        "warnings": [f"{item['ticker']} : {item['warning']}" for item in comparisons if item["warning"]],
    }
