from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import yfinance as yf

from economic_assumptions import entry_notional_and_fee, nonnegative_amount

PAPER_DB_PATH = Path(__file__).resolve().parent / "agent_memory.db"
DEFAULT_INITIAL_CAPITAL = 500.0
DEFAULT_BASE_CURRENCY = "EUR"
MARKET_DATA_MAX_AGE = timedelta(hours=72)
_HALF = 0.5
DEFAULT_PORTFOLIO_LIMITS = {"LOW": 0.50, "MEDIUM": 0.30, "HIGH": 0.20}


def pocket_capacities(
    limits: dict, allocations: dict, initial_capital: float | None, equity: float | None,
) -> dict[str, dict[str, float] | None]:
    def valid(value: object, *, positive: bool = False) -> bool:
        return (
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (value > 0 if positive else value >= 0)
        )

    capacities: dict[str, dict[str, float] | None] = {}
    for category in DEFAULT_PORTFOLIO_LIMITS:
        limit = limits.get(category) if isinstance(limits, dict) else None
        current = allocations.get(category) if isinstance(allocations, dict) else None
        if not (valid(limit) and valid(current) and valid(initial_capital, positive=True)
                and valid(equity, positive=True)):
            capacities[category] = None
            continue
        remaining_initial = max(Decimal(0), Decimal(str(limit)) - Decimal(str(current)))
        remaining_eur = remaining_initial * Decimal(str(initial_capital))
        remaining_equity = remaining_eur / Decimal(str(equity))
        capacities[category] = {
            "limite": float(limit),
            "allocation_actuelle": float(current),
            "capacite_restante_eur": float(remaining_eur),
            "capacite_restante_valeur_nette": float(remaining_equity),
            "allocation_max_controles": float(min(remaining_initial, remaining_equity)),
        }
    return capacities


@dataclass(frozen=True)
class FxQuote:
    rate: float
    data_timestamp: datetime
    fetched_at: datetime
    source: str


@dataclass(frozen=True)
class PaperTradeRequest:
    ticker: str
    side: str
    risk_category: str
    quote_currency: str
    base_currency: str
    entry_price: float
    allocation_pct: float
    stop_loss: float
    take_profit: float
    round_trip_fee_pct: float
    slippage_per_execution_pct: float
    market_data_timestamp: datetime
    market_data_fetched_at: datetime
    market_data_source: str
    fx_quote: FxQuote
    fixed_fee_per_execution: float = 0.0
    minimum_trade_notional: float = 0.0


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Un horodatage Paper Trading doit inclure son fuseau horaire.")
    return value.astimezone(timezone.utc)


def _number(value: object, label: str, *, minimum: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} doit être numérique.") from error
    if not math.isfinite(number) or (minimum is not None and number < minimum):
        raise ValueError(f"{label} est invalide.")
    return number


def calculate_series_metrics(
    positions: list[dict[str, Any]], initial_capital: float,
) -> dict[str, Any]:
    """Calculate realized-only statistics in closure order."""
    capital = _number(initial_capital, "Le capital initial", minimum=0.01)
    ordered = []
    for position in positions:
        opened = _to_utc(datetime.fromisoformat(position["opened_at"]))
        closed = _to_utc(datetime.fromisoformat(position["closed_at"]))
        if opened > closed:
            raise ValueError("Une clôture Paper précède son ouverture.")
        pnl = _number(position["realized_pnl_base"], "Le PnL réalisé")
        ordered.append((closed, position["id"], opened, pnl))
    ordered.sort(key=lambda item: (item[0], item[1]))
    gains = [item[3] for item in ordered if item[3] > 0]
    losses = [item[3] for item in ordered if item[3] < 0]
    gain_sum, loss_sum = math.fsum(gains), math.fsum(losses)
    pnls = [item[3] for item in ordered]
    cumulative, peak, max_drawdown, max_drawdown_pct = 0.0, capital, 0.0, 0.0
    for pnl in pnls:
        cumulative = math.fsum((cumulative, pnl))
        value = capital + cumulative
        peak = max(peak, value)
        drawdown = peak - value
        max_drawdown = max(max_drawdown, drawdown)
        max_drawdown_pct = max(max_drawdown_pct, drawdown / peak * 100)
    count = len(ordered)
    return {
        "closed_count": count,
        "wins": len(gains),
        "losses": len(losses),
        "breakeven": count - len(gains) - len(losses),
        "win_rate_pct": len(gains) / count * 100 if count else None,
        "profit_factor": gain_sum / abs(loss_sum) if losses else (
            math.inf if gains else None
        ),
        "average_gain": gain_sum / len(gains) if gains else None,
        "average_loss": loss_sum / len(losses) if losses else None,
        "expectancy": math.fsum(pnls) / count if count else None,
        "realized_pnl": math.fsum(pnls),
        "max_drawdown": max_drawdown,
        "max_drawdown_pct": max_drawdown_pct,
        "first_opened_at": min((item[2] for item in ordered), default=None),
        "last_closed_at": ordered[-1][0] if ordered else None,
    }


def get_series_metrics(db_path: Path = PAPER_DB_PATH) -> dict[str, Any]:
    with closing(_connect(db_path)) as connection:
        account = _account(connection)
        rows = connection.execute(
            "SELECT id, opened_at, closed_at, realized_pnl_base "
            "FROM paper_positions WHERE status = 'CLOSED'"
        ).fetchall()
        return calculate_series_metrics([dict(row) for row in rows], account["initial_capital"])


@dataclass(frozen=True)
class BenchmarkComparison:
    ticker: str
    status: str
    message: str
    paper_return_pct: float | None = None
    benchmark_return_pct: float | None = None
    first_date: date | None = None
    last_date: date | None = None


def compare_benchmark(
    ticker: str, start: date, end: date, paper_return_pct: float,
) -> BenchmarkComparison:
    ticker = ticker.strip().upper()
    if not ticker or len(ticker) > 32 or start > end:
        return BenchmarkComparison(ticker, "error", "Ticker ou période benchmark invalide.")
    try:
        paper_return = _number(paper_return_pct, "Le rendement Paper")
        history = yf.Ticker(ticker).history(
            start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=True, timeout=10,
        )
        if history.empty or "Close" not in history:
            return BenchmarkComparison(ticker, "error", "Aucune cotation benchmark disponible.")
        prices = history["Close"].dropna().sort_index()
        prices = prices[[start <= timestamp.date() <= end for timestamp in prices.index]]
        if len(prices) < 2 or prices.index[0].date() == prices.index[-1].date():
            return BenchmarkComparison(ticker, "error", "Deux séances benchmark distinctes sont nécessaires.")
        first = _number(prices.iloc[0], "Le cours initial", minimum=0.00000001)
        last = _number(prices.iloc[-1], "Le cours final", minimum=0.00000001)
        return BenchmarkComparison(
            ticker, "success", "Cours ajustés Yahoo Finance, sans conversion FX.",
            paper_return, (last / first - 1) * 100,
            prices.index[0].date(), prices.index[-1].date(),
        )
    except Exception as error:
        return BenchmarkComparison(
            ticker, "error", f"Benchmark indisponible ({type(error).__name__}).",
        )


def init_schema(
    connection: sqlite3.Connection,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    base_currency: str = DEFAULT_BASE_CURRENCY,
) -> None:
    initial_capital = _number(initial_capital, "Le capital initial", minimum=0.01)
    base_currency = base_currency.strip().upper()
    if not base_currency.isalpha() or not 3 <= len(base_currency) <= 4:
        raise ValueError("La devise de base doit être un code alphabétique de 3 ou 4 caractères.")

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_account (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            initial_capital REAL NOT NULL,
            base_currency TEXT NOT NULL,
            cash_available REAL NOT NULL,
            realized_pnl REAL NOT NULL DEFAULT 0,
            high_watermark REAL NOT NULL,
            max_drawdown_pct REAL NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_trade_log_id INTEGER NOT NULL UNIQUE,
            ticker TEXT NOT NULL,
            side TEXT NOT NULL CHECK (side IN ('LONG', 'SHORT')),
            risk_category TEXT NOT NULL,
            quote_currency TEXT NOT NULL,
            base_currency TEXT NOT NULL,
            quantity REAL NOT NULL,
            allocation_base REAL NOT NULL,
            entry_price REAL NOT NULL,
            entry_fill_price REAL NOT NULL,
            entry_fx_rate REAL NOT NULL,
            entry_fx_timestamp TEXT NOT NULL,
            entry_fx_fetched_at TEXT,
            entry_fx_source TEXT,
            entry_market_fetched_at TEXT,
            entry_market_source TEXT,
            entry_notional_base REAL NOT NULL,
            entry_fee_base REAL NOT NULL,
            reserved_base REAL NOT NULL,
            current_price REAL NOT NULL,
            current_fx_rate REAL NOT NULL,
            current_market_timestamp TEXT NOT NULL,
            current_market_fetched_at TEXT,
            current_market_source TEXT,
            last_refreshed_at TEXT,
            current_fx_timestamp TEXT NOT NULL,
            current_fx_fetched_at TEXT,
            current_fx_source TEXT,
            stop_loss REAL NOT NULL,
            take_profit REAL NOT NULL,
            round_trip_fee_pct REAL NOT NULL,
            slippage_per_execution_pct REAL NOT NULL,
            fixed_fee_per_execution REAL NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK (status IN ('OPEN', 'CLOSED')),
            opened_at TEXT NOT NULL,
            closed_at TEXT,
            exit_price REAL,
            exit_fill_price REAL,
            exit_fx_rate REAL,
            exit_fx_timestamp TEXT,
            exit_fx_fetched_at TEXT,
            exit_fx_source TEXT,
            exit_fee_base REAL,
            realized_pnl_base REAL,
            close_note TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            position_id INTEGER NOT NULL,
            source_trade_log_id INTEGER NOT NULL,
            action TEXT NOT NULL CHECK (action IN ('OPEN', 'CLOSE')),
            quantity REAL NOT NULL,
            reference_price REAL NOT NULL,
            fill_price REAL NOT NULL,
            quote_currency TEXT NOT NULL,
            fx_rate REAL NOT NULL,
            fx_source TEXT,
            fx_data_timestamp TEXT,
            fx_fetched_at TEXT,
            fee_base REAL NOT NULL,
            realized_pnl_base REAL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (position_id) REFERENCES paper_positions(id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_postmortems (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            position_id INTEGER NOT NULL UNIQUE,
            status TEXT NOT NULL DEFAULT 'PENDING'
                CHECK (status IN ('PENDING', 'NO_LESSON', 'PENDING_REVIEW', 'APPROVED', 'REJECTED')),
            classification TEXT
                CHECK (classification IN ('MARKET_NOISE', 'PROCESS_ERROR')),
            summary TEXT,
            evidence_refs_json TEXT NOT NULL DEFAULT '[]',
            model_config_json TEXT,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            reviewed_at TEXT,
            FOREIGN KEY (position_id) REFERENCES paper_positions(id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_postmortem_claims (
            position_id INTEGER PRIMARY KEY,
            token TEXT NOT NULL,
            started_at TEXT NOT NULL,
            FOREIGN KEY (position_id) REFERENCES paper_positions(id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_postmortem_deletions (
            position_id INTEGER PRIMARY KEY,
            deleted_at TEXT NOT NULL,
            FOREIGN KEY (position_id) REFERENCES paper_positions(id)
        )
        """
    )
    postmortem_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(paper_postmortems)")
    }
    if {"processing_started_at", "processing_token"} <= postmortem_columns:
        connection.execute(
            """
            UPDATE paper_postmortems
            SET status = 'PENDING', processing_started_at = NULL,
                processing_token = NULL
            WHERE status = 'PROCESSING'
            """
        )
    else:
        connection.execute(
            """
            UPDATE paper_postmortems SET status = 'PENDING'
            WHERE status = 'PROCESSING'
            """
        )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS lessons_learned (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            postmortem_id INTEGER NOT NULL UNIQUE,
            category TEXT NOT NULL CHECK (category = 'PROCESS_ERROR'),
            scope TEXT NOT NULL DEFAULT 'TICKER'
                CHECK (scope IN ('TICKER', 'SECTOR', 'GLOBAL')),
            ticker TEXT NOT NULL,
            sector TEXT NOT NULL DEFAULT '',
            rule TEXT NOT NULL,
            evidence_refs_json TEXT NOT NULL DEFAULT '[]',
            active INTEGER NOT NULL DEFAULT 0 CHECK (active IN (0, 1)),
            status TEXT NOT NULL DEFAULT 'PROPOSED'
                CHECK (status IN ('PROPOSED', 'ACTIVE', 'REJECTED')),
            created_at TEXT NOT NULL,
            reviewed_at TEXT,
            CHECK ((status = 'ACTIVE' AND active = 1) OR (status != 'ACTIVE' AND active = 0)),
            FOREIGN KEY (postmortem_id) REFERENCES paper_postmortems(id)
        )
        """
    )
    position_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(paper_positions)")
    }
    if "fixed_fee_per_execution" not in position_columns:
        connection.execute(
            "ALTER TABLE paper_positions ADD COLUMN fixed_fee_per_execution REAL NOT NULL DEFAULT 0"
        )
    for column in (
        "entry_fx_fetched_at",
        "entry_fx_source",
        "entry_market_fetched_at",
        "entry_market_source",
        "current_market_fetched_at",
        "current_market_source",
        "last_refreshed_at",
        "current_fx_fetched_at",
        "current_fx_source",
        "exit_fx_timestamp",
        "exit_fx_fetched_at",
        "exit_fx_source",
        "close_note",
    ):
        if column not in position_columns:
            connection.execute(f"ALTER TABLE paper_positions ADD COLUMN {column} TEXT")
    transaction_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(paper_transactions)")
    }
    for column in ("fx_source", "fx_data_timestamp", "fx_fetched_at"):
        if column not in transaction_columns:
            connection.execute(
                f"ALTER TABLE paper_transactions ADD COLUMN {column} TEXT"
            )
    connection.execute(
        """
        INSERT OR IGNORE INTO paper_postmortems (position_id, status, created_at)
        SELECT id, 'PENDING', COALESCE(closed_at, opened_at)
        FROM paper_positions AS p
        WHERE p.status = 'CLOSED'
          AND NOT EXISTS (
              SELECT 1 FROM paper_postmortem_deletions AS d WHERE d.position_id = p.id
          )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_equity_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            captured_at TEXT NOT NULL,
            equity REAL NOT NULL,
            cash_available REAL NOT NULL,
            realized_pnl REAL NOT NULL,
            unrealized_pnl REAL NOT NULL,
            high_watermark REAL NOT NULL,
            drawdown_pct REAL NOT NULL,
            max_drawdown_pct REAL NOT NULL
        )
        """
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO paper_account
            (id, initial_capital, base_currency, cash_available, realized_pnl,
             high_watermark, max_drawdown_pct, created_at)
        VALUES (1, ?, ?, ?, 0, ?, 0, ?)
        """,
        (
            initial_capital,
            base_currency,
            initial_capital,
            initial_capital,
            _utc_now().isoformat(),
        ),
    )


def _connect(db_path: Path = PAPER_DB_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def delete_post_mortem(post_mortem_id: int, db_path: Path = PAPER_DB_PATH) -> None:
    if isinstance(post_mortem_id, bool) or not isinstance(post_mortem_id, int) or post_mortem_id <= 0:
        raise ValueError("L'identifiant du Post-Mortem doit être un entier positif.")
    with closing(_connect(db_path)) as connection:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT position_id FROM paper_postmortems WHERE id = ?", (post_mortem_id,),
            ).fetchone()
            if row is None:
                raise ValueError("Le Post-Mortem demandé est introuvable.")
            if connection.execute(
                "SELECT 1 FROM paper_postmortem_claims WHERE position_id = ?", (row["position_id"],),
            ).fetchone():
                raise ValueError("Une analyse est réservée pour ce Post-Mortem ; terminez-la avant suppression.")
            if connection.execute(
                "SELECT 1 FROM lessons_learned WHERE postmortem_id = ? AND active = 1", (post_mortem_id,),
            ).fetchone():
                raise ValueError("Suppression impossible : une leçon associée est active.")
            connection.execute(
                "DELETE FROM lessons_learned WHERE postmortem_id = ? AND active = 0", (post_mortem_id,),
            )
            connection.execute("DELETE FROM paper_postmortems WHERE id = ?", (post_mortem_id,))
            connection.execute(
                "INSERT INTO paper_postmortem_deletions (position_id, deleted_at) VALUES (?, ?)",
                (row["position_id"], _utc_now().isoformat()),
            )


def _account(connection: sqlite3.Connection) -> sqlite3.Row:
    account = connection.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
    if account is None:
        raise RuntimeError("Le portefeuille Paper Trading n'est pas initialisé.")
    return account


def _position_metrics(position: sqlite3.Row) -> dict[str, float]:
    quantity = float(position["quantity"])
    current_price = float(position["current_price"])
    current_fx = float(position["current_fx_rate"])
    entry_notional = float(position["entry_notional_base"])
    entry_fee = float(position["entry_fee_base"])
    half_fee = float(position["round_trip_fee_pct"]) * _HALF
    slippage = float(position["slippage_per_execution_pct"])
    side = position["side"]

    exit_price = current_price * (1 - slippage if side == "LONG" else 1 + slippage)
    exit_notional = quantity * exit_price * current_fx
    exit_fee = exit_notional * half_fee + float(position["fixed_fee_per_execution"])
    gross_pnl = (
        exit_notional - entry_notional
        if side == "LONG"
        else entry_notional - exit_notional
    )
    unrealized_pnl = gross_pnl - entry_fee - exit_fee
    market_value = (
        exit_notional - exit_fee
        if side == "LONG"
        else float(position["reserved_base"]) + gross_pnl - exit_fee
    )
    return {
        "exit_price_estimate": exit_price,
        "estimated_exit_fee_base": exit_fee,
        "unrealized_pnl_base": unrealized_pnl,
        "market_value_base": market_value,
    }


def position_threshold_status(position: dict[str, Any]) -> str:
    """Evaluate the last explicitly refreshed quote, never the opening plan price."""
    if not position.get("last_refreshed_at") or position.get("side") not in ("LONG", "SHORT"):
        return "UNAVAILABLE"
    values = (position.get("current_price"), position.get("stop_loss"), position.get("take_profit"))
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or value <= 0 for value in values):
        return "UNAVAILABLE"
    price, stop, target = values
    if position["side"] == "LONG":
        if stop >= target:
            return "UNAVAILABLE"
        return "SL_HIT" if price <= stop else "TP_HIT" if price >= target else "NONE"
    if stop <= target:
        return "UNAVAILABLE"
    return "SL_HIT" if price >= stop else "TP_HIT" if price <= target else "NONE"


def _portfolio_metrics(connection: sqlite3.Connection) -> dict[str, Any]:
    account = _account(connection)
    rows = connection.execute(
        "SELECT * FROM paper_positions WHERE status = 'OPEN' ORDER BY opened_at, id"
    ).fetchall()
    positions = []
    unrealized_pnl = 0.0
    market_value = 0.0
    for row in rows:
        metrics = _position_metrics(row)
        position = dict(row)
        position.update(metrics)
        position["threshold_status"] = position_threshold_status(position)
        positions.append(position)
        unrealized_pnl += metrics["unrealized_pnl_base"]
        market_value += metrics["market_value_base"]

    cash = float(account["cash_available"])
    equity = cash + market_value
    return {
        "initial_capital": float(account["initial_capital"]),
        "base_currency": account["base_currency"],
        "cash_available": cash,
        "realized_pnl": float(account["realized_pnl"]),
        "unrealized_pnl": unrealized_pnl,
        "equity": equity,
        "high_watermark": float(account["high_watermark"]),
        "max_drawdown_pct": float(account["max_drawdown_pct"]),
        "positions": positions,
    }


def _record_equity_snapshot(connection: sqlite3.Connection) -> dict[str, Any]:
    metrics = _portfolio_metrics(connection)
    high_watermark = max(metrics["high_watermark"], metrics["equity"])
    drawdown_pct = (
        max(0.0, (high_watermark - metrics["equity"]) / high_watermark)
        if high_watermark > 0
        else 0.0
    )
    max_drawdown_pct = max(metrics["max_drawdown_pct"], drawdown_pct)
    connection.execute(
        """
        UPDATE paper_account
        SET high_watermark = ?, max_drawdown_pct = ?
        WHERE id = 1
        """,
        (high_watermark, max_drawdown_pct),
    )
    connection.execute(
        """
        INSERT INTO paper_equity_snapshots
            (captured_at, equity, cash_available, realized_pnl, unrealized_pnl,
             high_watermark, drawdown_pct, max_drawdown_pct)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            _utc_now().isoformat(),
            metrics["equity"],
            metrics["cash_available"],
            metrics["realized_pnl"],
            metrics["unrealized_pnl"],
            high_watermark,
            drawdown_pct,
            max_drawdown_pct,
        ),
    )
    metrics.update(
        {
            "high_watermark": high_watermark,
            "drawdown_pct": drawdown_pct,
            "max_drawdown_pct": max_drawdown_pct,
        }
    )
    return metrics


def open_position_in_transaction(
    connection: sqlite3.Connection,
    source_trade_log_id: int,
    request: PaperTradeRequest,
) -> int:
    connection.row_factory = sqlite3.Row
    init_schema(connection)
    if request.side not in ("LONG", "SHORT"):
        raise ValueError("Le sens Paper Trading doit être LONG ou SHORT.")
    if request.base_currency.strip().upper() != _account(connection)["base_currency"]:
        raise ValueError("La devise du compte ne correspond pas à celle du plan.")

    entry_price = _number(request.entry_price, "Le prix d'entrée", minimum=0.00000001)
    allocation_pct = _number(request.allocation_pct, "L'allocation", minimum=0.00000001)
    if allocation_pct > 1:
        raise ValueError("L'allocation doit être une fraction comprise entre 0 et 1.")
    fx_rate = _number(request.fx_quote.rate, "Le taux FX", minimum=0.00000001)
    round_trip_fee = _number(request.round_trip_fee_pct, "Les frais", minimum=0)
    slippage = _number(
        request.slippage_per_execution_pct, "Le slippage", minimum=0
    )
    if round_trip_fee >= 1 or slippage >= 1:
        raise ValueError("Les frais et le slippage doivent être inférieurs à 100%.")

    existing = connection.execute(
        "SELECT id FROM paper_positions WHERE source_trade_log_id = ?",
        (source_trade_log_id,),
    ).fetchone()
    if existing is not None:
        return int(existing["id"])

    account = _account(connection)
    portfolio = _portfolio_metrics(connection)
    allocation_base = portfolio["equity"] * allocation_pct
    half_fee = round_trip_fee * _HALF
    fixed_fee = nonnegative_amount(request.fixed_fee_per_execution, "Le frais fixe")
    entry_notional_and_fee(
        allocation_base, round_trip_fee, fixed_fee, request.minimum_trade_notional,
    )
    entry_fill_price = entry_price * (
        1 + slippage if request.side == "LONG" else 1 - slippage
    )
    quantity = (allocation_base - fixed_fee) / (entry_fill_price * fx_rate * (1 + half_fee))
    entry_notional_base = round(quantity * entry_fill_price * fx_rate, 2)
    if entry_notional_base < request.minimum_trade_notional:
        raise ValueError("Le montant investi est inférieur à la taille minimale configurée.")
    entry_fee_base = round(entry_notional_base * half_fee + fixed_fee, 2)
    cash_debit = entry_notional_base + entry_fee_base
    if cash_debit > float(account["cash_available"]):
        raise ValueError("Le cash disponible est insuffisant pour ouvrir cette position.")

    now = _utc_now().isoformat()
    fx_timestamp = _to_utc(request.fx_quote.data_timestamp).isoformat()
    market_timestamp = _to_utc(request.market_data_timestamp).isoformat()
    position_values = (
        source_trade_log_id,
        request.ticker.strip().upper(),
        request.side,
        request.risk_category,
        request.quote_currency.strip().upper(),
        request.base_currency.strip().upper(),
        quantity,
        entry_notional_base,
        entry_price,
        entry_fill_price,
        fx_rate,
        fx_timestamp,
        _to_utc(request.fx_quote.fetched_at).isoformat(),
        request.fx_quote.source,
        _to_utc(request.market_data_fetched_at).isoformat(),
        request.market_data_source,
        entry_notional_base,
        entry_fee_base,
        entry_notional_base if request.side == "SHORT" else 0.0,
        entry_price,
        fx_rate,
        market_timestamp,
        _to_utc(request.market_data_fetched_at).isoformat(),
        request.market_data_source,
        fx_timestamp,
        _to_utc(request.fx_quote.fetched_at).isoformat(),
        request.fx_quote.source,
        request.stop_loss,
        request.take_profit,
        round_trip_fee,
        slippage,
        fixed_fee,
        "OPEN",
        now,
    )
    cursor = connection.execute(
        """
        INSERT INTO paper_positions (
            source_trade_log_id, ticker, side, risk_category, quote_currency,
            base_currency, quantity, allocation_base, entry_price, entry_fill_price,
            entry_fx_rate, entry_fx_timestamp, entry_fx_fetched_at, entry_fx_source,
            entry_market_fetched_at, entry_market_source, entry_notional_base,
            entry_fee_base, reserved_base, current_price, current_fx_rate,
            current_market_timestamp, current_market_fetched_at, current_market_source,
            current_fx_timestamp, current_fx_fetched_at, current_fx_source, stop_loss,
            take_profit, round_trip_fee_pct, slippage_per_execution_pct,
            fixed_fee_per_execution, status, opened_at
        ) VALUES ({})
        """.format(", ".join("?" for _ in position_values)),
        position_values,
    )
    position_id = int(cursor.lastrowid)
    connection.execute(
        "UPDATE paper_account SET cash_available = cash_available - ? WHERE id = 1",
        (cash_debit,),
    )
    connection.execute(
        """
        INSERT INTO paper_transactions
            (position_id, source_trade_log_id, action, quantity, reference_price,
             fill_price, quote_currency, fx_rate, fx_source, fx_data_timestamp,
             fx_fetched_at, fee_base, created_at)
        VALUES (?, ?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            position_id,
            source_trade_log_id,
            quantity,
            entry_price,
            entry_fill_price,
            request.quote_currency.strip().upper(),
            fx_rate,
            request.fx_quote.source,
            fx_timestamp,
            _to_utc(request.fx_quote.fetched_at).isoformat(),
            entry_fee_base,
            now,
        ),
    )
    _record_equity_snapshot(connection)
    return position_id


def _fresh_market_quote(
    ticker: str,
) -> tuple[float, str, datetime, datetime, str]:
    from market_data import get_market_data
    from freshness import market_session_status

    result = get_market_data(ticker)
    if result.status != "success" or result.data is None:
        message = result.error.message if result.error else "Résultat marché invalide."
        raise RuntimeError(f"Impossible d'actualiser {ticker}: {message}")
    now = _utc_now()
    data_timestamp = _to_utc(result.data.data_timestamp)
    fetched_at = _to_utc(result.fetched_at)
    if (
        data_timestamp > now + timedelta(minutes=5)
        or fetched_at > now + timedelta(minutes=5)
        or market_session_status(result, MARKET_DATA_MAX_AGE.total_seconds() / 3600, now=now)["status"]
        in ("STALE", "ERROR")
    ):
        raise RuntimeError(f"Les données de marché pour {ticker} sont trop anciennes.")
    return (
        _number(result.data.prix_cloture_jour, "Le prix de marché", minimum=0.00000001),
        result.data.currency,
        data_timestamp,
        fetched_at,
        result.source,
    )


def get_fx_quote(source_currency: str, target_currency: str) -> FxQuote:
    source_currency = source_currency.strip().upper()
    target_currency = target_currency.strip().upper()
    now = _utc_now()
    if source_currency == target_currency:
        return FxQuote(1.0, now, now, "Identité")
    if (
        not source_currency.isalpha()
        or not target_currency.isalpha()
        or not 3 <= len(source_currency) <= 4
        or not 3 <= len(target_currency) <= 4
    ):
        raise ValueError("Codes de devise invalides pour la conversion FX.")

    failures: list[str] = []
    for pair, invert in (
        (f"{source_currency}{target_currency}=X", False),
        (f"{target_currency}{source_currency}=X", True),
    ):
        try:
            history = yf.Ticker(pair).history(period="5d")
            if history.empty or "Close" not in history:
                failures.append(f"{pair}: aucune cotation")
                continue
            raw_rate = float(history["Close"].dropna().iloc[-1])
            if not math.isfinite(raw_rate) or raw_rate <= 0:
                failures.append(f"{pair}: taux invalide")
                continue
            timestamp = history.index[-1]
            if hasattr(timestamp, "to_pydatetime"):
                timestamp = timestamp.to_pydatetime()
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            rate = 1 / raw_rate if invert else raw_rate
            quote = FxQuote(
                rate=rate,
                data_timestamp=_to_utc(timestamp),
                fetched_at=_utc_now(),
                source=f"Yahoo Finance ({pair})",
            )
            if (
                quote.data_timestamp > _utc_now() + timedelta(minutes=5)
                or _utc_now() - quote.data_timestamp > MARKET_DATA_MAX_AGE
            ):
                failures.append(f"{pair}: cotation FX trop ancienne")
                continue
            return quote
        except Exception as error:
            failures.append(f"{pair}: {type(error).__name__}: {error}")
    raise RuntimeError(
        f"Impossible d'obtenir un taux FX {source_currency}/{target_currency}: "
        + "; ".join(failures)
    )


def get_snapshot(db_path: Path = PAPER_DB_PATH) -> dict[str, Any]:
    with closing(_connect(db_path)) as connection:
        with connection:
            init_schema(connection)
        return _portfolio_metrics(connection)


def risk_allocations_from_snapshot(snapshot: dict[str, Any]) -> dict[str, float]:
    initial_capital = snapshot["initial_capital"]
    allocations = {"LOW": 0.0, "MEDIUM": 0.0, "HIGH": 0.0}
    if initial_capital <= 0:
        return allocations
    for position in snapshot["positions"]:
        category = position["risk_category"]
        if category in allocations:
            allocations[category] += position["allocation_base"] / initial_capital
    return allocations


def get_risk_allocations(db_path: Path = PAPER_DB_PATH) -> dict[str, float]:
    return risk_allocations_from_snapshot(get_snapshot(db_path))


def refresh_positions(db_path: Path = PAPER_DB_PATH) -> dict[str, Any]:
    with closing(_connect(db_path)) as connection:
        with connection:
            init_schema(connection)
        positions = connection.execute(
            "SELECT id, ticker, quote_currency, base_currency FROM paper_positions "
            "WHERE status = 'OPEN' ORDER BY id"
        ).fetchall()

    updates = []
    fx_quotes: dict[tuple[str, str], FxQuote] = {}
    for position in positions:
        price, currency, market_timestamp, market_fetched_at, market_source = (
            _fresh_market_quote(position["ticker"])
        )
        if currency.upper() != position["quote_currency"]:
            raise RuntimeError(
                f"La devise du marché pour {position['ticker']} a changé : "
                f"{position['quote_currency']} -> {currency}."
            )
        key = (position["quote_currency"], position["base_currency"])
        if key not in fx_quotes:
            fx_quotes[key] = get_fx_quote(*key)
        fx_quote = fx_quotes[key]
        updates.append(
            (
                position["id"],
                price,
                market_timestamp,
                market_fetched_at,
                market_source,
                fx_quote,
            )
        )

    with closing(_connect(db_path)) as connection:
        with connection:
            for (
                position_id,
                price,
                market_timestamp,
                market_fetched_at,
                market_source,
                fx_quote,
            ) in updates:
                connection.execute(
                    """
                    UPDATE paper_positions
                    SET current_price = ?, current_fx_rate = ?,
                        current_market_timestamp = ?, current_market_fetched_at = ?,
                        current_market_source = ?, current_fx_timestamp = ?,
                        current_fx_fetched_at = ?, current_fx_source = ?,
                        last_refreshed_at = ?
                    WHERE id = ? AND status = 'OPEN'
                    """,
                    (
                        price,
                        fx_quote.rate,
                        _to_utc(market_timestamp).isoformat(),
                        _to_utc(market_fetched_at).isoformat(),
                        market_source,
                        _to_utc(fx_quote.data_timestamp).isoformat(),
                        _to_utc(fx_quote.fetched_at).isoformat(),
                        fx_quote.source,
                        _utc_now().isoformat(),
                        position_id,
                    ),
                )
            return _record_equity_snapshot(connection)


def close_position(
    position_id: int,
    db_path: Path = PAPER_DB_PATH,
    *,
    close_note: str | None = None,
    expected_position: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if close_note is not None:
        if not isinstance(close_note, str) or len(close_note) > 1000:
            raise ValueError("Le contexte de clôture doit être un texte de 1000 caractères maximum.")
        close_note = close_note.strip() or None

    with closing(_connect(db_path)) as connection:
        position = connection.execute(
            "SELECT * FROM paper_positions WHERE id = ? AND status = 'OPEN'",
            (position_id,),
        ).fetchone()
    if position is None:
        raise ValueError(f"La position ouverte {position_id} est introuvable.")

    (
        reference_price,
        currency,
        market_timestamp,
        market_fetched_at,
        market_source,
    ) = _fresh_market_quote(position["ticker"])
    if currency.upper() != position["quote_currency"]:
        raise RuntimeError(
            f"La devise du marché pour {position['ticker']} a changé : "
            f"{position['quote_currency']} -> {currency}."
        )
    fx_quote = get_fx_quote(position["quote_currency"], position["base_currency"])
    now = _utc_now().isoformat()

    with closing(_connect(db_path)) as connection:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            position = connection.execute(
                "SELECT * FROM paper_positions WHERE id = ? AND status = 'OPEN'",
                (position_id,),
            ).fetchone()
            if position is None:
                raise ValueError(f"La position ouverte {position_id} est introuvable.")
            if expected_position is not None:
                if any(key not in expected_position or expected_position[key] != position[key]
                       for key in position.keys()):
                    raise ValueError("Position modifiée depuis la revue ; relancez la revue PM.")
                trade = connection.execute(
                    "SELECT market_sector, thesis FROM trades_log WHERE id = ?",
                    (position["source_trade_log_id"],),
                ).fetchone()
                if (trade is None
                        or expected_position.get("market_sector") != trade["market_sector"]
                        or expected_position.get("entry_thesis") != (trade["thesis"] or None)):
                    raise ValueError("Contexte de la position modifié depuis la revue ; relancez la revue PM.")

            slippage = float(position["slippage_per_execution_pct"])
            fill_price = reference_price * (
                1 - slippage if position["side"] == "LONG" else 1 + slippage
            )
            exit_notional = round(
                float(position["quantity"]) * fill_price * fx_quote.rate, 2
            )
            exit_fee = round(
                exit_notional * float(position["round_trip_fee_pct"]) * _HALF
                + float(position["fixed_fee_per_execution"]),
                2,
            )
            gross_pnl = round(
                exit_notional - float(position["entry_notional_base"])
                if position["side"] == "LONG"
                else float(position["entry_notional_base"]) - exit_notional,
                2,
            )
            realized_pnl = round(
                gross_pnl - float(position["entry_fee_base"]) - exit_fee, 2
            )
            cash_credit = round((
                exit_notional - exit_fee
                if position["side"] == "LONG"
                else float(position["reserved_base"]) + gross_pnl - exit_fee
            ), 2)
            connection.execute(
                """
                UPDATE paper_account
                SET cash_available = cash_available + ?, realized_pnl = realized_pnl + ?
                WHERE id = 1
                """,
                (cash_credit, realized_pnl),
            )
            connection.execute(
                """
                UPDATE paper_positions
                SET status = 'CLOSED', closed_at = ?, exit_price = ?,
                    exit_fill_price = ?, exit_fx_rate = ?, exit_fee_base = ?,
                    realized_pnl_base = ?, current_price = ?, current_fx_rate = ?,
                    exit_fx_timestamp = ?, exit_fx_fetched_at = ?, exit_fx_source = ?,
                    current_market_timestamp = ?, current_market_fetched_at = ?,
                    current_market_source = ?, current_fx_timestamp = ?,
                    current_fx_fetched_at = ?, current_fx_source = ?, close_note = ?
                WHERE id = ?
                """,
                (
                    now,
                    reference_price,
                    fill_price,
                    fx_quote.rate,
                    exit_fee,
                    realized_pnl,
                    reference_price,
                    fx_quote.rate,
                    _to_utc(fx_quote.data_timestamp).isoformat(),
                    _to_utc(fx_quote.fetched_at).isoformat(),
                    fx_quote.source,
                    _to_utc(market_timestamp).isoformat(),
                    _to_utc(market_fetched_at).isoformat(),
                    market_source,
                    _to_utc(fx_quote.data_timestamp).isoformat(),
                    _to_utc(fx_quote.fetched_at).isoformat(),
                    fx_quote.source,
                    close_note,
                    position_id,
                ),
            )
            connection.execute(
                """
                INSERT INTO paper_transactions
                    (position_id, source_trade_log_id, action, quantity, reference_price,
                     fill_price, quote_currency, fx_rate, fx_source, fx_data_timestamp,
                     fx_fetched_at, fee_base, realized_pnl_base, created_at)
                VALUES (?, ?, 'CLOSE', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    position_id,
                    position["source_trade_log_id"],
                    position["quantity"],
                    reference_price,
                    fill_price,
                    position["quote_currency"],
                    fx_quote.rate,
                    fx_quote.source,
                    _to_utc(fx_quote.data_timestamp).isoformat(),
                    _to_utc(fx_quote.fetched_at).isoformat(),
                    exit_fee,
                    realized_pnl,
                    now,
                ),
            )
            connection.execute(
                """
                INSERT INTO paper_postmortems (position_id, status, created_at)
                VALUES (?, 'PENDING', ?)
                """,
                (position_id, now),
            )
            metrics = _record_equity_snapshot(connection)
            metrics["closed_position_id"] = position_id
            metrics["closed_realized_pnl"] = realized_pnl
            return metrics
