from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from data_contracts import PostMortemAssessment
from paper_trading import PAPER_DB_PATH, init_schema

LessonScope = Literal["TICKER", "SECTOR", "GLOBAL"]
_LESSON_LIMIT = 5
POSTMORTEM_CLAIM_TIMEOUT = timedelta(minutes=10)


def _connect(db_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    init_schema(connection)
    return connection


def _decode_refs(value: str) -> list[str]:
    refs = json.loads(value)
    if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
        raise ValueError("Les références de preuve persistées sont invalides.")
    return refs


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _execution_breakdown(record: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "quantity", "entry_price", "exit_price", "entry_fill_price",
        "exit_fill_price", "entry_fx_rate", "exit_fx_rate",
        "entry_fee_base", "exit_fee_base", "realized_pnl_base",
    )
    missing = [field for field in fields if record.get(field) is None]
    if missing:
        return {"statut": "indisponible", "champs_manquants": missing}
    values = {field: float(record[field]) for field in fields}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Les données d'exécution Paper doivent être finies.")
    if any(values[field] <= 0 for field in fields[:7]):
        raise ValueError("La quantité, les prix et les taux FX Paper doivent être positifs.")
    if values["entry_fee_base"] < 0 or values["exit_fee_base"] < 0:
        raise ValueError("Les frais Paper ne peuvent pas être négatifs.")
    if record["side"] not in ("LONG", "SHORT"):
        raise ValueError("La direction Paper doit être LONG ou SHORT.")
    direction = 1 if record["side"] == "LONG" else -1
    quantity = values["quantity"]
    entry, exit_price = values["entry_price"], values["exit_price"]
    entry_fx, exit_fx = values["entry_fx_rate"], values["exit_fx_rate"]
    market = direction * quantity * (exit_price - entry) * entry_fx
    fx = direction * quantity * exit_price * (exit_fx - entry_fx)
    slippage = direction * quantity * (
        (values["exit_fill_price"] - exit_price) * exit_fx
        - (values["entry_fill_price"] - entry) * entry_fx
    )
    fees = values["entry_fee_base"] + values["exit_fee_base"]
    return {
        "statut": "calculé",
        "devise_base": record["base_currency"],
        "prix_ref_entree": entry,
        "nature_prix_ref_entree": "prix d'entrée visé par le plan, utilisé comme référence Paper",
        "prix_ref_sortie": exit_price,
        "variation_marche_pct": (exit_price / entry - 1) * 100,
        "impact_marche_base": market,
        "impact_fx_base": fx,
        "impact_slippage_base": slippage,
        "frais_totaux_base": fees,
        "ecart_reconciliation_base": values["realized_pnl_base"] - (market + fx + slippage - fees),
        "pnl_realise_base": values["realized_pnl_base"],
    }


def list_postmortems(
    db_path: Path = PAPER_DB_PATH,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("La limite d'affichage doit être comprise entre 1 et 100.")
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            """
            SELECT pm.id AS postmortem_id, pm.position_id,
                   CASE
                       WHEN c.position_id IS NOT NULL AND pm.status = 'PENDING'
                       THEN 'PROCESSING'
                       ELSE pm.status
                   END AS status,
                   pm.classification, pm.summary, pm.evidence_refs_json,
                   pm.model_config_json, pm.created_at, pm.completed_at,
                   pm.reviewed_at, c.started_at AS processing_started_at,
                   p.ticker, p.side, p.realized_pnl_base,
                   p.closed_at, p.close_note, t.market_sector,
                   l.id AS lesson_id, l.scope, l.sector, l.rule, l.active,
                   l.status AS lesson_status
            FROM paper_postmortems pm
            JOIN paper_positions p ON p.id = pm.position_id
            LEFT JOIN trades_log t ON t.id = p.source_trade_log_id
            LEFT JOIN lessons_learned l ON l.postmortem_id = pm.id
            LEFT JOIN paper_postmortem_claims c ON c.position_id = pm.position_id
            ORDER BY CASE
                         WHEN pm.status = 'PENDING' AND c.position_id IS NULL THEN 0
                         WHEN pm.status = 'PENDING' THEN 1
                         WHEN pm.status = 'PENDING_REVIEW' THEN 2
                         ELSE 3
                     END,
                     pm.created_at DESC, pm.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    items = [dict(row) for row in rows]
    for item in items:
        item["evidence_refs"] = _decode_refs(item.pop("evidence_refs_json"))
        item["active"] = bool(item["active"]) if item["active"] is not None else False
    return items


def load_postmortem_context(
    position_id: int,
    db_path: Path = PAPER_DB_PATH,
    *,
    require_pending: bool = True,
) -> dict[str, Any]:
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            """
            SELECT pm.id AS postmortem_id, pm.status AS postmortem_status,
                   p.id AS position_id, p.ticker, p.side, p.quote_currency,
                   p.base_currency, p.quantity, p.entry_price, p.entry_fill_price,
                   p.stop_loss, p.take_profit, p.opened_at, p.closed_at,
                   p.exit_price, p.exit_fill_price, p.entry_fx_rate, p.exit_fx_rate,
                   p.entry_fee_base, p.exit_fee_base,
                   p.realized_pnl_base, p.close_note, t.thesis, t.plan_status,
                   t.entry_price AS logged_entry_price,
                   t.stop_loss AS logged_stop_loss,
                   t.take_profit AS logged_take_profit,
                   t.allocation_pct, t.leverage, t.risk_category,
                   t.human_decision, t.human_override, t.override_reason,
                   t.market_sector, t.risk_decision, t.risk_feedback
            FROM paper_postmortems pm
            JOIN paper_positions p ON p.id = pm.position_id
            LEFT JOIN trades_log t ON t.id = p.source_trade_log_id
            WHERE pm.position_id = ?
            """,
            (position_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Aucun post-mortem n'est associé à la position {position_id}.")
        if require_pending and row["postmortem_status"] != "PENDING":
            raise ValueError(
                f"Le post-mortem de la position {position_id} n'est pas en attente."
            )
        if row["closed_at"] is None:
            raise ValueError("Le post-mortem ne peut analyser qu'une position clôturée.")
        transactions = connection.execute(
            """
            SELECT action, quantity, reference_price, fill_price, quote_currency,
                   fx_rate, fee_base, realized_pnl_base, created_at
            FROM paper_transactions
            WHERE position_id = ?
            ORDER BY id
            """,
            (position_id,),
        ).fetchall()

    record = dict(row)
    sector = (record.get("market_sector") or "").strip()
    evidence_sources: list[dict[str, Any]] = []
    available_refs: list[str] = []
    if record.get("thesis"):
        evidence_sources.append(
            {"id": "thesis", "label": "Thèse archivée", "content": record["thesis"]}
        )
        available_refs.append("thesis")
    approved_plan = {
        key: record[key]
        for key in (
            "plan_status",
            "logged_entry_price",
            "logged_stop_loss",
            "logged_take_profit",
            "allocation_pct",
            "leverage",
            "risk_category",
            "human_decision",
            "human_override",
            "override_reason",
        )
        if record.get(key) is not None
    }
    if approved_plan:
        evidence_sources.append(
            {
                "id": "approved_plan",
                "label": "Plan et décision humaine archivés",
                "content": approved_plan,
            }
        )
        available_refs.append("approved_plan")
    risk_review = {
        key: record[key]
        for key in ("risk_decision", "risk_feedback")
        if record.get(key) is not None
    }
    if risk_review:
        evidence_sources.append(
            {
                "id": "risk_review",
                "label": "Revue du Risk Manager archivée",
                "content": risk_review,
            }
        )
        available_refs.append("risk_review")
    execution = {
        key: record[key]
        for key in (
            "ticker",
            "side",
            "quote_currency",
            "base_currency",
            "quantity",
            "entry_price",
            "entry_fill_price",
            "stop_loss",
            "take_profit",
            "opened_at",
            "closed_at",
            "exit_price",
            "exit_fill_price",
            "entry_fx_rate",
            "exit_fx_rate",
            "entry_fee_base",
            "exit_fee_base",
            "realized_pnl_base",
            "close_note",
        )
    }
    execution["transactions"] = [dict(transaction) for transaction in transactions]
    execution["decomposition_pnl"] = _execution_breakdown(record)
    evidence_sources.append(
        {
            "id": "paper_execution",
            "label": "Exécution Paper enregistrée",
            "content": execution,
        }
    )
    available_refs.append("paper_execution")
    return {
        "position_id": position_id,
        "ticker": record["ticker"],
        "sector": sector,
        "evidence_sources": evidence_sources,
        "available_evidence_refs": available_refs,
    }


def is_postmortem_retryable(item: dict[str, Any]) -> bool:
    if item["status"] == "PENDING":
        return True
    if item["status"] != "PROCESSING":
        return False
    started_at = item.get("processing_started_at")
    if not started_at:
        raise ValueError("L'horodatage de traitement Post-Mortem est absent.")
    started = datetime.fromisoformat(started_at)
    if started.tzinfo is None or started.utcoffset() is None:
        raise ValueError("L'horodatage de traitement Post-Mortem doit inclure son fuseau.")
    return started <= datetime.now(timezone.utc) - POSTMORTEM_CLAIM_TIMEOUT


def claim_postmortem(
    position_id: int,
    db_path: Path = PAPER_DB_PATH,
) -> str:
    now = datetime.now(timezone.utc)
    now_text = now.isoformat()
    stale_before = (now - POSTMORTEM_CLAIM_TIMEOUT).isoformat()
    token = uuid4().hex
    with closing(_connect(db_path)) as connection:
        with connection:
            row = connection.execute(
                "SELECT status FROM paper_postmortems WHERE position_id = ?",
                (position_id,),
            ).fetchone()
            if row is None or row["status"] != "PENDING":
                raise ValueError(
                    f"Le post-mortem de la position {position_id} est déjà traité."
                )
            connection.execute(
                """
                DELETE FROM paper_postmortem_claims
                WHERE position_id = ? AND started_at <= ?
                """,
                (position_id, stale_before),
            )
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO paper_postmortem_claims
                    (position_id, token, started_at)
                VALUES (?, ?, ?)
                """,
                (position_id, token, now_text),
            )
            if cursor.rowcount != 1:
                raise ValueError(
                    f"Le post-mortem de la position {position_id} est déjà en cours."
                )
    return token


def release_postmortem_claim(
    position_id: int,
    claim_token: str,
    db_path: Path = PAPER_DB_PATH,
) -> None:
    with closing(_connect(db_path)) as connection:
        with connection:
            connection.execute(
                """
                DELETE FROM paper_postmortem_claims
                WHERE position_id = ? AND token = ?
                """,
                (position_id, claim_token),
            )


def complete_postmortem(
    position_id: int,
    assessment: PostMortemAssessment,
    available_evidence_refs: list[str],
    model_config: list[dict[str, str | float]],
    db_path: Path = PAPER_DB_PATH,
    *,
    claim_token: str | None = None,
) -> str:
    proposed_rule = assessment.proposed_rule
    if assessment.classification == "PROCESS_ERROR" and not proposed_rule:
        raise ValueError("Une erreur de processus doit proposer une règle.")
    unknown_refs = set(assessment.evidence_refs) - set(available_evidence_refs)
    if unknown_refs:
        raise ValueError(
            "Le post-mortem cite des preuves non disponibles : "
            + ", ".join(sorted(unknown_refs))
        )
    if not all(
        isinstance(record, dict)
        and all(isinstance(key, str) and isinstance(value, (str, float)) for key, value in record.items())
        for record in model_config
    ):
        raise ValueError("Les métadonnées de modèle du post-mortem sont invalides.")

    status = (
        "NO_LESSON"
        if assessment.classification == "MARKET_NOISE"
        else "PENDING_REVIEW"
    )
    now = _now()
    with closing(_connect(db_path)) as connection:
        with connection:
            row = connection.execute(
                """
                SELECT pm.id, pm.status, p.ticker, t.market_sector,
                       c.token AS claim_token
                FROM paper_postmortems pm
                JOIN paper_positions p ON p.id = pm.position_id
                LEFT JOIN trades_log t ON t.id = p.source_trade_log_id
                LEFT JOIN paper_postmortem_claims c ON c.position_id = pm.position_id
                WHERE pm.position_id = ?
                """,
                (position_id,),
            ).fetchone()
            if (
                row is None
                or row["status"] != "PENDING"
                or (claim_token is not None and row["claim_token"] != claim_token)
                or (claim_token is None and row["claim_token"] is not None)
            ):
                raise ValueError(
                    f"Le post-mortem de la position {position_id} n'est plus en attente."
                )
            cursor = connection.execute(
                """
                UPDATE paper_postmortems
                SET status = ?, classification = ?, summary = ?,
                    evidence_refs_json = ?, model_config_json = ?,
                    completed_at = ?
                WHERE id = ? AND status = 'PENDING'
                """,
                (
                    status,
                    assessment.classification,
                    assessment.summary,
                    json.dumps(assessment.evidence_refs, ensure_ascii=False),
                    json.dumps(model_config, ensure_ascii=False, sort_keys=True),
                    now,
                    row["id"],
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(
                    f"Le post-mortem de la position {position_id} a changé d'état."
                )
            if claim_token is not None:
                claim_delete = connection.execute(
                    """
                    DELETE FROM paper_postmortem_claims
                    WHERE position_id = ? AND token = ?
                    """,
                    (position_id, claim_token),
                )
                if claim_delete.rowcount != 1:
                    raise ValueError(
                        f"La réservation du post-mortem {position_id} a changé d'état."
                    )
            if status == "PENDING_REVIEW":
                if proposed_rule is None:
                    raise ValueError("Une erreur de processus doit proposer une règle.")
                connection.execute(
                    """
                    INSERT INTO lessons_learned
                        (postmortem_id, category, ticker, sector, rule,
                         evidence_refs_json, active, status, created_at)
                    VALUES (?, 'PROCESS_ERROR', ?, ?, ?, ?, 0, 'PROPOSED', ?)
                    """,
                    (
                        row["id"],
                        row["ticker"],
                        (row["market_sector"] or "").strip(),
                        proposed_rule.strip(),
                        json.dumps(assessment.evidence_refs, ensure_ascii=False),
                        now,
                    ),
                )
    return status


def approve_lesson(
    lesson_id: int,
    scope: LessonScope,
    db_path: Path = PAPER_DB_PATH,
) -> None:
    if scope not in {"TICKER", "SECTOR", "GLOBAL"}:
        raise ValueError("La portée de la leçon est invalide.")
    now = _now()
    with closing(_connect(db_path)) as connection:
        with connection:
            row = connection.execute(
                """
                SELECT l.status, l.sector, l.postmortem_id
                FROM lessons_learned l WHERE l.id = ?
                """,
                (lesson_id,),
            ).fetchone()
            if row is None or row["status"] != "PROPOSED":
                raise ValueError(f"La proposition de leçon {lesson_id} n'est plus à valider.")
            if scope == "SECTOR" and not row["sector"]:
                raise ValueError("Cette proposition n'a pas de secteur enregistré.")
            lesson_update = connection.execute(
                """
                UPDATE lessons_learned
                SET scope = ?, active = 1, status = 'ACTIVE', reviewed_at = ?
                WHERE id = ? AND status = 'PROPOSED'
                """,
                (scope, now, lesson_id),
            )
            if lesson_update.rowcount != 1:
                raise ValueError(f"La proposition de leçon {lesson_id} a changé d'état.")
            postmortem_update = connection.execute(
                """
                UPDATE paper_postmortems SET status = 'APPROVED', reviewed_at = ?
                WHERE id = ? AND status = 'PENDING_REVIEW'
                """,
                (now, row["postmortem_id"]),
            )
            if postmortem_update.rowcount != 1:
                raise ValueError("Le post-mortem associé à cette leçon a changé d'état.")


def reject_lesson(lesson_id: int, db_path: Path = PAPER_DB_PATH) -> None:
    now = _now()
    with closing(_connect(db_path)) as connection:
        with connection:
            row = connection.execute(
                "SELECT status, postmortem_id FROM lessons_learned WHERE id = ?",
                (lesson_id,),
            ).fetchone()
            if row is None or row["status"] != "PROPOSED":
                raise ValueError(f"La proposition de leçon {lesson_id} n'est plus à valider.")
            lesson_update = connection.execute(
                """
                UPDATE lessons_learned
                SET active = 0, status = 'REJECTED', reviewed_at = ?
                WHERE id = ? AND status = 'PROPOSED'
                """,
                (now, lesson_id),
            )
            if lesson_update.rowcount != 1:
                raise ValueError(f"La proposition de leçon {lesson_id} a changé d'état.")
            postmortem_update = connection.execute(
                """
                UPDATE paper_postmortems SET status = 'REJECTED', reviewed_at = ?
                WHERE id = ? AND status = 'PENDING_REVIEW'
                """,
                (now, row["postmortem_id"]),
            )
            if postmortem_update.rowcount != 1:
                raise ValueError("Le post-mortem associé à cette leçon a changé d'état.")


def get_relevant_lessons(
    ticker: str,
    sector: str = "",
    *,
    limit: int = _LESSON_LIMIT,
    db_path: Path = PAPER_DB_PATH,
) -> list[dict[str, Any]]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= _LESSON_LIMIT:
        raise ValueError(f"Le nombre de leçons doit être compris entre 0 et {_LESSON_LIMIT}.")
    if limit == 0:
        return []
    normalized_ticker = ticker.strip().upper()
    normalized_sector = sector.strip()
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            """
            SELECT id, scope, ticker, sector, rule, evidence_refs_json, created_at
            FROM lessons_learned
            WHERE active = 1 AND (
                (scope = 'TICKER' AND upper(ticker) = ?)
                OR (scope = 'SECTOR' AND ? != '' AND lower(trim(sector)) = lower(?))
                OR scope = 'GLOBAL'
            )
            ORDER BY CASE scope
                         WHEN 'TICKER' THEN 0
                         WHEN 'SECTOR' THEN 1
                         ELSE 2
                     END,
                     created_at DESC, id ASC
            LIMIT ?
            """,
            (normalized_ticker, normalized_sector, normalized_sector, limit),
        ).fetchall()
    return [
        {
            **dict(row),
            "evidence_refs": _decode_refs(row["evidence_refs_json"]),
        }
        for row in rows
    ]


def get_portfolio_lessons(
    tickers: list[str], sectors: list[str], *, db_path: Path = PAPER_DB_PATH,
) -> list[dict[str, Any]]:
    normalized_tickers = sorted({ticker.strip().upper() for ticker in tickers if ticker.strip()})
    normalized_sectors = sorted({sector.strip().lower() for sector in sectors if sector.strip()})
    clauses = ["scope = 'GLOBAL'"]
    params: list[Any] = []
    if normalized_tickers:
        clauses.append("(scope = 'TICKER' AND upper(trim(ticker)) IN ("
                       + ", ".join("?" for _ in normalized_tickers) + "))")
        params.extend(normalized_tickers)
    if normalized_sectors:
        clauses.append("(scope = 'SECTOR' AND lower(trim(sector)) IN ("
                       + ", ".join("?" for _ in normalized_sectors) + "))")
        params.extend(normalized_sectors)
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT id, scope, ticker, sector, rule, created_at FROM lessons_learned "
            "WHERE active = 1 AND status = 'ACTIVE' AND (" + " OR ".join(clauses) + ") "
            "ORDER BY CASE scope WHEN 'TICKER' THEN 0 WHEN 'SECTOR' THEN 1 ELSE 2 END, "
            "created_at DESC, id ASC LIMIT ?",
            (*params, _LESSON_LIMIT),
        ).fetchall()
    return [dict(row) for row in rows]
