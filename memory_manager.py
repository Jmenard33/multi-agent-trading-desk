import datetime
import json
import math
import sqlite3
from contextlib import nullcontext
from pathlib import Path

from data_contracts import TradeLogEntry
from paper_trading import (
    DEFAULT_INITIAL_CAPITAL,
    PaperTradeRequest,
    init_schema as init_paper_schema,
    open_position_in_transaction,
)

chemin_db = Path(__file__).resolve().parent / "agent_memory.db"


def init_db():
    """Crée les tables historique, trades_log, trade_proposals et configure Paper Trading."""
    connexion = sqlite3.connect(chemin_db)
    try:
        with connexion:
            connexion.execute(
                """
                CREATE TABLE IF NOT EXISTS historique (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actif TEXT,
                    date TEXT,
                    rapport TEXT
                )
                """
            )
            connexion.execute(
                """
                CREATE TABLE IF NOT EXISTS trades_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    plan_status TEXT NOT NULL,
                    thesis TEXT NOT NULL,
                    raw_thesis TEXT,
                    side TEXT,
                    entry_price REAL,
                    stop_loss REAL,
                    take_profit REAL,
                    allocation_pct REAL,
                    leverage REAL,
                    risk_category TEXT,
                    market_currency TEXT,
                    portfolio_currency TEXT NOT NULL,
                    estimated_loss_pct REAL,
                    max_trade_loss_pct REAL,
                    risk_decision TEXT NOT NULL,
                    risk_feedback TEXT NOT NULL,
                    risk_approval_note TEXT,
                    human_decision TEXT NOT NULL,
                    human_override INTEGER NOT NULL,
                    override_reason TEXT,
                    market_source TEXT,
                    market_sector TEXT,
                    market_data_timestamp TEXT,
                    market_data_fetched_at TEXT,
                    news_sources_json TEXT NOT NULL DEFAULT '[]',
                    obsidian_sources_json TEXT,
                    model_config_json TEXT NOT NULL DEFAULT '[]',
                    round_trip_fee_pct REAL,
                    slippage_per_execution_pct REAL,
                    stop_gap_buffer_pct REAL,
                    foreign_currency_buffer_pct REAL,
                    risk_estimate_error TEXT
                )
                """
            )
            trades_log_columns = {
                row[1] for row in connexion.execute("PRAGMA table_info(trades_log)")
            }
            if "news_sources_json" not in trades_log_columns:
                connexion.execute(
                    "ALTER TABLE trades_log ADD COLUMN news_sources_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "model_config_json" not in trades_log_columns:
                connexion.execute(
                    "ALTER TABLE trades_log ADD COLUMN model_config_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "obsidian_sources_json" not in trades_log_columns:
                connexion.execute(
                    "ALTER TABLE trades_log ADD COLUMN obsidian_sources_json TEXT"
                )
            if "market_sector" not in trades_log_columns:
                connexion.execute(
                    "ALTER TABLE trades_log ADD COLUMN market_sector TEXT"
                )
            if "raw_thesis" not in trades_log_columns:
                connexion.execute(
                    "ALTER TABLE trades_log ADD COLUMN raw_thesis TEXT"
                )
            if "risk_approval_note" not in trades_log_columns:
                connexion.execute(
                    "ALTER TABLE trades_log ADD COLUMN risk_approval_note TEXT"
                )
            if "workflow_id" not in trades_log_columns:
                connexion.execute(
                    "ALTER TABLE trades_log ADD COLUMN workflow_id TEXT"
                )
            connexion.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_trades_log_workflow_id
                ON trades_log(workflow_id)
                WHERE workflow_id IS NOT NULL
                """
            )
            
            # --- ADDITIVE MIGRATION: trade_proposals table ---
            connexion.execute(
                """
                CREATE TABLE IF NOT EXISTS trade_proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL CHECK (side IN ('LONG', 'SHORT')),
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    take_profit REAL NOT NULL,
                    allocation_pct REAL NOT NULL,
                    risk_category TEXT NOT NULL CHECK (risk_category IN ('LOW', 'MEDIUM', 'HIGH')),
                    thesis TEXT NOT NULL,
                    risk_approval_note TEXT,
                    news_sources_json TEXT NOT NULL DEFAULT '[]',
                    obsidian_sources_json TEXT,
                    model_config_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED', 'EXPIRED')),
                    source_trades_log_id INTEGER UNIQUE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    portfolio_currency TEXT NOT NULL DEFAULT 'EUR',
                    market_sector TEXT,
                    max_trade_loss_pct REAL,
                    round_trip_fee_pct REAL,
                    slippage_per_execution_pct REAL,
                    stop_gap_buffer_pct REAL,
                    foreign_currency_buffer_pct REAL,
                    FOREIGN KEY (source_trades_log_id) REFERENCES trades_log(id)
                )
                """
            )
            connexion.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_trade_proposals_status_expires_at
                ON trade_proposals(status, expires_at)
                """
            )
            proposal_columns = {
                row[1] for row in connexion.execute("PRAGMA table_info(trade_proposals)")
            }
            if "workflow_id" not in proposal_columns:
                connexion.execute("ALTER TABLE trade_proposals ADD COLUMN workflow_id TEXT")
            if "validity_hours" not in proposal_columns:
                connexion.execute("ALTER TABLE trade_proposals ADD COLUMN validity_hours REAL")
            if "leverage" not in proposal_columns:
                connexion.execute("ALTER TABLE trade_proposals ADD COLUMN leverage REAL")
            if "proposal_context_json" not in proposal_columns:
                connexion.execute("ALTER TABLE trade_proposals ADD COLUMN proposal_context_json TEXT")
            connexion.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_trade_proposals_workflow_id
                ON trade_proposals(workflow_id) WHERE workflow_id IS NOT NULL
                """
            )

            init_paper_schema(connexion, initial_capital=DEFAULT_INITIAL_CAPITAL)
    finally:
        connexion.close()


# Initialisation au chargement du module
init_db()


def sauvegarder_rapport(ticker_symbol: str, rapport: str):
    """
    Sauvegarde le rapport généré par l'IA dans la base de données SQLite.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    connexion = sqlite3.connect(chemin_db)
    try:
        with connexion:
            connexion.execute(
                "INSERT INTO historique (actif, date, rapport) VALUES (?, ?, ?)",
                (ticker_symbol, timestamp, rapport),
            )
        print(f"\n💾 [MÉMOIRE] Rapport pour {ticker_symbol} archivé avec succès.")
    finally:
        connexion.close()


def sauvegarder_decision(
    ticker_symbol: str,
    rapport: str,
    trade_record: TradeLogEntry,
    workflow_id: str | None = None,
    paper_trade_request: PaperTradeRequest | None = None,
    *,
    connection: sqlite3.Connection | None = None,
) -> int:
    """Atomically stores the approved report and its structured trade audit row."""
    if ticker_symbol != trade_record.ticker:
        raise ValueError("Le ticker du rapport et celui du registre doivent correspondre.")
    data = trade_record.model_dump(mode="json")
    columns = (
        "ticker",
        "created_at",
        "plan_status",
        "thesis",
        "raw_thesis",
        "side",
        "entry_price",
        "stop_loss",
        "take_profit",
        "allocation_pct",
        "leverage",
        "risk_category",
        "market_currency",
        "portfolio_currency",
        "estimated_loss_pct",
        "max_trade_loss_pct",
        "risk_decision",
        "risk_feedback",
        "risk_approval_note",
        "human_decision",
        "human_override",
        "override_reason",
        "market_source",
        "market_sector",
        "market_data_timestamp",
        "market_data_fetched_at",
        "news_sources_json",
        "obsidian_sources_json",
        "model_config_json",
        "round_trip_fee_pct",
        "slippage_per_execution_pct",
        "stop_gap_buffer_pct",
        "foreign_currency_buffer_pct",
        "risk_estimate_error",
        "workflow_id",
    )
    values = tuple(
        int(data[column])
        if column == "human_override"
        else json.dumps(data["news_sources"], ensure_ascii=False)
        if column == "news_sources_json"
        else json.dumps(data["obsidian_sources"], ensure_ascii=False)
        if column == "obsidian_sources_json" and data["obsidian_sources"] is not None
        else None
        if column == "obsidian_sources_json"
        else json.dumps(
            data["models_used"],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        if column == "model_config_json"
        else workflow_id
        if column == "workflow_id"
        else data[column]
        for column in columns
    )
    placeholders = ", ".join("?" for _ in columns)
    column_names = ", ".join(columns)
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

    owns_connection = connection is None
    connexion = sqlite3.connect(chemin_db) if connection is None else connection
    if owns_connection:
        connexion.execute("PRAGMA foreign_keys = ON")
    elif not connexion.in_transaction:
        raise ValueError("La connexion fournie doit être dans une transaction active.")
    try:
        with connexion if owns_connection else nullcontext():
            existing = None
            if workflow_id is not None:
                existing = connexion.execute(
                    "SELECT id FROM trades_log WHERE workflow_id = ?",
                    (workflow_id,),
                ).fetchone()
            if existing is None:
                connexion.execute(
                    "INSERT INTO historique (actif, date, rapport) VALUES (?, ?, ?)",
                    (ticker_symbol, timestamp, rapport),
                )
                cursor = connexion.execute(
                    f"INSERT INTO trades_log ({column_names}) VALUES ({placeholders})",
                    values,
                )
                trade_log_id = int(cursor.lastrowid)
            else:
                trade_log_id = int(existing[0])

            if paper_trade_request is not None:
                open_position_in_transaction(
                    connexion,
                    source_trade_log_id=trade_log_id,
                    request=paper_trade_request,
                )
        if owns_connection:
            print(f"\n💾 [MÉMOIRE] Rapport et trade pour {ticker_symbol} archivés.")
        return trade_log_id
    finally:
        if owns_connection:
            connexion.close()


def recuperer_anciens_rapports(ticker_symbol: str, nb_resultats: int = 2) -> str:
    """
    Recherche dans la mémoire les dernières analyses concernant cet actif.
    Retourne un texte formaté pour être lu par le LLM.
    """
    connexion = sqlite3.connect(chemin_db)
    try:
        curseur = connexion.cursor()
        curseur.execute(
            "SELECT date, rapport FROM historique WHERE actif = ? ORDER BY date DESC LIMIT ?",
            (ticker_symbol, nb_resultats),
        )
        resultats = curseur.fetchall()

        if resultats:
            archives = "\n\n--- ARCHIVES PRÉCÉDENTES ---\n"
            for ligne in resultats:
                date_archive = ligne[0]
                contenu = ligne[1]
                archives += f"\n[Rapport du {date_archive}]\n{contenu}\n"
            return archives

        return "\nAucun historique trouvé pour cet actif dans la mémoire."

    except Exception as e:
        return f"\nErreur de mémoire : {str(e)}"
    finally:
        connexion.close()


def insert_proposal_to_queue(
    ticker: str,
    side: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    allocation_pct: float,
    risk_category: str,
    thesis: str,
    risk_approval_note: str | None,
    news_sources: list[dict],
    obsidian_sources: dict | None,
    models_used: list[dict],
    market_sector: str | None,
    max_trade_loss_pct: float,
    round_trip_fee_pct: float,
    slippage_per_execution_pct: float,
    stop_gap_buffer_pct: float,
    foreign_currency_buffer_pct: float,
    portfolio_currency: str = "EUR",
    proposal_valid_hours: float = 24.0,
    *,
    workflow_id: str,
    leverage: float,
    proposal_context: dict | None = None,
) -> int:
    """Insert once per workflow; repeated calls must have identical proposal data."""
    if not isinstance(workflow_id, str) or not workflow_id.strip():
        raise ValueError("Un identifiant de workflow est requis pour la proposition.")
    if (
        isinstance(allocation_pct, bool)
        or not isinstance(allocation_pct, (int, float))
        or not math.isfinite(allocation_pct)
        or not 0 < allocation_pct <= 1
    ):
        raise ValueError("L'allocation doit être une fraction comprise dans (0, 1].")
    if isinstance(leverage, bool) or not isinstance(leverage, (int, float)) or leverage != 1.0:
        raise ValueError("La proposition doit être sans levier.")
    if (
        isinstance(proposal_valid_hours, bool)
        or not isinstance(proposal_valid_hours, (int, float))
        or not math.isfinite(proposal_valid_hours)
        or proposal_valid_hours <= 0
    ):
        raise ValueError("La durée de validité doit être un nombre fini positif.")
    workflow_id = workflow_id.strip()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    created_at = now_utc.isoformat()
    expires_at = (now_utc + datetime.timedelta(hours=proposal_valid_hours)).isoformat()
    columns = (
        "ticker", "side", "entry_price", "stop_loss", "take_profit",
        "allocation_pct", "risk_category", "thesis", "risk_approval_note",
        "news_sources_json", "obsidian_sources_json", "model_config_json",
        "market_sector", "max_trade_loss_pct", "round_trip_fee_pct",
        "slippage_per_execution_pct", "stop_gap_buffer_pct",
        "foreign_currency_buffer_pct", "portfolio_currency", "validity_hours", "leverage",
        "proposal_context_json",
    )
    values = (
        ticker, side, entry_price, stop_loss, take_profit, allocation_pct,
        risk_category, thesis, risk_approval_note,
        json.dumps(news_sources, ensure_ascii=False, sort_keys=True, allow_nan=False),
        json.dumps(obsidian_sources, ensure_ascii=False, sort_keys=True, allow_nan=False)
        if obsidian_sources is not None else None,
        json.dumps(models_used, ensure_ascii=False, sort_keys=True, allow_nan=False),
        market_sector, max_trade_loss_pct, round_trip_fee_pct,
        slippage_per_execution_pct, stop_gap_buffer_pct,
        foreign_currency_buffer_pct, portfolio_currency, proposal_valid_hours, leverage,
        json.dumps(proposal_context, ensure_ascii=False, sort_keys=True, allow_nan=False)
        if proposal_context is not None else None,
    )
    connexion = sqlite3.connect(chemin_db)
    try:
        with connexion:
            column_names = ", ".join((*columns, "workflow_id", "created_at", "expires_at"))
            placeholders = ", ".join("?" for _ in range(len(values) + 3))
            connexion.execute(
                f"INSERT INTO trade_proposals ({column_names}) VALUES ({placeholders}) "
                "ON CONFLICT(workflow_id) WHERE workflow_id IS NOT NULL DO NOTHING",
                (*values, workflow_id, created_at, expires_at),
            )
            row = connexion.execute(
                f"SELECT id, {', '.join(columns)} FROM trade_proposals WHERE workflow_id = ?",
                (workflow_id,),
            ).fetchone()
            if row is None:
                raise RuntimeError("La proposition n'a pas été enregistrée.")
            if row[1:] != values:
                raise ValueError("Cet identifiant de workflow désigne déjà une autre proposition.")
            return int(row[0])
    finally:
        connexion.close()


def get_pending_proposals(exclude_expired: bool = True) -> list[dict]:
    """Fetch all pending, non-expired proposals; return as list of dicts for PM."""
    connexion = sqlite3.connect(chemin_db)
    try:
        now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
        query = "SELECT * FROM trade_proposals WHERE status = 'PENDING'"
        if exclude_expired:
            query += " AND expires_at > ?"
            params = (now_utc,)
        else:
            params = ()
        
        query += " ORDER BY created_at ASC"
        
        cursor = connexion.execute(query, params)
        columns = [description[0] for description in cursor.description]
        proposals = []
        for row in cursor.fetchall():
            proposal_dict = dict(zip(columns, row))
            # Parse JSON fields
            proposal_dict["news_sources_json"] = json.loads(proposal_dict["news_sources_json"] or "[]")
            proposal_dict["obsidian_sources_json"] = (
                json.loads(proposal_dict["obsidian_sources_json"]) 
                if proposal_dict["obsidian_sources_json"] else None
            )
            proposal_dict["model_config_json"] = json.loads(proposal_dict["model_config_json"] or "[]")
            proposals.append(proposal_dict)
        return proposals
    finally:
        connexion.close()


def update_proposal_status(proposal_id: int, new_status: str) -> None:
    """Reject or expire a pending proposal; approval cannot be performed here."""
    if new_status not in ("REJECTED", "EXPIRED"):
        raise ValueError("Seuls les statuts REJECTED et EXPIRED sont autorisés.")
    
    connexion = sqlite3.connect(chemin_db)
    connexion.execute("PRAGMA foreign_keys = ON")
    try:
        with connexion:
            cursor = connexion.execute(
                "UPDATE trade_proposals SET status = ? WHERE id = ? AND status = 'PENDING'",
                (new_status, proposal_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("Proposition introuvable ou non PENDING.")
    finally:
        connexion.close()


# --- TEST DE L'OUTIL DE MÉMOIRE ---
if __name__ == "__main__":
    print("--- Test 1 : Sauvegarde d'un faux rapport ---")
    faux_rapport = "Je recommande l'achat d'Apple car l'iPhone 18 s'annonce prometteur."
    sauvegarder_rapport("AAPL", faux_rapport)

    print("\n--- Test 2 : Récupération des souvenirs ---")
    souvenirs = recuperer_anciens_rapports("AAPL")
    print(souvenirs)