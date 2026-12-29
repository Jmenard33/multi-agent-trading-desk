from datetime import date, datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


MarketMetric = Annotated[float, Field(allow_inf_nan=False)] | Literal["N/A"]
PostMortemEvidenceRef = Literal[
    "thesis",
    "approved_plan",
    "risk_review",
    "paper_execution",
]


class DataError(BaseModel):
    code: Literal[
        "MARKET_DATA_UNAVAILABLE",
        "MARKET_DATA_INVALID",
        "MARKET_DATA_FETCH_FAILED",
        "NEWS_FETCH_FAILED",
        "INVALID_DATA_CONTRACT",
    ]
    message: str


class MarketDataPayload(BaseModel):
    actif: str
    nom_entreprise: str
    secteur: str
    prix_cloture_jour: float = Field(gt=0, allow_inf_nan=False)
    volume_jour: int = Field(ge=0)
    plus_haut_52_semaines: MarketMetric
    plus_bas_52_semaines: MarketMetric
    ratio_pe: MarketMetric
    data_timestamp: datetime
    currency: str = Field(min_length=3, max_length=4)
    exchange: str | None = None

    @field_validator("currency")
    @classmethod
    def validate_currency_code(cls, value: str) -> str:
        value = value.strip()
        if not value.isalpha() or not 3 <= len(value) <= 4:
            raise ValueError("La devise doit être un code alphabétique de 3 ou 4 caractères.")
        return value

    @field_validator("data_timestamp")
    @classmethod
    def normalize_data_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("L'horodatage de marché doit inclure son fuseau horaire.")
        return value.astimezone(timezone.utc)


class MarketDataResult(BaseModel):
    status: Literal["success", "error"]
    data: MarketDataPayload | None = None
    error: DataError | None = None
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: str = Field(default="Yahoo Finance via yfinance", min_length=1)

    @model_validator(mode="after")
    def validate_result_payload(self):
        if self.status == "success" and (self.data is None or self.error is not None):
            raise ValueError("Un résultat marché réussi doit contenir data uniquement.")
        if self.status == "error" and (self.error is None or self.data is not None):
            raise ValueError("Un résultat marché en erreur doit contenir error uniquement.")
        return self

    @field_validator("fetched_at")
    @classmethod
    def normalize_fetched_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("L'horodatage de collecte doit inclure son fuseau horaire.")
        return value.astimezone(timezone.utc)


class NewsArticle(BaseModel):
    titre: str
    date: str
    source: str
    lien: str


class NewsPayload(BaseModel):
    requete: str
    actualites: list[NewsArticle]


class NewsResult(BaseModel):
    status: Literal["success", "error"]
    data: NewsPayload | None = None
    error: DataError | None = None
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: str = Field(default="Google News RSS", min_length=1)
    freshness: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_result_payload(self):
        if self.status == "success" and (self.data is None or self.error is not None):
            raise ValueError("Un résultat actualités réussi doit contenir data uniquement.")
        if self.status == "error" and (self.error is None or self.data is not None):
            raise ValueError("Un résultat actualités en erreur doit contenir error uniquement.")
        return self

    @field_validator("fetched_at")
    @classmethod
    def normalize_fetched_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("L'horodatage de collecte doit inclure son fuseau horaire.")
        return value.astimezone(timezone.utc)


class NewsSourceAudit(BaseModel):
    status: Literal["success", "error"]
    source: str = Field(min_length=1)
    query: str
    fetched_at: datetime
    articles: list[NewsArticle] = Field(default_factory=list)
    error_code: str | None = None
    freshness: dict[str, Any] | None = None

    @field_validator("fetched_at")
    @classmethod
    def normalize_fetched_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("L'horodatage de collecte des actualités doit inclure son fuseau horaire.")
        return value.astimezone(timezone.utc)


class ObsidianNote(BaseModel):
    filename: str
    title: str
    date: date
    tags: list[str]
    excerpt: str


class ObsidianResult(BaseModel):
    status: Literal["disabled", "success", "empty", "missing", "error"]
    fetched_at: datetime
    notes: list[ObsidianNote] = Field(default_factory=list)
    files_omitted: int = Field(default=0, ge=0)
    oversized_files: list[str] = Field(default_factory=list, max_length=100)
    error: str | None = None

    @field_validator("fetched_at")
    @classmethod
    def normalize_fetched_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("L'horodatage de collecte doit inclure son fuseau horaire.")
        return value.astimezone(timezone.utc)


def obsidian_sources_for_model(sources: dict | None) -> dict | None:
    if sources is None:
        return None
    return {key: value for key, value in sources.items() if key != "oversized_files"}


class TradeLogEntry(BaseModel):
    ticker: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    plan_status: Literal["structured", "unstructured_override"]
    thesis: str
    raw_thesis: str | None = None
    side: Literal["LONG", "SHORT"] | None = None
    entry_price: float | None = Field(default=None, allow_inf_nan=False)
    stop_loss: float | None = Field(default=None, allow_inf_nan=False)
    take_profit: float | None = Field(default=None, allow_inf_nan=False)
    allocation_pct: float | None = Field(default=None, allow_inf_nan=False)
    leverage: float | None = Field(default=None, allow_inf_nan=False)
    risk_category: str | None = None
    market_currency: str | None = None
    portfolio_currency: str
    estimated_loss_pct: float | None = Field(default=None, allow_inf_nan=False)
    max_trade_loss_pct: float | None = Field(default=None, allow_inf_nan=False)
    risk_decision: str
    risk_feedback: str = ""
    risk_approval_note: str | None = None
    human_decision: str
    human_override: bool
    override_reason: str | None = None
    market_source: str | None = None
    market_sector: str | None = None
    market_data_timestamp: datetime | None = None
    market_data_fetched_at: datetime | None = None
    news_sources: list[NewsSourceAudit] = Field(default_factory=list)
    obsidian_sources: dict[str, object] | None = None
    round_trip_fee_pct: float | None = Field(default=None, allow_inf_nan=False)
    slippage_per_execution_pct: float | None = Field(default=None, allow_inf_nan=False)
    stop_gap_buffer_pct: float | None = Field(default=None, allow_inf_nan=False)
    foreign_currency_buffer_pct: float | None = Field(default=None, allow_inf_nan=False)
    risk_estimate_error: str | None = None
    models_used: list[dict[str, str | float]] = Field(default_factory=list)

    @field_validator("created_at", "market_data_timestamp", "market_data_fetched_at")
    @classmethod
    def normalize_log_timestamps(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Les horodatages du journal doivent inclure leur fuseau horaire.")
        return value.astimezone(timezone.utc)


class PostMortemAssessment(BaseModel):
    classification: Literal["MARKET_NOISE", "PROCESS_ERROR"]
    summary: str = Field(min_length=1, max_length=800)
    evidence_refs: list[PostMortemEvidenceRef] = Field(default_factory=list, max_length=4)
    proposed_rule: str | None = Field(default=None, max_length=280)

    @field_validator("summary")
    @classmethod
    def normalize_summary(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Le résumé Post-Mortem ne peut pas être vide.")
        return value

    @field_validator("evidence_refs")
    @classmethod
    def validate_unique_evidence_refs(
        cls,
        value: list[PostMortemEvidenceRef],
    ) -> list[PostMortemEvidenceRef]:
        if len(value) != len(set(value)):
            raise ValueError("Les références de preuve doivent être uniques.")
        return value

    @model_validator(mode="after")
    def validate_lesson_proposal(self):
        if self.classification == "PROCESS_ERROR":
            if not self.evidence_refs or not (self.proposed_rule or "").strip():
                raise ValueError(
                    "Une erreur de processus doit citer des preuves et proposer une règle."
                )
        elif self.proposed_rule is not None:
            raise ValueError("Le bruit de marché ne doit pas produire de règle.")
        return self
