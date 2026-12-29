import json
import math
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


DEFAULT_MAX_TRADE_LOSS_PCT = 0.02
DEFAULT_MIN_STOP_DISTANCE_PCT = 0.01
DEFAULT_MAX_TARGET_DISTANCE_PCT = 0.50
DEFAULT_MIN_RISK_REWARD = 1.5
DEFAULT_ROUND_TRIP_FEE_PCT = 0.002
DEFAULT_SLIPPAGE_PER_EXECUTION_PCT = 0.0005
DEFAULT_STOP_GAP_BUFFER_PCT = 0.005
DEFAULT_FOREIGN_CURRENCY_BUFFER_PCT = 0.01
DEFAULT_FIXED_FEE_PER_EXECUTION = 0.0
DEFAULT_MINIMUM_TRADE_NOTIONAL = 0.0
DEFAULT_ECONOMIC_ASSUMPTIONS_PATH = Path(__file__).resolve().parent / "economic_assumptions.json"


class EconomicAssumptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    max_trade_loss_pct: float = Field(default=DEFAULT_MAX_TRADE_LOSS_PCT, gt=0, le=DEFAULT_MAX_TRADE_LOSS_PCT)
    min_stop_distance_pct: float = Field(default=DEFAULT_MIN_STOP_DISTANCE_PCT, ge=DEFAULT_MIN_STOP_DISTANCE_PCT, le=1)
    max_target_distance_pct: float = Field(default=DEFAULT_MAX_TARGET_DISTANCE_PCT, gt=0, le=DEFAULT_MAX_TARGET_DISTANCE_PCT)
    round_trip_fee_pct: float = Field(default=DEFAULT_ROUND_TRIP_FEE_PCT, ge=DEFAULT_ROUND_TRIP_FEE_PCT, lt=1)
    slippage_per_execution_pct: float = Field(default=DEFAULT_SLIPPAGE_PER_EXECUTION_PCT, ge=DEFAULT_SLIPPAGE_PER_EXECUTION_PCT, lt=1)
    stop_gap_buffer_pct: float = Field(default=DEFAULT_STOP_GAP_BUFFER_PCT, ge=DEFAULT_STOP_GAP_BUFFER_PCT, le=1)
    foreign_currency_buffer_pct: float = Field(default=DEFAULT_FOREIGN_CURRENCY_BUFFER_PCT, ge=DEFAULT_FOREIGN_CURRENCY_BUFFER_PCT, le=1)
    fixed_fee_per_execution: float = Field(default=DEFAULT_FIXED_FEE_PER_EXECUTION, ge=0, allow_inf_nan=False)
    minimum_trade_notional: float = Field(default=DEFAULT_MINIMUM_TRADE_NOTIONAL, ge=0, allow_inf_nan=False)


def load_economic_assumptions(
    path: Path | None = None,
) -> EconomicAssumptions:
    config_path = path if path is not None else DEFAULT_ECONOMIC_ASSUMPTIONS_PATH
    try:
        contents = config_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return EconomicAssumptions()
    except OSError as error:
        raise ValueError(f"Lecture des hypothèses économiques impossible : {config_path}") from error
    try:
        return EconomicAssumptions.model_validate_json(contents)
    except ValueError as error:
        raise ValueError("Hypothèses économiques invalides : vérifiez leurs bornes.") from error


def save_economic_assumptions(
    assumptions: EconomicAssumptions,
    path: Path | None = None,
) -> None:
    config_path = path if path is not None else DEFAULT_ECONOMIC_ASSUMPTIONS_PATH
    validated = EconomicAssumptions.model_validate(
        assumptions.model_dump() if isinstance(assumptions, EconomicAssumptions) else assumptions
    )
    write_json_atomically(config_path, validated.model_dump(mode="json"))


def write_json_atomically(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(payload, temporary, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    except OSError as error:
        raise ValueError(f"Écriture de configuration impossible : {path}") from error
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def nonnegative_amount(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} doit être un nombre fini positif ou nul.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} doit être un nombre fini positif ou nul.")
    return number


def entry_notional_and_fee(
    budget: float, round_trip_fee_pct: float, fixed_fee: float, minimum_notional: float,
) -> tuple[float, float]:
    budget = nonnegative_amount(budget, "Le budget")
    fixed_fee = nonnegative_amount(fixed_fee, "Le frais fixe")
    minimum_notional = nonnegative_amount(minimum_notional, "Le montant minimum")
    round_trip_fee_pct = nonnegative_amount(round_trip_fee_pct, "Les frais proportionnels")
    if round_trip_fee_pct >= 1 or budget <= fixed_fee:
        raise ValueError("Le budget est insuffisant après frais fixes ou les frais sont invalides.")
    notional = round((budget - fixed_fee) / (1 + round_trip_fee_pct / 2), 2)
    fee = round(notional * round_trip_fee_pct / 2 + fixed_fee, 2)
    if notional <= 0 or notional < minimum_notional:
        raise ValueError("Le montant investi est inférieur à la taille minimale configurée.")
    return notional, fee
