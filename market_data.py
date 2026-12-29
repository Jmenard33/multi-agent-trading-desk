import math
import yfinance as yf
from datetime import datetime, timezone
from pydantic import ValidationError

from data_contracts import DataError, MarketDataPayload, MarketDataResult


def _market_metric(info: dict, key: str) -> float | str:
    value = info.get(key)
    return "N/A" if value is None else value


def _utc_datetime(value) -> datetime:
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if value.tzinfo is None or value.utcoffset() is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _market_data_timestamp(info: dict, history_timestamp) -> datetime:
    quote_timestamp = info.get("regularMarketTime")
    if isinstance(quote_timestamp, (int, float)) and math.isfinite(quote_timestamp):
        return datetime.fromtimestamp(quote_timestamp, tz=timezone.utc)
    return _utc_datetime(history_timestamp)


def get_market_data(ticker_symbol: str) -> MarketDataResult:
    """
    Récupère les données financières essentielles dans un contrat succès/erreur validé.
    """
    try:
        asset = yf.Ticker(ticker_symbol)
        todays_data = asset.history(period='1d')
        
        if todays_data.empty:
            return MarketDataResult(
                status="error",
                error=DataError(
                    code="MARKET_DATA_UNAVAILABLE",
                    message=f"Aucune donnée trouvée pour le ticker {ticker_symbol}.",
                ),
            )
            
        info = asset.info
        
        data = MarketDataPayload(
            actif=ticker_symbol,
            nom_entreprise=info.get("shortName") or "Inconnu",
            secteur=info.get("sector") or "Inconnu",
            prix_cloture_jour=round(todays_data['Close'].iloc[0], 2),
            volume_jour=int(todays_data['Volume'].iloc[0]),
            plus_haut_52_semaines=_market_metric(info, "fiftyTwoWeekHigh"),
            plus_bas_52_semaines=_market_metric(info, "fiftyTwoWeekLow"),
            ratio_pe=_market_metric(info, "trailingPE"),
            data_timestamp=_market_data_timestamp(info, todays_data.index[-1]),
            currency=info.get("currency") or "N/A",
            exchange=info.get("exchange"),
        )
        return MarketDataResult(
            status="success",
            data=data,
            fetched_at=datetime.now(timezone.utc),
        )

    except ValidationError as e:
        return MarketDataResult(
            status="error",
            error=DataError(
                code="MARKET_DATA_INVALID",
                message=f"Les données reçues pour {ticker_symbol} sont invalides : {e}",
            ),
        )
    except Exception as e:
        return MarketDataResult(
            status="error",
            error=DataError(
                code="MARKET_DATA_FETCH_FAILED",
                message=f"Erreur lors de la récupération des données : {e}",
            ),
        )

# --- TEST DE L'OUTIL ---
if __name__ == "__main__":
    print("--- Test sur une action Tech (Apple) ---")
    print(get_market_data("AAPL"))
    
    print("\n--- Test sur une Crypto (Bitcoin en Euros) ---")
    print(get_market_data("BTC-EUR"))