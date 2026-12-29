import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pydantic import ValidationError

from data_contracts import DataError, NewsArticle, NewsPayload, NewsResult


def get_financial_news(query: str, max_results: int = 3) -> NewsResult:
    """
    Récupère les actualités dans un contrat succès/erreur validé.
    """
    try:
        # Encodage de la recherche pour l'URL (ex: "Apple stock" devient "Apple+stock")
        query_encoded = urllib.parse.quote(query)
        # URL du flux RSS Google News (en français)
        url = f"https://news.google.com/rss/search?q={query_encoded}&hl=fr&gl=FR&ceid=FR:fr"
        
        # On simule un navigateur classique pour être bien reçu
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        
        with urllib.request.urlopen(req) as response:
            xml_data = response.read()
            
        root = ET.fromstring(xml_data)
        news_list = []
        
        # Parcours des balises <item> du flux XML
        for item in root.findall('./channel/item')[:max_results]:
            news_list.append(
                NewsArticle(
                    titre=item.find('title').text if item.find('title') is not None else "Sans titre",
                    date=item.find('pubDate').text if item.find('pubDate') is not None else "Date inconnue",
                    source=item.find('source').text if item.find('source') is not None else "Google News",
                    lien=item.find('link').text if item.find('link') is not None else "",
                )
            )

        return NewsResult(
            status="success",
            data=NewsPayload(requete=query, actualites=news_list),
            fetched_at=datetime.now(timezone.utc),
        )

    except ValidationError as e:
        return NewsResult(
            status="error",
            error=DataError(
                code="NEWS_FETCH_FAILED",
                message=f"Les actualités reçues pour {query} sont invalides : {e}",
            ),
        )
    except Exception as e:
        return NewsResult(
            status="error",
            error=DataError(
                code="NEWS_FETCH_FAILED",
                message=f"Erreur lors de la récupération des actualités : {e}",
            ),
        )

# --- TEST DE L'OUTIL ---
if __name__ == "__main__":
    print("--- Test Actualités : Apple ---")
    print(get_financial_news("Apple action bourse", max_results=2))
    
    print("\n--- Test Actualités : Bitcoin ---")
    print(get_financial_news("Bitcoin crypto", max_results=2))