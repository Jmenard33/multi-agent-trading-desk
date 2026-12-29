# IA Patrimoine

Prototype de recherche et d'aide à la décision patrimoniale : ce n'est ni un conseil financier ni un système de trading autonome. Les résultats peuvent être erronés et ne démontrent aucune rentabilité.

## Fonctionnement

Des agents spécialisés, orchestrés avec LangGraph, produisent des analyses soumises à des contrôles de risque. Le Portfolio Manager articule la session Top-Down : **mandat → qualification → arbitrage → bulletin avec validation humaine (HITL)**. Les actions Paper demandent une confirmation humaine ; aucune connexion à un courtier n'est implémentée.

Le mode Paper Trading utilise un portefeuille simulé. Les scénarios manuels constituent des portefeuilles distincts, sans modifier les positions Paper ; les imports historiques peuvent néanmoins initialiser les bases SQLite au démarrage, même en mode scénario.

OpenAI, Google, Anthropic et les services locaux compatibles OpenAI sont proposés. Les listes de modèles sont découvertes dynamiquement ou remplacées par une liste de secours ; elles ne garantissent pas la compatibilité avec les outils ou sorties structurées. Les clés saisies dans l'interface restent en session par défaut ; l'enregistrement dans `.env` est une option explicite. Les variables de l'environnement et de `.env` existant sont aussi prises en compte. Un service local doit utiliser une URL de boucle locale terminée par `/v1`.

## Démarrage sous Windows

Depuis une copie vierge du projet :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item investment_policy.example.json investment_policy.json
Copy-Item .env.example .env
streamlit run app_ui.py
```

Adaptez la charte d'exemple avant utilisation ; elle ne constitue pas une stratégie recommandée. Renseignez si nécessaire les clés dans `.env` ou dans l'interface. Ne publiez jamais `.env`, les bases locales, les scénarios, les profils ou votre charte personnalisée. Les règles `.gitignore` ne retirent pas les fichiers déjà suivis ni ceux présents dans l'historique Git : inspectez les fichiers et l'historique avant toute publication.

Les notes Obsidian sont facultatives et désactivées sans consentement dans l'interface. Pour les utiliser sous Windows, définissez dans `.env` le chemin absolu `OBSIDIAN_ALLOWED_DIR` vers le dossier autorisé ; `OBSIDIAN_NEWS_DIR`, facultatif, doit être ce dossier ou un de ses sous-dossiers. Les liens et points de réanalyse sont interdits. Les extraits autorisés peuvent être transmis au fournisseur du modèle.

Le traçage LangSmith est facultatif et peut transmettre des données sensibles à un service externe. Les variables correspondantes sont documentées dans `.env.example`.

## Limites et validation

Des parcours OpenAI et Paper ont été éprouvés ponctuellement en conditions réelles. L'essai de `google/gemini-3.8-flash` est rapporté par l'utilisateur, sans vérification indépendante ici. Les fournisseurs Anthropic et local n'ont pas été éprouvés en réel ; les catalogues multi-fournisseurs ont été testés avec mocks. La disponibilité des modèles, leur compatibilité et la qualité des décisions ne sont pas garanties.
