# IA Patrimoine

Prototype de recherche et d'aide à la décision patrimoniale : ce n'est ni un conseil financier ni un système de trading autonome. Les résultats peuvent être erronés et ne démontrent aucune rentabilité.

L'application combine des agents d'analyse, des contrôles de risque et une validation humaine pour explorer des propositions sur un portefeuille simulé.

## Cycle Top-Down

Des agents spécialisés, orchestrés avec LangGraph, produisent des analyses soumises à des contrôles de risque. Le Portfolio Manager (PM) articule la session :

```mermaid
flowchart LR
    A["Mandat PM"] --> B["Qualification"]
    B --> C["Arbitrage PM aval"]
    C --> D["Bulletin et validation humaine (HITL)"]
```

Le PM borne ou abandonne la recherche en amont ; en aval, il arbitre les propositions et peut suggérer des clôtures ou rotations. Les actions Paper demandent une confirmation humaine ; aucune connexion à un courtier n'est implémentée.

## Parcours d'usage

1. **Analyse unitaire** — Analyser un actif ou laisser le spécialiste en choisir un. Après validation par le Risk Manager, le plan peut être placé en file `PENDING`, avec expiration réglable, pour une revue globale du PM, sans ouvrir de position.
2. **Session Top-Down complète** — Lancer le cycle du mandat au bulletin, puis examiner et confirmer les propositions retenues. Une revue PM seule est aussi disponible pour les positions et propositions existantes.
3. **Scénarios manuels** — Créer ou consulter un portefeuille distinct du Paper Trading. Cet espace n'exécute ni actions Paper, ni propositions, ni Post-Mortem ; les imports historiques peuvent néanmoins initialiser les bases SQLite au démarrage, même en mode scénario.

## Repères dans l'application

| Onglet ou espace | Rôle | Modules principaux |
| --- | --- | --- |
| Front-Desk & Pilotage | Orienter les demandes et préparer des actions à confirmer | `app_ui.py`, `front_desk.py` |
| Session Top-Down & Analyse | Analyse unitaire, session complète et revue PM | `agent_trader.py`, `portfolio_manager.py` |
| Portefeuille & Performance | Consulter le portefeuille Paper et ses indicateurs | `paper_trading.py` |
| Post-Mortem & Architecture | Examiner les clôtures Paper et l'architecture | `post_mortem.py`, `lesson_manager.py` |
| Scénario manuel | Explorer un portefeuille distinct | `scenario_portfolios.py` |

## Modèles et sécurité

OpenAI, Google, Anthropic et les services locaux compatibles OpenAI sont proposés. Les listes de modèles sont découvertes dynamiquement ou remplacées par une liste de secours ; elles ne garantissent pas la compatibilité avec les outils ou sorties structurées. Un service local doit utiliser une URL de boucle locale terminée par `/v1`.

- **Clés** — Les clés saisies dans l'interface restent en session par défaut ; l'enregistrement dans `.env` est une option explicite. La priorité est : **session → variables d'environnement → `.env`**.
- **Obsidian** — Les notes sont facultatives et désactivées sans consentement dans l'interface. Pour les utiliser sous Windows, définissez dans `.env` le chemin absolu `OBSIDIAN_ALLOWED_DIR` vers le dossier autorisé ; `OBSIDIAN_NEWS_DIR`, facultatif, doit être ce dossier ou un de ses sous-dossiers. Les liens et points de réanalyse sont interdits. Les extraits autorisés peuvent être transmis au fournisseur du modèle.
- **Traçage** — LangSmith est facultatif et peut transmettre des données sensibles à un service externe. Les variables correspondantes sont documentées dans `.env.example`.
- **Fichiers locaux** — Ne publiez jamais `.env`, les bases locales, les scénarios, les profils ou votre charte personnalisée. Les règles `.gitignore` ne retirent pas les fichiers déjà suivis ni ceux présents dans l'historique Git : inspectez les fichiers et l'historique avant toute publication.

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

Adaptez la charte d'exemple avant utilisation ; elle ne constitue pas une stratégie recommandée. Renseignez si nécessaire les clés dans `.env` ou dans l'interface.

## Limites et validation

Des parcours OpenAI et Paper ont été éprouvés ponctuellement en conditions réelles. L'essai de `google/gemini-3.8-flash` est rapporté par l'utilisateur, sans vérification indépendante ici. Les fournisseurs Anthropic et local n'ont pas été éprouvés en réel ; les catalogues multi-fournisseurs ont été testés avec mocks. La disponibilité des modèles, leur compatibilité et la qualité des décisions ne sont pas garanties.
