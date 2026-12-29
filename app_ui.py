import hashlib
import os
import time
import sqlite3
import math
import json
import re
from uuid import uuid4

import streamlit as st
from langgraph.types import Command
from pydantic import ValidationError

from data_contracts import MarketDataResult
from api_credentials import (
    API_KEY_ENV_NAMES,
    DEFAULT_ENV_PATH,
    SAVE_ENV_CHECKBOX_KEY,
    SESSION_OVERRIDES_STATE_KEY,
    CredentialStoreError,
    remove_env_values,
    set_session_overrides,
    validate_credential_values,
    write_env_values,
)
from freshness import market_session_status
from front_desk import (
    FrontDeskDecision,
    apply_confirmed_strategy_changes,
    format_paper_state,
    get_strategy_overview,
    interpret_front_desk_request,
    preview_strategy_changes,
)
from agent_trader import (
    MODEL_CONFIG,
    ModelExecutionError,
    _validated_local_base_url,
    app,
    build_initial_state,
    get_available_model_providers,
    get_model_provider_configuration_error,
    normalize_model_config,
)
from lesson_manager import (
    approve_lesson,
    is_postmortem_retryable,
    list_postmortems,
    load_postmortem_context,
    reject_lesson,
)
from memory_manager import get_pending_proposals, update_proposal_status
from model_catalog import FALLBACK_MODELS_BY_PROVIDER, discover_models, discover_openai_models
from model_presets import delete_preset, load_presets, save_preset
from paper_trading import (
    close_position, compare_benchmark, delete_post_mortem, get_series_metrics, get_snapshot, refresh_positions,
)
from portfolio_manager import (
    PortfolioMandateDecision, PortfolioManagerDecision, approve_proposal_and_open_paper,
    evaluate_rotations, get_portfolio_snapshot, proposal_fingerprint, proposal_obsidian_context,
    proposal_market_session, proposal_liquidity_metrics,
    qualify_mandate, reject_reviewed_proposal, run_pm_mandate, run_portfolio_review,
)
from post_mortem import analyze_closed_position
from scenario_portfolios import (
    ScenarioPMReview,
    ScenarioPortfolio,
    analyze_scenario,
    load_scenarios,
    parse_holdings_import,
    run_scenario_pm_review,
    save_scenario,
    validate_holdings,
)

available_model_providers = get_available_model_providers()

MODEL_ROLES = [
    ("🎯 Sélecteur d'actif", "asset_selector", "Choix initial de l'actif."),
    ("🔎 Analyste Quant", "quant_analyst", "Données chiffrées & marché."),
    ("📰 Analyste News", "news_analyst", "Sentiment de presse & actualités."),
    ("📚 Analyste Obsidian", "obsidian_analyst", "Notes de newsletters autorisées."),
    ("🆕 Analyste Dynamique", "dynamic_analyst", "Créé à la volée sur demande."),
    ("💼 Spécialiste", "investment_specialist", "Orchestre et rédige le plan."),
    ("🛡️ Risk Manager", "risk_manager", "Audit strict et validation du plan."),
    ("📋 Portfolio Manager", "portfolio_manager", "Revue globale des propositions en file."),
    ("🧭 Front-Desk", "front_desk", "Interprète les demandes et prépare des actions à confirmer."),
    ("🧠 Post-Mortem", "post_mortem", "Analyse les clôtures Paper."),
]


def selected_model_config() -> dict[str, dict[str, object]]:
    selected = {}
    for _, role, _ in MODEL_ROLES:
        defaults = MODEL_CONFIG[role]
        selected[role] = {
            "provider": st.session_state.get(
                f"model_provider_{role}",
                defaults["provider"],
            ),
            "model": st.session_state.get(
                f"model_id_{role}",
                defaults["model"],
            ),
            "temperature": st.session_state.get(f"model_temperature_{role}", defaults["temperature"]),
        }
    return selected


def _render_api_credentials_panel() -> None:
    input_names = (*API_KEY_ENV_NAMES, "LOCAL_LLM_BASE_URL")
    input_labels = {
        "OPENAI_API_KEY": "Clé OpenAI",
        "ANTHROPIC_API_KEY": "Clé Anthropic",
        "GOOGLE_API_KEY": "Clé Google",
        "LOCAL_LLM_BASE_URL": "Endpoint local (URL /v1)",
    }
    if st.session_state.pop("_model_api_clear_inputs", False):
        for name in input_names:
            st.session_state[f"model_api_input_{name}"] = ""

    with st.sidebar.expander("Clés API & endpoint local", expanded=False):
        st.caption(
            "Les clés restent en mémoire de session, sauf sauvegarde locale explicitement activée."
        )
        notice = st.session_state.pop("_model_api_notice", None)
        if notice:
            st.success(notice)

        save_to_env = st.checkbox(
            "Sauvegarder localement dans .env (texte clair sur disque, non suivi par Git)",
            key=SAVE_ENV_CHECKBOX_KEY,
        )
        if save_to_env:
            st.warning(
                "Les valeurs seront écrites en texte clair dans .env. "
                "Ne sauvegardez pas sur un appareil partagé."
            )

        raw_values = {}
        with st.form("model_api_credentials_form"):
            for name in input_names:
                raw_values[name] = st.text_input(
                    input_labels[name],
                    key=f"model_api_input_{name}",
                    type="password" if name in API_KEY_ENV_NAMES else "default",
                )
            apply_clicked = st.form_submit_button("Appliquer", key="model_api_apply")

        if apply_clicked:
            try:
                validated = validate_credential_values(
                    raw_values,
                    local_url_validator=_validated_local_base_url,
                )
                if save_to_env and validated:
                    write_env_values(
                        validated,
                        path=DEFAULT_ENV_PATH,
                        local_url_validator=_validated_local_base_url,
                    )
                    for name, value in validated.items():
                        if not os.environ.get(name, "").strip():
                            os.environ[name] = value
            except CredentialStoreError as error:
                st.error(str(error))
            else:
                active = dict(st.session_state.get(SESSION_OVERRIDES_STATE_KEY, {}))
                active.update(validated)
                st.session_state[SESSION_OVERRIDES_STATE_KEY] = active
                set_session_overrides(
                    active,
                    local_url_validator=_validated_local_base_url,
                )
                if save_to_env and validated:
                    st.session_state["_model_api_notice"] = (
                        "Configuration appliquée en session et sauvegardée localement. "
                        "La session reste prioritaire."
                    )
                elif save_to_env:
                    st.session_state["_model_api_notice"] = (
                        "Aucune nouvelle valeur à sauvegarder ; la session reste inchangée."
                    )
                else:
                    st.session_state["_model_api_notice"] = (
                        "Configuration appliquée en mémoire de session uniquement."
                    )
                st.session_state["_model_api_clear_inputs"] = True
                st.rerun()

        if save_to_env and st.button("Retirer du .env", key="model_api_remove_env"):
            try:
                removed = remove_env_values(path=DEFAULT_ENV_PATH)
            except CredentialStoreError as error:
                st.error(str(error))
            else:
                st.session_state["_model_api_notice"] = (
                    "Valeurs retirées du fichier .env. Les variables déjà chargées "
                    "dans ce processus peuvent rester actives jusqu'au redémarrage."
                    if removed
                    else "Aucune valeur gérée n'était présente dans .env."
                )
                st.rerun()

        if st.button("Effacer la session", key="model_api_clear_session"):
            st.session_state.pop(SESSION_OVERRIDES_STATE_KEY, None)
            set_session_overrides(
                {},
                local_url_validator=_validated_local_base_url,
            )
            st.session_state["_model_api_notice"] = (
                "Les surcharges de cette session ont été effacées. "
                "Le fichier .env n'a pas été modifié."
            )
            st.session_state["_model_api_clear_inputs"] = True
            st.rerun()

        env_names_by_value = {
            "OPENAI_API_KEY": ("OPENAI_API_KEY",),
            "ANTHROPIC_API_KEY": ("ANTHROPIC_API_KEY",),
            "GOOGLE_API_KEY": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
            "LOCAL_LLM_BASE_URL": ("LOCAL_LLM_BASE_URL",),
        }
        active = st.session_state.get(SESSION_OVERRIDES_STATE_KEY, {})
        for name in input_names:
            if active.get(name):
                status = "configurée (session)"
            elif any(os.environ.get(env_name, "").strip() for env_name in env_names_by_value[name]):
                status = "configurée (env)"
            else:
                status = "absente"
            st.caption(f"{input_labels[name]} : {status}")


def stream_workflow(input_value, config):
    try:
        yield from app.stream(input_value, config=config)
    except ModelExecutionError as error:
        st.error(str(error))
        st.stop()


def _scenario_holding_rows(portfolio: ScenarioPortfolio | None) -> list[dict]:
    if portfolio is None or not portfolio.holdings:
        return [{
            "ticker": "",
            "quantity": "",
            "average_cost": "",
            "sector": "",
            "risk_pocket": "",
        }]
    return [
        {
            "ticker": holding.ticker,
            "quantity": str(holding.quantity) if holding.quantity is not None else "",
            "average_cost": str(holding.average_cost)
            if holding.average_cost is not None else "",
            "sector": holding.sector or "",
            "risk_pocket": holding.risk_pocket or "",
        }
        for holding in portfolio.holdings
    ]


def _scenario_pm_consent_key(
    portfolio: ScenarioPortfolio,
    provider: str,
    model: str,
) -> str:
    payload = json.dumps(
        {
            "scenario": portfolio.model_dump(mode="json"),
            "provider": provider,
            "model": model,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"scenario_pm_consent_{digest}"


def _langsmith_tracing_enabled() -> bool:
    return any(
        os.environ.get(name, "").strip().casefold() in {"1", "true", "yes", "on"}
        for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2")
    )


def render_manual_scenario_workspace() -> None:
    st.title("Portefeuilles scénarios manuels")
    st.info(
        "Mode strictement séparé : aucune valorisation de marché et aucune action Paper, "
        "proposition ou Post-Mortem n'est exécutée depuis cet espace.",
        title="Scénario en lecture seule",
    )
    try:
        collection = load_scenarios()
    except ValueError as error:
        st.error(str(error))
        return

    scenarios = {item.scenario_id: item for item in collection.portfolios}
    new_scenario = "__new_scenario__"
    options = [new_scenario, *scenarios]
    saved_id = st.session_state.pop("_scenario_select_after_save", None)
    if saved_id in scenarios:
        st.session_state["scenario_selected_id"] = saved_id
    if st.session_state.get("scenario_selected_id") not in options:
        st.session_state["scenario_selected_id"] = new_scenario
    selected_id = st.selectbox(
        "Portefeuille scénario",
        options=options,
        format_func=lambda value: (
            "Créer un scénario" if value == new_scenario else scenarios[value].name
        ),
        key="scenario_selected_id",
    )
    selected = scenarios.get(selected_id)
    if st.session_state.get("_scenario_form_loaded_id") != selected_id:
        st.session_state.pop("_scenario_import_rows", None)
        st.session_state.pop("_scenario_import_for", None)
        st.session_state["scenario_name_input"] = selected.name if selected else ""
        st.session_state["scenario_currency_input"] = selected.base_currency if selected else "EUR"
        st.session_state["scenario_cash_input"] = str(selected.initial_cash) if selected else "0"
        st.session_state["_scenario_form_loaded_id"] = selected_id
        st.session_state["_scenario_editor_generation"] = (
            st.session_state.get("_scenario_editor_generation", 0) + 1
        )

    if st.session_state.get("scenario_notice"):
        st.success(st.session_state.pop("scenario_notice"))

    uploaded_file = st.file_uploader(
        "Importer des lignes CSV ou JSON (1 Mio maximum)",
        type=["csv", "json"],
        max_upload_size=1,
        key="scenario_holdings_upload",
        help="Champs autorisés : ticker, quantity, average_cost (ou avg_cost/PRU en CSV), sector et risk_pocket.",
    )
    if uploaded_file is not None:
        try:
            preview = parse_holdings_import(uploaded_file.name, uploaded_file.getvalue())
        except ValueError as error:
            st.error(str(error))
        else:
            st.dataframe(
                [item.model_dump(mode="json") for item in preview],
                hide_index=True,
                alt="Aperçu des lignes de scénario importées.",
            )
            if st.button("Charger ces lignes dans le formulaire", key="scenario_apply_import"):
                imported_rows = _scenario_holding_rows(
                    ScenarioPortfolio(
                        name="Import temporaire",
                        base_currency="EUR",
                        initial_cash=0,
                        holdings=preview,
                    )
                )
                st.session_state["_scenario_editor_generation"] += 1
                st.session_state["_scenario_import_rows"] = imported_rows
                st.session_state["_scenario_import_for"] = selected_id

    imported_rows = st.session_state.get("_scenario_import_rows")
    if st.session_state.get("_scenario_import_for") != selected_id:
        imported_rows = None
    editor_data = imported_rows if imported_rows is not None else _scenario_holding_rows(selected)
    editor_key = (
        f"scenario_holdings_editor_{selected_id}_"
        f"{st.session_state.get('_scenario_editor_generation', 0)}"
    )
    with st.form("scenario_portfolio_form"):
        st.text_input("Nom du scénario", max_chars=64, key="scenario_name_input")
        st.text_input("Devise de base", max_chars=4, key="scenario_currency_input")
        st.text_input(
            "Cash initial en devise de base",
            max_chars=32,
            key="scenario_cash_input",
            help="Valeur décimale, sans séparateur de milliers.",
        )
        edited_rows = st.data_editor(
            editor_data,
            key=editor_key,
            num_rows="dynamic",
            column_config={
                "ticker": st.column_config.TextColumn("Ticker"),
                "quantity": st.column_config.TextColumn("Quantité (décimale positive)"),
                "average_cost": st.column_config.TextColumn(
                    "PRU en devise de base (décimal positif)",
                ),
                "sector": st.column_config.TextColumn("Secteur manuel"),
                "risk_pocket": st.column_config.TextColumn("Poche LOW/MEDIUM/HIGH"),
            },
            hide_index=True,
            alt="Lignes modifiables du portefeuille scénario.",
        )
        submitted = st.form_submit_button(
            "Enregistrer le scénario",
            type="primary",
            key="scenario_save",
        )
    if submitted:
        try:
            holdings = validate_holdings(edited_rows)
            portfolio = ScenarioPortfolio(
                scenario_id=selected.scenario_id if selected else uuid4().hex,
                name=st.session_state["scenario_name_input"],
                base_currency=st.session_state["scenario_currency_input"],
                initial_cash=st.session_state["scenario_cash_input"],
                holdings=holdings,
            )
            saved = save_scenario(portfolio)
        except (ValueError, ValidationError):
            st.error(
                "Scénario invalide : vérifiez le nom, la devise, le cash initial "
                "et les lignes saisies."
            )
        else:
            st.session_state.pop("_scenario_import_rows", None)
            st.session_state.pop("_scenario_import_for", None)
            st.session_state.pop("scenario_pm_review_result", None)
            st.session_state["_scenario_select_after_save"] = saved.scenario_id
            st.session_state["scenario_notice"] = "Scénario enregistré localement."
            st.rerun()

    if selected is None:
        st.info("Enregistrez un scénario pour afficher son analyse.")
        return

    st.caption("L'analyse porte sur la dernière version enregistrée du scénario.")
    analysis = analyze_scenario(selected)
    st.subheader("Analyse déterministe du scénario")
    cash = selected.initial_cash
    known_basis = analysis["known_cost_basis"]
    equity_at_cost = analysis["equity_at_cost"]
    with st.container(horizontal=True):
        st.metric("Cash initial", f"{cash:.2f} {selected.base_currency}", border=True)
        st.metric("Base connue au PRU", f"{known_basis:.2f} {selected.base_currency}", border=True)
        st.metric(
            "Valeur indicative au PRU",
            f"{equity_at_cost:.2f} {selected.base_currency}",
            border=True,
        )
    if not analysis["basis_complete"]:
        st.warning(
            "La valeur indicative exclut les lignes sans quantité et PRU connus.",
            title="Base de calcul incomplète",
        )
    duplicates = analysis["duplicate_tickers"]
    if duplicates:
        st.warning("Tickers présents plusieurs fois : " + ", ".join(duplicates))
    for label, key_name in (
        ("Exposition connue par poche", "pocket_exposure"),
        ("Exposition connue par secteur", "sector_exposure"),
    ):
        st.markdown(f"**{label}**")
        rows = analysis[key_name]
        if key_name == "pocket_exposure":
            rows = [
                {
                    "Poche": item["risk_pocket"],
                    "Base au PRU": f"{item['known_basis']:.2f} {selected.base_currency}",
                    "Part du PRU connu": (
                        "n/d" if item["share_of_known_basis"] is None
                        else f"{item['share_of_known_basis'] * 100:.2f} %"
                    ),
                }
                for item in rows
            ]
        else:
            rows = [
                {
                    "Secteur (manuel)": item["sector"],
                    "Base au PRU": f"{item['known_basis']:.2f} {selected.base_currency}",
                    "Part du PRU connu": (
                        "n/d" if item["share_of_known_basis"] is None
                        else f"{item['share_of_known_basis'] * 100:.2f} %"
                    ),
                }
                for item in rows
            ]
        if rows:
            st.dataframe(rows, hide_index=True, alt=label)
        else:
            st.caption("Aucune exposition catégorisée avec les données fournies.")
    if analysis["missing_sector_tickers"] or analysis["missing_pocket_tickers"]:
        st.caption(
            "Étiquettes manquantes — secteurs : "
            + (", ".join(analysis["missing_sector_tickers"]) or "aucun")
            + " · poches : "
            + (", ".join(analysis["missing_pocket_tickers"]) or "aucune")
        )
    for assumption in analysis["assumptions"]:
        st.caption(assumption)

    st.subheader("Revue PM en lecture seule")
    if not available_model_providers:
        st.info("Aucune intégration LLM disponible ; l'analyse déterministe reste affichée.")
        return
    defaults = MODEL_CONFIG["portfolio_manager"]
    if "scenario_pm_provider" not in st.session_state:
        st.session_state["scenario_pm_provider"] = (
            defaults["provider"]
            if defaults["provider"] in available_model_providers
            else available_model_providers[0]
        )
    st.session_state.setdefault("scenario_pm_model", defaults["model"])
    st.session_state.setdefault(
        "scenario_pm_temperature",
        float(defaults["temperature"]),
    )
    st.selectbox(
        "Fournisseur de la revue",
        options=available_model_providers,
        key="scenario_pm_provider",
    )
    st.text_input(
        "Modèle PM",
        max_chars=128,
        key="scenario_pm_model",
    )
    st.number_input(
        "Température PM",
        min_value=0.0,
        max_value=2.0,
        step=0.1,
        key="scenario_pm_temperature",
    )
    provider = st.session_state["scenario_pm_provider"]
    configuration_error = get_model_provider_configuration_error(provider)
    if configuration_error:
        st.warning(configuration_error)
    if not st.session_state["scenario_pm_model"].strip():
        configuration_error = "L'identifiant du modèle PM ne peut pas être vide."
        st.warning(configuration_error)
    consent_key = _scenario_pm_consent_key(
        selected,
        st.session_state["scenario_pm_provider"],
        st.session_state["scenario_pm_model"],
    )
    reset_consent_key = st.session_state.pop("_scenario_pm_reset_consent_key", None)
    if reset_consent_key:
        st.session_state.pop(reset_consent_key, None)
    active_consent_key = st.session_state.get("_scenario_pm_active_consent_key")
    if active_consent_key != consent_key:
        if active_consent_key:
            st.session_state.pop(active_consent_key, None)
        st.session_state["_scenario_pm_active_consent_key"] = consent_key
    if _langsmith_tracing_enabled():
        st.warning(
            "Le traçage LangSmith est actif : les données envoyées pour la revue, "
            "ainsi que les entrées/sorties du modèle, peuvent être enregistrées dans les traces."
        )
    consent = st.checkbox(
        "J'autorise l'envoi de ce scénario au fournisseur LLM sélectionné.",
        key=consent_key,
    )
    if st.button(
        "Demander une revue PM",
        key=f"scenario_pm_review_{selected.scenario_id}",
        disabled=not consent or bool(configuration_error),
    ):
        config = {
            "configurable": {
                "model_config": {
                    "portfolio_manager": {
                        "provider": provider,
                        "model": st.session_state["scenario_pm_model"],
                        "temperature": st.session_state["scenario_pm_temperature"],
                    }
                }
            }
        }
        try:
            with st.spinner("Revue PM du scénario en cours..."):
                review = run_scenario_pm_review(selected, config)
        except ModelExecutionError as error:
            st.session_state["scenario_pm_review_error"] = {
                "consent_key": consent_key,
                "message": f"Revue du scénario impossible : {error}",
            }
        except (ValueError, RuntimeError):
            st.session_state["scenario_pm_review_error"] = {
                "consent_key": consent_key,
                "message": (
                    "Revue du scénario impossible : vérifiez la configuration du fournisseur "
                    "et le format du modèle."
                ),
            }
        else:
            st.session_state.pop("scenario_pm_review_error", None)
            st.session_state["scenario_pm_review_result"] = {
                "scenario_id": selected.scenario_id,
                "review": review.model_dump(mode="json"),
            }
        st.session_state["_scenario_pm_reset_consent_key"] = consent_key
        st.rerun()
    saved_error = st.session_state.get("scenario_pm_review_error")
    if saved_error and saved_error.get("consent_key") == consent_key:
        st.error(saved_error["message"])
    saved_review = st.session_state.get("scenario_pm_review_result")
    if saved_review and saved_review.get("scenario_id") == selected.scenario_id:
        review = ScenarioPMReview.model_validate(saved_review["review"])
        st.markdown("**Synthèse PM**")
        st.text(review.summary)
        for finding in review.findings:
            st.markdown(f"**{finding.category}**")
            st.text(finding.observation)


st.set_page_config(
    page_title="Orchestration Multi-Agents Trading",
    page_icon="📊",
    layout="wide",
)

st.html("""
    <style>
        .st-key-desk-header { border-left: 3px solid #3974c6; padding-left: 1rem; }
        .st-key-refresh_openai_models button, .st-key-bulletin_accept button { font-weight: 600; }
    </style>
""")

# ==============================================================================
# INITIALISATION DE LA SESSION
# ==============================================================================
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "workflow_running" not in st.session_state:
    st.session_state.workflow_running = False
if "obsidian_consent_generation" not in st.session_state:
    st.session_state.obsidian_consent_generation = 0
if "pm_consent_generation" not in st.session_state:
    st.session_state.pm_consent_generation = 0
if "topdown_consent_generation" not in st.session_state:
    st.session_state.topdown_consent_generation = 0
st.session_state.setdefault("frontdesk_messages", [])
st.session_state.setdefault("frontdesk_pending_action", None)
st.session_state.setdefault("frontdesk_consent_generation", 0)

_render_api_credentials_panel()
set_session_overrides(
    st.session_state.get(SESSION_OVERRIDES_STATE_KEY, {}),
    local_url_validator=_validated_local_base_url,
)

# Scenario mode exits before rendering any Paper, proposal, or Post-Mortem actions.
portfolio_context = st.sidebar.segmented_control(
    "Contexte du portefeuille",
    options=("Paper réel", "Scénario manuel"),
    default="Paper réel",
    key="portfolio_context",
    required=True,
    width="stretch",
)
if portfolio_context == "Scénario manuel":
    render_manual_scenario_workspace()
    st.stop()

# ==============================================================================
# EN-TÊTE & CONFIGURATION
# ==============================================================================
with st.container(key="desk-header"):
    st.title("📊 Desk d'investissement multi-agents")
    st.caption("Aide à l'analyse et à la décision · Supervision des risques · Validation humaine")

st.header("Portefeuille Paper Trading")
paper_snapshot = get_snapshot()
st.caption(
    f"Capital initial : {paper_snapshot['initial_capital']:.2f} "
    f"{paper_snapshot['base_currency']} · Valorisation manuelle, sans surveillance continue."
)
with st.container(horizontal=True):
    st.metric(
        "Valeur nette",
        f"{paper_snapshot['equity']:.2f} {paper_snapshot['base_currency']}",
        border=True,
    )
    st.metric(
        "Cash disponible",
        f"{paper_snapshot['cash_available']:.2f} {paper_snapshot['base_currency']}",
        border=True,
    )
    st.metric(
        "PnL réalisé",
        f"{paper_snapshot['realized_pnl']:+.2f} {paper_snapshot['base_currency']}",
        border=True,
    )
    st.metric(
        "PnL latent net estimé",
        f"{paper_snapshot['unrealized_pnl']:+.2f} {paper_snapshot['base_currency']}",
        border=True,
    )
    st.metric(
        "Drawdown maximal",
        f"{paper_snapshot['max_drawdown_pct'] * 100:.2f}%",
        border=True,
    )

if st.button("Actualiser les valorisations marché et FX"):
    try:
        with st.spinner("Récupération des cours et taux FX..."):
            refresh_positions()
        st.session_state.pop("pm_review", None)
        st.rerun()
    except (RuntimeError, ValueError) as error:
        st.error(f"Valorisation impossible : {error}")


tab_front, tab_session, tab_portfolio, tab_architecture = st.tabs([
    "💬 Front-Desk & Pilotage", "📋 Session Top-Down & Analyse",
    "💼 Portefeuille & Performance", "🔬 Post-Mortem & Architecture",
])

with tab_portfolio:
    st.subheader("Métriques avancées de la série Paper")
    try:
        series = get_series_metrics()
    except (sqlite3.Error, ValueError, TypeError, KeyError) as error:
        st.error(f"Métriques de série indisponibles : {error}")
    else:
        currency = paper_snapshot["base_currency"]

        def series_amount(value):
            return "Non défini" if value is None else f"{value:+.2f} {currency}"

        profit_factor = series["profit_factor"]
        factor_text = (
            "Non défini" if profit_factor is None else
            "Infini (aucune perte)" if math.isinf(profit_factor) else f"{profit_factor:.2f}"
        )
        win_rate = series["win_rate_pct"]
        st.dataframe(
            [
                {"Métrique": "Trades clôturés", "Valeur": str(series["closed_count"]), "Périmètre / précision": "Toutes les clôtures Paper"},
                {"Métrique": "Gagnants / perdants / nuls", "Valeur": f"{series['wins']} / {series['losses']} / {series['breakeven']}", "Périmètre / précision": "Selon le PnL net réalisé"},
                {"Métrique": "Win rate", "Valeur": "Non défini" if win_rate is None else f"{win_rate:.2f} %", "Périmètre / précision": "Gagnants / clôturés, nuls inclus"},
                {"Métrique": "Profit factor", "Valeur": factor_text, "Périmètre / précision": "Gains nets / pertes nettes absolues"},
                {"Métrique": "Gain moyen", "Valeur": series_amount(series["average_gain"]), "Périmètre / précision": "Trades gagnants uniquement"},
                {"Métrique": "Perte moyenne", "Valeur": series_amount(series["average_loss"]), "Périmètre / précision": "Trades perdants uniquement"},
                {"Métrique": "Espérance par trade", "Valeur": series_amount(series["expectancy"]), "Périmètre / précision": "PnL net / clôturés, nuls inclus"},
                {"Métrique": "PnL réalisé cumulé", "Valeur": series_amount(series["realized_pnl"]), "Périmètre / précision": "Hors positions ouvertes"},
                {"Métrique": "Drawdown maximal réalisé", "Valeur": f"{series['max_drawdown']:.2f} {currency} / {series['max_drawdown_pct']:.2f} %", "Périmètre / précision": "Capital initial + PnL à chaque clôture ; hors latent"},
            ],
            hide_index=True,
            alt="Métriques de la série Paper clôturée",
        )
        st.caption("Simulation Paper : coûts simulés inclus dans le PnL net ; pas une preuve de performance.")
        st.subheader("Comparaison benchmark")
        benchmark_ticker = st.text_input("Ticker benchmark", value="SPY", max_chars=32, key="paper_benchmark_ticker")
        start, end = series["first_opened_at"], series["last_closed_at"]
        signature = (
            benchmark_ticker.strip().upper(), start, end, series["realized_pnl"],
            series["closed_count"], paper_snapshot["initial_capital"],
        )
        if st.button("Comparer au benchmark", key="paper_compare_benchmark", disabled=start is None):
            with st.spinner("Récupération du benchmark..."):
                comparison = compare_benchmark(
                    benchmark_ticker, start.date(), end.date(),
                    series["realized_pnl"] / paper_snapshot["initial_capital"] * 100,
                )
            st.session_state["paper_benchmark_result"] = (signature, comparison)
        saved_comparison = st.session_state.get("paper_benchmark_result")
        if saved_comparison and saved_comparison[0] == signature:
            comparison = saved_comparison[1]
            if comparison.status == "success":
                st.write(
                    f"Benchmark {comparison.ticker} : disponible · "
                    f"Paper réalisé {comparison.paper_return_pct:+.2f} % · "
                    f"benchmark {comparison.benchmark_return_pct:+.2f} %."
                )
                st.caption(
                    f"Période Paper (UTC) : {start.date()} au {end.date()} ; "
                    f"séances benchmark : {comparison.first_date} au {comparison.last_date}. "
                    "Cours ajustés en devise de cotation, sans conversion FX ; "
                    "Paper = PnL réalisé / capital initial, positions ouvertes exclues. "
                    "Dates, exposition, frais et devises peuvent différer : comparaison indicative."
                )
            else:
                st.warning(f"Benchmark {comparison.ticker or '(vide)'} : indisponible. {comparison.message}")
        else:
            st.info(
                f"Benchmark {benchmark_ticker.strip().upper() or '(vide)'} : indisponible "
                "(aucune comparaison demandée ou série modifiée)."
            )

    if paper_snapshot["positions"]:
        for position in paper_snapshot["positions"]:
            if position["threshold_status"] in ("SL_HIT", "TP_HIT"):
                st.warning(
                    f"{position['ticker']} #{position['id']} : {position['threshold_status']} "
                    "au dernier cours rafraîchi. Aucune clôture automatique."
                )
            elif position["threshold_status"] == "UNAVAILABLE":
                st.caption(f"{position['ticker']} #{position['id']} : franchissement SL/TP indisponible avant rafraîissement valide.")
            with st.expander(
                f"#{position['id']} · {position['side']} {position['ticker']} · "
                f"{position['risk_category']} · "
                f"PnL latent {position['unrealized_pnl_base']:+.2f} "
                f"{position['base_currency']}"
            ):
                st.write(
                    f"Quantité : {position['quantity']:.8f} · "
                    f"Entrée simulée : {position['entry_fill_price']:.4f} "
                    f"{position['quote_currency']} · "
                    f"Dernier cours : {position['current_price']:.4f} "
                    f"{position['quote_currency']} · "
                    f"FX : {position['current_fx_rate']:.6f} "
                    f"{position['base_currency']}/{position['quote_currency']}"
                )
                st.caption(
                    f"Stop : {position['stop_loss']:.4f} · "
                    f"Objectif : {position['take_profit']:.4f} · "
                    f"Marché : {position['current_market_source']} · "
                    f"observation UTC {position['current_market_timestamp']} · "
                    f"FX : {position['current_fx_source']} · "
                    f"observation UTC {position['current_fx_timestamp']} · "
                    f"Allocation à l'ouverture : {position['allocation_base']:.2f} "
                    f"{position['base_currency']}"
                )
                close_note = st.text_area(
                    "Contexte de clôture (facultatif)",
                    max_chars=1000,
                    key=f"paper_close_note_{position['id']}",
                )
                if st.button(
                    "Clôturer au prochain cours disponible",
                    key=f"close_paper_{position['id']}",
                ):
                    try:
                        with st.spinner("Récupération du cours de clôture..."):
                            closed = close_position(
                                position["id"],
                                close_note=close_note,
                            )
                        st.success(
                            f"Position clôturée. PnL réalisé : "
                            f"{closed['closed_realized_pnl']:+.2f} "
                            f"{paper_snapshot['base_currency']}."
                        )
                        st.session_state.pop(
                            f"paper_close_note_{position['id']}",
                            None,
                        )
                        st.rerun()
                    except (RuntimeError, ValueError) as error:
                        st.error(f"Clôture impossible : {error}")
    else:
        st.info("Aucune position Paper Trading ouverte.")


with tab_architecture:
    st.subheader("Post-Mortem des clôtures Paper")
    st.caption(
        "Examinez les clôtures simulées, puis décidez si une règle proposée doit être activée. "
        "Les analyses ne sont jamais lancées automatiquement."
    )
    postmortem_items = list_postmortems()
    st.caption(
        f"Éléments affichés : {len(postmortem_items)} clôtures · "
        f"Bruit de marché (MARKET_NOISE) : {sum(item.get('classification') == 'MARKET_NOISE' for item in postmortem_items)} · "
        f"Erreurs de processus (PROCESS_ERROR) : {sum(item.get('classification') == 'PROCESS_ERROR' for item in postmortem_items)} · "
        f"Leçons actives : {sum(bool(item.get('active')) for item in postmortem_items)} "
        "(20 clôtures affichées au maximum)."
    )
    if not postmortem_items:
        st.info("Aucune clôture Paper à analyser.")
    for item in postmortem_items:
        ticker = item["ticker"]
        realized_pnl = item["realized_pnl_base"]
        pnl_label = (
            f"{realized_pnl:+.2f}"
            if isinstance(realized_pnl, (int, float))
            else "n/d"
        )
        title = (
            f"{ticker} · position #{item['position_id']} · {item['side']} · "
            f"statut {item['status']} · PnL {pnl_label}"
        )
        with st.expander(title):
            st.caption(
                f"Clôturée le {item['closed_at']} · Secteur : "
                f"{item['market_sector'] or 'non renseigné'}"
            )
            confirm_delete = st.checkbox(
                "Confirmer la suppression de ce Post-Mortem et de sa leçon inactive",
                key=f"confirm_delete_postmortem_{item['postmortem_id']}",
            )
            if st.button(
                "Supprimer", key=f"delete_postmortem_{item['postmortem_id']}",
                disabled=not confirm_delete,
            ):
                try:
                    delete_post_mortem(item["postmortem_id"])
                except (ValueError, sqlite3.Error) as error:
                    st.error(f"Suppression impossible : {error}")
                else:
                    st.rerun()
            if item["summary"]:
                st.text(item["summary"])
            if is_postmortem_retryable(item):
                st.info(
                    "Analyse en attente. Aucun appel LLM n'est effectué automatiquement."
                    if item["status"] == "PENDING"
                    else "L'analyse précédente est bloquée depuis plus de 10 minutes; "
                    "vous pouvez la relancer."
                )
                if st.button(
                    "Analyser cette clôture",
                    key=f"analyze_postmortem_{item['postmortem_id']}",
                    disabled=not available_model_providers,
                ):
                    try:
                        model_config = normalize_model_config(selected_model_config())
                    except ValueError as error:
                        st.error(f"Configuration du modèle invalide : {error}")
                    else:
                        try:
                            with st.spinner("Analyse Post-Mortem en cours..."):
                                analyze_closed_position(
                                    item["position_id"],
                                    config={"configurable": {"model_config": model_config}},
                                )
                        except ModelExecutionError as error:
                            st.error(str(error))
                        else:
                            st.rerun()
            elif item["status"] == "PROCESSING":
                st.info("Analyse en cours. Elle pourra être relancée si elle reste bloquée.")
            elif item["evidence_refs"]:
                context = load_postmortem_context(
                    item["position_id"],
                    require_pending=False,
                )
                evidence_by_id = {
                    evidence["id"]: evidence for evidence in context["evidence_sources"]
                }
                st.markdown("**Éléments cités**")
                for evidence_ref in item["evidence_refs"]:
                    evidence = evidence_by_id[evidence_ref]
                    st.markdown(f"*{evidence['label']}*")
                    content = evidence["content"]
                    if isinstance(content, str):
                        try:
                            parsed = json.loads(content)
                        except json.JSONDecodeError:
                            parsed = None
                        if isinstance(parsed, (dict, list)):
                            content = parsed
                    if isinstance(content, (dict, list)):
                        st.json(content)
                    elif content is None or (isinstance(content, str) and not content.strip()):
                        st.caption("Contenu indisponible.")
                    else:
                        st.text(content)

            if item["status"] == "PENDING_REVIEW" and item["lesson_id"] is not None:
                scope_options = (
                    ("TICKER", "SECTOR", "GLOBAL")
                    if item["market_sector"]
                    else ("TICKER", "GLOBAL")
                )
                selected_scope = st.selectbox(
                    "Portée de cette règle",
                    options=scope_options,
                    format_func={
                        "TICKER": "Ticker uniquement",
                        "SECTOR": "Secteur enregistré",
                        "GLOBAL": "Globale",
                    }.get,
                    key=f"lesson_scope_{item['lesson_id']}",
                )
                st.text(f"Règle proposée (inactive) : {item['rule']}")
                approve_col, reject_col = st.columns(2)
                with approve_col:
                    if st.button(
                        "Valider et activer",
                        key=f"approve_lesson_{item['lesson_id']}",
                    ):
                        approve_lesson(item["lesson_id"], selected_scope)
                        st.rerun()
                with reject_col:
                    if st.button(
                        "Rejeter",
                        key=f"reject_lesson_{item['lesson_id']}",
                    ):
                        reject_lesson(item["lesson_id"])
                        st.rerun()

    st.subheader("Architecture et rôles")
    st.caption("Vue pédagogique des parcours ; le graphe compilé réel est consultable ci-dessous. Le Front-Desk, le PM, le Bulletin, Paper Trading et le Post-Mortem sont hors de ce graphe. La session Top-Down peut aussi être lancée directement dans l'UI.")
    st.mermaid_chart(
        """flowchart TD
        subgraph pilotage["Pilotage Global (Top-Down) — hors graphe"]
            front_desk["Front-Desk"] -->|"Session confirmée"| pm_amont["Portfolio Manager<br/>Mandat amont : portefeuille, poches, liquidités"]
            pm_amont --> mandat{"Décision du mandat"}
            mandat -->|"NE_RIEN_LANCER"| pm_aval["Portfolio Manager<br/>Arbitrage aval (ou statu quo déterministe)"]
            pm_aval --> bulletin["Bulletin de Gestion (HITL)"]
            bulletin -->|"Sélection confirmée"| execution["Exécution Paper<br/>Clôtures puis achats revalidés"]
        end
        unitaire["Analyse unitaire directe"] --> start
        front_desk -.->|"Analyse confirmée"| unitaire
        mandat -->|"LANCER_RECHERCHE (1..N candidats)"| start
        subgraph qualification["Graphe LangGraph : qualification et analyse unitaire"]
            subgraph collecte["Sélection et collecte"]
                start([Début]) --> asset_selector
                start --> quant_analyst & news_analyst & obsidian_analyst
                asset_selector --> quant_analyst & news_analyst & obsidian_analyst
            end
            subgraph analyse["Analyse et contrôles"]
                quant_analyst & news_analyst & obsidian_analyst --> investment_specialist
                dynamic_analyst --> investment_specialist
                investment_specialist --> quant_analyst & news_analyst
                investment_specialist --> investment_specialist
                investment_specialist --> human_recruitment & risk_manager & batch_recruitment_refused
                human_recruitment --> dynamic_analyst & investment_specialist
                risk_manager --> investment_specialist & human_review
            end
            subgraph decision["Décision et fin"]
                human_review --> save_decision & queue_proposal & investment_specialist
                human_review --> finish([Fin])
                investment_specialist --> finish
                batch_recruitment_refused & save_decision & queue_proposal --> finish
            end
        end
        queue_proposal --> pending[("File PENDING")]
        pending -.->|"Revue dans la session Top-Down"| pm_aval
        finish -.->|"Batch terminé, y compris rejets"| pm_aval""",
        alt="Architecture complète des parcours Top-Down et unitaire, avec transitions conditionnelles.",
    )
    with st.expander("Graphe LangGraph compilé", expanded=False):
        st.mermaid_chart(app.get_graph().draw_mermaid(), alt="Graphe LangGraph compilé réel.")
    st.dataframe([
        {"Nœud / rôle": "asset_selector", "Mission": "Sélection de l'actif", "Garde-fous": "Identité et données contrôlées"},
        {"Nœud / rôle": "quant_analyst", "Mission": "Analyse quantitative", "Garde-fous": "Données externes non fiables"},
        {"Nœud / rôle": "news_analyst", "Mission": "Analyse des actualités", "Garde-fous": "Traçabilité et fraîcheur RSS"},
        {"Nœud / rôle": "obsidian_analyst", "Mission": "Analyse des notes autorisées", "Garde-fous": "Consentement explicite"},
        {"Nœud / rôle": "investment_specialist", "Mission": "Synthèse et plan", "Garde-fous": "Poches, cash et données non fiables"},
        {"Nœud / rôle": "risk_manager", "Mission": "Audit du plan", "Garde-fous": "Contrôles Python prioritaires"},
        {"Nœud / rôle": "human_recruitment", "Mission": "Validation du recrutement d'un analyste", "Garde-fous": "Interruption humaine"},
        {"Nœud / rôle": "dynamic_analyst", "Mission": "Analyse spécialisée demandée", "Garde-fous": "Recrutement confirmé"},
        {"Nœud / rôle": "batch_recruitment_refused", "Mission": "Refus de recrutement en qualification batch", "Garde-fous": "Aucun recrutement automatique"},
        {"Nœud / rôle": "human_review", "Mission": "Revue finale ou mise en file automatique en batch", "Garde-fous": "HITL en parcours unitaire ; pas d'interruption en batch"},
        {"Nœud / rôle": "queue_proposal", "Mission": "Mise en file de la proposition", "Garde-fous": "Pas d'ouverture de position"},
        {"Nœud / rôle": "save_decision", "Mission": "Archivage et ouverture Paper éventuelle", "Garde-fous": "Validation humaine et transaction atomique"},
    ], hide_index=True, alt="Rôles, missions et garde-fous du graphe.")
    st.markdown("**Hors graphe** : Front-Desk conversationnel ; Portfolio Manager amont/aval et Bulletin de Gestion ; Paper Trading SQLite ; Post-Mortem et leçons.")
    displayed_config = st.session_state.get("workflow_model_config", selected_model_config())
    st.dataframe(
        [
            {"Rôle": title, "Fournisseur": displayed_config.get(role, MODEL_CONFIG[role])["provider"],
             "Modèle": displayed_config.get(role, MODEL_CONFIG[role])["model"],
             "Mission": description}
            for title, role, description in MODEL_ROLES
        ],
        hide_index=True, alt="Modèles configurés par rôle.",
    )

with st.sidebar:
    st.header("⚙️ Paramètres")
    with st.expander("Profils de modèles", expanded=False):
        st.caption("N'entrez aucune clé API ni secret dans les noms de profils ou identifiants de modèles.")
        if st.session_state.get("model_preset_notice"):
            st.success(st.session_state.pop("model_preset_notice"))
        try:
            preset_file = load_presets()
        except ValueError as error:
            st.error(str(error))
        else:
            names = sorted(preset_file.presets)
            if names:
                chosen_preset = st.selectbox("Profil enregistré", names, key="model_preset_selected")
                if st.button("Appliquer le profil", key="model_preset_apply"):
                    preset = preset_file.presets[chosen_preset]
                    unavailable = sorted({
                        selection.provider for selection in preset.models.values()
                        if selection.provider not in available_model_providers
                    })
                    if unavailable:
                        st.error("Fournisseurs non disponibles : " + ", ".join(unavailable))
                    else:
                        for role, selection in preset.models.items():
                            st.session_state[f"model_provider_{role}"] = selection.provider
                            st.session_state[f"model_id_{role}"] = selection.model
                            st.session_state[f"model_temperature_{role}"] = selection.temperature
                        st.session_state.model_preset_notice = "Profil appliqué."
                        st.rerun()
                if st.button("Supprimer le profil", key="model_preset_delete"):
                    try:
                        delete_preset(chosen_preset)
                    except ValueError as error:
                        st.error(str(error))
                    else:
                        st.session_state.model_preset_notice = "Profil supprimé."
                        st.rerun()
            name = st.text_input("Nom du nouveau profil", max_chars=64, key="model_preset_name")
            if st.button("Sauvegarder le profil", key="model_preset_save"):
                try:
                    save_preset(name, selected_model_config())
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.session_state.model_preset_notice = "Profil sauvegardé."
                    st.rerun()
    with st.expander("Modèles LLM par agent", expanded=False):
        st.caption(
            "Les fournisseurs affichés ont leur intégration installée. "
            "La présence dans le catalogue ne garantit ni l'accès ni la compatibilité "
            "avec les outils et sorties structurées."
        )
        for provider in available_model_providers:
            configuration_error = get_model_provider_configuration_error(provider)
            if configuration_error:
                st.warning(f"{provider} : {configuration_error}")
        if "local" in available_model_providers:
            st.caption("Pour local, configurez LOCAL_LLM_BASE_URL hors des profils enregistrés.")
        refresh_models = st.button("Rafraîchir les modèles", key="refresh_openai_models")
        catalogs = {}
        for provider in available_model_providers:
            if provider not in FALLBACK_MODELS_BY_PROVIDER:
                continue
            catalog = (
                discover_openai_models(force_refresh=refresh_models)
                if provider == "openai"
                else discover_models(provider, force_refresh=refresh_models)
            )
            catalogs[provider] = catalog
            if catalog.source != "fallback":
                st.caption(catalog.message)
            else:
                st.warning(catalog.message)
        if not available_model_providers:
            st.error("Aucune intégration LLM prise en charge n'est installée.")
        else:
            for title, role, _ in MODEL_ROLES:
                defaults = MODEL_CONFIG[role]
                st.markdown(f"**{title}**")
                provider_key = f"model_provider_{role}"
                st.session_state.setdefault(
                    provider_key,
                    defaults["provider"] if defaults["provider"] in available_model_providers else None,
                )
                provider = st.selectbox(
                    "Fournisseur",
                    options=available_model_providers,
                    index=None,
                    key=provider_key,
                )
                model_key = f"model_id_{role}"
                default_model = defaults.get("model")
                if not isinstance(default_model, str) or not default_model.strip():
                    default_model = None
                current_model = st.session_state.get(model_key, default_model)
                if not isinstance(current_model, str) or not current_model.strip():
                    current_model = default_model
                    st.session_state[model_key] = current_model
                elif model_key not in st.session_state:
                    st.session_state[model_key] = current_model
                if current_model is None:
                    st.warning("Sélectionnez ou saisissez un identifiant de modèle.")
                if provider in FALLBACK_MODELS_BY_PROVIDER:
                    suggested_models = catalogs[provider].models
                    options = {
                        model for model in (*suggested_models, default_model)
                        if isinstance(model, str) and model.strip()
                    }
                    if options:
                        if current_model is not None:
                            options.add(current_model)
                        st.selectbox(
                            "Identifiant du modèle", options=sorted(options),
                            index=None, key=model_key,
                            accept_new_options=True,
                        )
                    else:
                        st.text_input(
                            "Identifiant du modèle",
                            value=None,
                            max_chars=128,
                            key=model_key,
                        )
                else:
                    st.text_input(
                        "Identifiant du modèle",
                        value=None,
                        max_chars=128,
                        key=model_key,
                    )
                temperature_key = f"model_temperature_{role}"
                st.session_state.setdefault(temperature_key, float(defaults["temperature"]))
                st.number_input(
                    "Température", min_value=0.0, max_value=2.0, step=0.1,
                    key=temperature_key,
                    help=(
                        "Pour les sorties structurées, une valeur basse de 0,0 à 0,2 est généralement "
                        "préférable. La prise en charge dépend du modèle et du fournisseur."
                    ),
                )


with tab_session:
    current_model_config = selected_model_config()
    st.subheader("1. Analyse unitaire")
    st.caption(
        "Analysez un actif ou laissez le spécialiste en sélectionner un. Après validation par le Risk Manager, "
        "vous pouvez mettre le plan en file PENDING avec une durée de validité réglable pour la revue globale "
        "du Portfolio Manager, sans ouvrir de position."
    )
    st.caption(
        "Obsidian est une source locale facultative de notes Markdown macro, désactivée par défaut. "
        "Définir OBSIDIAN_ALLOWED_DIR ; OBSIDIAN_NEWS_DIR peut préciser un sous-dossier."
    )
    obsidian_opt_in = st.toggle(
        "Autoriser les notes locales Obsidian pour cette analyse",
        key=f"obsidian_opt_in_{st.session_state.obsidian_consent_generation}",
        help=(
            "Des extraits des notes sélectionnées seront transmis aux fournisseurs LLM "
            "choisis ; leur synthèse et leurs métadonnées pourront être conservées "
            "dans les checkpoints et archives. Consentement à renouveler pour chaque analyse."
        ),
    )
    mode_auto = st.checkbox("🤖 Laisser le Spécialiste choisir l'actif", value=True)

    if mode_auto:
        theme = st.text_input("Thème / Secteur", value="Intelligence Artificielle & Semi-conducteurs")
        nom_actif, ticker = "", ""
    else:
        theme = ""
        nom_actif = st.text_input("Nom de l'actif", value="Apple")
        ticker = st.text_input("Ticker Yahoo", value="AAPL")

    if st.button(
        "🚀 Démarrer une analyse",
        type="primary",
        width="stretch",
        disabled=not available_model_providers,
    ):
        try:
            model_config = normalize_model_config(current_model_config)
        except ValueError as error:
            st.error(f"Configuration des modèles invalide : {error}")
        else:
            tag = "AUTO" if mode_auto else ticker
            st.session_state.thread_id = f"session_{tag}_{int(time.time())}"
            st.session_state.workflow_model_config = model_config
            st.session_state.obsidian_consent_generation += 1

            config = {
                "configurable": {
                    "thread_id": st.session_state.thread_id,
                    "model_config": model_config,
                },
                "recursion_limit": 40,
            }
            initial_state = build_initial_state()
            initial_state["nom_actif"] = nom_actif
            initial_state["ticker_symbol"] = ticker
            initial_state["theme_recherche"] = theme
            initial_state["obsidian_opt_in"] = obsidian_opt_in

            with st.status("🚀 Lancement de l'équipe d'agents...", expanded=True) as status:
                for event in stream_workflow(initial_state, config=config):
                    for node_name in event.keys():
                        if node_name != "__interrupt__":
                            st.write(f"✅ Nœud **{node_name}** exécuté.")
                status.update(label="Analyse interrompue ou terminée !", state="complete", expanded=False)
            st.rerun()


with tab_front:
    with st.container(border=True):
        st.subheader("Front-Desk")
        try:
            strategy_overview = get_strategy_overview()
        except ValueError as error:
            st.error(f"Stratégie indisponible : {error}")
            strategy_overview = None
        if strategy_overview is not None:
            policy = strategy_overview["investment_policy"]
            positions_limit = policy["max_open_positions"]
            st.markdown("**Stratégie active en bref**")
            horizon_col, bias_col, positions_col = st.columns(3)
            horizon_col.caption("Horizon")
            horizon_col.text(str(policy["holding_horizon"]))
            bias_col.caption("Biais")
            bias_col.text(str(policy["strategy_bias"]))
            positions_col.caption("Plafond de positions")
            positions_col.text(str(positions_limit) if positions_limit is not None else "Non défini")
            pocket_summary = " · ".join(
                f"{name} {limit * 100:.0f} %"
                for name, limit in strategy_overview["risk_pocket_limits"].items()
            )
            st.caption(f"Poches de risque : {pocket_summary}.")
            st.caption(
                "Pour modifier la stratégie, formulez votre demande au Front-Desk ; "
                "les changements sont présentés avant votre confirmation."
            )
        for chat_message in st.session_state.frontdesk_messages:
            with st.chat_message(chat_message["role"]):
                st.markdown(chat_message["content"])

        chat_prompt = st.chat_input(
            "Demandez l'état, une analyse, une session PM ou un changement de stratégie",
            key="frontdesk_chat_input",
            max_chars=2000,
        )
        if chat_prompt:
            st.session_state.frontdesk_messages.append({"role": "user", "content": chat_prompt})
            try:
                frontdesk_config = {
                    "configurable": {
                        "model_config": normalize_model_config(selected_model_config()),
                    },
                }
                decision, model_record = interpret_front_desk_request(chat_prompt, frontdesk_config)
            except (ValueError, RuntimeError) as error:
                st.session_state.frontdesk_messages.append({
                    "role": "assistant", "content": f"Demande non traitée : {error}",
                })
                st.rerun()
            else:
                st.session_state.frontdesk_pending_model = model_record
                answer = decision.response
                if decision.intent == "CONSULTER_ETAT":
                    try:
                        answer = format_paper_state(get_portfolio_snapshot(), get_pending_proposals())
                    except (ValueError, sqlite3.Error) as error:
                        answer = f"État du portefeuille Paper indisponible : {error}"
                    if strategy_overview is not None:
                        answer += "\n\nLa stratégie et les hypothèses actives sont dans l’aperçu de stratégie."
                st.session_state.frontdesk_messages.append({"role": "assistant", "content": answer})
                st.session_state.frontdesk_pending_action = (
                    decision.model_dump(mode="json")
                    if decision.intent in {
                        "ANALYSER_ACTIF", "LANCER_SESSION_PM",
                        "ORIENTER_REPROPOSITION", "MODIFIER_STRATEGIE",
                    } else None
                )
                st.session_state.frontdesk_obsidian_requested = bool(
                    re.search(r"\bobsidian\b", chat_prompt, re.IGNORECASE)
                )
                st.session_state.frontdesk_consent_generation += 1
                st.rerun()

        pending_frontdesk = st.session_state.get("frontdesk_pending_action")
        if pending_frontdesk:
            decision = FrontDeskDecision.model_validate(pending_frontdesk)
            st.info(f"Action proposée : **{decision.intent}** — {decision.response}")
            if decision.intent == "ORIENTER_REPROPOSITION":
                details = [f"Cible : {decision.target}"]
                if decision.ticker is not None:
                    details.append(f"Ticker : {decision.ticker}")
                if decision.proposal_id is not None:
                    details.append(f"Proposition : {decision.proposal_id}")
                st.caption(" · ".join(details))
            if decision.user_guidance:
                st.caption(f"Guidance à transmettre aux agents : {decision.user_guidance}")
            uses_agents = decision.intent in {
                "ANALYSER_ACTIF", "LANCER_SESSION_PM", "ORIENTER_REPROPOSITION",
            }
            if uses_agents:
                if st.session_state.get("frontdesk_obsidian_requested", False):
                    st.caption("Obsidian mentionné dans la demande ; consentement distinct requis ci-dessous.")
                st.checkbox(
                    "Autoriser les notes locales Obsidian pour cette action",
                    key=f"frontdesk_obsidian_{st.session_state.frontdesk_consent_generation}",
                    help=(
                        "Notes Markdown macro locales, désactivées par défaut. Définir "
                        "OBSIDIAN_ALLOWED_DIR ; OBSIDIAN_NEWS_DIR peut préciser un sous-dossier. "
                        "Les extraits peuvent être transmis au modèle sélectionné."
                    ),
                )
            strategy_preview = None
            if decision.intent == "MODIFIER_STRATEGIE":
                try:
                    strategy_preview = preview_strategy_changes(decision.strategy_changes)
                except ValueError as error:
                    st.error(f"Modification refusée : {error}")
                else:
                    st.markdown("**Aperçu de la stratégie — avant → après**")
                    st.dataframe(
                        [
                            {**item, "before": str(item["before"]), "after": str(item["after"])}
                            for item in strategy_preview["diff"]
                        ],
                        hide_index=True,
                        alt="Aperçu des changements de stratégie avant confirmation.",
                    )
            action_label = {
                "ANALYSER_ACTIF": f"Confirmer l'analyse de {decision.ticker}",
                "LANCER_SESSION_PM": "Confirmer le lancement de la session Top-Down",
                "ORIENTER_REPROPOSITION": (
                    "Confirmer l'orientation vers le Spécialiste"
                    if decision.target == "SPECIALIST" else "Confirmer la revue PM"
                ),
                "MODIFIER_STRATEGIE": "Confirmer et appliquer la modification",
            }.get(decision.intent)
            if action_label and (decision.intent != "MODIFIER_STRATEGIE" or strategy_preview is not None):
                if st.button(
                    action_label, key="frontdesk_confirm_action", type="primary",
                    disabled=not available_model_providers,
                ):
                    consent = uses_agents and st.session_state.get(
                        f"frontdesk_obsidian_{st.session_state.frontdesk_consent_generation}", False,
                    ) is True
                    guidance = decision.user_guidance or ""
                    try:
                        if decision.intent == "MODIFIER_STRATEGIE":
                            apply_confirmed_strategy_changes(
                                decision.strategy_changes, confirmed=True,
                            )
                            st.session_state.frontdesk_notice = "La stratégie a été validée et sauvegardée."
                        elif decision.intent == "ANALYSER_ACTIF" or (
                            decision.intent == "ORIENTER_REPROPOSITION" and decision.target == "SPECIALIST"
                        ):
                            ticker = decision.ticker
                            liquidity = None
                            if decision.proposal_id is not None:
                                selected_proposal = next(
                                    (item for item in get_pending_proposals() if item["id"] == decision.proposal_id),
                                    None,
                                )
                                if selected_proposal is None:
                                    raise ValueError("La proposition visée n'est plus PENDING.")
                                if ticker and selected_proposal["ticker"].strip().upper() != ticker:
                                    raise ValueError("Le ticker ne correspond pas à la proposition visée.")
                                ticker = selected_proposal["ticker"]
                                liquidity = proposal_liquidity_metrics(
                                    get_portfolio_snapshot(), selected_proposal,
                                )
                            elif decision.intent == "ORIENTER_REPROPOSITION" and ticker:
                                matches = [
                                    item for item in get_pending_proposals()
                                    if item["ticker"].strip().upper() == ticker
                                ]
                                if len(matches) > 1:
                                    raise ValueError("Plusieurs propositions correspondent au ticker ; précisez leur identifiant.")
                                snapshot_pm = get_portfolio_snapshot()
                                if matches:
                                    liquidity = proposal_liquidity_metrics(snapshot_pm, matches[0])
                                else:
                                    liquidity = {
                                        "status": "UNAVAILABLE",
                                        "reason": "Aucune proposition PENDING pour ce ticker.",
                                        "cash_available": snapshot_pm.cash_available,
                                        "max_affordable_allocation_pct": None,
                                        "max_bucket_allocation_pct": None,
                                    }
                            if not ticker:
                                raise ValueError("Un ticker est requis pour lancer cette analyse.")
                            selected_config = normalize_model_config(selected_model_config())
                            thread_id = f"frontdesk_{ticker}_{uuid4().hex}"
                            initial_state = build_initial_state()
                            initial_state.update({
                                "nom_actif": ticker,
                                "ticker_symbol": ticker,
                                "user_guidance": guidance,
                                "obsidian_opt_in": consent,
                                "reproposal_liquidity": liquidity,
                            })
                            config = {
                                "configurable": {
                                    "thread_id": thread_id,
                                    "model_config": selected_config,
                                },
                                "recursion_limit": 40,
                            }
                            with st.status("Analyse confirmée par le Front-Desk...", expanded=True) as status:
                                for event in stream_workflow(initial_state, config=config):
                                    for node_name in event:
                                        if node_name != "__interrupt__":
                                            st.write(f"✅ Nœud **{node_name}** exécuté.")
                                status.update(label="Analyse interrompue ou terminée.", state="complete")
                            st.session_state.thread_id = thread_id
                            st.session_state.workflow_model_config = selected_config
                            st.session_state.frontdesk_notice = (
                                "Analyse lancée dans un nouveau workflow ; aucune proposition existante n'a été modifiée."
                            )
                        elif decision.intent == "LANCER_SESSION_PM":
                            if st.session_state.get("topdown_job") is not None:
                                raise ValueError("Une session Top-Down est déjà en cours ; reprenez-la ou abandonnez-la d'abord.")
                            selected_config = normalize_model_config(selected_model_config())
                            st.session_state.pop("topdown_bulletin", None)
                            st.session_state.topdown_job = {
                                "id": uuid4().hex,
                                "config": {
                                    "configurable": {"model_config": selected_config},
                                    "recursion_limit": 40,
                                },
                                "consent": consent, "refresh": False, "mandate": None,
                                "qualification": None, "user_guidance": guidance,
                            }
                            st.session_state.frontdesk_run_topdown = True
                        elif decision.intent == "ORIENTER_REPROPOSITION" and decision.target == "PM":
                            pending = get_pending_proposals()
                            if decision.proposal_id is not None:
                                pending = [item for item in pending if item["id"] == decision.proposal_id]
                                if not pending:
                                    raise ValueError("La proposition visée n'est plus PENDING.")
                            if decision.ticker is not None:
                                pending = [item for item in pending if item["ticker"].strip().upper() == decision.ticker]
                                if not pending:
                                    raise ValueError("Aucune proposition PENDING ne correspond au ticker et à l'identifiant demandés.")
                            snapshot_pm = get_portfolio_snapshot()
                            if not pending and not snapshot_pm.open_positions:
                                raise ValueError("Aucune proposition PENDING ni position ouverte à revoir.")
                            selected_config = normalize_model_config(selected_model_config())
                            decision_pm, controls_pm, model_record_pm = run_portfolio_review(
                                pending, snapshot_pm,
                                {"configurable": {"model_config": selected_config}},
                                obsidian_consent=consent, user_guidance=guidance,
                            )
                            st.session_state.pm_review = {
                                "decision": decision_pm.model_dump(mode="json"), "controls": controls_pm,
                                "model": model_record_pm,
                                "fingerprints": {item["id"]: proposal_fingerprint(item) for item in pending},
                                "positions": {item["id"]: item for item in snapshot_pm.open_positions},
                                "rejected_closures": [],
                            }
                            st.session_state.frontdesk_notice = "Revue PM terminée ; les décisions restent soumises aux contrôles et à la sélection humaine."
                        st.session_state.pop("frontdesk_pending_action", None)
                        st.session_state.frontdesk_consent_generation += 1
                        st.rerun()
                    except (ValueError, RuntimeError, sqlite3.Error) as error:
                        st.error(f"Action Front-Desk impossible : {error}")
        if st.session_state.get("frontdesk_notice"):
            st.success(st.session_state.pop("frontdesk_notice"))

        with st.expander("Aperçu de la stratégie active", expanded=False):
            if strategy_overview is not None:
                strategy_columns = st.columns(2)
                with strategy_columns[0]:
                    st.markdown("**Charte active**")
                    st.dataframe(
                        [{"Paramètre": key, "Valeur": str(value)}
                         for key, value in strategy_overview["investment_policy"].items()],
                        hide_index=True,
                        alt="Paramètres de la charte d'investissement active.",
                    )
                    st.markdown("**Limites des poches**")
                    st.dataframe(
                        [{"Poche": key, "Limite": value}
                         for key, value in strategy_overview["risk_pocket_limits"].items()],
                        hide_index=True,
                        alt="Limites déterministes des poches de risque.",
                    )
                with strategy_columns[1]:
                    st.markdown("**Hypothèses économiques et risque actives**")
                    st.dataframe(
                        [{"Paramètre": key, "Valeur": str(value)}
                         for key, value in strategy_overview["economic_assumptions"].items()],
                        hide_index=True,
                        alt="Hypothèses économiques et risque actives.",
                    )
                    st.caption(
                        "Les contrôles Python (cash, poches, perte, stop, objectif, R/R et levier) "
                        "restent prioritaires et ne peuvent être assouplis ici."
                    )


with tab_session:
    with st.expander("Session Top-Down et Portfolio Manager", expanded=True):
        st.subheader("2. Session Top-Down complète")
        st.markdown("**Mandat PM → Qualification → Arbitrage aval → Bulletin HITL**")
        st.caption(
            "La qualification peut alimenter la file de propositions. Aucune position Paper n'est ouverte "
            "ou clôturée sans validation humaine."
        )
        st.info(
            "**Rôle clé du Portfolio Manager** — En amont, il examine le portefeuille et borne ou abandonne "
            "la recherche. En aval, il propose de conserver ou de clôturer des positions, classe les achats, "
            "peut réduire leurs allocations et suggérer des rotations indicatives. Le bulletin soumet ces "
            "propositions à votre sélection et aux contrôles Python ; aucune exécution n'est automatique."
        )
        pending = get_pending_proposals()
        all_pending = get_pending_proposals(exclude_expired=False)
        if not all_pending:
            st.info("Aucune proposition en attente.")
        for proposal in all_pending:
            expired = proposal["id"] not in {item["id"] for item in pending}
            st.markdown(f"**{proposal['ticker']} · proposition {proposal['id']}**")
            st.caption(
                f"{proposal['side']} · allocation {proposal['allocation_pct'] * 100:.2f} % · "
                f"expiration UTC {proposal['expires_at']}" + (" · expirée" if expired else "")
            )
            st.text(proposal["thesis"])
            reject_col, expire_col = st.columns(2)
            if reject_col.button("Rejeter", key=f"pm_reject_{proposal['id']}"):
                update_proposal_status(proposal["id"], "REJECTED")
                st.session_state.pop("pm_review", None)
                st.rerun()
            if expire_col.button("Expirer", key=f"pm_expire_{proposal['id']}"):
                update_proposal_status(proposal["id"], "EXPIRED")
                st.session_state.pop("pm_review", None)
                st.rerun()

        st.markdown("**Lancement et bulletin de gestion**")
        st.caption(
            "Le lancement peut appeler les modèles configurés et mettre des propositions en file, "
            "mais n'ouvre ni ne clôture aucune position."
        )
        topdown_refresh = st.checkbox(
            "Rafraîchir les cours et taux FX avant la session",
            key="topdown_refresh",
            help="Rafraîchissement mécanique sans appel LLM.",
        )
        topdown_consent = st.checkbox(
            "Autoriser les notes locales Obsidian pour cette session",
            key=f"topdown_obsidian_{st.session_state.topdown_consent_generation}",
            help="Source facultative désactivée par défaut ; les notes ou synthèses peuvent être transmises aux fournisseurs LLM et archivées.",
        )
        st.caption(
            "Sans consentement, aucune note Obsidian n'est transmise. Avec consentement, le PM "
            "reçoit les synthèses archivées disponibles des propositions en attente."
        )
        job = st.session_state.get("topdown_job")
        launch = st.button(
            "Lancer une session Top-Down", key="topdown_launch",
            disabled=job is not None or not available_model_providers,
        )
        retry = False
        if job is not None:
            st.warning("Session interrompue : vous pouvez reprendre les étapes déjà enregistrées ou l'abandonner.")
            st.caption(
                "La reprise conserve la configuration des modèles et le consentement Obsidian initial : "
                + ("accordé." if job["consent"] else "non accordé.")
            )
            retry = (
                st.button("Reprendre la session Top-Down", key="topdown_retry")
                or st.session_state.pop("frontdesk_run_topdown", False)
            )
            if st.button("Abandonner la session Top-Down", key="topdown_abandon"):
                st.session_state.pop("topdown_job", None)
                st.rerun()
        if launch:
            try:
                config = {"configurable": {"model_config": normalize_model_config(selected_model_config())},
                          "recursion_limit": 40}
            except ValueError as error:
                st.error(f"Configuration Top-Down invalide : {error}")
                launch = False
            else:
                st.session_state.pop("topdown_bulletin", None)
                st.session_state.pop("topdown_report", None)
                job = {
                    "id": uuid4().hex, "config": config,
                    "consent": topdown_consent is True,
                    "refresh": topdown_refresh is True,
                    "mandate": None,
                    "qualification": None,
                }
                st.session_state.topdown_job = job
                st.session_state.topdown_consent_generation += 1
        if launch or retry:
            try:
                with st.spinner("Préparation du Bulletin de Gestion..."):
                    if job["refresh"]:
                        refresh_positions()
                        job["refresh"] = False
                        st.session_state.pop("pm_review", None)
                    if job["mandate"] is None:
                        before = get_pending_proposals()
                        context = proposal_obsidian_context(before) if job["consent"] else None
                        mandate, mandate_model = run_pm_mandate(
                            get_portfolio_snapshot(), before, job["config"],
                            obsidian_consent=job["consent"], obsidian_context=context,
                            user_guidance=job.get("user_guidance", ""),
                        )
                        job["mandate"] = mandate.model_dump(mode="json")
                        job["mandate_model"] = mandate_model
                    mandate = PortfolioMandateDecision.model_validate(job["mandate"])
                    if job["qualification"] is None:
                        job["qualification"] = (
                            qualify_mandate(
                                mandate, job["config"], mandate_id=job["id"],
                                obsidian_consent=job["consent"],
                                user_guidance=job.get("user_guidance", ""),
                            ) if mandate.action == "LANCER_RECHERCHE"
                            else {"proposals": [], "rejected": []}
                        )
                    current_pending = get_pending_proposals()
                    snapshot = get_portfolio_snapshot()
                    if current_pending or snapshot.open_positions:
                        decision, controls, model = run_portfolio_review(
                            current_pending, snapshot, job["config"], obsidian_consent=job["consent"],
                            user_guidance=job.get("user_guidance", ""),
                        )
                    else:
                        decision = PortfolioManagerDecision(
                            action="NE_RIEN_ACHETER", proposal_evaluations=[],
                            portfolio_summary="Aucune position ouverte ni proposition en attente : statu quo.",
                        )
                        controls, model = {}, None
                    st.session_state.topdown_bulletin = {
                        "id": job["id"], "mandate": job["mandate"],
                        "mandate_model": job["mandate_model"],
                        "rejected": job["qualification"]["rejected"],
                        "obsidian_warnings": job["qualification"].get("obsidian_warnings", []),
                        "decision": decision.model_dump(mode="json"), "controls": controls,
                        "model": model,
                        "fingerprints": {item["id"]: proposal_fingerprint(item) for item in current_pending},
                        "positions": {item["id"]: item for item in snapshot.open_positions},
                        "market_sessions": [
                            {"ticker": item["ticker"], **proposal_market_session(item)}
                            for item in current_pending
                        ],
                        "rotation_estimates": (
                            evaluate_rotations(snapshot, current_pending)
                            if decision.rotation_recommendations else []
                        ),
                        "review_performed": model is not None,
                    }
                    st.session_state.pop("topdown_job", None)
                st.rerun()
            except (ValueError, RuntimeError, sqlite3.Error) as error:
                st.error(f"Session Top-Down interrompue : {error}")

        job = st.session_state.get("topdown_job")
        saved_bulletin = st.session_state.get("topdown_bulletin")
        qualification = job.get("qualification") if job else None
        obsidian_warnings = (
            qualification.get("obsidian_warnings", []) if qualification else
            saved_bulletin.get("obsidian_warnings", []) if saved_bulletin else []
        )
        for warning in obsidian_warnings:
            st.warning(f"Obsidian · {warning['ticker']} : fichiers ignorés car supérieurs à 64 Kio.")
            for filename in warning["files"]:
                st.text(filename)

        bulletin = st.session_state.get("topdown_bulletin")
        if bulletin:
            mandate = PortfolioMandateDecision.model_validate(bulletin["mandate"])
            decision = PortfolioManagerDecision.model_validate(bulletin["decision"])
            for session in bulletin.get("market_sessions", []):
                if session.get("warning"):
                    st.warning(f"{session['ticker']} : {session['warning']}")
            st.markdown(f"**Mandat amont : {mandate.action}**")
            st.text(mandate.justification)
            for candidate in mandate.candidates:
                st.text(f"{candidate.ticker or candidate.theme} · {candidate.risk_category} : {candidate.justification}")
            st.markdown("**Candidats écartés**")
            if not bulletin["rejected"]:
                st.caption("Aucun candidat écarté.")
            for rejected in bulletin["rejected"]:
                st.text(f"{rejected.get('ticker') or rejected.get('theme')} · {rejected['status']}")
                for reason in rejected["reasons"]:
                    st.text(reason)
            st.markdown(f"**Synthèse aval : {decision.action}**")
            if not bulletin["review_performed"]:
                st.caption("Statu quo déterministe : aucune revue LLM aval nécessaire.")
            st.text(decision.portfolio_summary)
            if decision.rotation_recommendations:
                st.markdown("**Rotations recommandées — simulation indicative**")
                st.caption(
                    "Objectif et stop conditionnels, FX supposé constant ; frais de sortie future exclus. "
                    "Estimation sur l'allocation initiale, même si le PM la réduit. "
                    "Ni espérance ni autorisation d'achat : les contrôles actuels restent applicables. "
                    "Cours et FX peuvent changer ; relancez la revue après clôture si l'achat est bloqué."
                )
                estimates = {
                    (item["position_id"], item["proposal_id"]): item
                    for item in bulletin.get("rotation_estimates", [])
                }
                positions = {item.position_id: item for item in decision.position_evaluations}
                purchases = {item.proposal_id: item for item in decision.proposal_evaluations}
                for rotation in decision.rotation_recommendations:
                    position = positions[rotation.position_id]
                    purchase = purchases[rotation.proposal_id]
                    st.text(
                        f"Clôture {position.ticker} #{rotation.position_id} → "
                        f"achat {purchase.ticker} #{rotation.proposal_id} : {rotation.justification}"
                    )
                    estimate = estimates.get((rotation.position_id, rotation.proposal_id))
                    if not estimate or estimate["status"] != "AVAILABLE":
                        reason = estimate["reason"] if estimate else "Estimation absente."
                        st.caption(f"Estimation indisponible : {reason}")
                        continue
                    st.caption(
                        f"Cash net libéré : {estimate['cash_released_base']:.2f} · "
                        f"finançable : {estimate['financeable_base']:.2f} / {estimate['purchase_budget_base']:.2f} · "
                        f"friction sortie + entrée : {estimate['rotation_friction_base']:.2f} · "
                        f"(sortie {estimate['exit_friction_base']:.2f}, entrée {estimate['entry_friction_base']:.2f}) · "
                        f"gain brut à l'objectif : {estimate['target_gross_gain_base']:.2f} · "
                        f"perte brute au stop : {estimate['stop_gross_loss_base']:.2f} · "
                        f"gain objectif moins friction : {estimate['net_benefit_vs_friction']:.2f} "
                        "(devise de base)"
                    )
                    st.caption(
                        f"Financement complet : {'oui' if estimate['fully_funded'] else 'non'} · "
                        f"Gain à l'objectif supérieur à la friction : "
                        f"{'oui' if estimate['favorable_at_target'] else 'non'}"
                    )
                    st.caption(
                        f"Cours position : {estimate['position_market_timestamp'] or 'date indisponible'} · "
                        f"FX : {estimate['position_fx_timestamp'] or 'date indisponible'}"
                    )
            st.markdown("**Clôtures proposées**")
            selected_closures = []
            for evaluation in decision.position_evaluations:
                if evaluation.action != "CLÔTURER":
                    continue
                position = bulletin["positions"][evaluation.position_id]
                st.caption(
                    f"{evaluation.ticker} #{evaluation.position_id} · {evaluation.reason} · "
                    f"SL/TP : {position.get('threshold_status', 'UNAVAILABLE')}"
                )
                st.text(evaluation.justification)
                if st.checkbox(
                    f"Clôturer {evaluation.ticker} #{evaluation.position_id}", value=True,
                    key=f"bulletin_close_{bulletin['id']}_{evaluation.position_id}",
                ):
                    selected_closures.append(evaluation)
            st.markdown("**Achats évalués**")
            selected_purchases = []
            for evaluation in decision.proposal_evaluations:
                st.text(f"{evaluation.ticker} #{evaluation.proposal_id} · {evaluation.decision} : {evaluation.justification}")
                if evaluation.decision != "VALIDER":
                    continue
                control = bulletin["controls"].get(evaluation.proposal_id)
                st.caption(f"Contrôle Python sur le portefeuille actuel : {control}")
                if control == "VALIDÉ":
                    if st.checkbox(
                        f"Acheter {evaluation.ticker} #{evaluation.proposal_id}", value=True,
                        key=f"bulletin_buy_{bulletin['id']}_{evaluation.proposal_id}",
                    ):
                        selected_purchases.append(evaluation)
            reject_unchecked = st.checkbox(
                "Rejeter les propositions PENDING du bulletin non sélectionnées",
                key=f"bulletin_reject_unchecked_{bulletin['id']}",
            )
            st.caption(
                "Valider exécute uniquement les actions cochées. Tout rejeter refuse les propositions "
                "PENDING du bulletin et ne clôture aucune position."
            )
            accept = st.button("Valider la sélection", key="bulletin_accept")
            reject_all = st.button("Tout rejeter", key="bulletin_reject_all")
            if accept or reject_all:
                lines = []
                if reject_all:
                    for evaluation in decision.position_evaluations:
                        if evaluation.action == "CLÔTURER":
                            lines.append(f"Clôture {evaluation.ticker} #{evaluation.position_id} rejetée pour ce bulletin.")
                if accept:
                    for evaluation in selected_closures:
                        try:
                            close_position(
                                evaluation.position_id,
                                close_note=f"PM {evaluation.reason} : {evaluation.justification}",
                                expected_position=bulletin["positions"][evaluation.position_id],
                            )
                        except (ValueError, RuntimeError, sqlite3.Error) as error:
                            lines.append(f"Clôture {evaluation.ticker} #{evaluation.position_id} refusée : {error}")
                        else:
                            lines.append(f"Clôture {evaluation.ticker} #{evaluation.position_id} exécutée.")
                    for evaluation in selected_purchases:
                        try:
                            approve_proposal_and_open_paper(
                                evaluation.proposal_id, evaluation, bulletin["model"],
                                human_approval=True,
                                expected_fingerprint=bulletin["fingerprints"][evaluation.proposal_id],
                            )
                        except (ValueError, RuntimeError, sqlite3.Error) as error:
                            lines.append(f"Achat {evaluation.ticker} #{evaluation.proposal_id} refusé : {error}")
                        else:
                            lines.append(f"Achat {evaluation.ticker} #{evaluation.proposal_id} exécuté.")
                if reject_all or reject_unchecked:
                    selected_ids = {item.proposal_id for item in selected_purchases} if accept else set()
                    for evaluation in decision.proposal_evaluations:
                        if evaluation.proposal_id in selected_ids:
                            continue
                        try:
                            reject_reviewed_proposal(
                                evaluation.proposal_id, bulletin["fingerprints"][evaluation.proposal_id],
                            )
                        except (ValueError, RuntimeError, sqlite3.Error) as error:
                            lines.append(f"Rejet {evaluation.ticker} #{evaluation.proposal_id} refusé : {error}")
                        else:
                            lines.append(f"Proposition {evaluation.ticker} #{evaluation.proposal_id} rejetée.")
                if not lines:
                    lines.append("Aucune action exécutée ; les propositions restent en attente.")
                st.session_state.topdown_report = lines
                st.session_state.pop("topdown_bulletin", None)
                st.session_state.pop("pm_review", None)
                st.rerun()

        st.subheader("3. Revue Portfolio Manager seule")
        st.caption("Examinez le portefeuille et la file existante, sans lancer de qualification Top-Down.")
        include_obsidian = st.checkbox(
            "Autoriser les synthèses Obsidian archivées pour cette revue",
            key=f"pm_obsidian_consent_{st.session_state.pm_consent_generation}",
            help="Consentement distinct à renouveler pour chaque revue ; ces données sont transmises au fournisseur choisi.",
        )
        if st.button(
            "Lancer une revue Portfolio Manager",
            disabled=(not pending and not paper_snapshot["positions"]) or not available_model_providers,
        ):
            st.session_state.pop("pm_review", None)
            try:
                model_config = normalize_model_config(selected_model_config())
                config_pm = {"configurable": {"model_config": model_config}}
                snapshot_pm = get_portfolio_snapshot()
                with st.spinner("Revue Portfolio Manager en cours..."):
                    decision, controls, model_record = run_portfolio_review(
                        pending, snapshot_pm, config_pm, obsidian_consent=include_obsidian,
                    )
                st.session_state.pm_review = {
                    "decision": decision.model_dump(mode="json"), "controls": controls,
                    "model": model_record,
                    "fingerprints": {item["id"]: proposal_fingerprint(item) for item in pending},
                    "positions": {item["id"]: item for item in snapshot_pm.open_positions},
                    "rejected_closures": [],
                }
            except (ValueError, RuntimeError) as error:
                st.error(f"Revue impossible : {error}")
            finally:
                st.session_state.pm_consent_generation += 1

        review = st.session_state.get("pm_review")
        if review:
            decision = PortfolioManagerDecision.model_validate(review["decision"])
            st.markdown(f"**Décision : {decision.action}**")
            st.text(decision.portfolio_summary)
            if decision.next_opportunity:
                st.text(decision.next_opportunity)
            st.markdown("**Positions ouvertes évaluées**")
            for evaluation in decision.position_evaluations:
                position = review.get("positions", {}).get(evaluation.position_id)
                if position is None:
                    st.warning("Contexte de la position indisponible : relancez la revue.")
                    continue
                st.markdown(f"**{evaluation.ticker} #{evaluation.position_id} · {evaluation.action}**")
                st.caption(
                    f"SL/TP : {position.get('threshold_status', 'UNAVAILABLE')} · "
                    f"Motif : {evaluation.reason or 'aucun'}"
                )
                st.text(evaluation.justification)
                if evaluation.action == "CLÔTURER":
                    if evaluation.position_id in review.get("rejected_closures", []):
                        st.caption("Clôture rejetée par l'utilisateur pour cette revue.")
                        continue
                    current = next(
                        (item for item in paper_snapshot["positions"] if item["id"] == evaluation.position_id),
                        None,
                    )
                    if current is None:
                        st.caption("Position déjà clôturée ou indisponible.")
                        continue
                    approve_col, reject_col = st.columns(2)
                    if approve_col.button(
                        "Approuver la clôture Paper",
                        key=f"pm_close_approve_{evaluation.position_id}",
                    ):
                        try:
                            latest = get_portfolio_snapshot()
                            latest_position = next(
                                (item for item in latest.open_positions if item["id"] == evaluation.position_id),
                                None,
                            )
                            if latest_position != position:
                                raise ValueError("Position modifiée depuis la revue ; relancez la revue PM.")
                            close_position(
                                evaluation.position_id,
                                close_note=f"PM {evaluation.reason} : {evaluation.justification}",
                            )
                        except (ValueError, RuntimeError) as error:
                            st.error(f"Clôture impossible : {error}")
                        else:
                            st.rerun()
                    if reject_col.button(
                        "Rejeter la clôture",
                        key=f"pm_close_reject_{evaluation.position_id}",
                    ):
                        review["rejected_closures"].append(evaluation.position_id)
                        st.rerun()
            st.markdown("**Propositions d'achat évaluées**")
            pending_by_id = {item["id"]: item for item in pending}
            for evaluation in decision.proposal_evaluations:
                st.markdown(f"**{evaluation.ticker} · {evaluation.decision}**")
                st.text(evaluation.justification)
                if evaluation.adjusted_allocation_pct is not None:
                    st.caption(f"Allocation recommandée : {evaluation.adjusted_allocation_pct * 100:.2f} %")
                if evaluation.decision == "VALIDER":
                    result = review["controls"][evaluation.proposal_id]
                    st.caption(f"Contrôles Python lors de la revue : {result}")
                    if evaluation.proposal_id in pending_by_id and result == "VALIDÉ":
                        if st.button(
                            "Approuver humainement et ouvrir en Paper",
                            key=f"pm_approve_{evaluation.proposal_id}",
                        ):
                            try:
                                approve_proposal_and_open_paper(
                                    evaluation.proposal_id, evaluation, review["model"],
                                    human_approval=True,
                                    expected_fingerprint=review["fingerprints"][evaluation.proposal_id],
                                )
                            except (ValueError, RuntimeError) as error:
                                st.error(f"Ouverture refusée : {error}")
                            else:
                                st.success("Position Paper ouverte après nouvelle validation déterministe.")
                                st.rerun()

    report = st.session_state.get("topdown_report")
    if report:
        with st.expander("Compte rendu du bulletin", expanded=False):
            for line in report:
                st.text(line)

    # ==============================================================================
    # ZONE CENTRALE : SUivi ET INTERRACTIONS (HITL)
    # ==============================================================================
    if st.session_state.thread_id:
        config = {
            "configurable": {
                "thread_id": st.session_state.thread_id,
                "model_config": st.session_state.get(
                    "workflow_model_config",
                    MODEL_CONFIG,
                ),
            },
            "recursion_limit": 40,
        }
        snapshot = app.get_state(config)
        vals = snapshot.values

        # Affichage de l'actif s'il a été déterminé
        if vals.get("ticker_symbol"):
            st.subheader(f"🎯 Actif en cours : {vals.get('nom_actif')} (`{vals.get('ticker_symbol')}`)")

        if vals.get("data_block_reason"):
            st.error(f"Plan bloqué : {vals['data_block_reason']}")
        elif vals.get("ticker_symbol"):
            market_result = vals.get("market_data_results", {}).get(vals["ticker_symbol"].strip().upper())
            market_details = (market_result or {}).get("data") or {}
            if market_details:
                st.caption(
                    f"Données marché : {market_result.get('source', 'source inconnue')} · "
                    f"observation UTC {market_details.get('data_timestamp', 'inconnue')} · "
                    f"collecte UTC {market_result.get('fetched_at', 'inconnue')} · "
                    f"devise {market_details.get('currency', 'inconnue')}"
                )
                try:
                    session = market_session_status(
                        MarketDataResult.model_validate(market_result),
                        vals.get("market_data_max_age_hours", 72),
                    )
                    if session["warning"]:
                        st.warning(session["warning"])
                except (ValidationError, TypeError, ValueError):
                    st.warning("Statut de séance indisponible : données de marché invalides.")

        # Tableaux de bord des rapports intermédiaires
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 🔎 Rapport Quantitatif")
            st.info(vals.get("quant_report") or "En attente de génération...")
        with c2:
            st.markdown("#### 📰 Rapport Actualités")
            st.info(vals.get("news_report") or "En attente de génération...")

        if vals.get("dynamic_analyst_report"):
            st.markdown("#### 🆕 Rapport Complémentaire (Analyste à la volée)")
            st.warning(vals["dynamic_analyst_report"])

        if vals.get("obsidian_opt_in"):
            source = vals.get("obsidian_sources") or {}
            st.caption(f"Newsletters Obsidian : {source.get('status', 'en attente')}")
            if source.get("error"):
                st.error(f"Lecture Obsidian : {source['error']}")
            if source.get("oversized_files"):
                st.warning("Fichiers Obsidian ignorés car supérieurs à 64 Kio.")
                for filename in source["oversized_files"]:
                    st.text(filename)
            if vals.get("obsidian_report"):
                st.subheader("Rapport Obsidian")
                st.text(vals["obsidian_report"])

        if vals.get("investment_plan"):
            st.markdown("#### 💼 Plan d'Investissement Proposé")
            st.success(vals["investment_plan"])

        if vals.get("risk_decision") == "VALIDÉ" and (
            "human_review" in snapshot.next or not snapshot.next
        ):
            st.subheader("Justification du Risk Manager")
            if vals.get("risk_approval_note"):
                st.text(vals["risk_approval_note"])
            else:
                st.caption("Justification de validation indisponible dans cet état.")

        # Gestion des interruptions (HITL)
        if snapshot.next:
            st.divider()
            st.markdown("### 🛑 Action humaine requise")

            # Cas 1 : Recrutement d'un analyste dynamique
            if "human_recruitment" in snapshot.next:
                role = vals.get("new_analyst_role")
                focus = vals.get("new_analyst_focus")
                st.warning(
                    f"📢 **Proposition du Spécialiste :**\n\n"
                    f"« J'aimerais recruter un nouvel analyste **{role}** spécialisé sur : *{focus}*. »"
                )
                col_b1, col_b2 = st.columns(2)
                if col_b1.button("✅ Valider le recrutement", use_container_width=True):
                    with st.spinner("Déploiement de l'analyste..."):
                        list(stream_workflow(Command(resume="oui"), config=config))
                    st.rerun()
                if col_b2.button("❌ Refuser", use_container_width=True):
                    with st.spinner("Reprise sans recrutement..."):
                        list(stream_workflow(Command(resume="non"), config=config))
                    st.rerun()

                donnees_manuel = st.text_input("Ou fournissez directement les données vous-même :")
                if st.button("📩 Transmettre ces données") and donnees_manuel:
                    with st.spinner("Transmission..."):
                        list(stream_workflow(Command(resume=donnees_manuel), config=config))
                    st.rerun()

            # Cas 2 : Revue finale du plan par le Risk Manager / Humain
            elif "human_review" in snapshot.next:
                risk_rejected = vals.get("risk_decision") == "REJETÉ"
                audit_history = vals.get("risk_audit_history", [])
                if audit_history:
                    st.markdown("#### Historique des rejets de risque")
                    for index, audit in enumerate(audit_history, 1):
                        st.text(f"{index}. {audit}")
                elif risk_rejected:
                    st.caption("Aucun historique de rejet disponible dans ce checkpoint.")
                if risk_rejected:
                    st.error(
                        "Le plan a échoué à trois audits de risque. "
                        "L'approuver constitue une dérogation humaine explicite."
                    )
                    approval_label = "⚠️ Forcer l'approbation et archiver"
                else:
                    st.info("Le plan a franchi l'audit du Gestionnaire de Risques. Il attend votre accord final.")
                    approval_label = "✅ Approuver et archiver dans SQLite"

                col_h1, col_h2 = st.columns(2)
                if col_h1.button(approval_label, type="primary", use_container_width=True):
                    with st.spinner("Sauvegarde en cours..."):
                        list(stream_workflow(Command(resume="oui"), config=config))
                    if risk_rejected:
                        st.warning("Plan archivé avec une dérogation humaine malgré l'échec de l'audit de risque.")
                    else:
                        st.success("Plan approuvé et archivé !")
                    time.sleep(1)
                    st.rerun()
                if col_h2.button("❌ Rejeter / Annuler", use_container_width=True):
                    with st.spinner("Annulation..."):
                        list(stream_workflow(Command(resume="non"), config=config))
                    st.rerun()

                if not risk_rejected and vals.get("risk_decision") == "VALIDÉ":
                    validity = st.number_input(
                        "Validité de la proposition (heures)", min_value=1.0,
                        max_value=720.0, value=24.0, step=1.0,
                    )
                    if st.button("📥 Mettre en file (trade_proposals)"):
                        try:
                            with st.spinner("Mise en file sans ouverture Paper..."):
                                list(stream_workflow(Command(resume={"action": "queue", "valid_hours": validity}), config=config))
                        except (ValueError, RuntimeError) as error:
                            st.error(f"Mise en file refusée : {error}")
                        else:
                            st.rerun()

                modif = st.text_input("Demander une modification spécifique au Spécialiste :")
                if st.button("🔄 Envoyer la consigne de révision") and modif:
                    with st.spinner("Révision du plan par l'équipe..."):
                        list(stream_workflow(Command(resume=modif), config=config))
                    st.rerun()
            elif "queue_proposal" in snapshot.next:
                st.warning("La mise en file n'a pas abouti. Elle peut être réessayée sans ouvrir de position.")
                if st.button("Réessayer la mise en file"):
                    try:
                        list(stream_workflow(None, config=config))
                    except (ValueError, RuntimeError) as error:
                        st.error(f"Mise en file refusée : {error}")
                    else:
                        st.rerun()
        else:
            # Fin de workflow
            if vals.get("human_decision") == "APPROUVÉ":
                if vals.get("risk_decision") == "REJETÉ":
                    st.warning(
                        "🏁 Processus terminé avec dérogation humaine. "
                        "L'archive conserve la mention du rejet de l'audit de risque."
                    )
                else:
                    st.balloons()
                    st.success("🏁 Processus terminé avec succès. Le rapport est sécurisé dans la base SQLite.")
            elif vals.get("human_decision") == "ANNULÉ":
                st.error("🏁 Processus interrompu et annulé.")
            elif vals.get("human_decision") == "EN_FILE":
                st.success("🏁 Proposition en file, sans ouverture de position Paper.")
    else:
        st.info("👈 Configurez vos paramètres dans la barre latérale et lancez une nouvelle analyse pour démarrer.")