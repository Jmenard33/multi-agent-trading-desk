import unittest
from datetime import datetime, timezone

# On importe les éléments nécessaires depuis votre fichier principal
from agent_trader import (
    validate_trade_maths,
    format_trade_risk,
    SpecialistDecision,
    build_initial_state
)
from data_contracts import MarketDataPayload, MarketDataResult

class TestRiskManagerMaths(unittest.TestCase):
    
    def setUp(self):
        """Préparation de l'état du portefeuille avant chaque test."""
        self.state = build_initial_state()
        # On définit un portefeuille strict pour nos tests
        self.state["portfolio_limits"] = {"LOW": 0.50, "MEDIUM": 0.30, "HIGH": 0.20}
        self.state["portfolio_current"] = {"LOW": 0.40, "MEDIUM": 0.25, "HIGH": 0.10}
        self.state["ticker_symbol"] = "TEST"
        self.state["market_data_results"] = {
            "TEST": MarketDataResult(
                status="success",
                data=MarketDataPayload(
                    actif="TEST",
                    nom_entreprise="Test",
                    secteur="Test",
                    prix_cloture_jour=100.0,
                    volume_jour=1000,
                    plus_haut_52_semaines=120.0,
                    plus_bas_52_semaines=80.0,
                    ratio_pe=20.0,
                    data_timestamp=datetime.now(timezone.utc),
                    currency="USD",
                ),
            ).model_dump(mode="json")
        }

    def test_trade_long_valide(self):
        """Test un trade LONG parfait."""
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="LONG",
            entry_price=100.0,
            stop_loss=90.0,
            take_profit=120.0,  # Risque: 10, Gain: 20 => R:R de 2.0 (Validé)
            allocation_pct=0.05, # Demande 5% 
            risk_category="HIGH" # Portefeuille: 10% actuel + 5% = 15% (Max 20%, donc Validé)
        )
        is_valid, msg = validate_trade_maths(decision, self.state)
        self.assertTrue(is_valid, f"Devrait être valide, mais rejeté avec: {msg}")

    def test_trade_short_valide(self):
        """Test un trade SHORT parfait."""
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="SHORT",
            entry_price=100.0,
            stop_loss=110.0,
            take_profit=80.0, # Risque: 10, Gain: 20 => R:R de 2.0
            allocation_pct=0.05,
            risk_category="MEDIUM"
        )
        is_valid, msg = validate_trade_maths(decision, self.state)
        self.assertTrue(is_valid, f"Devrait être valide, mais rejeté avec: {msg}")

    def test_rejet_ratio_risque_rendement(self):
        """Test le rejet d'un plan qui ne rapporte pas assez par rapport au risque."""
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="LONG",
            entry_price=100.0,
            stop_loss=90.0,
            take_profit=110.0,  # Risque: 10, Gain: 10 => R:R de 1.0 (Rejeté car < 1.5)
            allocation_pct=0.05,
            risk_category="HIGH"
        )
        is_valid, msg = validate_trade_maths(decision, self.state)
        self.assertFalse(is_valid)
        self.assertIn("Ratio Risque/Rendement insuffisant", msg)

    def test_rejet_depassement_budget_risque(self):
        """Test le rejet si la poche macroéconomique déborde."""
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="LONG",
            entry_price=100.0,
            stop_loss=90.0,
            take_profit=120.0,
            allocation_pct=0.15, # Demande 15%
            risk_category="HIGH" # Actuel: 10% + 15% = 25% (Rejeté car Max est 20%)
        )
        is_valid, msg = validate_trade_maths(decision, self.state)
        self.assertFalse(is_valid)
        self.assertIn("Dépassement du budget de risque", msg)

    def test_plausibility_limits_long_short_boundaries_and_configuration(self):
        for side, stop, target in (("LONG", 99.0, 150.0), ("SHORT", 101.0, 50.0)):
            decision = SpecialistDecision(
                action="PLAN_FINAL", side=side, entry_price=100, stop_loss=stop,
                take_profit=target, allocation_pct=0.01, risk_category="HIGH",
            )
            with self.subTest(side=side, case="boundary"):
                self.assertTrue(validate_trade_maths(decision, self.state)[0])
            with self.subTest(side=side, case="stop"):
                tight_stop = 99.01 if side == "LONG" else 100.99
                valid, message = validate_trade_maths(
                    decision.model_copy(update={"stop_loss": tight_stop}), self.state
                )
                self.assertFalse(valid)
                self.assertIn("Distance du Stop Loss insuffisante", message)
            with self.subTest(side=side, case="target"):
                far_target = 150.01 if side == "LONG" else 49.99
                valid, message = validate_trade_maths(
                    decision.model_copy(update={"take_profit": far_target}), self.state
                )
                self.assertFalse(valid)
                self.assertIn("Distance du Take Profit excessive", message)
            with self.subTest(side=side, case="configured"):
                configured = {
                    **self.state, "min_stop_distance_pct": 0.005,
                    "max_target_distance_pct": 0.60,
                }
                tight_stop = 99.5 if side == "LONG" else 100.5
                far_target = 160.0 if side == "LONG" else 40.0
                self.assertTrue(validate_trade_maths(
                    decision.model_copy(update={"stop_loss": tight_stop, "take_profit": far_target}),
                    configured,
                )[0])
        for field in ("min_stop_distance_pct", "max_target_distance_pct"):
            for value in (0, -0.1, 1.1, float("nan"), None):
                with self.subTest(field=field, value=value):
                    valid, message = validate_trade_maths(decision, {**self.state, field: value})
                    self.assertFalse(valid)
                    self.assertIn(field, message)

    def test_nvda_plan_rejected_and_pocket_display_rounded(self):
        decision = SpecialistDecision(
            action="PLAN_FINAL", side="LONG", entry_price=127.52, stop_loss=126.3,
            take_profit=243.37, allocation_pct=0.05, risk_category="HIGH",
        )
        valid, message = validate_trade_maths(decision, self.state)
        self.assertFalse(valid)
        self.assertIn("Distance du Stop Loss insuffisante", message)
        self.state["portfolio_current"]["HIGH"] = 0.0499
        valid, message = validate_trade_maths(
            decision.model_copy(update={"allocation_pct": 0.2}), self.state
        )
        self.assertFalse(valid)
        self.assertIn("portant le total à 24.99%", message)

    def test_rejet_incoherence_prix_long(self):
        """Test le rejet si le Stop Loss est au-dessus du prix d'entrée en LONG."""
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="LONG",
            entry_price=100.0,
            stop_loss=110.0, # Erreur ici
            take_profit=120.0,
            allocation_pct=0.05,
            risk_category="LOW"
        )
        is_valid, msg = validate_trade_maths(decision, self.state)
        self.assertFalse(is_valid)
        self.assertIn("Incohérence LONG", msg)

    def test_rejet_parametres_manquants(self):
        """Test le rejet si le LLM a oublié de fournir des champs."""
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="LONG",
            entry_price=100.0
            # stop_loss, take_profit, etc. sont manquants
        )
        is_valid, msg = validate_trade_maths(decision, self.state)
        self.assertFalse(is_valid)
        self.assertIn("Paramètres obligatoires manquants", msg)

    def test_rejet_perte_economique_superieure_a_la_limite(self):
        """Test le rejet si le stop-loss représente plus de 2% du capital."""
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="LONG",
            entry_price=100.0,
            stop_loss=70.0,
            take_profit=150.0,
            allocation_pct=0.10,
            risk_category="LOW"
        )
        is_valid, msg = validate_trade_maths(decision, self.state)
        self.assertFalse(is_valid)
        self.assertIn("Perte de stress au Stop-Loss trop élevée", msg)

    def test_limite_max_trade_loss_pct_acceptee_a_la_frontiere(self):
        """Test l'égalité au plafond sans coûts ni buffers."""
        self.state["round_trip_fee_pct"] = 0
        self.state["slippage_per_execution_pct"] = 0
        self.state["stop_gap_buffer_pct"] = 0
        self.state["foreign_currency_buffer_pct"] = 0
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="LONG",
            entry_price=100.0,
            stop_loss=80.0,
            take_profit=140.0,
            allocation_pct=0.10,
            risk_category="LOW"
        )
        is_valid, msg = validate_trade_maths(decision, self.state)
        self.assertTrue(is_valid, f"Devrait être valide à la limite, mais rejeté avec: {msg}")

    def test_limite_max_trade_loss_pct_invalide(self):
        """Test le rejet si la limite globale n'est pas valide."""
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="LONG",
            entry_price=100.0,
            stop_loss=95.0,
            take_profit=110.0,
            allocation_pct=0.05,
            risk_category="LOW"
        )
        self.state["max_trade_loss_pct"] = float("nan")
        is_valid, msg = validate_trade_maths(decision, self.state)
        self.assertFalse(is_valid)
        self.assertIn("max_trade_loss_pct", msg)

    def test_affichage_risque_au_stop_loss(self):
        """Test que le détail d'affichage inclut coûts et exposition FX."""
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="LONG",
            entry_price=100.0,
            stop_loss=80.0,
            take_profit=140.0,
            allocation_pct=0.10,
            risk_category="LOW"
        )
        risk_summary = format_trade_risk(decision, self.state)
        self.assertIn("Distance entrée/Stop-Loss : 20.00%", risk_summary)
        self.assertIn("Buffer gap adverse : 0.50%", risk_summary)
        self.assertIn("Slippage aller-retour estimé : 0.10%", risk_summary)
        self.assertIn("Frais aller-retour estimés : 0.20%", risk_summary)
        self.assertIn("Buffer FX (USD/EUR) : 1.00%", risk_summary)
        self.assertIn("Perte de stress estimée : 2.18% du capital total", risk_summary)
        self.assertIn("Limite stricte autorisée : 2.00%", risk_summary)

    def test_rejet_si_couts_font_depasse_le_plafond(self):
        """Test le rejet d'un risque brut sous le plafond mais trop élevé avec les coûts."""
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="LONG",
            entry_price=100.0,
            stop_loss=80.5,
            take_profit=140.0,
            allocation_pct=0.10,
            risk_category="LOW",
        )
        is_valid, msg = validate_trade_maths(decision, self.state)
        self.assertFalse(is_valid)
        self.assertIn("Perte de stress au Stop-Loss trop élevée", msg)

    def test_rejet_du_levier(self):
        decision = SpecialistDecision(
            action="PLAN_FINAL",
            side="LONG",
            entry_price=100.0,
            stop_loss=90.0,
            take_profit=120.0,
            allocation_pct=0.05,
            leverage=2.0,
            risk_category="LOW",
        )
        is_valid, msg = validate_trade_maths(decision, self.state)
        self.assertFalse(is_valid)
        self.assertIn("Le levier n'est pas pris en charge", msg)

if __name__ == '__main__':
    unittest.main(verbosity=2)