# main_test.py
from ev_engine import ValuePredictorEngine

def run_pipeline():
    BANKROLL = 1000.00         # Total starting bankroll
    KELLY_FRACTION = 0.25      # Quarter-Kelly for risk mitigation

    print("--- 1. INITIALIZING Predictor Engine ---")
    engine = ValuePredictorEngine(bankroll=BANKROLL, kelly_fraction=KELLY_FRACTION)
    
    if not engine.train_model_from_db():
        print("Training failed.")
        return

    # Sample market fixtures
    sample_fixtures = [
        {"home": "Arsenal", "away": "Chelsea", "home_odds": 2.10, "draw_odds": 3.40, "away_odds": 3.80},
        {"home": "Manchester City", "away": "Liverpool", "home_odds": 1.95, "draw_odds": 3.60, "away_odds": 4.20},
    ]

    print(f"\n--- 2. VALUE & STAKE ANALYSIS (Bankroll: R{BANKROLL:.2f} | Quarter-Kelly: {KELLY_FRACTION*100:.0f}%) ---")
    
    for match in sample_fixtures:
        res = engine.predict_fixture_value(
            match["home"], match["away"], match["home_odds"], match["draw_odds"], match["away_odds"]
        )
        
        print(f"\n================ {res['fixture'].upper()} ================")
        for key in ["home", "draw", "away"]:
            out = res[key]
            value_tag = "🔥 +EV (VALUE FOUND)" if out["is_value"] else "❌ No Value"
            
            print(f"[{out['outcome']}]")
            print(f"  Model Prob : {out['prob']*100:.1f}% | Bookie Odds: {out['odds']}")
            print(f"  EV         : {out['ev']:+.4f} -> {value_tag}")
            
            if out["is_value"]:
                print(f"  Full Kelly : {out['full_kelly_pct']}% of bankroll")
                print(f"  Q-Kelly    : {out['fractional_kelly_pct']}% of bankroll")
                print(f"  👉 STAKE   : R{out['recommended_stake']:.2f}")
            else:
                print("  👉 STAKE   : R0.00")

if __name__ == "__main__":
    run_pipeline()