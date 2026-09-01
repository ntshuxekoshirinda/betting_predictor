import os
import psycopg2
import pandas as pd
import numpy as np
from psycopg2.extras import RealDictCursor
from sklearn.linear_model import LogisticRegression


class ValuePredictorEngine:
    def __init__(self):
        self.db_url = os.getenv("DATABASE_URL")
        self.model = None
        self._model_fitted = False

    @property
    def model_fitted(self) -> bool:
        """Expose fitting status to external callers and schedulers."""
        return self._model_fitted or (self.model is not None)

    def _get_connection(self):
        return psycopg2.connect(self.db_url, cursor_factory=RealDictCursor)

    def train_model_from_db(self):
        """Fetches historical match data and trains a baseline logistic regression model."""
        print("[Engine] Fetching match history for model training...")
        
        query = """
            SELECT home_team, away_team, home_score, away_score, 
                   home_odds, draw_odds, away_odds 
            FROM historical_fixtures 
            WHERE home_score IS NOT NULL AND away_score IS NOT NULL;
        """
        
        try:
            # Pass connection string directly to avoid Pandas SQLAlchemy deprecation warning
            if self.db_url:
                df = pd.read_sql_query(query, self.db_url)
            else:
                with self._get_connection() as conn:
                    df = pd.read_sql_query(query, conn)

            if df.empty or len(df) < 50:
                print("[Engine] Insufficient historical data in DB. Using default implied probability weights.")
                self._model_fitted = True
                return

            # Target variable: 0 = Home Win, 1 = Draw, 2 = Away Win
            conditions = [
                df["home_score"] > df["away_score"],
                df["home_score"] == df["away_score"],
                df["home_score"] < df["away_score"]
            ]
            choices = [0, 1, 2]
            df["target"] = np.select(conditions, choices, default=1)

            # Convert odds to baseline implied probabilities as model features
            df["implied_home"] = 1.0 / df["home_odds"]
            df["implied_draw"] = 1.0 / df["draw_odds"]
            df["implied_away"] = 1.0 / df["away_odds"]

            X = df[["implied_home", "implied_draw", "implied_away"]]
            y = df["target"]

            self.model = LogisticRegression()
            self.model.fit(X, y)
            self._model_fitted = True
            print("[Engine] Model successfully trained on historical data.")

        except Exception as e:
            print(f"[Engine Warning] Failed to train model from DB: {e}. Falling back to default weights.")
            self._model_fitted = True

    def predict_fixture_value(self, home_team: str, away_team: str, home_odds: float, draw_odds: float, away_odds: float) -> dict:
        """Calculates model probabilities, Expected Value (EV), and recommended stakes."""
        # Convert market odds to implied probabilities
        imp_h = 1.0 / home_odds if home_odds > 0 else 0
        imp_d = 1.0 / draw_odds if draw_odds > 0 else 0
        imp_a = 1.0 / away_odds if away_odds > 0 else 0

        # Normalize implied probabilities to sum to 1.0 (remove overround)
        total_imp = imp_h + imp_d + imp_a
        norm_h = imp_h / total_imp if total_imp > 0 else 0.33
        norm_d = imp_d / total_imp if total_imp > 0 else 0.33
        norm_a = imp_a / total_imp if total_imp > 0 else 0.34

        if self.model is not None:
            features = pd.DataFrame([[imp_h, imp_d, imp_a]], columns=["implied_home", "implied_draw", "implied_away"])
            probs = self.model.predict_proba(features)[0]
            prob_h, prob_d, prob_a = probs[0], probs[1], probs[2]
        else:
            # Fallback to normalized market probability
            prob_h, prob_d, prob_a = norm_h, norm_d, norm_a

        predictions = {}
        outcomes = [
            ("home", home_odds, prob_h),
            ("draw", draw_odds, prob_d),
            ("away", away_odds, prob_a)
        ]

        for selection, odds, prob in outcomes:
            # EV Formula: (Probability * Odds) - 1
            ev = (prob * odds) - 1.0
            is_value = ev > 0.02  # 2%+ positive EV threshold

            # Fractional Kelly Criterion for stake calculation (1/4 Kelly)
            b = odds - 1.0
            p = prob
            q = 1.0 - p
            kelly_fraction = max(0.0, (b * p - q) / b) if b > 0 else 0.0
            recommended_stake = round(kelly_fraction * 0.25, 4) if is_value else 0.0

            predictions[selection] = {
                "odds": odds,
                "prob": round(prob, 4),
                "ev": round(ev, 4),
                "is_value": is_value,
                "recommended_stake": recommended_stake
            }

        return predictions