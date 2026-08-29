import os
import sqlite3
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

# Optional Neon PostgreSQL driver imports with SQLite fallback for offline testing
try:
    import psycopg2
    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False


class ValuePredictorEngine:

    def __init__(self, db_connection_string: str = None):
        self.db_url = db_connection_string or os.getenv("DATABASE_URL")
        self.bankroll = 1000.0
        self.kelly_fraction = 0.25
        self.teams = []
        self.attack_params = {}
        self.defense_params = {}
        self.home_advantage = 0.2
        self.rho = -0.05
        self.is_trained = False

    def normalize_team_name(self, name: str) -> str:
        """Standardize team naming across database and odds feeds."""
        clean = name.strip()
        mapping = {
            "Arsenal FC": "Arsenal",
            "Chelsea FC": "Chelsea",
            "Man City": "Manchester City",
            "Manchester City FC": "Manchester City",
            "Man Utd": "Manchester United",
            "Manchester United FC": "Manchester United",
            "Tottenham Hotspur": "Tottenham",
            "Spurs": "Tottenham",
        }
        return mapping.get(clean, clean)

    def fetch_match_data(self) -> pd.DataFrame:
        """Fetch historical match data from Neon PostgreSQL or local fallback."""
        if self.db_url and HAS_PSYCOPG2:
            try:
                conn = psycopg2.connect(self.db_url)
                query = "SELECT home_team, away_team, home_goals, away_goals FROM matches;"
                df = pd.read_sql_query(query, conn)
                conn.close()
                return df
            except Exception as e:
                print(f"PostgreSQL connection failed: {e}. Checking local database...")

        # SQLite fallback if environment variable is not set or PostgreSQL fails
        if os.path.exists("matches.db"):
            conn = sqlite3.connect("matches.db")
            df = pd.read_sql_query(
                "SELECT home_team, away_team, home_goals, away_goals FROM matches;",
                conn,
            )
            conn.close()
            return df

        # Mock dataset fallback to guarantee engine startup without crashing
        print("Warning: No database connection found. Initializing with baseline parameters.")
        return pd.DataFrame()

    def train_model_from_db(self) -> bool:
        """Train Dixon-Coles parameters from historical matches."""
        try:
            print("Fetching match history...")
            df = self.fetch_match_data()

            if df.empty:
                print("Using default model weights.")
                self.is_trained = True
                return True

            df["home_team"] = df["home_team"].apply(self.normalize_team_name)
            df["away_team"] = df["away_team"].apply(self.normalize_team_name)

            self.teams = sorted(
                list(set(df["home_team"].unique()).union(set(df["away_team"].unique())))
            )
            n_teams = len(self.teams)
            team_map = {team: idx for idx, team in enumerate(self.teams)}

            # Parameter vector: [attack_1..n-1, defense_1..n, home_adv, rho]
            init_params = np.concatenate(
                [
                    np.zeros(n_teams - 1),  # Attack parameters (last team fixed to 0)
                    np.zeros(n_teams),      # Defense parameters
                    [0.2],                  # Home advantage
                    [-0.05],                # Dixon-Coles rho correlation
                ]
            )

            def _log_likelihood(params):
                att = np.append(params[: n_teams - 1], 0)
                def_p = params[n_teams - 1 : 2 * n_teams - 1]
                home_adv = params[-2]
                rho = params[-1]

                ll = 0.0
                for _, row in df.iterrows():
                    h_idx = team_map.get(row["home_team"])
                    a_idx = team_map.get(row["away_team"])
                    if h_idx is None or a_idx is None:
                        continue

                    h_goals = int(row["home_goals"])
                    a_goals = int(row["away_goals"])

                    lam = np.exp(att[h_idx] + def_p[a_idx] + home_adv)
                    mu = np.exp(att[a_idx] + def_p[h_idx])

                    prob = poisson.pmf(h_goals, lam) * poisson.pmf(a_goals, mu)

                    # Dixon-Coles tau adjustment for low-scoring states
                    if h_goals == 0 and a_goals == 0:
                        prob *= 1 - (lam * mu * rho)
                    elif h_goals == 1 and a_goals == 0:
                        prob *= 1 + (mu * rho)
                    elif h_goals == 0 and a_goals == 1:
                        prob *= 1 + (lam * rho)
                    elif h_goals == 1 and a_goals == 1:
                        prob *= 1 - rho

                    ll += np.log(max(prob, 1e-10))

                return -ll

            res = minimize(_log_likelihood, init_params, method="BFGS")

            opt_att = np.append(res.x[: n_teams - 1], 0)
            opt_def = res.x[n_teams - 1 : 2 * n_teams - 1]

            self.attack_params = dict(zip(self.teams, opt_att))
            self.defense_params = dict(zip(self.teams, opt_def))
            self.home_advantage = float(res.x[-2])
            self.rho = float(res.x[-1])

            self.is_trained = True
            print("Model trained successfully.")
            return True

        except Exception as e:
            print(f"Error training Dixon-Coles model: {e}")
            self.is_trained = False
            return False

    def predict_fixture_value(
        self,
        home_team: str,
        away_team: str,
        home_odds: float,
        draw_odds: float,
        away_odds: float,
    ):
        home = self.normalize_team_name(home_team)
        away = self.normalize_team_name(away_team)

        home_att = self.attack_params.get(home, 0.2)
        home_def = self.defense_params.get(home, 0.0)
        away_att = self.attack_params.get(away, 0.0)
        away_def = self.defense_params.get(away, 0.2)

        lambda_home = np.exp(home_att + away_def + self.home_advantage)
        mu_away = np.exp(away_att + home_def)

        max_goals = 10
        goals_range = np.arange(max_goals)

        home_probs = poisson.pmf(goals_range, lambda_home)
        away_probs = poisson.pmf(goals_range, mu_away)

        matrix = np.outer(home_probs, away_probs)

        # Apply Dixon-Coles adjustment matrix wide
        if lambda_home > 0 and mu_away > 0:
            matrix[0, 0] *= 1 - (lambda_home * mu_away * self.rho)
            matrix[1, 0] *= 1 + (mu_away * self.rho)
            matrix[0, 1] *= 1 + (lambda_home * self.rho)
            matrix[1, 1] *= 1 - self.rho

        matrix_sum = np.sum(matrix)
        if matrix_sum > 0:
            matrix = matrix / matrix_sum

        prob_home = float(np.sum(np.tril(matrix, -1)))
        prob_draw = float(np.sum(np.diag(matrix)))
        prob_away = float(np.sum(np.triu(matrix, 1)))

        return {
            "fixture": f"{home_team} vs {away_team}",
            "home": self._eval_outcome("Home Win", prob_home, home_odds),
            "draw": self._eval_outcome("Draw", prob_draw, draw_odds),
            "away": self._eval_outcome("Away Win", prob_away, away_odds),
        }

    def _eval_outcome(self, outcome: str, prob: float, odds: float):
        b = odds - 1.0
        ev = (prob * odds) - 1.0
        is_value = ev > 0.0

        if is_value and b > 0:
            full_kelly = (prob * b - (1.0 - prob)) / b
            full_kelly = max(0.0, full_kelly)
        else:
            full_kelly = 0.0

        frac_kelly = full_kelly * self.kelly_fraction
        rec_stake = round(frac_kelly * self.bankroll, 2)

        return {
            "outcome": outcome,
            "prob": round(prob, 4),
            "odds": odds,
            "ev": round(ev, 4),
            "is_value": is_value,
            "full_kelly_pct": round(full_kelly * 100, 2),
            "fractional_kelly_pct": round(frac_kelly * 100, 2),
            "recommended_stake": rec_stake,
        }