import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


class DixonColesModel:
    def __init__(self):
        self.teams = []
        self.params = {}
        self.home_advantage = 0.0
        self.rho = 0.0

    @staticmethod
    def _tau(x: int, y: int, home_rate: float, away_rate: float, rho: float) -> float:
        """Tau correction factor for low-scoring matches (0-0, 1-0, 0-1, 1-1)."""
        if x == 0 and y == 0:
            return 1.0 - (home_rate * away_rate * rho)
        elif x == 1 and y == 0:
            return 1.0 + (home_rate * rho)
        elif x == 0 and y == 1:
            return 1.0 + (away_rate * rho)
        elif x == 1 and y == 1:
            return 1.0 - rho
        else:
            return 1.0

    def _log_likelihood(self, params: np.ndarray, matches: pd.DataFrame) -> float:
        """Calculates negative log-likelihood to be minimized by Scipy."""
        num_teams = len(self.teams)
        attack = dict(zip(self.teams, params[:num_teams]))
        defense = dict(zip(self.teams, params[num_teams:2 * num_teams]))
        home_adv = params[2 * num_teams]
        rho = params[2 * num_teams + 1]

        log_lik = 0.0
        for _, row in matches.iterrows():
            home, away = row["home_team"], row["away_team"]
            h_goals, a_goals = int(row["home_goals"]), int(row["away_goals"])

            # Calculate expected goals (lambda and mu)
            lambda_home = np.exp(attack[home] + defense[away] + home_adv)
            mu_away = np.exp(attack[away] + defense[home])

            # Calculate probability of observed scoreline
            prob_home = poisson.pmf(h_goals, lambda_home)
            prob_away = poisson.pmf(a_goals, mu_away)
            tau = self._tau(h_goals, a_goals, lambda_home, mu_away, rho)

            match_prob = tau * prob_home * prob_away
            if match_prob > 0:
                log_lik += np.log(match_prob)

        return -log_lik

    def fit(self, matches: pd.DataFrame):
        """Fits attack, defense, home advantage, and rho parameters using Maximum Likelihood Estimation."""
        self.teams = sorted(list(set(matches["home_team"]).union(set(matches["away_team"]))))
        num_teams = len(self.teams)

        # Initial Parameter Guesses: Attack=0, Defense=0, Home Advantage=0.2, Rho=0.0
        init_params = np.concatenate([
            np.zeros(num_teams),
            np.zeros(num_teams),
            [0.2],
            [-0.05]
        ])

        # Constraint: Sum of attack parameters = 0 (Identifiability constraint)
        constraints = ({
            'type': 'eq',
            'fun': lambda p: np.sum(p[:num_teams])
        })

        # Bounds: Rho constrained between -0.15 and 0.15 to prevent invalid probabilities
        bounds = [(None, None)] * (2 * num_teams + 1) + [(-0.15, 0.15)]

        res = minimize(
            self._log_likelihood,
            init_params,
            args=(matches,),
            method='SLSQP',
            constraints=constraints,
            bounds=bounds
        )

        if not res.success:
            raise RuntimeError(f"Optimization failed: {res.message}")

        # Extract parameters
        self.params["attack"] = dict(zip(self.teams, res.x[:num_teams]))
        self.params["defense"] = dict(zip(self.teams, res.x[num_teams:2 * num_teams]))
        self.home_advantage = res.x[2 * num_teams]
        self.rho = res.x[2 * num_teams + 1]

    def predict_score_matrix(self, home_team: str, away_team: str, max_goals: int = 6) -> np.ndarray:
        """Returns a matrix of score probabilities up to max_goals x max_goals."""
        lambda_home = np.exp(self.params["attack"][home_team] + self.params["defense"][away_team] + self.home_advantage)
        mu_away = np.exp(self.params["attack"][away_team] + self.params["defense"][home_team])

        matrix = np.zeros((max_goals + 1, max_goals + 1))
        for h in range(max_goals + 1):
            for a in range(max_goals + 1):
                tau = self._tau(h, a, lambda_home, mu_away, self.rho)
                matrix[h, a] = tau * poisson.pmf(h, lambda_home) * poisson.pmf(a, mu_away)

        return matrix

    def predict_probabilities(self, home_team: str, away_team: str) -> dict:
        """Extracts 1X2, Over/Under 2.5, and BTTS probabilities from the score matrix."""
        matrix = self.predict_score_matrix(home_team, away_team)

        home_win = float(np.sum(np.tril(matrix, -1)))
        draw = float(np.sum(np.diag(matrix)))
        away_win = float(np.sum(np.triu(matrix, 1)))

        # Over/Under 2.5 Goals
        total_goals_grid = np.fromfunction(lambda i, j: i + j, matrix.shape)
        over_25 = float(np.sum(matrix[total_goals_grid > 2.5]))
        under_25 = 1.0 - over_25

        # Both Teams To Score (BTTS)
        btts_yes = float(np.sum(matrix[1:, 1:]))

        return {
            "expected_goals": {
                "home": float(np.exp(self.params["attack"][home_team] + self.params["defense"][away_team] + self.home_advantage)),
                "away": float(np.exp(self.params["attack"][away_team] + self.params["defense"][home_team]))
            },
            "probabilities": {
                "1X2": {"home_win": home_win, "draw": draw, "away_win": away_win},
                "goals": {"over_2_5": over_25, "under_2_5": under_25},
                "btts": {"yes": btts_yes, "no": 1.0 - btts_yes}
            }
        }


if __name__ == "__main__":
    # Synthetic dataset for validation
    data = pd.DataFrame([
        {"home_team": "Arsenal", "away_team": "Chelsea", "home_goals": 2, "away_goals": 1},
        {"home_team": "Liverpool", "away_team": "Arsenal", "home_goals": 1, "away_goals": 1},
        {"home_team": "Chelsea", "away_team": "Liverpool", "home_goals": 0, "away_goals": 2},
        {"home_team": "Arsenal", "away_team": "Liverpool", "home_goals": 3, "away_goals": 1},
        {"home_team": "Chelsea", "away_team": "Arsenal", "home_goals": 1, "away_goals": 2},
    ])

    model = DixonColesModel()
    model.fit(data)

    probs = model.predict_probabilities("Arsenal", "Chelsea")
    print("\n--- DIXON-COLES PREDICTION METRICS ---")
    print(f"Expected Goals: Arsenal ({probs['expected_goals']['home']:.2f}) vs Chelsea ({probs['expected_goals']['away']:.2f})")
    print(f"1X2 Probabilities: Home Win: {probs['probabilities']['1X2']['home_win']:.1%}, Draw: {probs['probabilities']['1X2']['draw']:.1%}, Away Win: {probs['probabilities']['1X2']['away_win']:.1%}")
    print(f"Over 2.5 Goals: {probs['probabilities']['goals']['over_2_5']:.1%}")
    print(f"BTTS Yes: {probs['probabilities']['btts']['yes']:.1%}")