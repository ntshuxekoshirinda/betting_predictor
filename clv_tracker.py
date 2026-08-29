import os
import psycopg2
from psycopg2.extras import RealDictCursor

class CLVTracker:
    def __init__(self, db_url: str = None):
        self.db_url = db_url or os.getenv("DATABASE_URL")

    def _get_connection(self):
        return psycopg2.connect(self.db_url, cursor_factory=RealDictCursor)

    def log_bet_snapshot(self, fixture: str, home_team: str, away_team: str, 
                         bet_selection: str, placed_odds: float, 
                         model_prob: float, model_ev: float, stake: float) -> int:
        """Logs an active value bet snapshot before kickoff."""
        query = """
            INSERT INTO odds_snapshots 
            (fixture, home_team, away_team, bet_selection, placed_odds, model_prob, model_ev, recommended_stake)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id;
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (fixture, home_team, away_team, bet_selection, placed_odds, model_prob, model_ev, stake))
                bet_id = cur.fetchone()['id']
                conn.commit()
                return bet_id

    def update_closing_line(self, snapshot_id: int, closing_odds: float, result: str = "PENDING"):
        """Updates closing line odds and calculates CLV percentage."""
        query = """
            UPDATE odds_snapshots
            SET closing_odds = %s,
                clv_pct = (%s / closing_odds) - 1.0,
                outcome_result = %s
            WHERE id = %s;
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (closing_odds, closing_odds, result, snapshot_id))
                conn.commit()

    def get_clv_metrics(self) -> dict:
        """Retrieves aggregated CLV performance metrics."""
        query = """
            SELECT 
                COUNT(*) as total_bets,
                AVG(clv_pct) * 100 as avg_clv_pct,
                COUNT(CASE WHEN clv_pct > 0 THEN 1 END) as positive_clv_count,
                AVG(model_ev) * 100 as avg_expected_ev
            FROM odds_snapshots
            WHERE closing_odds IS NOT NULL;
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query)
                row = cur.fetchone()
                
                total = row['total_bets'] or 0
                pos_clv = row['positive_clv_count'] or 0
                
                return {
                    "total_logged_bets": total,
                    "avg_clv_percentage": round(float(row['avg_clv_pct'] or 0.0), 2),
                    "beat_closing_line_rate": round((pos_clv / total * 100), 2) if total > 0 else 0.0,
                    "avg_expected_ev": round(float(row['avg_expected_ev'] or 0.0), 2)
                }