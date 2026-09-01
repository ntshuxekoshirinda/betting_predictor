import os
from datetime import datetime, timedelta
import psycopg2
from psycopg2.extras import RealDictCursor
from apscheduler.schedulers.background import BackgroundScheduler
from odds_api_client import OddsAPIClient
from ev_engine import ValuePredictorEngine

class MatchAwareCLVWorker:
    def __init__(self):
        self.db_url = os.getenv("DATABASE_URL")
        self.odds_client = OddsAPIClient()
        self.engine = ValuePredictorEngine()
        self.scheduler = BackgroundScheduler()

    def _get_connection(self):
        return psycopg2.connect(self.db_url, cursor_factory=RealDictCursor)

    def daily_fixture_sync(self):
        """Runs once daily: Checks if there are games today and schedules targeted odds calls."""
        odds_df = self.odds_client.fetch_live_epl_odds(regions="uk,eu")
        if odds_df.empty:
            return

        # Filter fixtures scheduled for today
        now = datetime.utcnow()
        today_fixtures = odds_df[odds_df['commence_time'].dt.date == now.date()] if 'commence_time' in odds_df.columns else odds_df

        if today_fixtures.empty:
            print("[Scheduler] No EPL matches scheduled today. Skipping odds polling.")
            return

        print(f"[Scheduler] Found {len(today_fixtures)} matches today. Scheduling targeted jobs.")

        # Trigger immediate evaluation for today's match window
        self.poll_and_log_value_bets(today_fixtures)
        self.resolve_closing_lines(today_fixtures)

    def poll_and_log_value_bets(self, odds_df=None):
        """Fetch live market odds and evaluate EV only when matches are active."""
        if odds_df is None or odds_df.empty:
            odds_df = self.odds_client.fetch_live_epl_odds(regions="uk,eu")

        if odds_df.empty:
            return

        if not self.engine.model_fitted:
            self.engine.train_model_from_db()

        insert_query = """
            INSERT INTO odds_snapshots 
            (fixture, home_team, away_team, bet_selection, placed_odds, model_prob, model_ev, recommended_stake)
            SELECT %s, %s, %s, %s, %s, %s, %s, %s
            WHERE NOT EXISTS (
                SELECT 1 FROM odds_snapshots 
                WHERE home_team = %s AND away_team = %s AND bet_selection = %s AND closing_odds IS NULL
            );
        """

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                for _, row in odds_df.iterrows():
                    try:
                        res = self.engine.predict_fixture_value(
                            row["home_team"], row["away_team"],
                            row["home_odds"], row["draw_odds"], row["away_odds"]
                        )
                        for selection in ["home", "draw", "away"]:
                            outcome = res[selection]
                            if outcome["is_value"]:
                                fixture_name = f"{row['home_team']} vs {row['away_team']}"
                                cur.execute(insert_query, (
                                    fixture_name, row["home_team"], row["away_team"],
                                    selection, outcome["odds"], outcome["prob"],
                                    outcome["ev"], outcome["recommended_stake"],
                                    row["home_team"], row["away_team"], selection
                                ))
                    except Exception as e:
                        print(f"[Worker Error] Fixture evaluation failed: {e}")
                conn.commit()

    def resolve_closing_lines(self, odds_df=None):
        """Lock in closing line odds at kickoff."""
        if odds_df is None or odds_df.empty:
            odds_df = self.odds_client.fetch_live_epl_odds(regions="uk,eu")

        if odds_df.empty:
            return

        update_query = """
            UPDATE odds_snapshots
            SET closing_odds = %s,
                clv_pct = (placed_odds / %s) - 1.0
            WHERE home_team = %s AND away_team = %s AND closing_odds IS NULL;
        """

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                for _, row in odds_df.iterrows():
                    cur.execute(update_query, (
                        row["home_odds"], row["home_odds"],
                        row["home_team"], row["away_team"]
                    ))
                conn.commit()

    def start(self):
        """Start scheduler with match-aware cron timing."""
        # Run fixture sync once every morning at 08:00 UTC
        self.scheduler.add_job(self.daily_fixture_sync, 'cron', hour=8, minute=0, id='daily_sync')
        
        # Backup polling on Saturday/Sunday afternoons during typical EPL game windows
        self.scheduler.add_job(
            self.daily_fixture_sync, 
            'cron', 
            day_of_week='sat,sun', 
            hour='12,14,17', 
            id='weekend_matchday_sync'
        )
        self.scheduler.start()