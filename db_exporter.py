import os
import logging
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.dialects.postgresql import insert
from typing import List, Dict

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()

# Read DB URL securely
DATABASE_URL = os.getenv("DATABASE_URL")


class PostgresIngestionPipeline:
    def __init__(self, db_url: str = None):
        """
        Uses DATABASE_URL from environment if not explicitly passed.
        Format: postgresql://user:password@host:port/dbname?sslmode=require
        """
        self.db_url = db_url or DATABASE_URL
        if not self.db_url:
            raise ValueError("DATABASE_URL is missing. Please verify your .env file.")
        
        self.engine = create_engine(self.db_url, pool_pre_ping=True)

    def initialize_tables(self):
        """Creates table schemas with Primary Keys and Constraints to enable Upserts."""
        schema_sql = """
        -- 1. Matches Table
        CREATE TABLE IF NOT EXISTS epl_matches (
            match_id INT PRIMARY KEY,
            is_result BOOLEAN,
            match_datetime TIMESTAMP WITH TIME ZONE,
            home_team VARCHAR(100),
            away_team VARCHAR(100),
            home_goals INT,
            away_goals INT,
            home_xg FLOAT,
            away_xg FLOAT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        -- 2. Player Aggregates Table
        CREATE TABLE IF NOT EXISTS epl_player_season_stats (
            player_id INT,
            season INT,
            player_name VARCHAR(150),
            team_title VARCHAR(100),
            games INT,
            time INT,
            goals INT,
            xg FLOAT,
            assists INT,
            xa FLOAT,
            shots INT,
            key_passes INT,
            shots_per_90 FLOAT,
            xg_per_90 FLOAT,
            PRIMARY KEY (player_id, season)
        );

        -- 3. Shot Events Table
        CREATE TABLE IF NOT EXISTS epl_shots (
            shot_id INT PRIMARY KEY,
            match_id INT REFERENCES epl_matches(match_id) ON DELETE CASCADE,
            player VARCHAR(150),
            minute INT,
            result VARCHAR(50),
            x_coord FLOAT,
            y_coord FLOAT,
            xg FLOAT,
            shot_type VARCHAR(50),
            situation VARCHAR(50)
        );

        -- 4. Entity Mapping Table (Bookie String -> Standard Name)
        CREATE TABLE IF NOT EXISTS team_mappings (
            raw_name VARCHAR(100) PRIMARY KEY,
            standard_name VARCHAR(100) NOT NULL
        );

        -- Seed default Premier League team string variations
        INSERT INTO team_mappings (raw_name, standard_name) VALUES
        ('MAN CITY', 'Manchester City'),
        ('MAN UTD', 'Manchester United'),
        ('MANCHESTER UTD', 'Manchester United'),
        ('SPURS', 'Tottenham'),
        ('TOTTENHAM HOTSPUR', 'Tottenham'),
        ('NEWCASTLE UTD', 'Newcastle United'),
        ('LEICESTER', 'Leicester'),
        ('WOLVES', 'Wolverhampton Wanderers'),
        ('WEST HAM', 'West Ham'),
        ('BRIGHTON', 'Brighton'),
        ('FOREST', 'Nottingham Forest'),
        ('NOTTINGHAM', 'Nottingham Forest')
        ON CONFLICT (raw_name) DO NOTHING;
        """
        with self.engine.begin() as conn:
            conn.execute(text(schema_sql))
        logger.info("Database schemas and mapping tables initialized successfully.")

    @staticmethod
    def _create_upsert_method(index_elements: List[str]):
        """
        Generates a custom Pandas to_sql callable using PostgreSQL ON CONFLICT (DO NOTHING)
        to prevent primary key duplication errors on re-ingestion.
        """
        def method(table, conn, keys, data_iter):
            data = [dict(zip(keys, row)) for row in data_iter]
            stmt = (
                insert(table.table)
                .values(data)
                .on_conflict_do_nothing(index_elements=index_elements)
            )
            result = conn.execute(stmt)
            return result.rowcount
        return method

    def save_matches(self, df: pd.DataFrame):
        """Saves or updates match records."""
        if df.empty:
            logger.warning("Matches DataFrame is empty. Skipping save.")
            return

        rename_map = {
            "match_id": "match_id",
            "isResult": "is_result",
            "datetime": "match_datetime",
            "home_team": "home_team",
            "away_team": "away_team",
            "home_goals": "home_goals",
            "away_goals": "away_goals",
            "home_xG": "home_xg",
            "away_xG": "away_xg"
        }
        
        clean_df = df[list(rename_map.keys())].rename(columns=rename_map)

        clean_df.to_sql(
            name="epl_matches",
            con=self.engine,
            if_exists="append",
            index=False,
            method=self._create_upsert_method(index_elements=["match_id"])
        )
        logger.info(f"Saved {len(clean_df)} match records to Neon.")

    def save_player_stats(self, df: pd.DataFrame, season: int):
        """Saves or updates player aggregates."""
        if df.empty:
            logger.warning("Player stats DataFrame is empty. Skipping save.")
            return

        df = df.copy()
        df["season"] = season
        
        rename_map = {
            "id": "player_id",
            "season": "season",
            "player_name": "player_name",
            "team_title": "team_title",
            "games": "games",
            "time": "time",
            "goals": "goals",
            "xG": "xg",
            "assists": "assists",
            "xA": "xa",
            "shots": "shots",
            "key_passes": "key_passes",
            "shots_per_90": "shots_per_90",
            "xG_per_90": "xg_per_90"
        }
        
        clean_df = df[list(rename_map.keys())].rename(columns=rename_map)

        clean_df.to_sql(
            name="epl_player_season_stats",
            con=self.engine,
            if_exists="append",
            index=False,
            method=self._create_upsert_method(index_elements=["player_id", "season"])
        )
        logger.info(f"Saved {len(clean_df)} player statistical records to Neon.")

    def save_shots(self, df: pd.DataFrame):
        """Saves shot event maps."""
        if df.empty:
            logger.warning("Shots DataFrame is empty. Skipping save.")
            return

        rename_map = {
            "id": "shot_id",
            "match_id": "match_id",
            "player": "player",
            "minute": "minute",
            "result": "result",
            "X": "x_coord",
            "Y": "y_coord",
            "xG": "xg",
            "shotType": "shot_type",
            "situation": "situation"
        }
        
        clean_df = df[list(rename_map.keys())].rename(columns=rename_map)

        clean_df.to_sql(
            name="epl_shots",
            con=self.engine,
            if_exists="append",
            index=False,
            method=self._create_upsert_method(index_elements=["shot_id"])
        )
        logger.info(f"Saved {len(clean_df)} shot map events to Neon.")


if __name__ == "__main__":
    # Standalone execution to initialize schema in Neon
    pipeline = PostgresIngestionPipeline()
    pipeline.initialize_tables()
    print("Schema setup completed successfully.")