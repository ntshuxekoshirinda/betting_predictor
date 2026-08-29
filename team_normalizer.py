import os
import logging
import pandas as pd
from sqlalchemy import create_engine
from rapidfuzz import process, fuzz
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

class TeamNameNormalizer:
    def __init__(self, db_url: str = None, cutoff_score: float = 70.0):
        """
        :param db_url: Database connection string.
        :param cutoff_score: Minimum similarity score (0-100) to consider a match valid.
        """
        self.db_url = db_url or os.getenv("DATABASE_URL")
        self.cutoff_score = cutoff_score
        self.canonical_teams = self._fetch_canonical_teams()

    def _fetch_canonical_teams(self) -> list:
        """Fetches unique team names directly from the Neon DB matches table."""
        if not self.db_url:
            logger.warning("No DATABASE_URL provided. Normalizer initialized with empty targets.")
            return []

        engine = create_engine(self.db_url)
        query = """
            SELECT DISTINCT home_team AS team FROM epl_matches 
            UNION 
            SELECT DISTINCT away_team AS team FROM epl_matches;
        """
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
        
        teams = df["team"].dropna().tolist()
        logger.info(f"Loaded {len(teams)} canonical team names from Neon DB.")
        return teams

    def normalize(self, raw_name: str) -> str:
        """
        Matches a raw API team name against canonical DB names.
        Returns the DB string if score >= cutoff_score, else returns raw_name.
        """
        if not raw_name or not self.canonical_teams:
            return raw_name

        # RapidFuzz WRatio handles case sensitivity, abbreviations, and word order differences
        match = process.extractOne(
            raw_name, 
            self.canonical_teams, 
            scorer=fuzz.WRatio
        )

        if match:
            best_match, score, _ = match
            if score >= self.cutoff_score:
                return best_match
            else:
                logger.warning(f"Low match score ({score:.1f}) for '{raw_name}'. Best candidate: '{best_match}'.")
        
        return raw_name