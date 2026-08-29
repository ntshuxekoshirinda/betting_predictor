import asyncio
import logging
import aiohttp
import pandas as pd
from typing import Dict, Tuple
from understat import Understat

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class EPLDataPipeline:
    def __init__(self, season: int = 2025):
        """
        Initialize the pipeline for a specific season year (e.g., 2025 for 2025/2026).
        """
        self.league_name = "epl"
        self.season = season

    async def fetch_league_results(self, session: aiohttp.ClientSession) -> pd.DataFrame:
        """Fetches all match results and xG summaries for the season."""
        understat = Understat(session)
        logger.info(f"Fetching {self.league_name.upper()} match results for season {self.season}...")
        
        results = await understat.get_league_results(self.league_name, self.season)
        df = pd.DataFrame(results)
        
        if df.empty:
            logger.warning("No match data returned.")
            return df

        # Flatten nested home/away dictionary objects
        df["home_team"] = df["h"].apply(lambda x: x["title"])
        df["away_team"] = df["a"].apply(lambda x: x["title"])
        df["home_goals"] = df["goals"].apply(lambda x: int(x["h"]))
        df["away_goals"] = df["goals"].apply(lambda x: int(x["a"]))
        df["home_xG"] = df["xG"].apply(lambda x: float(x["h"]))
        df["away_xG"] = df["xG"].apply(lambda x: float(x["a"]))
        df["datetime"] = pd.to_datetime(df["datetime"])

        # Select relevant core columns
        columns_to_keep = [
            "id", "isResult", "datetime", "home_team", "away_team", 
            "home_goals", "away_goals", "home_xG", "away_xG", "forecast"
        ]
        
        clean_df = df[columns_to_keep].rename(columns={"id": "match_id"})
        logger.info(f"Successfully processed {len(clean_df)} match records.")
        return clean_df

    async def fetch_match_shots(self, session: aiohttp.ClientSession, match_id: int) -> pd.DataFrame:
        """Fetches detailed shot-by-shot data (including xG, situation, player, body part) for a match."""
        understat = Understat(session)
        shots_data = await understat.get_match_shots(match_id)
        
        home_shots = pd.DataFrame(shots_data.get("h", []))
        away_shots = pd.DataFrame(shots_data.get("a", []))
        
        combined_shots = pd.concat([home_shots, away_shots], ignore_index=True)
        if not combined_shots.empty:
            combined_shots["match_id"] = match_id
            # Clean numerical fields
            numeric_cols = ["xG", "X", "Y"]
            for col in numeric_cols:
                if col in combined_shots.columns:
                    combined_shots[col] = pd.to_numeric(combined_shots[col], errors="coerce")

        return combined_shots

    async def fetch_player_season_stats(self, session: aiohttp.ClientSession) -> pd.DataFrame:
        """Fetches aggregated player-level statistics for the season."""
        understat = Understat(session)
        logger.info(f"Fetching player statistics for season {self.season}...")
        
        players = await understat.get_league_players(self.league_name, self.season)
        df = pd.DataFrame(players)
        
        # Convert statistical columns to numeric
        numeric_fields = ["games", "time", "goals", "xG", "assists", "xA", "shots", "key_passes", "npg", "npxG"]
        for field in numeric_fields:
            if field in df.columns:
                df[field] = pd.to_numeric(df[field], errors="coerce")

        # Derive metric per 90 minutes
        df["shots_per_90"] = (df["shots"] / df["time"]) * 90
        df["xG_per_90"] = (df["xG"] / df["time"]) * 90
        
        logger.info(f"Processed stats for {len(df)} players.")
        return df

    async def run_full_pipeline(self, batch_shot_limit: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Runs the asynchronous extraction process for matches, player metrics, and match shot maps."""
        async with aiohttp.ClientSession() as session:
            # 1. Fetch Matches
            matches_df = await self.fetch_league_results(session)
            
            # 2. Fetch Player Aggregates
            players_df = await self.fetch_player_season_stats(session)
            
            # 3. Fetch Shot Maps for played matches (limit to recent games to avoid rate limits)
            played_matches = matches_df[matches_df["isResult"] == True]["match_id"].tolist()
            sample_match_ids = played_matches[:batch_shot_limit]
            
            logger.info(f"Fetching shot event data for {len(sample_match_ids)} matches...")
            shot_tasks = [self.fetch_match_shots(session, m_id) for m_id in sample_match_ids]
            shot_dfs = await asyncio.gather(*shot_tasks)
            
            all_shots_df = pd.concat(shot_dfs, ignore_index=True) if shot_dfs else pd.DataFrame()
            
            return matches_df, players_df, all_shots_df


if __name__ == "__main__":
    # Specify season year (2025 refers to 2025/2026)
    pipeline = EPLDataPipeline(season=2025)
    
    # Execute Pipeline
    matches, players, shots = asyncio.run(pipeline.run_full_pipeline(batch_shot_limit=5))
    
    print("\n--- MATCHES DATAFRAME SAMPLE ---")
    print(matches.head(3))
    
    print("\n--- PLAYER STATS SAMPLE ---")
    print(players[["player_name", "team_title", "goals", "xG", "shots_per_90"]].head(5))
    
    print("\n--- SHOT MAP DATA SAMPLE ---")
    if not shots.empty:
        print(shots[["match_id", "player", "minute", "result", "X", "Y", "xG", "shotType"]].head(5))