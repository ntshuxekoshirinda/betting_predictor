# run_sync.py
import asyncio
from epl_pipeline import EPLDataPipeline
from db_exporter import PostgresIngestionPipeline

async def run_pipeline():
    print("1. Initializing Neon DB Tables...")
    db = PostgresIngestionPipeline()
    db.initialize_tables()

    print("2. Pulling data from Understat...")
    scraper = EPLDataPipeline(season=2025)
    matches_df, players_df, shots_df = await scraper.run_full_pipeline(batch_shot_limit=10)

    print("3. Exporting DataFrames to Neon PostgreSQL...")
    db.save_matches(matches_df)
    db.save_player_stats(players_df, season=2025)
    db.save_shots(shots_df)
    
    print("Sync Successful!")

if __name__ == "__main__":
    asyncio.run(run_pipeline())