import os
import requests
import pandas as pd
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()

class OddsAPIClient:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("ODDS_API_KEY")
        self.base_url = "https://api.the-odds-api.com/v4/sports/soccer_epl/odds"

    def fetch_live_epl_odds(self, regions: str = "uk,eu", markets: str = "h2h") -> pd.DataFrame:
        """
        Fetches live 1X2 (h2h) odds for Premier League matches.
        Regions: 'uk', 'eu', 'us', 'au'
        """
        if not self.api_key:
            raise ValueError("ODDS_API_KEY is missing. Add it to your .env file.")

        params = {
            "apiKey": self.api_key,
            "regions": regions,
            "markets": markets,
            "oddsFormat": "decimal",
            "dateFormat": "iso"
        }

        response = requests.get(self.base_url, params=params)

        if response.status_code != 200:
            print(f"Error fetching odds from API: {response.status_code} - {response.text}")
            return pd.DataFrame()

        data = response.json()
        print(f"API Remaining Requests: {response.headers.get('x-requests-remaining')} / {response.headers.get('x-requests-used')}")

        parsed_matches = []
        for match in data:
            home_team = match.get("home_team")
            away_team = match.get("away_team")
            bookmakers = match.get("bookmakers", [])

            if not bookmakers:
                continue

            # Pick the first available bookmaker (e.g., Bet365, Unibet, 888sport)
            bookmaker = bookmakers[0]
            h2h_market = next((m for m in bookmaker.get("markets", []) if m["key"] == "h2h"), None)

            if not h2h_market:
                continue

            home_odds, draw_odds, away_odds = None, None, None
            for outcome in h2h_market.get("outcomes", []):
                if outcome["name"] == home_team:
                    home_odds = outcome["price"]
                elif outcome["name"] == away_team:
                    away_odds = outcome["price"]
                elif outcome["name"] == "Draw":
                    draw_odds = outcome["price"]

            if home_odds and draw_odds and away_odds:
                parsed_matches.append({
                    "home_team": home_team,
                    "away_team": away_team,
                    "bookmaker": bookmaker.get("title"),
                    "home_odds": home_odds,
                    "draw_odds": draw_odds,
                    "away_odds": away_odds,
                })

        return pd.DataFrame(parsed_matches)

if __name__ == "__main__":
    client = OddsAPIClient()
    df = client.fetch_live_epl_odds()
    print(df.head())