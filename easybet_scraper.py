import asyncio
import re
import logging
import pandas as pd
from typing import List, Dict
from playwright.async_api import async_playwright, Page, TimeoutError as PlaywrightTimeoutError

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Target EPL URL on Easybet South Africa
EASYBET_EPL_URL = "https://easybet.co.za/page/sports-betting/sports-soccer"


class EasybetScraper:
    def __init__(self, headless: bool = True):
        self.headless = headless
        self.target_url = EASYBET_EPL_URL

    async def _setup_browser_context(self, p):
        """Launches Chromium with anti-bot evasion properties."""
        browser = await p.chromium.launch(
            headless=self.headless,
            args=[
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-blink-features=AutomationControlled",
                "--disable-infobars",
                "--window-size=1920,1080",
            ]
        )
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            viewport={"width": 1920, "height": 1080},
            locale="en-ZA"
        )
        
        await context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {
                get: () => undefined
            });
        """)
        return browser, context

    async def extract_match_odds(self, page: Page) -> List[Dict]:
        """Parses the rendered DOM for match fixtures and 1X2 odds."""
        logger.info("Extracting match fixtures and odds from Easybet...")
        matches_data = []

        try:
            await page.wait_for_selector("body", timeout=15000)
            
            # Scroll down to hydrate dynamic content
            for _ in range(4):
                await page.evaluate("window.scrollBy(0, 800)")
                await asyncio.sleep(1)
                
        except PlaywrightTimeoutError:
            logger.error("Timeout waiting for page content to render.")
            return matches_data

        body_text = await page.inner_text("body")
        lines = [line.strip() for line in body_text.split("\n") if line.strip()]

        i = 0
        while i < len(lines):
            line = lines[i]
            # Match fixture separator patterns (e.g. "Arsenal vs Chelsea" or "Arsenal - Chelsea")
            if " vs " in line.lower() or " v " in line.lower():
                delimiter = " vs " if " vs " in line.lower() else " v "
                parts = line.split(delimiter)
                if len(parts) == 2:
                    home_team, away_team = parts[0].strip(), parts[1].strip()

                    # Scan subsequent lines for 1X2 decimal odds
                    odds_candidates = []
                    for j in range(i + 1, min(i + 15, len(lines))):
                        text_item = lines[j]
                        if re.match(r"^\d+\.\d{1,2}$", text_item):
                            odds_candidates.append(float(text_item))

                    if len(odds_candidates) >= 3:
                        matches_data.append({
                            "home_team": home_team,
                            "away_team": away_team,
                            "home_odds": odds_candidates[0],
                            "draw_odds": odds_candidates[1],
                            "away_odds": odds_candidates[2],
                            "implied_prob_home": round(1 / odds_candidates[0], 4) if odds_candidates[0] > 0 else 0,
                            "implied_prob_draw": round(1 / odds_candidates[1], 4) if odds_candidates[1] > 0 else 0,
                            "implied_prob_away": round(1 / odds_candidates[2], 4) if odds_candidates[2] > 0 else 0,
                        })
                        i += 6
                        continue
            i += 1

        return matches_data

    async def run(self, page_url: str = None) -> pd.DataFrame:
        """Executes the Easybet scraping pipeline."""
        target_url = page_url or self.target_url
        async with async_playwright() as p:
            browser, context = await self._setup_browser_context(p)
            page = await context.new_page()

            try:
                logger.info(f"Navigating to Easybet page: {target_url}")
                response = await page.goto(target_url, wait_until="domcontentloaded", timeout=45000)
                
                if response and response.status != 200:
                    logger.warning(f"HTTP response status code: {response.status}")

                await asyncio.sleep(4)

                raw_data = await self.extract_match_odds(page)
                df = pd.DataFrame(raw_data)
                
                logger.info(f"Successfully scraped {len(df)} match odds from Easybet.")
                return df

            except Exception as e:
                logger.error(f"Error occurred during Easybet execution: {str(e)}")
                return pd.DataFrame()

            finally:
                await context.close()
                await browser.close()


if __name__ == "__main__":
    scraper = EasybetScraper(headless=True)
    odds_df = asyncio.run(scraper.run())

    if not odds_df.empty:
        print("\n--- EASYBET PREMIER LEAGUE ODDS ---")
        print(odds_df[["home_team", "away_team", "home_odds", "draw_odds", "away_odds"]].head(10))
    else:
        print("No odds extracted. Check selector pattern or target URL.")