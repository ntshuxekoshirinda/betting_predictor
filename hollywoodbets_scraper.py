import asyncio
import re
import logging
import pandas as pd
from typing import List, Dict
from playwright.async_api import async_playwright, Page, TimeoutError as PlaywrightTimeoutError

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Updated EPL Market Endpoint
HOLLYWOODBETS_EPL_URL = "https://www.hollywoodbets.net/betting/1/soccer/all/248/england/3092452/premier-league"


class HollywoodbetsScraper:
    def __init__(self, headless: bool = True):
        self.headless = headless
        self.target_url = HOLLYWOODBETS_EPL_URL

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
        
        # Mask navigator.webdriver flag
        await context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {
                get: () => undefined
            });
        """)
        return browser, context

    async def extract_match_odds(self, page: Page) -> List[Dict]:
        """Parses the rendered DOM for match fixtures and 1X2 odds."""
        logger.info("Extracting match fixtures and decimal odds...")
        matches_data = []

        try:
            # Wait for content rendering
            await page.wait_for_selector("body", timeout=15000)
            
            # Scroll down to trigger lazy loading of odds cards
            for _ in range(3):
                await page.evaluate("window.scrollBy(0, 1000)")
                await asyncio.sleep(1)
                
        except PlaywrightTimeoutError:
            logger.error("Timeout waiting for page body to populate.")
            return matches_data

        body_text = await page.inner_text("body")
        lines = [line.strip() for line in body_text.split("\n") if line.strip()]

        i = 0
        while i < len(lines):
            line = lines[i]
            # Match pattern identifying fixture title (e.g., "ARSENAL vs CHELSEA")
            if " vs " in line and len(line.split(" vs ")) == 2:
                teams = line.split(" vs ")
                home_team, away_team = teams[0].strip(), teams[1].strip()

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
        """Main execution flow with HTML & Screenshot debugging."""
        target_url = page_url or self.target_url
        async with async_playwright() as p:
            browser, context = await self._setup_browser_context(p)
            page = await context.new_page()

            try:
                logger.info(f"Navigating to Hollywoodbets page: {target_url}")
                response = await page.goto(target_url, wait_until="domcontentloaded", timeout=45000)
                
                if response and response.status != 200:
                    logger.warning(f"HTTP response status code: {response.status}")

                # Give JavaScript framework time to mount & render components
                await asyncio.sleep(5)

                # Save debug artifacts
                logger.info("Capturing debug artifact: screenshot...")
                await page.screenshot(path="debug_page.png", full_page=True)
                
                logger.info("Capturing debug artifact: inner HTML...")
                html_content = await page.content()
                with open("debug_page.html", "w", encoding="utf-8") as f:
                    f.write(html_content)
                logger.info("Saved debug files: 'debug_page.png' and 'debug_page.html'")

                raw_data = await self.extract_match_odds(page)
                df = pd.DataFrame(raw_data)
                
                logger.info(f"Successfully scraped {len(df)} match odds.")
                return df

            except Exception as e:
                logger.error(f"Error occurred during execution: {str(e)}")
                return pd.DataFrame()

            finally:
                await context.close()
                await browser.close()


if __name__ == "__main__":
    scraper = HollywoodbetsScraper(headless=True)
    odds_df = asyncio.run(scraper.run())

    if not odds_df.empty:
        print("\n--- HOLLYWOODBETS EPL ODDS ---")
        print(odds_df[["home_team", "away_team", "home_odds", "draw_odds", "away_odds"]].head(10))
    else:
        print("No odds extracted. Check DOM selectors or debug artifacts.")