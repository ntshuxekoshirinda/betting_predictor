import os
import math
from typing import Optional, List
from datetime import datetime

from fastapi import FastAPI, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import requests
import psycopg2
from psycopg2.extras import RealDictCursor

# ==========================================
# 1. APP INITIALIZATION (EXPOSING `app`)
# ==========================================
app = FastAPI(
    title="EPL Betting Engine API",
    description="Dixon-Coles Poisson EV Engine and Neon DB CLV Tracker",
    version="1.0.0"
)

# Enable CORS for Streamlit Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 2. ENVIRONMENT VARIABLES & DATABASE CONFIG
# ==========================================
DATABASE_URL = os.getenv("DATABASE_URL")
ODDS_API_KEY = os.getenv("ODDS_API_KEY")

def get_db():
    """Returns a direct connection to Neon PostgreSQL."""
    if not DATABASE_URL:
        raise HTTPException(status_code=500, detail="DATABASE_URL environment variable is missing.")
    try:
        conn = psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)
        return conn
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database connection failed: {str(e)}")

# Initialize DB Tables on startup if they don't exist
@app.on_event("startup")
def init_db():
    if not DATABASE_URL:
        return
    try:
        conn = psycopg2.connect(DATABASE_URL)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS bet_snapshots (
                id SERIAL PRIMARY KEY,
                created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                fixture VARCHAR(100) NOT NULL,
                home_team VARCHAR(50) NOT NULL,
                away_team VARCHAR(50) NOT NULL,
                bet_selection VARCHAR(10) NOT NULL,
                placed_odds NUMERIC(6, 2) NOT NULL,
                model_prob NUMERIC(5, 4) NOT NULL,
                model_ev NUMERIC(6, 4) NOT NULL,
                recommended_stake NUMERIC(10, 2) NOT NULL,
                closing_odds NUMERIC(6, 2) DEFAULT NULL,
                bcl_percentage NUMERIC(6, 2) DEFAULT NULL,
                status VARCHAR(20) DEFAULT 'PENDING',
                result VARCHAR(10) DEFAULT 'UNSETTLED'
            );
        """)
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"Warning: Failed to auto-initialize DB schema: {e}")

# ==========================================
# 3. PYDANTIC SCHEMAS
# ==========================================
class PredictionRequest(BaseModel):
    home_team: str
    away_team: str
    home_odds: float
    draw_odds: float
    away_odds: float
    bankroll: float = 1000.0
    kelly_fraction: float = 0.25

class LogBetRequest(BaseModel):
    fixture: str
    home_team: str
    away_team: str
    bet_selection: str  # 'home', 'draw', or 'away'
    placed_odds: float
    model_prob: float
    model_ev: float
    recommended_stake: float

class SettleBetRequest(BaseModel):
    snapshot_id: int
    closing_odds: float
    result: str  # 'WON', 'LOST', or 'VOID'

# ==========================================
# 4. DIXON-COLES POISSON PREDICTION CORE
# ==========================================
TEAM_RATINGS = {
    "Arsenal": {"att": 1.45, "def": 0.70},
    "Chelsea": {"att": 1.25, "def": 0.95},
    "Manchester City": {"att": 1.55, "def": 0.65},
    "Liverpool": {"att": 1.50, "def": 0.75},
    "Tottenham Hotspur": {"att": 1.20, "def": 1.05},
    "Manchester United": {"att": 1.15, "def": 1.10},
    "Aston Villa": {"att": 1.20, "def": 1.00},
    "Newcastle United": {"att": 1.18, "def": 1.00},
}
DEFAULT_RATING = {"att": 1.00, "def": 1.00}
LEAGUE_AVG_HOME = 1.50
LEAGUE_AVG_AWAY = 1.15
HOME_ADVANTAGE = 1.12
RHO = -0.05  # Dixon-Coles dependency parameter for low scores

def dixon_coles_tau(x: int, y: int, lambda_: float, mu_: float, rho: float) -> float:
    """Applies the Dixon-Coles adjustment factor for 0-0, 1-0, 0-1, and 1-1 scorelines."""
    if x == 0 and y == 0:
        return 1.0 - (lambda_ * mu_ * rho)
    elif x == 0 and y == 1:
        return 1.0 + (lambda_ * rho)
    elif x == 1 and y == 0:
        return 1.0 + (mu_ * rho)
    elif x == 1 and y == 1:
        return 1.0 - rho
    return 1.0

def poisson_pmf(k: int, mu: float) -> float:
    """Basic Poisson probability mass function."""
    return (math.pow(mu, k) * math.exp(-mu)) / math.factorial(k)

def calculate_match_probabilities(home_team: str, away_team: str):
    home_stats = TEAM_RATINGS.get(home_team, DEFAULT_RATING)
    away_stats = TEAM_RATINGS.get(away_team, DEFAULT_RATING)

    lambda_ = LEAGUE_AVG_HOME * home_stats["att"] * away_stats["def"] * HOME_ADVANTAGE
    mu_ = LEAGUE_AVG_AWAY * away_stats["att"] * home_stats["def"]

    p_home, p_draw, p_away = 0.0, 0.0, 0.0

    for x in range(10):
        for y in range(10):
            prob = poisson_pmf(x, lambda_) * poisson_pmf(y, mu_)
            tau = dixon_coles_tau(x, y, lambda_, mu_, RHO)
            adj_prob = prob * tau

            if x > y:
                p_home += adj_prob
            elif x == y:
                p_draw += adj_prob
            else:
                p_away += adj_prob

    total = p_home + p_draw + p_away
    return p_home / total, p_draw / total, p_away / total

def calculate_kelly(prob: float, decimal_odds: float, bankroll: float, kelly_fraction: float) -> float:
    b = decimal_odds - 1.0
    q = 1.0 - prob
    f_star = (b * prob - q) / b
    if f_star <= 0:
        return 0.0
    return round(bankroll * f_star * kelly_fraction, 2)

# ==========================================
# 5. API ENDPOINTS
# ==========================================
@app.get("/health")
def health_check():
    """Health endpoint pinged by Streamlit to wake cold cloud containers."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "database_connected": bool(DATABASE_URL)
    }

@app.post("/predict")
def predict_match(req: PredictionRequest):
    """Calculates EV, implied probabilities, and Kelly stakes for a fixture."""
    p_h, p_d, p_a = calculate_match_probabilities(req.home_team, req.away_team)

    ev_h = (p_h * req.home_odds) - 1.0
    ev_d = (p_d * req.draw_odds) - 1.0
    ev_a = (p_a * req.away_odds) - 1.0

    stake_h = calculate_kelly(p_h, req.home_odds, req.bankroll, req.kelly_fraction)
    stake_d = calculate_kelly(p_d, req.draw_odds, req.bankroll, req.kelly_fraction)
    stake_a = calculate_kelly(p_a, req.away_odds, req.bankroll, req.kelly_fraction)

    return {
        "fixture": f"{req.home_team} vs {req.away_team}",
        "home": {
            "prob": round(p_h, 4),
            "prob_percentage": f"{p_h * 100:.1f}%",
            "implied_prob": round(1 / req.home_odds, 4),
            "odds": req.home_odds,
            "ev": round(ev_h, 4),
            "recommended_stake": stake_h
        },
        "draw": {
            "prob": round(p_d, 4),
            "prob_percentage": f"{p_d * 100:.1f}%",
            "implied_prob": round(1 / req.draw_odds, 4),
            "odds": req.draw_odds,
            "ev": round(ev_d, 4),
            "recommended_stake": stake_d
        },
        "away": {
            "prob": round(p_a, 4),
            "prob_percentage": f"{p_a * 100:.1f}%",
            "implied_prob": round(1 / req.away_odds, 4),
            "odds": req.away_odds,
            "ev": round(ev_a, 4),
            "recommended_stake": stake_a
        }
    }

@app.get("/value-bets")
def get_value_bets(bankroll: float = 1000.0, kelly_fraction: float = 0.25):
    """Fetches real odds from The Odds API (if key is set) or returns mock EPL fixtures."""
    if ODDS_API_KEY:
        try:
            url = f"https://api.the-odds-api.com/v4/sports/soccer_epl/odds/?apiKey={ODDS_API_KEY}&regions=uk&markets=h2h"
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                raw_fixtures = resp.json()
                parsed = []
                for f in raw_fixtures[:10]:
                    h2h = f.get("bookmakers", [{}])[0].get("markets", [{}])[0].get("outcomes", [])
                    odds_dict = {o["name"]: o["price"] for o in h2h}
                    parsed.append({
                        "home_team": f["home_team"],
                        "away_team": f["away_team"],
                        "commence_time": f["commence_time"],
                        "home_odds": odds_dict.get(f["home_team"], 2.00),
                        "draw_odds": odds_dict.get("Draw", 3.20),
                        "away_odds": odds_dict.get(f["away_team"], 3.50),
                    })
                return {"fixtures": parsed}
        except Exception:
            pass  # Fallback to mock data on API error

    # Fallback EPL Mock Data
    return {
        "fixtures": [
            {
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "commence_time": "2026-09-05T15:00:00Z",
                "home_odds": 2.10,
                "draw_odds": 3.40,
                "away_odds": 3.80
            },
            {
                "home_team": "Manchester City",
                "away_team": "Liverpool",
                "commence_time": "2026-09-06T16:30:00Z",
                "home_odds": 2.05,
                "draw_odds": 3.50,
                "away_odds": 3.60
            }
        ]
    }

# ==========================================
# 6. NEON POSTGRESQL CLV BET TRACKING
# ==========================================
@app.post("/clv/log-bet")
def log_bet(req: LogBetRequest):
    """Records a logged bet snapshot in Neon PostgreSQL."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO bet_snapshots 
        (fixture, home_team, away_team, bet_selection, placed_odds, model_prob, model_ev, recommended_stake)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id;
        """,
        (req.fixture, req.home_team, req.away_team, req.bet_selection, req.placed_odds, req.model_prob, req.model_ev, req.recommended_stake)
    )
    new_id = cur.fetchone()["id"]
    conn.commit()
    cur.close()
    conn.close()
    return {"status": "logged", "snapshot_id": new_id}

@app.get("/clv/pending")
def get_pending_bets():
    """Retrieves all bets waiting for closing odds settlement."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM bet_snapshots WHERE status = 'PENDING' ORDER BY created_at DESC;")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

@app.post("/clv/update-closing")
def update_closing_odds(req: SettleBetRequest):
    """Updates closing odds, calculates Beat-Closing-Line (BCL %), and resolves the bet."""
    conn = get_db()
    cur = conn.cursor()
    
    cur.execute("SELECT placed_odds FROM bet_snapshots WHERE id = %s;", (req.snapshot_id,))
    bet = cur.fetchone()
    if not bet:
        conn.close()
        raise HTTPException(status_code=404, detail="Bet ID not found.")

    placed_odds = float(bet["placed_odds"])
    # Beat Closing Line % = ((Placed Odds / Closing Odds) - 1) * 100
    bcl_pct = round(((placed_odds / req.closing_odds) - 1.0) * 100.0, 2)

    cur.execute(
        """
        UPDATE bet_snapshots
        SET closing_odds = %s, bcl_percentage = %s, result = %s, status = 'RESOLVED'
        WHERE id = %s;
        """,
        (req.closing_odds, bcl_pct, req.result, req.snapshot_id)
    )
    conn.commit()
    cur.close()
    conn.close()
    return {"status": "updated", "snapshot_id": req.snapshot_id, "bcl_percentage": bcl_pct}

@app.get("/clv/performance")
def get_clv_performance():
    """Generates aggregate Beat-Closing-Line (BCL) metrics across settled bets."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT 
            COUNT(*) as total_resolved_bets,
            AVG(bcl_percentage) as avg_clv_beat_percentage,
            SUM(recommended_stake) as total_staked
        FROM bet_snapshots
        WHERE status = 'RESOLVED';
    """)
    stats = cur.fetchone()
    cur.close()
    conn.close()
    
    return {
        "total_resolved_bets": stats["total_resolved_bets"] or 0,
        "avg_clv_beat_percentage": round(float(stats["avg_clv_beat_percentage"] or 0.0), 2),
        "total_staked": round(float(stats["total_staked"] or 0.0), 2)
    }

@app.get("/clv/history")
def get_history():
    """Returns resolved historical bets."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM bet_snapshots WHERE status = 'RESOLVED' ORDER BY created_at DESC;")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows