from contextlib import asynccontextmanager
import asyncio
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from schemas import SingleFixtureRequest
from ev_engine import ValuePredictorEngine
from odds_api_client import OddsAPIClient
from clv_tracker import CLVTracker
from clv_scheduler import MatchAwareCLVWorker

# Global Service Holder Container
class AppServices:
    engine: Optional[ValuePredictorEngine] = None
    odds_client: Optional[OddsAPIClient] = None
    clv_tracker: Optional[CLVTracker] = None
    worker: Optional[MatchAwareCLVWorker] = None

services = AppServices()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup Execution
    services.engine = ValuePredictorEngine()
    
    # Run heavy DB-bound training in worker thread to prevent blocking event loop
    await asyncio.to_thread(services.engine.train_model_from_db)
    
    services.odds_client = OddsAPIClient()
    services.clv_tracker = CLVTracker()
    
    # Initialize background scheduler worker
    services.worker = MatchAwareCLVWorker()
    services.worker.start()
    
    yield  # Application runtime window
    
    # Shutdown Execution
    if services.worker and getattr(services.worker, "scheduler", None) and services.worker.scheduler.running:
        services.worker.scheduler.shutdown()

# 1. FastAPI Application Initialization
app = FastAPI(
    title="EPL Expected Value Engine API",
    description="Dixon-Coles Model + Live Odds API + Kelly Staking + Auto-CLV Scheduler Backend",
    version="1.2.0",
    lifespan=lifespan,
)

# 2. CORS Setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Pydantic Request Schemas
class LogBetRequest(BaseModel):
    fixture: str = Field(..., json_schema_extra={"example": "Arsenal vs Chelsea"})
    home_team: str = Field(..., json_schema_extra={"example": "Arsenal"})
    away_team: str = Field(..., json_schema_extra={"example": "Chelsea"})
    bet_selection: str = Field(..., description="home, draw, or away", json_schema_extra={"example": "home"})
    placed_odds: float = Field(..., gt=1.0, json_schema_extra={"example": 2.10})
    model_prob: float = Field(..., gt=0.0, lt=1.0, json_schema_extra={"example": 0.5611})
    model_ev: float = Field(..., json_schema_extra={"example": 0.1784})
    recommended_stake: float = Field(..., ge=0.0, json_schema_extra={"example": 40.54})

class UpdateCLVRequest(BaseModel):
    snapshot_id: int = Field(..., json_schema_extra={"example": 1})
    closing_odds: float = Field(..., gt=1.0, json_schema_extra={"example": 1.95})
    result: str = Field(default="PENDING", description="WON, LOST, VOID, or PENDING", json_schema_extra={"example": "WON"})

# 4. Exception Handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": exc.errors(), "body": getattr(exc, "body", None)},
    )

# --- Endpoints ---

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    return {"status": "healthy", "model_trained": services.engine is not None}

@app.post("/predict")
def predict_single_fixture(payload: SingleFixtureRequest):
    if services.engine is None:
        raise HTTPException(status_code=500, detail="EV Engine service not initialized.")

    services.engine.bankroll = payload.bankroll
    services.engine.kelly_fraction = payload.kelly_fraction

    try:
        return services.engine.predict_fixture_value(
            payload.home_team,
            payload.away_team,
            payload.home_odds,
            payload.draw_odds,
            payload.away_odds,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.get("/value-bets")
def get_live_value_bets(
    bankroll: float = Query(default=1000.0, gt=0.0, description="Total betting capital"),
    kelly_fraction: float = Query(default=0.25, gt=0.0, le=1.0, description="Fractional Kelly multiplier"),
    regions: str = Query(default="uk,eu", description="Bookmaker regions for The Odds API"),
):
    if services.engine is None or services.odds_client is None:
        raise HTTPException(status_code=500, detail="Services not initialized.")

    odds_df = services.odds_client.fetch_live_epl_odds(regions=regions)
    if odds_df.empty:
        raise HTTPException(status_code=502, detail="Unable to retrieve live market odds.")

    services.engine.bankroll = bankroll
    services.engine.kelly_fraction = kelly_fraction

    results = []
    value_count = 0

    for _, row in odds_df.iterrows():
        try:
            res = services.engine.predict_fixture_value(
                row["home_team"],
                row["away_team"],
                row["home_odds"],
                row["draw_odds"],
                row["away_odds"],
            )
            if res["home"]["is_value"] or res["draw"]["is_value"] or res["away"]["is_value"]:
                value_count += 1

            results.append(res)
        except Exception:
            continue

    return {
        "total_fixtures_analyzed": len(results),
        "value_opportunities_found": value_count,
        "bankroll_used": bankroll,
        "kelly_fraction_used": kelly_fraction,
        "results": results,
    }

@app.post("/clv/log-bet", status_code=status.HTTP_201_CREATED)
def log_bet_snapshot(payload: LogBetRequest):
    if services.clv_tracker is None:
        raise HTTPException(status_code=500, detail="CLV Tracker service not initialized.")
    try:
        bet_id = services.clv_tracker.log_bet_snapshot(
            payload.fixture,
            payload.home_team,
            payload.away_team,
            payload.bet_selection,
            payload.placed_odds,
            payload.model_prob,
            payload.model_ev,
            payload.recommended_stake,
        )
        return {"status": "success", "snapshot_id": bet_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to log bet snapshot: {str(e)}")

@app.post("/clv/update-closing")
def update_closing_line(payload: UpdateCLVRequest):
    if services.clv_tracker is None:
        raise HTTPException(status_code=500, detail="CLV Tracker service not initialized.")
    try:
        services.clv_tracker.update_closing_line(payload.snapshot_id, payload.closing_odds, payload.result)
        return {
            "status": "success",
            "message": f"Updated snapshot #{payload.snapshot_id} with closing odds {payload.closing_odds}",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update closing odds: {str(e)}")

@app.get("/clv/performance")
def get_clv_performance():
    if services.clv_tracker is None:
        raise HTTPException(status_code=500, detail="CLV Tracker service not initialized.")
    try:
        return services.clv_tracker.get_clv_metrics()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to compute CLV metrics: {str(e)}")