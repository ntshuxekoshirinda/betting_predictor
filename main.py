from contextlib import asynccontextmanager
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

# Global Service Instances
engine = None
odds_client = None
clv_tracker = None
worker = None


# Modern FastAPI Lifespan Handler (Replaces @app.on_event)
@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, odds_client, clv_tracker, worker
    
    # --- Startup Execution ---
    engine = ValuePredictorEngine()
    engine.train_model_from_db()
    odds_client = OddsAPIClient()
    clv_tracker = CLVTracker()
    
    # Initialize and launch match-aware background scheduler
    worker = MatchAwareCLVWorker()
    worker.start()
    
    yield  # Application runs during this period
    
    # --- Shutdown Execution ---
    if worker and worker.scheduler.running:
        worker.scheduler.shutdown()


# 1. Instantiate FastAPI Application
app = FastAPI(
    title="EPL Expected Value Engine API",
    description="Dixon-Coles + Live Odds API + Kelly Staking + Auto-CLV Scheduler Backend",
    version="1.2.0",
    lifespan=lifespan,
)

# 2. Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 3. Request Schemas for CLV Endpoints
class LogBetRequest(BaseModel):
    fixture: str = Field(..., example="Arsenal vs Chelsea")
    home_team: str = Field(..., example="Arsenal")
    away_team: str = Field(..., example="Chelsea")
    bet_selection: str = Field(..., description="home, draw, or away", example="home")
    placed_odds: float = Field(..., gt=1.0, example=2.10)
    model_prob: float = Field(..., gt=0.0, lt=1.0, example=0.5611)
    model_ev: float = Field(..., example=0.1784)
    recommended_stake: float = Field(..., ge=0.0, example=40.54)


class UpdateCLVRequest(BaseModel):
    snapshot_id: int = Field(..., example=1)
    closing_odds: float = Field(..., gt=1.0, example=1.95)
    result: str = Field(default="PENDING", description="WON, LOST, VOID, or PENDING", example="WON")


# 4. Custom OpenAPI Generator (Bypasses Python 3.9 Pydantic V2 Schema Bug)
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    schema = {
        "openapi": "3.0.2",
        "info": {
            "title": app.title,
            "version": app.version,
            "description": app.description,
        },
        "paths": {
            "/health": {
                "get": {
                    "summary": "Health Check",
                    "responses": {
                        "200": {
                            "description": "Successful Response",
                            "content": {
                                "application/json": {
                                    "example": {"status": "healthy", "model_trained": True}
                                }
                            },
                        }
                    },
                }
            },
            "/predict": {
                "post": {
                    "summary": "Predict Single Fixture Value",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "home_team": {"type": "string", "example": "Arsenal"},
                                        "away_team": {"type": "string", "example": "Chelsea"},
                                        "home_odds": {"type": "number", "example": 2.10},
                                        "draw_odds": {"type": "number", "example": 3.40},
                                        "away_odds": {"type": "number", "example": 3.80},
                                        "bankroll": {"type": "number", "example": 1000.0},
                                        "kelly_fraction": {"type": "number", "example": 0.25},
                                    },
                                    "required": ["home_team", "away_team", "home_odds", "draw_odds", "away_odds"],
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Successful Response"}},
                }
            },
            "/value-bets": {
                "get": {
                    "summary": "Fetch Live Value Bets",
                    "parameters": [
                        {"name": "bankroll", "in": "query", "schema": {"type": "number", "default": 1000.0}},
                        {"name": "kelly_fraction", "in": "query", "schema": {"type": "number", "default": 0.25}},
                        {"name": "regions", "in": "query", "schema": {"type": "string", "default": "uk,eu"}},
                    ],
                    "responses": {"200": {"description": "Successful Response"}},
                }
            },
            "/clv/log-bet": {
                "post": {
                    "summary": "Log Bet Snapshot",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "fixture": {"type": "string", "example": "Arsenal vs Chelsea"},
                                        "home_team": {"type": "string", "example": "Arsenal"},
                                        "away_team": {"type": "string", "example": "Chelsea"},
                                        "bet_selection": {"type": "string", "example": "home"},
                                        "placed_odds": {"type": "number", "example": 2.10},
                                        "model_prob": {"type": "number", "example": 0.5611},
                                        "model_ev": {"type": "number", "example": 0.1784},
                                        "recommended_stake": {"type": "number", "example": 40.54},
                                    },
                                    "required": [
                                        "fixture",
                                        "home_team",
                                        "away_team",
                                        "bet_selection",
                                        "placed_odds",
                                        "model_prob",
                                        "model_ev",
                                        "recommended_stake",
                                    ],
                                }
                            }
                        },
                    },
                    "responses": {"201": {"description": "Created"}},
                }
            },
            "/clv/update-closing": {
                "post": {
                    "summary": "Update Closing Line Odds",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "snapshot_id": {"type": "integer", "example": 1},
                                        "closing_odds": {"type": "number", "example": 1.95},
                                        "result": {"type": "string", "example": "WON"},
                                    },
                                    "required": ["snapshot_id", "closing_odds"],
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Successful Response"}},
                }
            },
            "/clv/performance": {
                "get": {
                    "summary": "Get CLV Audit Performance Metrics",
                    "responses": {"200": {"description": "Successful Response"}},
                }
            },
        },
    }

    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi


# 5. Request Validation Error Handler
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    print(f"[Validation Error] Payload: {exc.body}")
    print(f"[Validation Error] Details: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": exc.errors(), "body": exc.body},
    )


# --- Core Model Endpoints ---

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    return {"status": "healthy", "model_trained": engine is not None}


@app.post("/predict")
def predict_single_fixture(payload: SingleFixtureRequest):
    if engine is None:
        raise HTTPException(status_code=500, detail="Engine not initialized.")

    engine.bankroll = payload.bankroll
    engine.kelly_fraction = payload.kelly_fraction

    try:
        return engine.predict_fixture_value(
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
    if engine is None or odds_client is None:
        raise HTTPException(status_code=500, detail="Services not initialized.")

    odds_df = odds_client.fetch_live_epl_odds(regions=regions)
    if odds_df.empty:
        raise HTTPException(status_code=502, detail="Unable to retrieve live market odds.")

    engine.bankroll = bankroll
    engine.kelly_fraction = kelly_fraction

    results = []
    value_count = 0

    for _, row in odds_df.iterrows():
        try:
            res = engine.predict_fixture_value(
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


# --- CLV Audit Endpoints ---

@app.post("/clv/log-bet", status_code=status.HTTP_201_CREATED)
def log_bet_snapshot(payload: LogBetRequest):
    if clv_tracker is None:
        raise HTTPException(status_code=500, detail="CLV Tracker service not initialized.")
    try:
        bet_id = clv_tracker.log_bet_snapshot(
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
    if clv_tracker is None:
        raise HTTPException(status_code=500, detail="CLV Tracker service not initialized.")
    try:
        clv_tracker.update_closing_line(payload.snapshot_id, payload.closing_odds, payload.result)
        return {
            "status": "success",
            "message": f"Updated snapshot #{payload.snapshot_id} with closing odds {payload.closing_odds}",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update closing odds: {str(e)}")


@app.get("/clv/performance")
def get_clv_performance():
    if clv_tracker is None:
        raise HTTPException(status_code=500, detail="CLV Tracker service not initialized.")
    try:
        return clv_tracker.get_clv_metrics()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to compute CLV metrics: {str(e)}")