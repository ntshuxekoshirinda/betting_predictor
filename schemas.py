from pydantic import BaseModel, Field


class SingleFixtureRequest(BaseModel):
    home_team: str = Field(..., example="Arsenal", description="Home team name")
    away_team: str = Field(..., example="Chelsea", description="Away team name")
    home_odds: float = Field(..., gt=1.0, example=2.10, description="Decimal home odds")
    draw_odds: float = Field(..., gt=1.0, example=3.40, description="Decimal draw odds")
    away_odds: float = Field(..., gt=1.0, example=3.80, description="Decimal away odds")
    bankroll: float = Field(default=1000.0, gt=0.0, example=1000.0, description="Total capital")
    kelly_fraction: float = Field(default=0.25, gt=0.0, le=1.0, example=0.25, description="Kelly fraction")


class LogBetRequest(BaseModel):
    fixture: str = Field(..., example="Arsenal vs Chelsea")
    home_team: str = Field(..., example="Arsenal")
    away_team: str = Field(..., example="Chelsea")
    bet_selection: str = Field(..., example="home", description="home, draw, or away")
    placed_odds: float = Field(..., gt=1.0, example=2.10)
    model_prob: float = Field(..., gt=0.0, lt=1.0, example=0.5611)
    model_ev: float = Field(..., example=0.1784)
    recommended_stake: float = Field(..., ge=0.0, example=40.54)


class UpdateCLVRequest(BaseModel):
    snapshot_id: int = Field(..., example=1)
    closing_odds: float = Field(..., gt=1.0, example=1.95)
    result: str = Field(default="PENDING", example="WON", description="WON, LOST, VOID, PENDING")