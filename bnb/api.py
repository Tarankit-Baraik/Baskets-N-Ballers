"""HTTP API and static frontend. Start with: python -m uvicorn bnb.api:app --port 8017"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression

from bnb import attention, pricing, winprob
from bnb.wiki import ROOT

ART = ROOT / "artifacts"
GAME_SECONDS_PER_MINUTE = 21  # 48 minutes of game clock take about 135 minutes of real time

app = FastAPI(title="Baskets & Ballers")
model = json.loads((ART / "model.json").read_text(encoding="utf-8"))
wp = LogisticRegression()
wp.coef_, wp.intercept_ = np.array(model["wp"]["coef"]), np.array(model["wp"]["intercept"])
wp.classes_, wp.feature_names_in_ = np.array([0, 1]), np.array(["margin_scaled", "elo_scaled", "home_scaled"], dtype=object)
alarms = {}
for h in winprob.HORIZONS:
    alarms[h] = xgb.XGBClassifier()
    alarms[h].load_model(ART / f"alarm{h}.ubj")


class GameState(BaseModel):
    margin: int = Field(ge=-70, le=70, description="Home score minus away score")
    margin_10_ago: int = Field(ge=-70, le=70, description="The same, ten real minutes ago")
    period: int = Field(ge=1, le=5, description="5 is overtime")
    seconds_left: int = Field(ge=1, le=720, description="Left in this period")
    elo_diff: float = Field(70, ge=-500, le=500, description="Home minus away Elo, home edge included")
    horizon: int = Field(10, description="Minutes until the break airs: 5 or 10", json_schema_extra={"enum": [5, 10]})


@app.post("/api/quote")
def quote(s: GameState):
    """Prices the break that airs `horizon` minutes from now."""
    horizon = 5 if s.horizon <= 5 else 10
    left = s.seconds_left + (4 - s.period) * 720 if s.period <= 4 else s.seconds_left
    ago = np.arange(10, -1, -1)
    m = pd.DataFrame({
        "game_id": "live", "minute": 10 - ago, "margin": s.margin + (s.margin_10_ago - s.margin) * ago / 10,
        "secs_left": np.minimum(left + ago * GAME_SECONDS_PER_MINUTE, 2880), "period": s.period,
        "elo_diff": s.elo_diff, "live": True, "home_win": 0})
    m = winprob.add_alarm(winprob.add_excitement(m, wp), {horizon: alarms[horizon]})
    a = model["attention"]
    # Real minutes played, to compare with a typical game at the same point.
    played = (2880 - left) / GAME_SECONDS_PER_MINUTE if s.period <= 4 else 145
    typical = a["typical"][int(min(played, len(a["typical"]) - 1))]
    # The state before the last ten minutes is unknown, so it starts at the typical level.
    m["attention"] = attention.attention_path(m, a["phi"], a["beta"], start=typical)
    now, f = m.iloc[-1], model["forecast"][str(horizon)]
    x = [now.attention - typical - f["level"], now.volatility, now.closeness, now.certainty, now.secs_left / 2880,
         now[f"risk{horizon}"]]
    audience = float(np.exp(f["intercept"] + np.dot(f["coef"], x)))
    price = float(pricing.quote(audience, 1.0))
    return {"home_win_prob": round(float(now.p), 4), "garbage_now": bool(now.garbage),
            "garbage_risk": round(float(now[f"risk{horizon}"]), 4), "audience_index": round(audience, 4),
            "price_index": round(price, 4), "cpm": round(price * model["base_cpm"], 2)}


app.mount("/artifacts", StaticFiles(directory=ART), name="artifacts")
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
