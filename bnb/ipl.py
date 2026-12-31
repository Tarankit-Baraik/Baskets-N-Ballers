"""IPL adapter: the same win-probability and garbage-time engine on Cricsheet ball-by-ball run chases."""
import json
import zipfile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from bnb.wiki import ROOT
from bnb.winprob import GARBAGE, calibration, train_alarm

AHEAD = 12  # legal balls, roughly 8 to 9 minutes of play
WINDOW = 2  # seasons of training data, chosen on 2015-2022: chasing gets easier every few years, old seasons mislead


def load_chases():
    """One row per legal ball of every completed second innings."""
    rows = []
    with zipfile.ZipFile(ROOT / "data/raw/ipl/ipl_json.zip") as z:
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            d = json.loads(z.read(name))
            winner = d["info"]["outcome"].get("winner")
            if winner is None or len(d["innings"]) < 2:  # ties and washouts have no normal-time winner
                continue
            chase = d["innings"][1]
            need, balls = chase["target"]["runs"], round(chase["target"]["overs"] * 6)
            wickets, chasing = 10, chase["team"]
            date = d["info"]["dates"][0]
            for over in chase["overs"]:
                for ball in over["deliveries"]:
                    need -= ball["runs"]["total"]
                    wickets -= len(ball.get("wickets", []))
                    if {"wides", "noballs"} & set(ball.get("extras", {})):
                        continue
                    balls -= 1
                    rows.append((name[:-5], date, chasing, need, balls, wickets, int(winner == chasing)))
    m = pd.DataFrame(rows, columns=["match", "date", "team", "need", "balls", "wickets", "won"])
    m["year"] = m.date.str[:4].astype(int)
    m["live"] = (m.need > 0) & (m.balls > 0) & (m.wickets > 0)
    return m.sort_values(["date", "match"], kind="stable").reset_index(drop=True)


def features(m):
    balls = m.balls.clip(lower=1)
    per_ball = m.need.clip(lower=0) / balls
    return pd.DataFrame({"rate": per_ball, "rate_pressure": per_ball * np.sqrt(balls), "wickets": m.wickets,
                         "wickets_late": m.wickets * np.sqrt(balls / 120), "time": np.sqrt(balls / 120)}, index=m.index)


def walk_forward(m, window):
    """Win probability for every season from 2010 on, each fitted only on the `window` seasons before it."""
    live = m[m.live]
    X, p = features(live), pd.Series(np.nan, index=m.index)
    for year in range(2010, m.year.max() + 1):
        tr, te = live.year.between(year - window, year - 1), live.year == year
        p[live.index[te]] = LogisticRegression(C=10, max_iter=5000).fit(X[tr], live.won[tr]).predict_proba(X[te])[:, 1]
    return p.where(m.live, m.won.astype(float))


def run():
    """Test on 2023-2026: three and a half years newer than the NBA file."""
    m = load_chases()
    m = m[m.year >= 2008]
    m["p_all"], m["p"] = walk_forward(m, 99), walk_forward(m, WINDOW)
    m = m[m.year >= 2010].copy()
    test = m[m.live & (m.year >= 2023)]
    scores = {name: {"log_loss": log_loss(test.won, test[c]), "ece": calibration(test.won, test[c])[1]}
              for name, c in {"last 2 seasons": "p", "all past seasons": "p_all"}.items()}
    m["certainty"] = np.maximum(m.p, 1 - m.p)
    m["garbage"] = (m.certainty >= GARBAGE) & m.live
    by = m.groupby("match")
    later = by[["garbage", "live"]].shift(-AHEAD)
    ask = m.live & ~m.garbage & (later.live == True)  # noqa: E712 - NaN past the last ball must be False
    fav = np.where(m.p >= 0.5, 1, -1)
    F = pd.DataFrame({
        "certainty": m.certainty, "balls": m.balls, "need": m.need, "wickets": m.wickets, "favours_chase": fav,
        "swing6": (m.p - by.p.shift(6).fillna(m.p)) * fav,
        "volatility": by.p.diff().abs().fillna(0).groupby(m.match).rolling(12, min_periods=1).sum().droplevel(0)})[ask]
    _, _, alarm = train_alarm(F, later.garbage[ask].astype(int), "balls", m.match[ask], (m.year <= 2022)[ask], (m.year >= 2023)[ask])
    return {"matches": int(m.match.nunique()), "test_matches": int(test.match.nunique()), "last_match": m.date.max(),
            "win_prob": scores, "alarm": alarm, "garbage_share": float(m[m.live & (m.year >= 2023)].garbage.mean())}


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=float))
