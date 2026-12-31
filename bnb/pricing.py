"""Break pricing, guarantee split and cross-city allocation.

No public data holds ad bids, so buyers are modelled and the assumptions are swept:
- buyers per break are Poisson(`buyers`), each wants one spot
- a buyer's value for a spot is log-normal with spread `spread`, times the audience delivered
Audience is an index where 1.0 is the average break of the training season. Prices are in the same units.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import norm, poisson
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from bnb.data import TEST, TRAIN

SPOTS = 5              # 30-second spots in a 2:30 break
FLOOR, CEILING = 0.5, 2.0
GRID = np.linspace(0.2, 4, 381)
FORECAST_COLS = ["attention", "volatility", "closeness", "certainty", "clock", "risk"]


def expected_sold(price, audience, buyers, spread):
    """Buyers willing to pay `price` are a thinned Poisson, so the expected fill has a closed form."""
    ratio = np.asarray(price, float) / np.asarray(audience, float)
    rate = buyers * norm.sf(np.log(ratio) / spread)
    return sum(poisson.sf(k, rate) for k in range(SPOTS))


def best_price(audience, buyers, spread):
    """The single price with the highest average revenue over these breaks."""
    a = np.asarray(audience, float).ravel()
    if len(a) > 200:  # 200 quantiles describe the distribution and make the search about 100 times faster
        a = np.quantile(a, (np.arange(200) + 0.5) / 200)
    revenue = GRID * expected_sold(GRID[:, None], a[None, :], buyers, spread).mean(axis=1)
    return float(GRID[np.argmax(revenue)])


def quote(audience, unit_price):
    """Price for a forecast audience, held between half and double the average-break price."""
    return unit_price * np.clip(audience, FLOOR, CEILING)


# --- audience at each break, and its forecast ------------------------------------------------------

def break_table(m, breaks, horizon):
    """Joins each break to its game-driven log attention and to what was known `horizon` minutes earlier."""
    now = m.loc[m.live, ["game_id", "wall", "season", "game_date", "home", "away", "garbage"]].assign(actual=m.attention)
    seen = m[["game_id", "attention", "volatility", "closeness", "certainty"]].assign(
        clock=m.secs_left / 2880, risk=m[f"risk{horizon}"], wall=m.wall + horizon)
    b = breaks.merge(now, on=["game_id", "wall"]).merge(seen, on=["game_id", "wall"])
    # Audience is an index: 1.0 is the average break of the last training season.
    level = np.log(np.exp(b.actual[b.season == TRAIN]).mean())
    return b.assign(actual=b.actual - level, attention=b.attention - level), float(level)


def fit_forecast(b):
    """Attention at the break from the state `horizon` minutes earlier. Trained on 2024-25, scored on 2025-26."""
    tr, te = b.season == TRAIN, b.season == TEST
    model = LinearRegression().fit(b.loc[tr, FORECAST_COLS], b.actual[tr])
    return model, {"r2": r2_score(b.actual[te], model.predict(b.loc[te, FORECAST_COLS])),
                   "r2_no_change": r2_score(b.actual[te], b.attention[te])}


def simulate(b, forecast, truth=1.0, belief=1.0, buyers=10, spread=0.5):
    """Replays every 2025-26 break under each policy. All tuned prices come from 2024-25.

    truth: how strongly real viewers respond, as a multiple of the pageview estimate. belief: what we price with.
    The static price is tuned knowing the truth, which favours the baseline.
    """
    b = b.assign(audience=np.exp(truth * b.actual))
    tr, te = b[b.season == TRAIN], b[b.season == TEST]
    unit = best_price([1.0], buyers, spread)
    card = tr.groupby(tr.period.clip(upper=4)).audience.apply(lambda a: best_price(a, buyers, spread))
    prices = {"static": np.full(len(te), best_price(tr.audience, buyers, spread)),
              "rate card": te.period.clip(upper=4).map(card).to_numpy(),
              "dynamic": quote(np.exp(belief * forecast.predict(te[FORECAST_COLS])), unit),
              "oracle": quote(te.audience.to_numpy(), unit)}
    per_game, out = {}, {}
    a = te.audience.to_numpy()
    for name, p in prices.items():
        sold = expected_sold(p, a, buyers, spread)
        paid_for = p / unit  # the audience this price is worth
        per_game[name] = pd.Series(p * sold).groupby(te.game_id.to_numpy()).sum()
        out[name] = {"revenue_per_break": float((p * sold).mean()), "fill": float(sold.mean() / SPOTS),
                     "cpm_index": float((p * sold).sum() / (a * sold).sum() / unit),
                     "wasted_share": float((sold * np.maximum(paid_for - a, 0)).sum() / (sold * paid_for).sum())}
    rng = np.random.default_rng(0)
    d = per_game["static"].to_numpy()
    pick = rng.integers(0, len(d), (500, len(d)))
    for name in ("rate card", "dynamic", "oracle"):
        n = per_game[name].to_numpy()
        ratio = n[pick].sum(axis=1) / d[pick].sum(axis=1) - 1
        out[name]["uplift"] = float(n.sum() / d.sum() - 1)
        out[name]["uplift_ci"] = [float(v) for v in np.percentile(ratio, [2.5, 97.5])]
    out["dynamic"]["over_rate_card"] = float(per_game["dynamic"].sum() / per_game["rate card"].sum() - 1)
    return out


def sweep(b, forecast):
    """The uplift under other assumptions: audience response, buyer count, value spread, and a wrong belief."""
    def up(**kw):
        r = simulate(b, forecast, **kw)
        return {**kw, "uplift": r["dynamic"]["uplift"], "over_rate_card": r["dynamic"]["over_rate_card"], "wasted_static": r["static"]["wasted_share"],
                "wasted_dynamic": r["dynamic"]["wasted_share"]}
    levels = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
    return {"response_known": [up(truth=t, belief=t) for t in levels],
            "full_belief": [up(truth=t, belief=1.0) for t in levels],
            "half_belief": [up(truth=t, belief=0.5) for t in levels],
            "buyers": [up(buyers=n) for n in (6, 10, 16)], "spread": [up(spread=v) for v in (0.3, 0.5, 0.8)]}


# --- how much to guarantee before tip-off ----------------------------------------------------------

def guarantee_split(b, games, price=1.0, spot=0.8, make_good=1.5):
    """Newsvendor: guarantee the delivery quantile where selling one more unit firm stops paying.

    price: guaranteed rate. spot: rate for the rest. make_good: cost of each unit promised and not delivered.
    """
    level = (price - spot) / (make_good - spot)
    d = (b.assign(units=np.exp(b.actual) * SPOTS).groupby("game_id").units.sum().rename("delivered").reset_index()
         .merge(games, on="game_id"))
    X = pd.DataFrame({"gap": d.elo_diff.abs(), "quality": d.elo_home + d.elo_away, "month": d.game_date.dt.month,
                      "playoffs": (d.season_type == "Playoffs").astype(int)})
    tr, te = d.season == TRAIN, d.season == TEST
    model = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=level, n_estimators=120, max_depth=3,
                             learning_rate=0.05, min_child_weight=30, random_state=0, n_jobs=8)
    model.fit(X[tr], d.delivered[tr])
    got = d.delivered[te].to_numpy()
    plans = {"guarantee the average": np.full(te.sum(), d.delivered[tr].mean()),
             "same quantile for all": np.full(te.sum(), d.delivered[tr].quantile(level)),
             "quantile model": model.predict(X[te])}
    out = {}
    for name, g in plans.items():
        income = price * g + spot * np.maximum(got - g, 0) - make_good * np.maximum(g - got, 0)
        out[name] = {"income_per_game": float(income.mean()), "guaranteed_share": float(g.mean() / got.mean()),
                     "short_games": float((g > got).mean())}
    return {"quantile": level, "plans": out}


# --- which campaign goes where ---------------------------------------------------------------------

def allocate(slots, campaigns):
    """Integer programme: maximise buyer value subject to break capacity, budgets, cities and per-game caps.

    slots: game_id, city, impressions (thousands), cpm. campaigns: name, cities, budget, value_cpm, per_game.
    Returns the spots matrix (campaigns x slots) and the first-come-first-served matrix.
    """
    nc, ns = len(campaigns), len(slots)
    cost = (slots.impressions * slots.cpm).to_numpy()
    imp = slots.impressions.to_numpy()
    ok = np.array([[c in camp["cities"] for c in slots.city] for camp in campaigns])
    value = np.array([camp["value_cpm"] for camp in campaigns])[:, None] * imp[None, :]
    games = pd.factorize(slots.game_id)[0]
    rows, cap = [], []
    for s in range(ns):
        r = np.zeros((nc, ns)); r[:, s] = 1
        rows.append(r.ravel()); cap.append(SPOTS)
    for c, camp in enumerate(campaigns):
        r = np.zeros((nc, ns)); r[c] = cost
        rows.append(r.ravel()); cap.append(camp["budget"])
        for g in range(games.max() + 1):
            r = np.zeros((nc, ns)); r[c, games == g] = 1
            rows.append(r.ravel()); cap.append(camp["per_game"])
    # One spot per campaign and break: nobody wants to follow their own ad.
    res = milp(-value.ravel(), constraints=LinearConstraint(np.array(rows), -np.inf, cap),
               integrality=np.ones(nc * ns), bounds=Bounds(0, ok.ravel().astype(float)),
               options={"time_limit": 20, "mip_rel_gap": 0.005})
    if res.x is None:
        raise RuntimeError(f"allocation failed: {res.message}")
    best = res.x.round().reshape(nc, ns)

    fcfs = np.zeros((nc, ns))
    left, room = [c["budget"] for c in campaigns], np.full(ns, SPOTS)
    for c, camp in enumerate(campaigns):
        used = np.zeros(games.max() + 1)
        for s in range(ns):
            if ok[c, s] and room[s] and used[games[s]] < camp["per_game"] and left[c] >= cost[s]:
                fcfs[c, s] = 1
                room[s] -= 1
                used[games[s]] += 1
                left[c] -= cost[s]
    return best, fcfs, value, cost
