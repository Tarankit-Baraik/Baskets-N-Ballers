"""Which ads to show in which US TV market, for profit, for new customers, or to keep customers."""
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression

from bnb import geo, spending

LESS, MORE = 0.5, 2.0  # a market may get half to double the national share of a category. Assumption, not data.
CPS_URL = geo.CENSUS + "/programs-surveys/cps/datasets/{0}/supp/nov{1}pub.zip"
# First column (counted from 1) of each answer in the November internet supplement: cable or satellite now,
# smart TV or streaming stick, internet at home.
CPS = {21: (1182, 1021, 1029), 23: (1180, 1021, 1029), 25: (1156, 1021, 1027)}
SEGMENTS = ["offline", "cable", "first_stream", "streamer"]


def download():
    geo.download()
    spending.download()
    for y in CPS:
        geo.save(geo.RAW / f"nov{y}pub.zip", CPS_URL.format(2000 + y, y))


def tv_survey(year):
    """One row per home from the Census Bureau's Current Population Survey: how it gets TV, with age, income and state."""
    cable, box, online = CPS[year]
    spans = {"income": (39, 40), "weight": (47, 56), "state": (93, 94), "role": (118, 119), "years": (122, 123),
             "cable": (cable, cable + 1), "box": (box, box + 1), "online": (online, online + 1)}
    z = zipfile.ZipFile(geo.RAW / f"nov{year}pub.zip")
    d = pd.read_fwf(z.open(next(n for n in z.namelist() if n.endswith(".dat"))), colspecs=[(a - 1, b) for a, b in spans.values()], names=list(spans))
    d = d[d.role.isin([40, 41]) & (d.weight > 0) & d.cable.isin([1, 2])].sort_values("income")
    kind = np.select([d.online != 1, d.cable == 1, d.box != 1], SEGMENTS[:3], SEGMENTS[3])
    bracket = d.groupby("income").weight.sum() / d.weight.sum()
    return pd.DataFrame({"kind": kind, "weight": d.weight / d.weight.mean(), "state": d.state, "year": year,
                         "age": np.searchsorted(spending.AGES, d.years, side="right") - 1, "rank": d.income.map(bracket.cumsum() - bracket / 2)})


def tv_features(age, rank, state, states):
    state = np.asarray(state)
    return np.hstack([spending.design(age, rank, np.zeros(len(state)))[:, :-4], (state[:, None] == np.array(states)).astype(float)])


def fit_tv(d, states):
    return LogisticRegression(C=0.3, max_iter=3000).fit(tv_features(d.age, d["rank"], d.state, states), d.kind, sample_weight=d.weight)


def streaming_homes(market):
    """Share of homes in each segment by county, and a check of 2021 and 2023 answers against 2025."""
    waves = {y: tv_survey(y) for y in CPS}
    states = sorted(waves[25].state.unique())
    past, now = pd.concat([waves[21], waves[23]]), waves[25]
    old = fit_tv(past, states)
    guess = old.predict_proba(tv_features(now.age, now["rank"], now.state, states))
    truth = (now.kind.to_numpy()[:, None] == old.classes_).astype(float)
    flat = np.average(past.kind.to_numpy()[:, None] == old.classes_, axis=0, weights=past.weight)
    loss = lambda p: float(-np.average((truth * np.log(p)).sum(1), weights=now.weight))
    by_state = lambda v: pd.Series(v * now.weight.to_numpy()).groupby(now.state.to_numpy()).sum() / now.groupby("state").weight.sum()
    at = {k: i for i, k in enumerate(old.classes_)}
    share = lambda d: {k: round(float(d.weight[d.kind == k].sum() / d.weight.sum()), 4) for k in SEGMENTS}
    metrics = {"homes": len(now), "by_year": {2000 + y: share(d) for y, d in waves.items()}, "log_loss_model": loss(guess), "log_loss_national": loss(flat[None]),
               "state_corr": {k: round(float(np.corrcoef(by_state(guess[:, at[k]]), by_state(truth[:, at[k]]))[0, 1]), 3) for k in SEGMENTS[1:]}}
    model = fit_tv(now, states)
    homes, age, rank = spending.cells()
    fips = homes.index.str[:2].astype(int)
    out = np.zeros((len(homes), 4))
    for s in states:
        out[fips == s] = homes.to_numpy()[fips == s] @ model.predict_proba(tv_features(age, rank, np.full(64, s), states))
    return pd.DataFrame(out, homes.index, model.classes_)[SEGMENTS], metrics


def plan(value, share, weight):
    """Best mix of ad categories for every market.

    value[c, z]: what one view of category c is worth in market z, national average 1.
    Every category keeps its national number of views (share[c]) and every market keeps its number of slots.
    """
    C, Z = value.shape
    A = np.zeros((Z + C, C * Z))
    for z in range(Z):
        A[z, z::Z] = 1
    for c in range(C):
        A[Z + c, c * Z:(c + 1) * Z] = weight
    bounds = [(LESS * s, min(MORE * s, 1)) for s in share for _ in range(Z)]
    r = linprog(-(value * weight).ravel(), A_eq=A, b_eq=np.r_[np.ones(Z), share], bounds=bounds, method="highs")
    if r.status:
        raise ValueError(r.message)
    return r.x.reshape(C, Z)


def gain(value, mix, share, weight):
    return float((value * weight * mix).sum() / (value * weight * share[:, None]).sum() - 1)


def relative(table, per, weight):
    """Dollars per home, divided by the national average an ad view would meet."""
    v = (table / per).to_numpy()
    return v / (v @ weight)[:, None]


def census_sales():
    """Sales by county and industry from the 2022 Economic Census. Withheld figures stay empty."""
    want = {c["census"]: n for n, c in spending.CATEGORIES.items() if "census" in c}
    out = {}
    for sector in ("44", "72"):
        z = zipfile.ZipFile(geo.RAW / f"ec{sector}.zip")
        d = pd.read_csv(z.open(f"EC22{sector}BASIC.dat"), sep="|", usecols=["GEO_ID", "NAICS2022", "RCPTOT", "RCPTOT_F"], dtype=str, encoding="latin-1")
        d = d[d.GEO_ID.str.startswith("0500000US") & d.NAICS2022.isin(want)]
        for code, v in d.groupby("NAICS2022"):
            out[want[code]] = pd.to_numeric(v.RCPTOT.where(v.RCPTOT_F.isna())).groupby(v.GEO_ID.str[9:]).first()
    return pd.DataFrame(out)


def check(spend, survey_only, homes, market, weight, size):
    """Does the plan hold up on sales that no model here was fitted on?

    Uses every category whose census sales are published for markets that hold half of all homes.
    """
    sales = census_sales().reindex(homes.index)
    total = homes.groupby(market).sum()
    cover = pd.DataFrame({n: (homes * sales[n].notna()).groupby(market).sum() / total for n in sales})
    names = [n for n in sales if total[cover[n] > 0.9].sum() > total.sum() / 2]
    per_market = {}
    for n in sales:
        u = cover.index[cover[n] > 0.9]
        w = (total[u] / total[u].sum()).to_numpy()
        real, guess = (v.groupby(market).sum()[u].to_numpy() / total[u].to_numpy() for v in (sales[n], spend[n]))
        real, guess = real / (real @ w), guess / (guess @ w)
        per_market[n] = {"markets": len(u), "error": float(np.abs(real - guess) @ w), "error_same_everywhere": float(np.abs(real - 1) @ w)}
    u = cover.index[(cover[names] > 0.9).all(axis=1)]
    w = (weight[u] / weight[u].sum()).to_numpy()
    share = (size[names] / size[names].sum()).to_numpy()
    sold = (homes.to_frame("h").join(sales[names]).groupby(market).sum().loc[u])
    real = relative(sold[names].T, sold.h, w)
    out = {"categories": names, "markets": len(u), "home_share": float(total[u].sum() / total.sum()), "by_category": per_market}
    rng = np.random.default_rng(0)
    state = pd.Series(homes.index.str[:2], homes.index)
    flat = pd.DataFrame({n: homes * state.map(spend[n].groupby(state).sum() / homes.groupby(state).sum()) for n in names})
    for label, table in (("plan", spend), ("survey_only", survey_only), ("state_only", flat)):
        value = relative(table[names].groupby(market).sum().loc[u].T, total[u], w)
        mix = plan(value, share, w)
        out[label] = {"promised": gain(value, mix, share, w), "real": gain(real, mix, share, w)}
        if label == "plan":
            out["shuffled_p95"] = float(np.percentile([gain(real, mix[:, rng.permutation(len(u))], share, w) for _ in range(500)], 95))
    out["best_possible"] = gain(real, plan(real, share, w), share, w)
    return out


def build(names):
    """Everything the map shows. names: team code to team name."""
    g = geo.counties()
    raw, spend, homes = spending.county_spending(g)
    g = g.loc[homes.index]
    market = g.market
    tv, tv_metrics = streaming_homes(g)
    total = homes.groupby(market).sum()
    online = geo.acs("b28002")[2].loc[homes.index].groupby(market).sum()
    fans, guessed = geo.interest(total.index)
    weight = online * fans / (online * fans).sum()
    w = weight.to_numpy()
    accounts, ads = spending.state_accounts().sum(), spending.ad_budgets()
    size = pd.Series({n: accounts[n] * ads[n] for n in spending.CATEGORIES})
    dollars = spend["profit"].groupby(market).sum().div(total, axis=0)
    goals, metrics = {}, {"markets": len(total), "counties": len(homes), "homes": int(homes.sum()), "no_search_data": guessed,
                          "ad_share_of_sales": ads, "survey_rows": len(spending.households()), "explained": spending.score(), "tv": tv_metrics}
    for goal in spending.GOALS:
        cats = list(spend[goal])
        share = (size[cats] / size[cats].sum()).to_numpy()
        value = relative(spend[goal].groupby(market).sum().T, total, w)
        mix = plan(value, share, w)
        goals[goal] = {"categories": cats, "share": share.round(4).tolist(), "index": value.T.round(2).tolist(), "mix": mix.T.round(4).tolist(),
                       "gain": ((value * mix).sum(0) / (value * share[:, None]).sum(0) - 1).round(4).tolist()}
        metrics.setdefault("gain", {})[goal] = gain(value, mix, share, w)
    metrics["check"] = check(spend["profit"], raw["profit"], homes, market, weight, size)

    lat, lon = ((g[c].astype(float) * homes).groupby(market).sum() / total for c in ("INTPTLAT", "INTPTLONG"))
    at_home = pd.Series({t: g.market[f] if f in g.index else None for t, f in geo.TEAMS.items()})
    court = g.loc[list(geo.TEAMS.values()), ["INTPTLAT", "INTPTLONG"]].astype(float).to_numpy()
    shape = geo.shapes(lambda f: market.get(geo.OLD_CONNECTICUT.get(f, f)))
    segments = tv.groupby(market).sum().div(total, axis=0)
    rows = []
    for m in total.index:
        away = geo.miles(court[:, 0], court[:, 1], lat[m], lon[m])
        teams = list(at_home.index[at_home == m]) or [list(geo.TEAMS)[int(away.argmin())]]
        rows.append({"name": m, "homes": int(total[m]), "online": round(float(online[m] / total[m]), 3), "fans": round(float(fans[m]), 2), "weight": round(float(weight[m]), 6),
                     "teams": teams, "local": bool((at_home == m).any()), "miles": 0 if (at_home == m).any() else round(float(away.min())),
                     "spend": dollars.loc[m].round().astype(int).tolist(), "tv": segments.loc[m, SEGMENTS[1:]].round(3).tolist(), "path": shape[m]})
    nation = (tv.sum() / homes.sum())[SEGMENTS[1:]].round(3).tolist()
    return {"categories": list(dollars), "goals": goals, "tv": {"segments": SEGMENTS[1:], "nation": nation}, "team_names": names, "markets": rows}, metrics
