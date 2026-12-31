"""Run every step and write artifacts.

python -m bnb.pipeline fetch   download everything (about 30 minutes, resumable)
python -m bnb.pipeline train   fit every model and write artifacts/ (about 3 minutes)
"""
import json
import sys

import numpy as np
import pandas as pd

from bnb import attention, data, ipl, markets, pricing, wiki, winprob

TITLES = wiki.ROOT / "data/raw/titles.json"
ARTIFACTS = wiki.ROOT / "artifacts"
N_NIGHTS = 48
BASE_CPM = 30.0      # dollars per thousand impressions for the average break. Assumption, not data.
VIEWING_SHARE = 0.02  # share of a city's TV homes watching the average break. Assumption, not data.
# Illustrative buyers for the allocation demo.
CAMPAIGNS = [
    {"name": "National auto", "cities": list(data.CITIES), "budget": 60_000, "value_cpm": 38, "per_game": 4},
    {"name": "Streaming launch", "cities": list(data.CITIES), "budget": 45_000, "value_cpm": 44, "per_game": 3},
    {"name": "Insurance", "cities": list(data.CITIES), "budget": 50_000, "value_cpm": 35, "per_game": 4},
    {"name": "Quick service food", "cities": list(data.CITIES), "budget": 40_000, "value_cpm": 41, "per_game": 5},
    {"name": "West coast grocer", "cities": ["Los Angeles", "Phoenix"], "budget": 25_000, "value_cpm": 46, "per_game": 5},
    {"name": "LA film studio", "cities": ["Los Angeles"], "budget": 30_000, "value_cpm": 55, "per_game": 4},
    {"name": "Chicago hospital group", "cities": ["Chicago"], "budget": 12_000, "value_cpm": 48, "per_game": 5},
    {"name": "Texas energy", "cities": ["Houston"], "budget": 10_000, "value_cpm": 50, "per_game": 6},
    {"name": "Philadelphia bank", "cities": ["Philadelphia"], "budget": 12_000, "value_cpm": 47, "per_game": 5},
    {"name": "Desert resorts", "cities": ["Phoenix"], "budget": 8_000, "value_cpm": 52, "per_game": 5},
]


def article_titles(games, points):
    """Titles for team pages, team season pages and every player who scored in 2021-22 or 2022-23."""
    if TITLES.exists():
        return json.loads(TITLES.read_text(encoding="utf-8"))
    names = games[games.season == 2022].groupby("home").home_name.first().replace("LA Clippers", "Los Angeles Clippers")
    teams = {}
    for abbr, name in names.items():
        page = name.replace(" ", "_")
        teams[abbr] = [page, f"2021–22_{page}_season", f"2022–23_{page}_season"]
    recent = points[points.game_id.isin(games[games.season >= 2021].game_id)]
    players = wiki.resolve_titles(sorted(recent.player.dropna().unique()))
    out = {"teams": teams, "players": players}
    TITLES.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def fetch():
    data.download()
    print("games, play-by-play and IPL files ready", flush=True)
    games, events = data.load_games(), data.load_events()
    titles = article_titles(games, data.player_points(events))
    print(len(titles["teams"]), "teams,", len(titles["players"]), "player articles", flush=True)
    wanted = [t for v in titles["teams"].values() for t in v] + list(titles["players"].values())
    # 22:00 to 06:59 UTC covers the hour before a 7 pm Eastern tip-off to the end of a 10:30 pm one.
    hours = [night + pd.Timedelta(hours=h) for night in data.sample_nights(games, N_NIGHTS) for h in range(22, 31)]
    print("cached", wiki.fetch_hours(hours, wanted), "of", len(hours), "hours")


def allocation_nights(b, n=15):
    """Runs the allocator on random 2022-23 nights with at least three focal-city games."""
    b = b[b.season == 2022]
    # Each game is sold in the home city, or the visitors' city when only they are focal.
    b = b.assign(city=b.home.map(data.TEAM_CITY).fillna(b.away.map(data.TEAM_CITY))).dropna(subset=["city"])
    per_night = b.groupby("game_date").game_id.nunique()
    nights = per_night[per_night >= 3].index
    rows, demo = [], None
    for night in pd.Series(nights).sample(n, random_state=7):
        s = b[b.game_date == night].sort_values(["wall", "game_id"]).reset_index(drop=True)
        homes = s.city.map(lambda c: data.CITIES[c]["tv_homes"])
        s["impressions"] = homes * VIEWING_SHARE * np.exp(s.forecast) / 1000
        s["cpm"] = BASE_CPM
        best, fcfs, value, cost = pricing.allocate(s, CAMPAIGNS)
        rows.append({"night": str(night.date()), "games": int(s.game_id.nunique()), "breaks": len(s),
                     "optimised": float((best * value).sum()), "first_come": float((fcfs * value).sum())})
        if demo is None:
            by_city = {c["name"]: {k: int(best[i][(s.city == k).to_numpy()].sum()) for k in data.CITIES}
                       for i, c in enumerate(CAMPAIGNS)}
            demo = {"night": rows[0]["night"], "spots": by_city,
                    "spend": {c["name"]: float((best[i] * cost).sum()) for i, c in enumerate(CAMPAIGNS)}}
    gain = [r["optimised"] / r["first_come"] - 1 for r in rows]
    return {"nights": rows, "mean_gain": float(np.mean(gain)), "min_gain": min(gain), "max_gain": max(gain), "demo": demo}


def pick_replays(b, games):
    """Per focal team in 2022-23: its two biggest swings, two flattest games and two at random."""
    s = b[b.season == 2022].groupby("game_id").actual.mean()
    g = games.set_index("game_id").loc[s.index].assign(level=s)
    ids = []
    for team in data.TEAM_CITY:
        t = g[(g.home == team) | (g.away == team)].sort_values("level")
        ids += list(t.index[-2:]) + list(t.index[:2]) + list(t.sample(2, random_state=7).index)
    return list(dict.fromkeys(ids))


def train():
    ARTIFACTS.mkdir(exist_ok=True)
    games, events = data.load_games(), data.load_events()
    points, breaks, titles = data.player_points(events), data.ad_breaks(events), article_titles(games, None)
    m = data.minute_panel(events, games)
    out = {"data": {"games": int(m.game_id.nunique()), "minutes": len(m), "events": len(events),
                    "first_game": str(m.game_date.min().date()), "last_game": str(m.game_date.max().date())}}
    print("panel", len(m), flush=True)

    wp, out["win_prob"] = winprob.fit_wp(m)
    m = winprob.add_excitement(m, wp)
    alarms, out["alarm"] = {}, {}
    for h in winprob.HORIZONS:
        alarms[h], out["alarm"][h] = winprob.fit_alarm(m, h)
        alarms[h].save_model(ARTIFACTS / f"alarm{h}.ubj")
    m = winprob.add_alarm(m, alarms)
    print("win probability and alarms", flush=True)

    s = m[m.season >= 2021]
    ids, y = attention.game_views(s, titles, points)
    keep, x = attention.game_inputs(s[s.game_id.isin(ids)])
    y = y[[ids.index(g) for g in keep]]
    night = games.set_index("game_id").game_date[keep].astype(str).to_numpy()
    fit, out["attention"] = attention.evaluate(y, x, night)
    beta = float(fit["beta"][-1])
    m["attention"] = attention.attention_path(m, fit["phi"], beta)
    typical = attention.typical_path(m)
    m["attention"] -= m.minute.clip(upper=typical.index.max()).map(typical)
    late = m[m.live & (m.season == 2022) & (m.period == 4)]
    out["attention"]["fourth_quarter_gap"] = float(
        np.exp(late.attention[late.garbage].mean() - late.attention[~late.garbage].mean()) - 1)
    print("attention", out["attention"], flush=True)

    out["pricing"], forecasts, levels = {}, {}, {}
    for h in winprob.HORIZONS:
        b, levels[h] = pricing.break_table(m, breaks, h)
        forecasts[h], score = pricing.fit_forecast(b)
        out["pricing"][h] = {"forecast": score, "policies": pricing.simulate(b, forecasts[h])}
    out["pricing"]["sweep"] = pricing.sweep(b, forecasts[10])  # b is the 10-minute table
    out["pricing"]["breaks"] = int((b.season == 2022).sum())
    unit = pricing.best_price([1.0], 10, 0.5)
    b["forecast"] = forecasts[10].predict(b[pricing.FORECAST_COLS])
    out["guarantee"] = pricing.guarantee_split(b, games)
    out["allocation"] = allocation_nights(b)
    print("pricing", flush=True)

    team_daily = wiki.fetch_daily([v[0] for v in titles["teams"].values()], "20180801", "20230731")
    d = markets.matchups(games[games.season >= 2018], team_daily, titles["teams"])
    out["elasticity"] = markets.excitement_elasticity(d, m)
    demand, out["city_demand"] = markets.city_demand(d)
    focal = points[points.game_id.isin(games[games.season >= 2021].game_id) & points.team.isin(data.TEAM_CITY)]
    n = focal.groupby("player").size()
    regulars = [p for p in n[n >= 20].index if p in titles["players"]]
    player_daily = wiki.fetch_daily([titles["players"][p] for p in regulars], "20190901", "20230731")
    latest, out["momentum"] = markets.player_momentum(games, points, player_daily, titles["players"])
    print("markets", flush=True)
    out["ipl"] = ipl.run()

    write("summary", out)
    write("model", {
        "wp": {"coef": wp.coef_.tolist(), "intercept": wp.intercept_.tolist()},
        "attention": {"phi": fit["phi"], "beta": beta, "typical": typical.round(5).tolist()},
        "forecast": {h: {"coef": f.coef_.tolist(), "intercept": float(f.intercept_), "level": levels[h]}
                     for h, f in forecasts.items()}, "unit_price": unit, "base_cpm": BASE_CPM})
    write("players", [{"player": r.player, "team": r.team, "city": data.TEAM_CITY[r.team], "ppg": round(r.ppg, 1),
                       "views_now": round(float(np.exp(r.d14))), "views_next": round(float(np.exp(r.predicted))),
                       "value_gap": round(float(np.exp(r.value_gap) - 1), 3), "as_of": str(r.game_date.date())}
                      for r in latest.sort_values("value_gap", ascending=False).itertuples()])
    write("cities", city_cards(m, b, demand))
    write("replays", replays(m, b, games, unit))
    print("done", flush=True)


def city_cards(m, b, demand):
    """What each focal team's 2022-23 inventory looked like."""
    live, cards = m[m.live & (m.season == 2022)], []
    for team, city in data.TEAM_CITY.items():
        mine = live[(live.home == team) | (live.away == team)]
        br = b[(b.season == 2022) & ((b.home == team) | (b.away == team))]
        t = demand[demand.team == team].nlargest(3, "predicted")
        cards.append({
            "team": team, "city": city, "tv_homes": data.CITIES[city]["tv_homes"], "games": int(mine.game_id.nunique()),
            "garbage_share": round(float(mine.garbage.mean()), 4), "breaks_in_garbage": round(float(br.garbage.mean()), 4),
            "audience": round(float(np.exp(br.actual).mean()), 4),
            "premium": [{"date": str(r.date.date()), "opponent": r.opponent, "home": bool(r.home),
                         "predicted": round(float(np.exp(r.predicted) - 1), 3), "actual": round(float(np.exp(r.lift) - 1), 3)}
                        for r in t.itertuples()]})
    return cards


def replays(m, b, games, unit):
    ids = pick_replays(b, games)
    info, panel, slots = games.set_index("game_id"), dict(list(m[m.game_id.isin(ids)].groupby("game_id"))), b.groupby("game_id")
    out = []
    for i in ids:
        g, p, s = info.loc[i], panel[i], slots.get_group(i)
        out.append({
            "id": i, "date": str(g.game_date.date()), "home": g.home, "away": g.away, "home_name": g.home_name,
            "away_name": g.away_name, "score": [int(g.pts_home), int(g.pts_away)],
            "city": data.TEAM_CITY.get(g.home) or data.TEAM_CITY.get(g.away),
            "period": p.period.astype(int).tolist(), "clock": p.secs_left.astype(int).tolist(),
            "margin": p.margin.astype(int).tolist(), "p": p.p.round(3).tolist(), "garbage": p.garbage.astype(int).tolist(),
            "risk": p.risk10.round(3).tolist(),
            "breaks": [{"minute": int(r.wall - p.wall.iloc[0]), "kind": r.kind,
                        "price": round(float(pricing.quote(np.exp(r.forecast), 1.0)), 3),
                        "audience": round(float(np.exp(r.actual)), 3)} for r in s.itertuples()]})
    return sorted(out, key=lambda r: r["date"])


def write(name, obj):
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=float, allow_nan=False)
    (ARTIFACTS / f"{name}.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    {"fetch": fetch, "train": train}[sys.argv[1]]()
