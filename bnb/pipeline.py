"""Run every step and write artifacts.

python -m bnb.pipeline fetch   download everything (about an hour, resumable)
python -m bnb.pipeline train   fit every model and write web/artifacts/ (about 10 minutes)
"""
import json
import sys

import numpy as np
import pandas as pd

from bnb import attention, corpus, data, markets, pricing, streaming, wiki, winprob, wnba

TITLES = wiki.ROOT / "data/raw/titles.json"
ARTIFACTS = wiki.ROOT / "web/artifacts"  # everything the public page may read
MODELS = wiki.ROOT / "models"
AS_OF = "20261231"  # last day of daily pageviews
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
    """Article titles for the 30 teams and every player who scored since 2021-22."""
    if TITLES.exists():
        return json.loads(TITLES.read_text(encoding="utf-8"))
    names = games.groupby("home").home_name.last().replace("LA Clippers", "Los Angeles Clippers")
    recent = points[points.game_id.isin(games[games.season >= 2021].game_id)]
    out = {"teams": names.str.replace(" ", "_").to_dict(),
           "players": wiki.resolve_titles(sorted(recent.player.unique()))}
    TITLES.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def night_sample(games):
    """Nights for the hourly pageviews: 5 in the held-out season to check the attention model, 67 before it to fit.

    shortcut: 5 nights leave a wide error on the held-out effect. Raise the first number and rerun fetch to narrow it.
    """
    recent = [d for d in data.sample_nights(games, [2023, 2024], 36) if d < pd.Timestamp("2024-11-12")]
    return data.sample_nights(games, [data.TEST], 5) + data.sample_nights(games, [2021, 2022], 48) + recent


def fetch():
    data.download()
    print("games and play-by-play ready", flush=True)
    games = data.load_games()
    titles = article_titles(games, data.player_points(data.load_events(), games))
    print(len(titles["teams"]), "teams,", len(titles["players"]), "player articles", flush=True)
    seasons = [attention.season_page(p, s) for p in titles["teams"].values() for s in range(2021, data.NOW)]
    wanted = [*titles["teams"].values(), *seasons, *titles["players"].values()]
    # 22:00 to 06:59 UTC covers the hour before a 7 pm Eastern tip-off to the end of a 10:30 pm one.
    hours = [night + pd.Timedelta(hours=h) for night in night_sample(games) for h in range(22, 31)]
    print("cached", wiki.fetch_hours(hours, wanted), "of", len(hours), "hours")


def allocation_nights(b, n=15):
    """Runs the allocator on random held-out nights with at least three focal-city games."""
    b = b[b.season == data.TEST]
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
    """Per focal team in the held-out season: its two biggest swings, two flattest games and two at random."""
    s = b[b.season == data.TEST].groupby("game_id").actual.mean()
    g = games.set_index("game_id").loc[s.index].assign(level=s)
    ids = []
    for team in data.TEAM_CITY:
        t = g[(g.home == team) | (g.away == team)].sort_values("level")
        ids += list(t.index[-2:]) + list(t.index[:2]) + list(t.sample(2, random_state=7).index)
    return list(dict.fromkeys(ids))


def trees(model, row):
    """An XGBoost model as flat arrays that web/engine.js can walk. `row` is any input, used to find the constant term."""
    out = []
    booster = model.get_booster()
    if model.early_stopping_rounds:
        booster = booster[:model.best_iteration + 1]  # predict() ignores the later trees too
    raw = json.loads(booster.save_raw("json"))["learner"]["gradient_booster"]["model"]
    for t, group in zip(raw["trees"], raw["tree_info"]):
        left, right = np.array(t["left_children"]), np.array(t["right_children"])
        if not (right[left >= 0] == left[left >= 0] + 1).all():
            raise ValueError("engine.js expects the right child right after the left one")
        # Shortest text that reads back as the same 32-bit number, so both engines take the same branch.
        out.append({"g": group, "f": t["split_indices"], "l": left.tolist(), "v": [float(str(np.float32(v))) for v in t["split_conditions"]]})
    groups = max(t["g"] for t in out) + 1
    x, total = np.asarray(row, np.float32), np.zeros(groups)
    for t in out:
        i = 0
        while t["l"][i] >= 0:
            i = t["l"][i] + (not x[t["f"][i]] < np.float32(t["v"][i]))
        total[t["g"]] += t["v"][i]
    want = booster.inplace_predict(x[None], predict_type="margin").ravel()
    return {"base": [round(float(v), 6) for v in want - total], "trees": out}


def train():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    games, events = data.load_games(), data.load_events()
    points, breaks, titles = data.player_points(events, games), data.ad_breaks(events), article_titles(games, None)
    m = data.minute_panel(events, games)
    out = {"data": {"games": int(m.game_id.nunique()), "minutes": len(m), "events": len(events),
                    "first_game": str(m.game_date.min().date()), "last_game": str(m.game_date.max().date())}}
    print("panel", len(m), flush=True)

    wp, out["win_prob"] = winprob.fit_wp(m)
    m = winprob.add_excitement(m, wp)
    everything, m = m, m[m.season >= 2021].reset_index(drop=True)
    alarms, out["alarm"] = {}, {}
    for h in winprob.HORIZONS:
        alarms[h], out["alarm"][str(h)] = winprob.fit_alarm(m, h)
    m = winprob.add_alarm(m, alarms)
    print("win probability and alarms", flush=True)

    X, at_break = streaming.live_features(m, breaks)
    end, widen, out["end"] = streaming.fit_end(m, X)
    breaker, level, out["break"] = streaming.fit_break(m, X, at_break)
    _, out["switch"] = streaming.fit_switch(m)
    plays = streaming.key_plays(events[events.game_id.isin(games.game_id[games.season == data.TEST])], games, wp)
    out["reel"] = streaming.reel_score(plays)
    out["wnba"] = wnba.run(wp, alarms[10], breaker)
    print("streaming", flush=True)
    from bnb import deep  # only training needs torch
    out["gru"] = deep.challenge(m)
    print("neural challenger", out["gru"], flush=True)

    ids, y = attention.game_views(m, titles, points)
    keep, x = attention.game_inputs(m[m.game_id.isin(ids)])
    y = y[[ids.index(g) for g in keep]]
    info = games.set_index("game_id").loc[keep]
    night, past = info.game_date.astype(str).to_numpy(), (info.season <= data.TRAIN).to_numpy()
    fit, out["attention"] = attention.evaluate(y[past], x[past], night[past], (y[~past], x[~past], night[~past]))
    own = {k: attention.fit(y[q], x[q], night[q]) for k in sorted(info.season.unique()) for q in [(info.season == k).to_numpy()]}
    out["attention"]["by_season"] = [{"season": data.label(k), "games": int((info.season == k).sum()), "beta": float(f["beta"][-1]),
                                      "se": float(f["se"][-1])} for k, f in own.items()]
    beta = float(fit["beta"][-1])
    m["attention"] = attention.attention_path(m, fit["phi"], beta)
    typical = attention.typical_path(m)
    m["attention"] -= m.minute.clip(upper=typical.index.max()).map(typical)
    late = m[m.live & (m.season == data.TEST) & (m.period == 4)]
    out["attention"]["fourth_quarter_gap"] = float(
        np.exp(late.attention[late.garbage].mean() - late.attention[~late.garbage].mean()) - 1)
    print("attention", out["attention"], flush=True)

    out["pricing"], forecasts, levels = {}, {}, {}
    for h in winprob.HORIZONS:
        b, levels[h] = pricing.break_table(m, breaks, h)
        forecasts[h], score = pricing.fit_forecast(b)
        out["pricing"][str(h)] = {"forecast": score, "policies": pricing.simulate(b, forecasts[h])}
    out["pricing"]["sweep"] = pricing.sweep(b, forecasts[10])  # b is the 10-minute table
    out["pricing"]["breaks"] = int((b.season == data.TEST).sum())
    unit = pricing.best_price([1.0], 10, 0.5)
    b["forecast"] = forecasts[10].predict(b[pricing.FORECAST_COLS])
    out["guarantee"] = pricing.guarantee_split(b, games)
    out["allocation"] = allocation_nights(b)
    print("pricing", flush=True)

    pages = titles["teams"]
    team_daily = wiki.fetch_daily(list(pages.values()), "20170801", AS_OF)
    views = team_daily.pivot_table(index="date", columns="title", values="views").fillna(0)
    d = markets.matchups(games, team_daily, pages)
    out["elasticity"] = markets.excitement_elasticity(d, everything)
    demand, out["city_demand"] = markets.city_demand(d)
    _, out["load"] = streaming.fit_load(streaming.nights(games[games.played], views, pages))
    season = streaming.rights_rows(games, views, pages)
    buyer, out["rights"] = streaming.fit_rights(season)
    focal = points[points.game_id.isin(games[games.season >= 2021].game_id) & points.team.isin(data.TEAM_CITY)]
    n = focal.groupby("player").size()
    regulars = [p for p in n[n >= 20].index if p in titles["players"]]
    player_daily = wiki.fetch_daily([titles["players"][p] for p in regulars], "20190901", AS_OF)
    latest, out["momentum"] = markets.player_momentum(games, points, player_daily, titles["players"])
    print("markets", flush=True)

    probe = X.iloc[0][streaming.LIVE_COLS]
    write("engine", {
        "wp": {"coef": wp.coef_[0].tolist(), "intercept": float(wp.intercept_[0])},
        "attention": {"phi": fit["phi"], "beta": beta, "typical": typical.round(5).tolist()},
        "forecast": {h: {"coef": f.coef_.tolist(), "intercept": float(f.intercept_), "level": levels[h]}
                     for h, f in forecasts.items()}, "base_cpm": BASE_CPM, "widen": widen, "break_alert": level,
        "alarm5": trees(alarms[5], winprob.alarm_features(m.iloc[:1]).iloc[0]),
        "alarm10": trees(alarms[10], winprob.alarm_features(m.iloc[:1]).iloc[0]),
        "end": trees(end, probe), "break": trees(breaker, probe)})
    for name, model in {"alarm5": alarms[5], "alarm10": alarms[10], "end": end, "break": breaker}.items():
        MODELS.mkdir(exist_ok=True)
        model.save_model(MODELS / f"{name}.ubj")

    players = [{"player": r.player, "team": r.team, "city": data.TEAM_CITY[r.team], "ppg": round(r.ppg, 1),
                "views_now": round(float(np.exp(r.d14))), "views_next": round(float(np.exp(r.predicted))),
                "value_gap": round(float(np.exp(r.value_gap) - 1), 3), "as_of": str(r.game_date.date())}
               for r in latest.sort_values("value_gap", ascending=False).itertuples()]
    cards, shows = city_cards(m, b, demand, games), replays(m, b, games, plays)
    soon, buy = upcoming(demand, games), rights_ahead(season, buyer, games)
    write("summary", out)
    write("players", players)
    write("cities", cards)
    write("replays", shows)
    write("upcoming", soon)
    write("rights", buy)
    # Going through JSON gives the documents the same rounding and string keys as the page.
    write("docs", corpus.build(json.loads((ARTIFACTS / "summary.json").read_text(encoding="utf-8")), cards, players[:40], soon, buy, shows))
    print("done", flush=True)


def city_cards(m, b, demand, games):
    """What each focal team's inventory looked like in the held-out season."""
    live, cards = m[m.live & (m.season == data.TEST)], []
    names = games.groupby("home").home_name.last()
    for team, city in data.TEAM_CITY.items():
        mine = live[(live.home == team) | (live.away == team)]
        br = b[(b.season == data.TEST) & ((b.home == team) | (b.away == team))]
        t = demand[(demand.team == team) & (demand.season == data.TEST) & demand.lift.notna()].nlargest(3, "predicted")
        cards.append({
            "team": team, "name": names[team], "city": city, "tv_homes": data.CITIES[city]["tv_homes"], "games": int(mine.game_id.nunique()),
            "garbage_share": round(float(mine.garbage.mean()), 4), "breaks_in_garbage": round(float(br.garbage.mean()), 4),
            "audience": round(float(np.exp(br.actual).mean()), 4),
            "premium": [{"date": str(r.date.date()), "opponent": r.opponent, "home": bool(r.home),
                         "predicted": round(float(np.exp(r.predicted) - 1), 3), "actual": round(float(np.exp(r.lift) - 1), 3)}
                        for r in t.itertuples()]})
    return cards


def upcoming(demand, games, days=14):
    """The five cities' next two weeks, priced on what is known today."""
    names, info = games.groupby("home").home_name.last(), games.set_index("game_id")
    d = demand[demand.game_id.isin(games.game_id[~games.played])]
    d = d[d.date <= d.date.min() + pd.Timedelta(days=days)].sort_values(["date", "city", "team"])
    return [{"date": str(r.date.date()), "city": r.city, "team": r.team, "name": names[r.team], "opponent": r.opponent,
             "opponent_name": names[r.opponent], "home": bool(r.home), "predicted": round(float(np.exp(r.predicted) - 1), 3),
             "home_win": round(float(1 / (1 + 10 ** (-info.at[r.game_id, "elo_diff"] / 400))), 3), "network": info.at[r.game_id, "network"]}
            for r in d.itertuples()]


def rights_ahead(season, buyer, games, n=12):
    """Games still to come this season with the highest forecast attention, against the season's average game."""
    s = season[season.season == data.NOW]
    s = s.assign(pull=np.exp(buyer.predict(s[streaming.RIGHTS_COLS])))
    s["pull"] /= s.pull.mean()
    return [{"date": str(r.game_date.date()), "home": r.home, "away": r.away, "home_name": r.home_name, "away_name": r.away_name,
             "network": r.network, "index": round(float(r.pull), 2)}
            for r in s[~s.played].nlargest(n, "pull").itertuples()]


def replays(m, b, games, plays):
    ids = pick_replays(b, games)
    info, panel, slots = games.set_index("game_id"), dict(list(m[m.game_id.isin(ids)].groupby("game_id"))), b.groupby("game_id")
    top = plays[plays.game_id.isin(ids)].sort_values("size", ascending=False).groupby("game_id").head(5)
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
            "plays": [{"minute": int(r.wall - p.wall.iloc[0]), "player": r.player, "team": r.team, "when": when(r.period, r.secs_left),
                       "shift": round(float(r.shift), 3)} for r in top[top.game_id == i].sort_values("wall").itertuples()],
            "breaks": [{"minute": int(r.wall - p.wall.iloc[0]), "kind": r.kind,
                        "price": round(float(pricing.quote(np.exp(r.forecast), 1.0)), 3),
                        "audience": round(float(np.exp(r.actual)), 3)} for r in s.itertuples()]})
    return sorted(out, key=lambda r: r["date"])


def when(period, secs_left):
    left = int(secs_left - (4 - period) * 720 if period <= 4 else secs_left)
    return f"{'Q' + str(period) if period <= 4 else 'OT'} {left // 60}:{left % 60:02d}"


def write(name, obj):
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=float, allow_nan=False)
    (ARTIFACTS / f"{name}.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    {"fetch": fetch, "train": train}[sys.argv[1]]()
