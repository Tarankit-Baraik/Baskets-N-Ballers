"""Runs the whole training pipeline on a small slice of the real data.

Play-by-play comes from the normal download, because its terms do not allow a copy in this repository:

    python -c "from bnb import data; data.download()"

Pageviews are free to share, so tests/pageviews.zip holds 30 teams, 30 players and 23 nights of them.
After a new download or a new pipeline.AS_OF, `python -m tests.test_training` makes that file again.
"""
import json
import zipfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bnb import attention, data, geo, markets, pipeline, streaming, wiki, wnba, zones

SLICE = Path(__file__).with_name("pageviews.zip")
PUBLISHED = wiki.ROOT / "web/artifacts"
AD_PLAN = zones.build  # the real one: `world` swaps it for the published result
FILES = ["summary", "players", "teams", "markets", "replays", "upcoming", "rights", "docs", "engine"]

pytestmark = [
    pytest.mark.skipif(not (data.RAW / f"pbp_nba_{data.NOW + 1}.parquet").exists() or not find_spec("torch"),
                       reason="needs the play-by-play download and requirements-train.txt"),
    # No game of the slice was played on Christmas in the held-out season, so that one effect has no error bar.
    pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt")]


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def schedule():
    """Every game, with results up to the last day of pageviews. Later downloads hold more, which would move the numbers."""
    g = data.load_games()
    late = g.game_date > pd.Timestamp(pipeline.AS_OF)
    g.loc[late, ["pts_home", "pts_away", "final_margin"]] = np.nan
    g.loc[late, "played"] = False
    return data.add_elo(g)


def plays(patch, league, ids):
    """All plays of the chosen games and every basket of the others, which is all the scoring history needs."""
    with patch.context() as p:
        load = pd.read_parquet
        p.setattr(pd, "read_parquet", lambda path, **k: load(path, filters=[[("source_game_id", "in", ids)], [("scoringPlay", "==", True)]], **k))
        return data.load_events(league, range(2022, data.NOW + 2) if league == "nba" else None)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Points the real loaders at the slice: about 500 NBA games and 75 WNBA games, and no network."""
    box = tmp_path_factory.mktemp("slice")
    zipfile.ZipFile(SLICE).extractall(box)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(wiki, "HOURLY", box / "wiki_hourly")
        patch.setattr(wiki, "DAILY", box / "wiki_daily")
        patch.setattr(pipeline, "TITLES", box / "titles.json")
        patch.setattr(wiki.requests, "get", lambda url, **_: pytest.fail(f"not in tests/pageviews.zip: {url}"))
        games, women = schedule(), data.load_games("wnba")
        nights = pd.to_datetime([p.stem[:8] for p in wiki.HOURLY.glob("*22.json")])
        some = games[games.played & (games.season >= 2021)].groupby("season").sample(60, random_state=7)
        ids = sorted({*some.game_id, *games.game_id[games.played & games.game_date.isin(nights)]})
        few = women[women.played].groupby("season").sample(25, random_state=7).game_id
        baskets = plays(patch, "nba", ids)
        players = read(box, "titles")["players"]
        points = data.player_points(baskets, games).query("player in @players")
        events = {"nba": baskets[baskets.game_id.isin(ids)].reset_index(drop=True),
                  "wnba": plays(patch, "wnba", list(few)).query("game_id in @few").reset_index(drop=True)}
        patch.setattr(data, "load_games", lambda league="nba": {"nba": games, "wnba": women}[league])
        patch.setattr(data, "load_events", lambda league="nba": events[league])
        patch.setattr(data, "player_points", lambda *_: points)
        # The ad plan needs 60 MB of government files and has its own test below.
        patch.setattr(zones, "build", lambda names: (read(PUBLISHED, "markets"), read(PUBLISHED, "summary")["zones"]))
        views = wiki.fetch_daily(list(read(box, "titles")["teams"].values()), "20170801", pipeline.AS_OF)
        yield {"box": box, "patch": patch, "games": games, "events": events, "points": points, "views": views, "pages": read(box, "titles")["teams"]}


def run(world, name, patch):
    """Trains into an empty folder. Returns it with the two models whose weights are not in any result file."""
    out, kept = world["box"] / name, {}
    patch.setattr(pipeline, "ARTIFACTS", out / "artifacts")
    patch.setattr(pipeline, "MODELS", out / "models")
    for f in ("fit_switch", "fit_rights"):
        def spy(*a, fit=getattr(streaming, f), f=f):
            result = fit(*a)
            kept[f] = bytes(result[0].get_booster().save_raw("json"))
            return result
        patch.setattr(streaming, f, spy)
    pipeline.train()
    return out, kept


@pytest.fixture(scope="module")
def trained(world):
    with world["patch"].context() as patch:
        return run(world, "first", patch)


def shape(x):
    """The keys and kinds of a result, without its values. The page relies on exactly these."""
    if isinstance(x, dict):
        return {k: shape(v) for k, v in x.items()}
    if isinstance(x, list):
        return sorted({json.dumps(shape(v), sort_keys=True) for v in x})
    return "number" if isinstance(x, (int, float)) and not isinstance(x, bool) else type(x).__name__


def test_training_writes_what_the_page_reads(world, trained):
    folder = trained[0] / "artifacts"
    assert sorted(p.stem for p in folder.iterdir()) == sorted(FILES)
    assert read(folder, "summary")["data"]["games"] > 0.97 * world["events"]["nba"].game_id.nunique()  # broken games are rare
    for name in FILES:
        assert shape(read(folder, name)) == shape(read(PUBLISHED, name)), name


def test_every_model_beats_the_simple_rule_it_replaces(trained):
    s = read(trained[0] / "artifacts", "summary")
    wp = {k: v["test_log_loss"] for k, v in s["win_prob"]["models"].items()}
    assert wp["logistic"] < wp["elo only"]
    for h in ("5", "10"):
        score = {k: v["pr_auc"] for k, v in s["alarm"][h]["scores"].items()}
        assert score["model"] > score["win prob only"] > s["alarm"][h]["base_rate"]
        assert s["pricing"][h]["forecast"]["r2"] > s["pricing"][h]["forecast"]["r2_no_change"]
        assert s["pricing"][h]["policies"]["dynamic"]["uplift"] > 0
    assert s["end"]["mae"] < s["end"]["mae_usual"] and 0.7 < s["end"]["coverage"] < 0.9
    assert s["break"]["scores"]["model"]["pr_auc"] > s["break"]["scores"]["clock only"]["pr_auc"] > s["break"]["base_rate"]
    got = s["switch"]["captured"]
    assert max(got, key=got.get) == "model" and min(got, key=got.get) == "random"
    assert s["reel"]["by swing"] > max(s["reel"][k] for k in ("last ten baskets", "ten random baskets", "biggest shots"))
    assert s["gru"]["test"]["roc_auc"] > 0.6  # 500 games are few for a neural net
    assert s["momentum"]["mae_model"] < s["momentum"]["mae_last_two_weeks"]
    w = s["wnba"]  # never fitted on a WNBA game
    assert w["win_prob"]["log_loss"] < w["win_prob"]["elo_only"]
    assert w["alarm"]["pr_auc"] > w["alarm"]["win_prob_only"] > w["alarm"]["base_rate"]
    assert w["breaks"]["pr_auc"] > w["breaks"]["base_rate"]


def test_the_held_out_seasons_never_reach_a_model(world, trained):
    """Trains again with other games and other pageviews after TRAIN. Every fitted number must stay the same."""
    games, hours, daily = world["games"], attention.load_hours, wiki.fetch_daily
    events, later = world["events"]["nba"], pd.Timestamp("2025-10-01")
    nights = attention.load_hours().ts.dt.tz_localize(None).dt.normalize().unique()
    spare = games[games.game_id.isin(events.game_id) & (games.season > data.TRAIN) & ~games.game_date.isin(nights)].game_id[::2]
    assert len(spare) > 20

    def other_hours():
        h = hours()
        late = h.ts >= later.tz_localize("UTC")
        h.loc[late, "views"] = h.views[late].to_numpy()[::-1]
        return h

    def other_days(*a):
        d = daily(*a)
        late = d.date >= later
        d.loc[late, "views"] = d[late].groupby("title").views.transform(lambda v: v.to_numpy()[::-1])
        return d

    from bnb import deep
    with world["patch"].context() as patch:
        patch.setattr(data, "load_events", lambda league="nba": {**world["events"], "nba": events[~events.game_id.isin(spare)]}[league])
        patch.setattr(attention, "load_hours", other_hours)
        patch.setattr(wiki, "fetch_daily", other_days)
        patch.setattr(deep, "challenge", lambda m: read(trained[0] / "artifacts", "summary")["gru"])  # slow, and its weights are not kept
        out, kept = run(world, "second", patch)
    a, b = (read(folder / "artifacts", "summary") for folder in (trained[0], out))
    for name in ("alarm", "attention", "city_demand", "load", "momentum"):
        assert a[name] != b[name], f"{name} was scored on the same data twice"
    fitted = lambda s: [s["alarm"][h][k] for h in ("5", "10") for k in ("threshold", "importance")] + [s["attention"][k] for k in ("phi", "beta", "se")] + [
        s[k]["weights"] for k in ("city_demand", "load", "momentum")]
    assert fitted(a) == fitted(b)
    assert read(trained[0] / "artifacts", "engine") == read(out / "artifacts", "engine")
    assert trained[1] == kept


def flat(x, at=""):
    if isinstance(x, (dict, list)):
        return {k: v for i, y in (x.items() if isinstance(x, dict) else enumerate(x)) for k, v in flat(y, f"{at}/{i}").items()}
    return {at: x}


def assert_same(got, want, **tolerance):
    got, want = flat(json.loads(json.dumps(got, default=float))), flat(want)
    assert got.keys() == want.keys()
    for k, v in want.items():
        assert got[k] == (pytest.approx(v, **tolerance) if isinstance(v, (int, float)) else v), k


def test_published_demand_capacity_and_rights_numbers_come_out_again(trained):
    """These three use every game and the pageviews of all teams, so the slice must give the numbers on the page."""
    got, want = (read(p, "summary") for p in (trained[0] / "artifacts", PUBLISHED))
    for name in ("city_demand", "load", "rights"):
        # Boosted trees come out slightly different on a machine with fewer cores, and the rights model is one.
        assert_same(got[name], want[name], rel=0.03 if name == "rights" else 0.01, abs=0.003)


def test_result_files_agree_with_each_other(world, trained):
    folder, last = trained[0] / "artifacts", str(world["games"].game_date[world["games"].played].max().date())
    shows = read(folder, "replays")
    assert {t for r in shows for t in (r["home"], r["away"])} >= set(data.TEAM_CITY)
    for r in shows:
        assert r["margin"][-1] == r["score"][0] - r["score"][1]  # the replay ends on the official score
        minutes = {len(r[k]) for k in ("period", "clock", "margin", "p", "garbage", "risk")}
        assert len(minutes) == 1 and all(0 <= e["minute"] < min(minutes) for e in r["plays"] + r["breaks"])
        assert all(0.5 <= b["price"] <= 2 for b in r["breaks"])
    soon = read(folder, "upcoming")
    assert last < min(g["date"] for g in soon) and max(g["date"] for g in soon) <= str((pd.Timestamp(min(g["date"] for g in soon)) + pd.Timedelta(7, "D")).date())
    assert min(g["date"] for g in read(folder, "rights")) > last
    assert [t["team"] for t in read(folder, "teams")] == list(data.TEAM_CITY)


@pytest.mark.parametrize("name", ["alarm5", "alarm10", "end", "break"])
def test_flat_trees_give_the_same_answer_as_the_model(trained, name):
    import xgboost as xgb
    flat_model, model = read(trained[0] / "artifacts", "engine")[name], (xgb.XGBRegressor if name == "end" else xgb.XGBClassifier)()
    model.load_model(trained[0] / f"models/{name}.ubj")
    # Inputs that sit exactly on the split points, where "less than" and "at most" part ways.
    splits = {}
    for t in flat_model["trees"]:
        for f, left, v in zip(t["f"], t["l"], t["v"]):
            if left >= 0:
                splits.setdefault(f, []).append(v)
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.choice(splits.get(f, [0.0]), 300) for f in range(model.n_features_in_)]).astype(np.float32)
    total = np.tile(flat_model["base"], (300, 1))
    for t in flat_model["trees"]:
        for row, x in enumerate(X):
            i = 0
            while t["l"][i] >= 0:
                i = t["l"][i] + (not x[t["f"][i]] < np.float32(t["v"][i]))
            total[row, t["g"]] += t["v"][i]
    assert total.squeeze() == pytest.approx(model.predict(X, output_margin=True), rel=1e-5, abs=1e-3)


def test_forecasts_before_tip_off_never_see_game_day(world):
    """Ten times the views from one day on must not change anything that was known before that day."""
    games, pages, daily = world["games"][world["games"].season == data.TEST], world["pages"], world["views"]
    wide = lambda d: d.pivot_table(index="date", columns="title", values="views").fillna(0)
    boom = lambda day: daily.assign(views=daily.views.where(daily.date < day, daily.views * 10))
    day = pd.Timestamp("2026-03-27")
    a, b = (markets.matchups(games, d, pages).set_index("date").loc[[day]] for d in (daily, boom(day)))
    assert len(a) == 20 and (b.lift > a.lift + 2).all()
    pd.testing.assert_frame_equal(a.drop(columns="lift"), b.drop(columns="lift"))
    a, b = (streaming.nights(games, wide(d), pages).set_index("date").loc[[day]] for d in (daily, boom(day)))
    assert b["load"].item() > a["load"].item() + 2
    pd.testing.assert_frame_equal(a[streaming.LOAD_COLS], b[streaming.LOAD_COLS])
    # Rights are bought in the summer: nothing from August on may count.
    a, b = (streaming.rights_rows(games, wide(d), pages) for d in (daily, boom(pd.Timestamp("2025-08-01"))))
    assert (b.drawn > 9 * a.drawn).all()
    pd.testing.assert_frame_equal(a[streaming.RIGHTS_COLS], b[streaming.RIGHTS_COLS])


def test_player_forecast_uses_the_two_weeks_up_to_two_days_after_the_game(world):
    players = read(world["box"], "titles")["players"]
    daily = wiki.fetch_daily(list(players.values()), "20190901", pipeline.AS_OF)
    latest, _ = markets.player_momentum(world["games"], world["points"], daily, players)
    assert len(latest) > 20
    for r in latest.itertuples():
        seen = daily[(daily.title == players[r.player]) & daily.date.between(r.game_date - pd.Timedelta(11, "D"), r.game_date + pd.Timedelta(2, "D"))]
        assert len(seen) == 14 and r.d14 == pytest.approx(np.log(seen.views + 1).mean())


def test_team_effects_regression(world):
    d = markets.matchups(world["games"][world["games"].season == data.TEST], world["views"], world["pages"]).dropna(subset=["lift"])
    cols = ["buzz", "opp_pull", "won"]
    b, se = markets._within_ols(d, cols)
    # A level per team drops out, and a known effect added to the real data comes back in full.
    b2, se2 = markets._within_ols(d.assign(lift=d.lift + 0.3 * d.opp_pull + d.groupby("team").ngroup()), cols)
    assert b2 == pytest.approx({**b, "opp_pull": b["opp_pull"] + 0.3}) and se2 == pytest.approx(se)
    # Errors are grouped by game, so listing each row twice must not look like more evidence.
    assert markets._within_ols(pd.concat([d, d]), cols)[1] == pytest.approx(se)


def test_neural_net_reads_twenty_minutes_of_its_own_game_only():
    from bnb import deep
    m = pd.DataFrame({"minute": [*range(30), *range(5)], "p": np.arange(35.0), "margin": 0.0, "secs_left": 0.0, "volatility": 0.0, "elo_diff": 0.0})
    seen = deep._windows(m, np.arange(35))[:, :, 0]
    assert seen.shape == (35, deep.STEPS)
    assert seen[25].tolist() == list(range(6, 26))
    assert seen[32].tolist() == [30] * 18 + [31, 32]  # the third minute of the second game


def test_wnba_quarters_last_ten_minutes(world):
    class Model:
        def predict_proba(self, X):
            self.seen = X
            p = 1 / (1 + np.exp(-4 * X.get("margin_scaled", X.iloc[:, 0] / 1e4)))
            return np.column_stack([1 - p, p])
    breaker = Model()
    wnba.run(Model(), Model(), breaker)
    assert breaker.seen.period_left.between(0, 600).all()  # with NBA quarters the early ones would end below zero


def test_clock_labels():
    assert [pipeline.when(*a) for a in ((1, 2880), (2, 1441), (4, 65), (5, 300), (6, 9))] == ["Q1 12:00", "Q2 0:01", "Q4 1:05", "OT 5:00", "OT 0:09"]


@pytest.mark.skipif(not (geo.RAW / "nov25pub.zip").exists(), reason="needs the files from `python -m bnb.pipeline fetch`")
def test_published_ad_plan_comes_out_again():
    want = read(PUBLISHED, "markets")
    plan, metrics = AD_PLAN(want["team_names"])
    assert_same(plan, want, rel=1e-3, abs=2e-3)
    assert_same(metrics, read(PUBLISHED, "summary")["zones"], rel=1e-3, abs=2e-3)


def make_slice():
    """Cuts tests/pageviews.zip out of data/raw. Needs a finished `python -m bnb.pipeline fetch`."""
    games, titles = data.load_games(), json.loads(pipeline.TITLES.read_text(encoding="utf-8"))
    nights = pd.Series(pipeline.night_sample(games))
    nights = nights.groupby(nights.map(games.groupby("game_date").season.first())).head(5)
    points = data.player_points(data.load_events(years=[data.TEST + 1, data.NOW + 1]), games)
    n = points[points.team.isin(data.TEAM_CITY)].groupby("player").size()
    players = pd.Series([p for p in n[n >= 60].index if p in titles["players"]]).sample(30, random_state=7)
    titles["players"] = {p: titles["players"][p] for p in sorted(players)}
    teams = titles["teams"].values()
    pages = {"_total", *teams, *titles["players"].values(), *(attention.season_page(t, s) for t in teams for s in range(2021, data.NOW))}
    with zipfile.ZipFile(SLICE, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr("titles.json", json.dumps(titles, ensure_ascii=False))
        for hour in (night + pd.Timedelta(h, "h") for night in nights for h in range(22, 31)):
            views = json.loads((wiki.HOURLY / f"{hour:%Y%m%d%H}.json").read_text(encoding="utf-8"))
            z.writestr(f"wiki_hourly/{hour:%Y%m%d%H}.json", json.dumps({k: v for k, v in views.items() if k in pages}, ensure_ascii=False))
        for title, start in [(t, "20170801") for t in teams] + [(p, "20190901") for p in titles["players"].values()]:
            z.write(f := wiki.DAILY / f"{wiki.quote(title, safe='')}_{start}_{pipeline.AS_OF}.json", f"wiki_daily/{f.name}")


if __name__ == "__main__":
    make_slice()
