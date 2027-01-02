"""Checks on the logic that decides prices, and on the promise that the browser and Python agree."""
import gzip
import io
import json
import re
import subprocess

import numpy as np
import pandas as pd
import pytest

from bnb import attention, corpus, data, geo, pricing, spending, streaming, wiki, winprob, zones


# --- data ------------------------------------------------------------------------------------------

def test_elo_moves_points_from_loser_to_winner():
    g = pd.DataFrame({"home": ["A", "A"], "away": ["B", "B"], "season": [2022, 2022], "final_margin": [12, -3]})
    out = data.add_elo(g)
    assert out.elo_home[0] == out.elo_away[0] == 1500
    assert out.elo_home[1] > 1500 > out.elo_away[1]
    assert out.elo_home[1] + out.elo_away[1] == pytest.approx(3000)


def test_games_to_come_never_move_ratings():
    g = pd.DataFrame({"home": ["A", "A", "A"], "away": ["B", "B", "B"], "season": 2026, "final_margin": [12, np.nan, np.nan]})
    out = data.add_elo(g)
    assert out.elo_home[1] == out.elo_home[2] > 1500


def _plays(**over):
    p = {"source_game_id": 1, "period.number": [1, 1, 4, 5], "clock.displayValue": ["12:00", "45.3", "0:30", "5:00"],
         "wallclock": ["2026-01-02T00:10:05Z", None, "2026-01-02T00:09:00Z", "2026-01-02T02:40:59Z"],
         "homeScore": [0, 1, 90, 95], "awayScore": [0, 0, 90, 95], "type.text": "x", "text": ["a", "Jo Lu makes free throw 1 of 2", "b", "c"],
         "scoringPlay": [False, True, False, None], "scoreValue": [0, 0, 0, None], "team.id": 5}
    return pd.DataFrame({**p, **over})


def test_play_by_play_is_repaired():
    e = data.tidy_events(_plays())
    assert e.secs_left.tolist() == [2880, 2205, 30, 300]  # overtime counts its own five minutes
    assert e.wall.is_monotonic_increasing and e.wall.iloc[1] == e.wall.iloc[0]  # missing and backward times
    assert e.value.tolist() == [0, 1, 0, 0]  # the 2018-19 feed gives free throws no points
    assert data.tidy_events(_plays(), quarter=600).secs_left.iloc[1] == 1845  # WNBA quarters are shorter


def test_minute_panel_fills_silence_and_drops_incomplete_games():
    e = pd.DataFrame({"game_id": ["g"] * 4 + ["cut"] * 2, "wall": [100, 101, 103, 104, 100, 101], "period": 4,
                      "secs_left": [60, 40, 10, 0, 60, 40], "margin": [1.0, 3.0, 3.0, 5.0, 1.0, 2.0]})
    g = pd.DataFrame({"game_id": ["g", "cut"], "game_date": pd.Timestamp("2026-01-02"), "season": 2025, "season_type": "Regular Season",
                      "home": "LAL", "away": "CHI", "elo_diff": 0.0, "final_margin": [5.0, 9.0], "network": ""})
    m = data.minute_panel(e, g)
    assert m.game_id.unique().tolist() == ["g"]  # the other one stops before the official score
    assert m.wall.tolist() == [100, 101, 102, 103, 104]
    assert m.margin.tolist() == [1, 3, 3, 3, 5]  # the silent minute keeps the last score
    assert m.live.tolist() == [True] * 4 + [False]


def test_dump_file_is_named_by_the_end_of_the_hour(tmp_path, monkeypatch):
    lines = [b"de Berlin 5 0", b"en Chicago_Bulls 3 0", b"en Other 7 0", b"en.b Chicago_Bulls 99 0",
             b"en.m Chicago_Bulls 4 0", b"en.m.b X 1 0", b"fr Paris 2 0"]
    # Chunks are a megabyte, so padding puts the end of English and the next project in different chunks.
    pad = [b"fr Page_%07d 1 0" % i for i in range(400_000)]
    body, seen = gzip.compress(b"\n".join(lines + pad), compresslevel=0), []

    class Reply(io.BytesIO):
        def raise_for_status(self): pass
        def iter_content(self, n): return iter(lambda: self.read(n), b"")

    monkeypatch.setattr(wiki, "HOURLY", tmp_path)
    monkeypatch.setattr(wiki.requests, "get", lambda url, **k: seen.append(url) or Reply(body))
    assert wiki.fetch_hour(pd.Timestamp("2022-12-31 23:00"), ["Chicago_Bulls"])
    assert seen[0].endswith("2023/2023-01/pageviews-20230101-000000.gz")
    row = wiki.load_hours().iloc[0]
    assert (row.ts, row.views, row.total) == (pd.Timestamp("2022-12-31 23:00", tz="UTC"), 7, 14)


# --- win probability and alarm ---------------------------------------------------------------------

def _game(margins, game_id="g"):
    n = len(margins)
    return pd.DataFrame({"game_id": game_id, "minute": range(n), "margin": np.array(margins, float), "period": 4,
                         "secs_left": np.linspace(700, 20, n), "elo_diff": 0.0, "live": True, "home_win": 1})


class _WinProb:
    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-4 * X.margin_scaled.to_numpy()))
        return np.column_stack([1 - p, p])


def test_alarm_features_never_see_the_future():
    calm, storm = [2] * 20 + [2] * 10, [2] * 20 + [40] * 10
    a, b = (winprob.alarm_features(winprob.add_excitement(_game(s), _WinProb())).iloc[:20] for s in (calm, storm))
    pd.testing.assert_frame_equal(a, b)


def test_onset_is_the_last_time_doubt_ended():
    m = winprob.add_excitement(_game([30] * 5 + [0] * 5 + [30] * 10), _WinProb())
    assert winprob.onset(m).to_dict() == {"g": 10}


# --- attention -------------------------------------------------------------------------------------

def test_attention_model_recovers_known_parameters():
    rng = np.random.default_rng(1)
    games, phi, beta = 300, 0.9, np.array([0.05, 0.02, 0.01, 0.12])
    x = np.zeros((games, attention.STEPS, 4))
    for g in range(games):
        a = rng.integers(12, 60)
        b = min(a + 28, attention.STEPS)
        x[g, a:b, 0], x[g, a:b, 1], x[g, b:, 2] = 1, np.arange(b - a) * 5 / 60, 1
        x[g, a:b, 3] = rng.gamma(2, 0.12, b - a)
    latent = attention.carry((x @ beta + rng.normal(0, 0.05, x.shape[:2]))[..., None], phi)[..., 0]
    y = latent @ attention.AGG.T + rng.normal(0, 0.15, (games, 9)) + rng.normal(0, 1, (games, 1))
    f = attention.fit(y, x, np.arange(games) // 7)
    assert f["phi"] == pytest.approx(phi, abs=0.04)
    assert abs(f["beta"][3] - beta[3]) < 4 * f["se"][3] < 0.12


def test_minute_path_reaches_the_same_level_as_the_five_minute_model():
    m = pd.DataFrame({"game_id": "g", "volatility": 0.3, "live": True}, index=range(3000))
    assert attention.attention_path(m, 0.9, 0.1)[-1] == pytest.approx(0.1 * 0.3 / (1 - 0.9))


# --- pricing ---------------------------------------------------------------------------------------

def test_expected_fill_matches_simulation():
    rng = np.random.default_rng(0)
    n = rng.poisson(10, 40_000)
    sold = np.array([min(pricing.SPOTS, (0.8 * rng.lognormal(0, 0.5, k) >= 1.0).sum()) for k in n])
    assert float(pricing.expected_sold(1.0, 0.8, 10, 0.5)) == pytest.approx(sold.mean(), abs=0.03)


def test_best_price_scales_with_audience():
    assert pricing.best_price([1.5], 10, 0.5) == pytest.approx(1.5 * pricing.best_price([1.0], 10, 0.5), abs=0.02)


def test_quote_respects_floor_and_ceiling():
    assert pricing.quote(np.array([0.01, 1.0, 9.0]), 2.0).tolist() == [1.0, 2.0, 4.0]


class _Perfect:
    def predict(self, X):
        return X["attention"].to_numpy()


def _breaks():
    rng = np.random.default_rng(3)
    n = 4000
    actual = rng.normal(0, 0.15, n)  # narrow enough that the price floor and ceiling never bind
    b = pd.DataFrame({c: 0.0 for c in pricing.FORECAST_COLS}, index=range(n))
    return b.assign(attention=actual, actual=actual, season=np.repeat([data.TRAIN, data.TEST], n // 2),
                    game_id=np.arange(n) // 14, period=np.arange(n) % 4 + 1)


def test_nothing_beats_the_oracle_and_a_wrong_belief_costs_money():
    r = pricing.simulate(_breaks(), _Perfect())
    assert r["static"]["revenue_per_break"] < r["dynamic"]["revenue_per_break"] <= r["oracle"]["revenue_per_break"] + 1e-9
    assert r["dynamic"]["wasted_share"] < 1e-9 < r["static"]["wasted_share"]
    assert pricing.simulate(_breaks(), _Perfect(), truth=0.0, belief=1.0)["dynamic"]["uplift"] < 0


# --- which ads to show where -----------------------------------------------------------------------

def test_ad_plan_keeps_every_promise_and_beats_one_mix():
    rng = np.random.default_rng(1)
    share, weight = np.array([0.5, 0.3, 0.2]), np.full(6, 1 / 6)
    value = rng.uniform(0.5, 1.5, (3, 6))
    mix = zones.plan(value, share, weight)
    assert mix.sum(axis=0) == pytest.approx(np.ones(6))  # every slot is filled
    assert mix @ weight == pytest.approx(share)  # every advertiser gets the views it bought
    assert (mix >= zones.LESS * share[:, None] - 1e-9).all() and (mix <= zones.MORE * share[:, None] + 1e-9).all()
    assert zones.gain(value, mix, share, weight) > 0
    assert zones.gain(np.ones((3, 6)), mix, share, weight) == pytest.approx(0)  # equal markets leave nothing to gain


def test_new_and_lost_customers_are_read_from_the_next_quarter():
    h = pd.DataFrame({"home": [1, 1, 1, 2], "wave": [1, 2, 3, 1], "quarter": [8060, 8061, 8062, 8060], "age": 1, "rank": 0.5, "region": 1, "weight": 1.0,
                      "Alcohol": [0.0, 50.0, 0.0, 70.0]})
    t = spending.targets(h, "Alcohol")
    assert t["profit"].y.tolist() == [0, 50, 0, 70]
    assert t["acquisition"].y.tolist() == [50, 0]  # home 1 starts in its second quarter
    assert t["retention"].y.tolist() == [0, 50]  # and stops in its third. Home 2 was seen once, so it says nothing


def test_market_names_are_readable():
    assert geo._title("WASHINGTON, DC (HAGERSTOWN, MD)") == "Washington, DC"
    assert geo._title("WICHITA-HUTCHINSON PLUS, KS") == "Wichita-Hutchinson, KS"
    assert geo._key("St. Louis County") == geo._key("Saint Louis")


def test_published_ad_plan_covers_the_country():
    z = json.loads((wiki.ROOT / "web/artifacts/markets.json").read_text(encoding="utf-8"))
    weight = np.array([m["weight"] for m in z["markets"]])
    assert len(z["markets"]) == 209 and sum(m["homes"] for m in z["markets"]) == 129_227_496  # all homes in the 50 states and DC
    assert weight.sum() == pytest.approx(1, abs=1e-3)
    assert sorted({t for m in z["markets"] if m["local"] for t in m["teams"]}) == sorted(data.TEAM_CITY)
    for g in z["goals"].values():
        mix, share = np.array(g["mix"]), np.array(g["share"])
        assert mix.sum(axis=1) == pytest.approx(np.ones(209), abs=2e-3)
        assert weight @ mix == pytest.approx(share, abs=2e-3)
    assert all(m["path"].startswith("M") and set(m["path"]) <= set("MLZ0123456789.,-") for m in z["markets"])


# --- streaming -------------------------------------------------------------------------------------

def _night():
    """Two games on at once: one ends early after a late swing, the other is flat."""
    def one(gid, p, elo=0.0):
        n = len(p)
        return pd.DataFrame({"game_id": gid, "wall": range(100, 100 + n), "minute": range(n), "p": p, "live": [True] * (n - 1) + [False],
                             "margin": 0.0, "elo_diff": elo, "period": 4, "secs_left": 100})
    m = pd.concat([one("short", [0.5] * 13 + [0.9, 1.0]), one("flat", [0.5] * 40)], ignore_index=True)
    return m.assign(volatility=0.0, closeness=1.0, certainty=0.5)


def test_a_game_that_ends_soon_still_counts_its_last_swing():
    r = streaming.switch_rows(_night(), 10).set_index(["wall", "game_id"]).gain
    assert r[110, "short"] == pytest.approx(0.5) and r[110, "flat"] == 0
    assert 120 not in r.index.get_level_values("wall")  # only one game left, nothing to choose


def test_live_features_count_breaks_without_looking_ahead():
    m = pd.DataFrame({"game_id": "g", "wall": range(6), "minute": range(6), "secs_left": 2800, "period": 1, "margin": -3.0,
                      "network": "Prime Video", "season_type": "Regular Season"})
    b = pd.DataFrame({"game_id": "g", "wall": [2, 5], "kind": "timeout"})
    X, at = streaming.live_features(m, b)
    assert X.since_break.tolist() == [0, 1, 0, 1, 2, 0]
    assert X.timeouts.tolist() == [0, 0, 1, 1, 1, 2]
    assert at.tolist() == [False, False, True, False, False, True]
    assert X.national.eq(1).all() and X.gap.eq(3).all()


def test_rights_package_respects_its_caps_and_beats_greedy_noise():
    rng = np.random.default_rng(0)
    teams = list("ABCDEFGH")
    g = pd.DataFrame([{"home": h, "away": a, "game_date": pd.Timestamp("2026-01-01") + pd.Timedelta(int(d), "D")}
                      for d in range(20) for h, a in [rng.choice(teams, 2, replace=False)] * 1 for _ in range(3)])
    score = rng.random(len(g))
    pick = streaming.choose(g, score, 12, per_team=5)
    chosen = g[pick]
    assert pick.sum() == 12 and chosen.game_date.value_counts().max() <= 2
    assert pd.concat([chosen.home, chosen.away]).value_counts().max() <= 5
    assert score[pick].mean() > score.mean()


def test_streaming_only_games_are_told_apart():
    only = lambda n: bool(data.STREAMERS.search(n)) and not data.LINEAR.search(n)
    assert [only(n) for n in ("Prime Video", "Peacock/NBCSN", "NBC/Peacock", "ESPN", "")] == [True, True, False, False, False]


# --- API and browser engine, against the committed models ------------------------------------------

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from bnb.api import app
    return TestClient(app)


def test_quote_is_cheaper_in_a_blowout(client):
    base = {"period": 4, "seconds_left": 420, "elo_diff": 40}
    close = client.post("/api/quote", json={**base, "margin": 1, "margin_10_ago": -5}).json()
    rout = client.post("/api/quote", json={**base, "margin": 27, "margin_10_ago": 24}).json()
    assert rout["garbage_now"] and not close["garbage_now"]
    assert rout["garbage_risk"] > close["garbage_risk"]
    assert rout["cpm"] < close["cpm"]


def test_quote_rejects_impossible_states(client):
    assert client.post("/api/quote", json={"margin": 500, "margin_10_ago": 0, "period": 9, "seconds_left": 10}).status_code == 422


def test_browser_engine_agrees_with_python(client):
    from bnb.api import GameState, quote
    rng = np.random.default_rng(5)
    states = [{"margin": int(rng.integers(-40, 41)), "margin_10_ago": int(rng.integers(-40, 41)), "period": int(rng.integers(1, 6)),
               "seconds_left": int(rng.integers(1, 301)), "elo_diff": round(float(rng.normal(70, 120)), 1), "horizon": int(rng.choice([5, 10])),
               "since_break": int(rng.integers(0, 21)), "timeouts": int(rng.integers(0, 7))} for _ in range(150)]
    js = subprocess.run(["node", str(wiki.ROOT / "tests/engine_cli.mjs")], input=json.dumps(states), capture_output=True, text=True, check=True)
    for state, got in zip(states, json.loads(js.stdout), strict=True):
        want = quote(GameState(**state))
        assert got == pytest.approx(want, abs=2e-4, rel=2e-4), state


# --- what the public site promises -----------------------------------------------------------------

def test_every_page_carries_the_security_headers(client):
    for path in ("/", "/app.js", "/artifacts/summary.json"):
        r = client.get(path)
        assert r.status_code == 200
        csp = r.headers["content-security-policy"]
        assert "default-src 'none'" in csp and "script-src 'self';" in csp and "unsafe" not in csp
        assert re.search(r"connect-src 'self' https://generativelanguage\.googleapis\.com;", csp)
        assert r.headers["x-frame-options"] == "DENY" and r.headers["x-content-type-options"] == "nosniff"


def test_the_page_never_stores_a_key_or_builds_html_from_text():
    code = "".join(p.read_text(encoding="utf-8") for p in (wiki.ROOT / "web").glob("*.js"))
    for banned in ("localStorage", "sessionStorage", "indexedDB", "document.cookie", "innerHTML", "outerHTML", "insertAdjacentHTML", "eval(", "?key="):
        assert banned not in code, banned
    page = (wiki.ROOT / "web/index.html").read_text(encoding="utf-8")
    assert not re.search(r"<script(?![^>]*src=)|\son\w+=|\sstyle=|src=\"https?:", page)


def test_the_analyst_reads_the_same_numbers_as_the_page():
    read = {n: json.loads((wiki.ROOT / f"web/artifacts/{n}.json").read_text(encoding="utf-8")) for n in ("summary", "teams", "markets", "players", "upcoming", "rights", "replays", "docs")}
    docs = read.pop("docs")
    assert corpus.build(*read.values()) == docs


def test_no_result_file_contains_a_secret():
    for p in (wiki.ROOT / "web").rglob("*.js*"):
        assert not re.search(r"AIza[\w-]{30}|AQ\.[\w-]{30}|ghp_\w{30}|-----BEGIN", p.read_text(encoding="utf-8")), p


def test_download_survives_a_dropped_connection(monkeypatch):
    answers = [wiki.requests.ReadTimeout(), type("R", (), {"status_code": 429, "headers": {}}), type("R", (), {"status_code": 200})]

    def get(*_, **__):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(wiki.requests, "get", get)
    monkeypatch.setattr(wiki.time, "sleep", lambda _: None)
    assert wiki._get("https://example.org").status_code == 200 and not answers
