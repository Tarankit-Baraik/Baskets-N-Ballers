"""Checks on the logic that decides prices."""
import gzip
import io

import numpy as np
import pandas as pd
import pytest

from bnb import attention, data, pricing, wiki, winprob


# --- data ------------------------------------------------------------------------------------------

def test_elo_moves_points_from_loser_to_winner():
    g = pd.DataFrame({"home": ["A", "A"], "away": ["B", "B"], "season": [2022, 2022], "final_margin": [12, -3]})
    out = data.add_elo(g)
    assert out.elo_home[0] == out.elo_away[0] == 1500
    assert out.elo_home[1] > 1500 > out.elo_away[1]
    assert out.elo_home[1] + out.elo_away[1] == pytest.approx(3000)


def test_minute_panel_crosses_midnight_and_ends_the_game():
    e = pd.DataFrame({"game_id": "g", "wall": [1438, 1439, 1441, 1442], "period": [4, 4, 4, 4],
                      "secs_left": [60, 40, 10, 0], "margin": [1.0, 3.0, 3.0, 5.0]})
    g = pd.DataFrame({"game_id": ["g"], "game_date": [pd.Timestamp("2023-01-02")], "season": [2022], "season_type": ["Regular Season"],
                      "home": ["LAL"], "away": ["CHI"], "elo_diff": [0.0], "final_margin": [5.0]})
    m = data.minute_panel(e, g)
    assert m.wall.tolist() == [1438, 1439, 1440, 1441, 1442]
    assert m.margin.tolist() == [1, 3, 3, 3, 5]  # the silent minute keeps the last score
    assert m.live.tolist() == [True] * 4 + [False]
    assert m.utc.iloc[2] == pd.Timestamp("2023-01-03 05:00", tz="UTC")  # midnight Eastern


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
    return b.assign(attention=actual, actual=actual, season=np.repeat([2021, 2022], n // 2),
                    game_id=np.arange(n) // 14, period=np.arange(n) % 4 + 1)


def test_nothing_beats_the_oracle_and_a_wrong_belief_costs_money():
    r = pricing.simulate(_breaks(), _Perfect())
    assert r["static"]["revenue_per_break"] < r["dynamic"]["revenue_per_break"] <= r["oracle"]["revenue_per_break"] + 1e-9
    assert r["dynamic"]["wasted_share"] < 1e-9 < r["static"]["wasted_share"]
    assert pricing.simulate(_breaks(), _Perfect(), truth=0.0, belief=1.0)["dynamic"]["uplift"] < 0


def test_allocation_respects_every_limit():
    slots = pd.DataFrame({"game_id": ["a"] * 6 + ["b"] * 6, "city": ["Chicago"] * 6 + ["Houston"] * 6,
                          "impressions": np.linspace(20, 60, 12), "cpm": 30.0})
    camps = [{"name": str(i), "cities": ["Chicago", "Houston"] if i else ["Houston"], "budget": 4000 + 500 * i,
              "value_cpm": 40 + i, "per_game": 3} for i in range(8)]
    best, fcfs, value, cost = pricing.allocate(slots, camps)
    for x in (best, fcfs):
        assert x.sum(axis=0).max() <= pricing.SPOTS
        assert all((x[i] * cost).sum() <= c["budget"] + 1e-6 for i, c in enumerate(camps))
        assert max(x[:, :6].sum(axis=1).max(), x[:, 6:].sum(axis=1).max()) <= 3
        assert x[0, :6].sum() == 0  # campaign 0 bought Houston only
    assert (best * value).sum() >= (fcfs * value).sum()


# --- API, against the committed artifacts ----------------------------------------------------------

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


def test_pages_and_artifacts_are_served(client):
    for path in ("/", "/app.js", "/style.css", "/artifacts/summary.json", "/artifacts/replays.json"):
        assert client.get(path).status_code == 200
