# Baskets & Ballers

Prices live-basketball ad breaks from what is happening in the game, and answers the revenue questions around that decision for Los Angeles, Chicago, Houston, Phoenix and Philadelphia.

Blowouts lose viewers and close games hold them, yet ad breaks are often sold at one price. This project measures how attention responds to the game, warns when a result is about to be settled, and re-prices the break before it airs.

## Results

Models are tested on the 2022-23 NBA season unless stated.

| Question | Result | Baseline it had to beat |
|---|---|---|
| Does excitement hold attention? | Yes (t = 9.4). Modelled attention is 13% lower in fourth-quarter garbage time than in fourth quarters still in doubt | Shuffled games match it 0.3% of the time |
| Can we see garbage time coming? | 59% of 543 collapses flagged 5 to 20 minutes ahead, 56% of alarms right | PR-AUC 0.578, against 0.545 for win probability plus clock |
| Does re-pricing pay? | +1.4% revenue. Audience paid for but not delivered falls from 2.2% to 0.8% | A rate card tuned for each quarter |
| How much can be guaranteed before tip-off? | Guaranteeing 87% of expected delivery earns 0.8% more | Guaranteeing the average |
| Which campaign runs in which city? | +6.9% buyer value | First come, first served |
| Which matchups deserve a premium? | Forecast error 0.150. The top fifth drew 52% more attention | 0.223 for the city average |
| Which player should a brand sponsor next? | Forecast error 0.268 | 0.296 for repeating the last two weeks |
| Does it transfer to cricket? | Partly, on IPL chases from 2023 to 2026 | See below |

### What did not work

- **Gradient boosting did not improve win probability** over a four-parameter logistic model (log loss 0.490 against 0.489), so the logistic model ships.
- **The IPL alarm did not beat win probability plus balls left** (PR-AUC 0.525 against 0.534). Chasing also got easier after 2022: training on all past seasons gives a 9.1-point calibration error, training on the last two gives 5.2.
- **The guarantee model barely beats a fixed quantile** (+0.8% against +0.7%). Use the fixed quantile.
- **Dynamic pricing can lose money.** If real viewers respond less than half as strongly as Wikipedia readers, pricing at full strength loses up to 1.5%. Pricing at half strength loses at most 0.4% and still earns 1.0% when the estimate is right.

## What is real and what is simulated

- **Real:** games, play-by-play with wall-clock times, and Wikipedia pageviews.
- **Assumed:** how buyers bid, a $30 average CPM, a 2% viewing share and the ten sample campaigns. No ad bids or minute-level ratings are public. The page and `summary.json` show how the uplift moves when these change.
- **Attention is not viewing.** Pageviews stand in for it, and they are only published per hour. They show attention drifting with a half-life of about 56 minutes, and they cannot show a sudden drop.
- The attention effect is one number estimated on 48 random nights across 2021-23, so the pricing replay is not fully independent of it.

## Run it

Trained artifacts are included, so the app starts without any download. Python 3.12.

```
pip install -r requirements.txt
python -m uvicorn bnb.api:app --port 8017
```

Open http://localhost:8017. To rebuild from raw data:

```
python -m bnb.pipeline fetch
python -m bnb.pipeline train
python -m pytest
```

`fetch` takes about 30 minutes and streams roughly 10 GB of pageview dumps, keeping only the counts it needs.

Price one break:

```
curl -X POST localhost:8017/api/quote -H "Content-Type: application/json" \
  -d '{"margin": 24, "margin_10_ago": 15, "period": 4, "seconds_left": 480, "horizon": 10}'
```

## Where to look

| Topic | File |
|---|---|
| Mixed-frequency state-space model, permutation test, held-out nights | [`bnb/attention.py`](bnb/attention.py) |
| Win probability, early warning, calibration, bootstrap by game | [`bnb/winprob.py`](bnb/winprob.py) |
| Pricing policy, stress tests, newsvendor split, integer programme | [`bnb/pricing.py`](bnb/pricing.py) |
| Fixed-effects elasticity on 4,456 games, demand and player forecasts | [`bnb/markets.py`](bnb/markets.py) |
| The same engine on a second sport, with drift handling | [`bnb/ipl.py`](bnb/ipl.py) |
| Streaming ingestion of large public dumps | [`bnb/wiki.py`](bnb/wiki.py) |
| Live quote service | [`bnb/api.py`](bnb/api.py) |
| Design, decisions and what changed | [`plans/baskets-n-ballers-blueprint.md`](plans/baskets-n-ballers-blueprint.md) |

## Taking it to a real streamer

1. Replace pageviews with the streamer's own concurrent-viewer logs and refit `attention.py`. The response strength is the number that decides whether this pays.
2. Replace the assumed bidder model with bid logs.
3. Start at half strength with the existing floor (0.5x) and ceiling (2x).
4. Prove the uplift by randomising whole games between static and dynamic prices, because breaks within a game share an audience.

## Data

- [NBA Database](https://www.kaggle.com/datasets/wyattowalsh/basketball) by Wyatt Walsh, CC BY-SA 4.0. The file updated in June 2026 contains games up to June 2023.
- [Wikimedia pageviews](https://dumps.wikimedia.org/other/pageviews/), hourly dumps and the daily API. Dump files are named by the end of the hour they cover.
- [Cricsheet](https://cricsheet.org/) IPL ball-by-ball data to May 2026.
- TV homes by market: Nielsen 2022-23 estimates, via [USTVDB](https://ustvdb.com/seasons/2022-23/markets/).
