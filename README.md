# Baskets & Ballers

[![CI](https://github.com/Tarankit-Baraik/Baskets-N-Ballers/actions/workflows/ci.yml/badge.svg)](https://github.com/Tarankit-Baraik/Baskets-N-Ballers/actions/workflows/ci.yml)

**Live demo: https://baskets-n-ballers.vercel.app**

Machine learning for the business of streaming live basketball: what an ad break is worth, when it will start, which ads to show in which part of the country, which game to put on screen, how much capacity to hold and which games to buy. Built on 10,655 NBA games and US census, spending and tax data for all 209 TV markets.

Everything runs in the browser. An analyst answers questions about the results with retrieval and live model calls, using the visitor's own free Gemini key.

## Results

Models learn from seasons up to 2024-25 and are scored on 2025-26, which they never saw. Two kinds of rows are exceptions: the first is an estimate from 2021-22 to 2024-25, and the rows on ads and cable use census and survey data.

| Question | Method | Result | What it had to beat |
|---|---|---|---|
| Does excitement hold attention? | State-space model on hourly pageviews | Yes. Attention is 15% lower in fourth-quarter garbage time | Shuffled games match it 0.3% of the time |
| Can garbage time be seen coming? | Gradient-boosted trees | 51% of 698 collapses flagged 5 to 20 minutes ahead, 58% of alarms right | PR-AUC 0.584 against 0.536 for win probability and clock |
| Does re-pricing breaks pay? | Forecast plus pricing policy | +1.5% revenue, wasted spend 3.1% to 0.8% (simulated) | A rate card tuned per quarter |
| When will the next break start? | Gradient-boosted hazard model | 48% of calls right, catching 78% of breaks two minutes ahead | 35% right for the game clock |
| When will the game end? | Quantile trees, conformal range | Off by 5.8 minutes, 80% range holds 81% | Off by 6.8 minutes for the usual time left |
| Which live game goes on the main screen? | Learning to rank (LambdaMART) | 89% of the drama a perfect picker catches | 79% for the latest close game |
| Which plays make the reel? | Win probability added | Ten clips hold 23% of the scoring drama | 8% for ten random baskets |
| How much capacity does tonight need? | Quantile regression | Short on 4.2% of nights with 35% spare | Short on 6.6% with 63% spare for a fixed headroom |
| Which games should a streamer buy? | Boosted regression plus integer programme | 1.33x the average game's attention | 1.13x for the best teams |
| How much can be guaranteed upfront? | Quantile trees, newsvendor | +1.5% income (simulated) | Guaranteeing the average |
| Which ads go to which market? | Survey model with poststratification, plus a linear programme | 6.7% more real sales in front of each ad view, on 70 markets | The same mix everywhere. Shuffled plans reach 3.4%, a perfect plan 8.8% |
| Who has cable and who streams? | Logistic model with poststratification | State ranking for 2025 correlates 0.85 (cable) and 0.78 (streaming) | Log loss 1.227 against 1.293 for national shares |
| Which matchups deserve a premium? | Ridge regression | Error 0.146 | 0.226 for the market average |
| Which player to sponsor next? | Ridge regression | Error 0.310 | 0.339 for the last two weeks |

### Which ads to show where

The map on the site answers this for every TV market and three goals: most profit now, new customers, and keeping customers.

1. **Who spends what.** A log-linear model learns from 82,372 household interviews how spending on 13 kinds of products depends on age, income and region.
2. **Who lives where.** Census counts of homes by age and income turn that into spending for all 3,144 counties, and state accounts fix the totals.
3. **New and lost customers.** The survey visits the same homes in consecutive quarters, so it shows who starts to buy and who stops.
4. **The plan.** A linear programme gives each market its own mix. Every advertiser keeps its national number of views, every slot is filled, and a market gets half to double the usual share of a category.
5. **The service's own ads.** A model on the Census Bureau's 2025 survey finds homes that still have cable, homes ready for a first streaming plan, and homes to protect.

Each ad view then meets 7.2% more spending, 9.4% more spending by new customers, or 6.9% more by customers about to stop. These are model estimates.

**The check.** The 2022 Economic Census publishes sales by county. On the 70 markets with full figures (57% of homes), the plan promised 5.2% and delivered 6.7%. State averages alone deliver 6.2%, and the household survey without state accounts only 0.4%. So most of the value comes from state differences. The state accounts also draw on the Economic Census, so this test is not fully independent.

### How sure is the attention effect?

The response of attention to a swing in win probability is the number that pricing rests on. Fitted on each season alone:

| Season | Games | Effect | Standard error |
|---|---|---|---|
| 2021-22 | 152 | 0.114 | 0.019 |
| 2022-23 | 159 | 0.131 | 0.016 |
| 2023-24 | 93 | 0.107 | 0.025 |
| 2024-25 | 24 | 0.150 | 0.023 |
| 2025-26 | 40 | 0.070 | 0.040 |

The latest season is smaller at 59% of the pooled 0.119, and with t = 1.7 on 40 games it is not clearly above zero. If that is the true level, pricing at full strength earns +0.3% and at half strength +0.5%. That is why the advice is to start at half strength. More held-out nights would settle it: raise the number in `night_sample` and rerun `fetch`.

### What did not work

- **Deep learning lost.** A GRU reading the last 20 minutes scored 0.561 on the garbage-time alarm, against 0.584 for boosted trees. The trees ship.
- **Boosting did not improve win probability** over a four-parameter logistic model (log loss 0.445 against 0.445).
- **Break timing does not transfer to the WNBA** (PR-AUC 0.330 against 0.680 in the NBA), which has other timeout rules. Win probability and the alarm do transfer without refitting, tested on 897 games.
- **Who starts and stops buying is hard to predict.** On interviews from 2016 the model explains 22% of the variation in restaurant spending, but only 1.4% for new customers. Trust the profit plan more than the other two.
- **The guarantee model barely beats one fixed quantile** (+1.49% against +1.31%). Use the fixed quantile.
- **Dynamic pricing can lose money.** If real viewers do not react to the game at all, full strength changes revenue by -1.5% and half strength by -0.4%. Start at half strength.
- **Overruns are hard to call.** At the start of the fourth quarter the model catches 39% of games that pass 150 minutes.

### This season

The models are also scored on the 484 games of 2026-27 played by 2026-12-30. Win probability's calibration error rose from 1.1% to 3.5%. The page shows every model's change.

## What is real and what is simulated

- **Real:** games, play-by-play with wall-clock times, broadcasters, Wikipedia pageviews, and every census, spending, tax and search figure. No data is generated.
- **Assumed:** how buyers bid, a $30 average CPM, and that a market can take half to double the usual share of an ad category. No ad bids or minute-level ratings are public.
- **The ad plan measures spending reached, not sales caused.** Proving that an ad changes what people buy needs an experiment.
- **Some sources are old.** Household interviews are from 2014 to 2016, search interest and market borders from 2016 and 2017. Only how spending varies between homes is taken from the interviews; the totals are from 2025.
- **Attention is not viewing.** Pageviews stand in for it. They are published per hour, so they cannot show a sudden drop.
- **The rights comparison is not like for like.** Real packages follow league rules, travel and shared picks. Games shown on broadcast TV also draw more attention (+13%) than a team's local games, partly because networks choose good ones.

## The analyst

1. **Search.** BM25 over 524 short documents that the training run writes from its own results. It runs in the browser and needs no key.
2. **Re-rank.** With a key, Gemini embeddings re-order the candidates and the two rankings are merged.
3. **Answer.** Gemini writes from the top six sources and cites them. For a game situation it calls the pricing models as a tool.
4. **Check.** The page drops citations to sources that were not given, and flags any number that is in neither the sources nor a model result.

Retrieval is tested in CI on 33 questions written in a visitor's words.

## Security

- **No server.** The public site is static files. There is no database, login, cookie or analytics.
- **The key** stays in one variable in the open tab. It is sent only to `generativelanguage.googleapis.com`, in a header and never in a URL. Nothing saves it. Requests ask Google not to log them (`store: false`), but Google's free plan may still use prompts to improve its products.
- **Content Security Policy** allows scripts, styles and fonts from the site only, and connections to the site and Gemini only. Trusted Types block HTML built from text, so an answer cannot inject a script.
- **Supply chain.** The page loads no third-party code. Python versions and GitHub Actions are pinned, and CI runs CodeQL and `pip-audit`.
- **What this cannot stop:** a malicious browser extension can read any page, including this one. Use a key made only for this demo and delete it afterwards.

## Run it

Trained models are included, so nothing needs downloading. Python 3.12.

```
pip install -r requirements.txt
python -m uvicorn bnb.api:app --port 8017
```

Open http://localhost:8017. The same address serves an HTTP API at `/api/quote`, documented at `/docs`.

Tests need Node 24 as well, because one of them checks that the browser engine and Python give the same answers:

```
python -m pytest
node --test tests/rag.test.mjs
node --test tests/page.test.mjs
```

`tests/test_training.py` trains every model on about 500 real games, which takes two minutes. It is skipped until the play-by-play is there:

```
pip install -r requirements-train.txt
python -c "from bnb import data; data.download()"
```

To rebuild from raw data:

```
pip install -r requirements-train.txt
python -m bnb.pipeline fetch
python -m bnb.pipeline train
```

`fetch` downloads about 500 MB of government files, then streams about 20 GB of pageview dumps and keeps only the counts it needs. It can be stopped and restarted.

To publish the site, sign in to Vercel once and run `npx vercel@latest deploy --prod`. Only `web/` and `vercel.json` are uploaded.

## Where to look

| Topic | File |
|---|---|
| Spending, new and lost customers by county | [`bnb/spending.py`](bnb/spending.py) |
| Ad plan per market, cable and streaming homes, sales check | [`bnb/zones.py`](bnb/zones.py) |
| TV markets, counties and map shapes | [`bnb/geo.py`](bnb/geo.py) |
| Break timing, end time, game ranking, capacity, rights | [`bnb/streaming.py`](bnb/streaming.py) |
| Mixed-frequency state-space model, permutation test, next-season check | [`bnb/attention.py`](bnb/attention.py) |
| Win probability, early warning, calibration, bootstrap by game | [`bnb/winprob.py`](bnb/winprob.py) |
| Pricing policy, stress tests, newsvendor split | [`bnb/pricing.py`](bnb/pricing.py) |
| Fixed-effects elasticity, matchup and player forecasts | [`bnb/markets.py`](bnb/markets.py) |
| Neural challenger and WNBA transfer | [`bnb/deep.py`](bnb/deep.py), [`bnb/wnba.py`](bnb/wnba.py) |
| Models in the browser | [`web/engine.js`](web/engine.js) |
| Smooth scrolling, the bouncing ball and the turning logo | [`web/motion.js`](web/motion.js), [`web/ball.js`](web/ball.js) |
| Retrieval, tool calls, answer checks | [`web/rag.js`](web/rag.js) |
| Court scenes: 3D players, matching shadows, nine courts | [`art/figure.py`](art/figure.py), [`art/courts.py`](art/courts.py) |
| Design, decisions and what changed | [`plans/baskets-n-ballers-blueprint.md`](plans/baskets-n-ballers-blueprint.md) |

## Taking it to a real streamer

1. Replace pageviews with the streamer's own concurrent-viewer logs and refit `attention.py`. The response strength decides whether re-pricing pays.
2. Replace the assumed bidder model with bid logs.
3. Start at half strength with the existing floor (0.5x) and ceiling (2x).
4. Prove the uplift by randomising whole games between static and dynamic prices, because breaks within a game share an audience.

## Data and credit

- Play-by-play and schedules: ESPN, compiled by [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data). Their CC BY 4.0 licence covers the compilation; ESPN's own terms apply to the content. This repository holds derived results only, not the plays.
- Attention: [Wikimedia pageviews](https://dumps.wikimedia.org/other/pageviews/readme.html) (CC0). `tests/pageviews.zip` holds a small part of them for the tests.
- Homes by age and income, and internet: [American Community Survey 2020-24](https://www.census.gov/programs-surveys/acs).
- Household spending: [Consumer Expenditure Survey 2014-16](https://data.nber.org/ces/), Bureau of Labor Statistics, files kept by NBER.
- Spending by state in 2025: [Bureau of Economic Analysis](https://www.bea.gov/data/consumer-spending/state).
- Cable and streaming: [Current Population Survey, November 2021, 2023 and 2025](https://www.census.gov/programs-surveys/cps.html).
- Advertising as a share of sales: [IRS corporation returns, 2023](https://www.irs.gov/statistics/soi-tax-stats-corporation-income-tax-returns-complete-report-publication-16).
- Sales by county, used only for the check: [2022 Economic Census](https://www.census.gov/programs-surveys/economic-census.html).
- Interest in the NBA by market: Google Trends, collected by [FiveThirtyEight](https://github.com/fivethirtyeight/data/tree/master/nfl-fandom) (CC BY 4.0).
- Counties in each TV market: [2016 lists kept by Gaurav Sood](https://gist.github.com/soodoku/f0f92abcf48218993d28db61a7377e5f). Counties split between markets go to one of them. Map shapes: [us-atlas](https://github.com/topojson/us-atlas).
- Typeface: [Urbanist](https://github.com/coreyhu/Urbanist), SIL Open Font License.

Not affiliated with or endorsed by the NBA, ESPN, Nielsen, any government agency or any streaming service.
