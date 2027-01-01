# Baskets & Ballers: blueprint

**Objective.** Price live-sports ad breaks from what is happening in the game, and solve the revenue problems that sit around that decision, for five US markets. Everything runs on public data and every headline number is measured against a real baseline.

**Who uses it.** The ad-sales desk of a regional sports streamer that carries NBA games in Los Angeles, Chicago, Houston, Phoenix and Philadelphia (the five largest US cities after New York).

> Sections 1 to 8 describe version 1 as it was planned and built, including the cricket check that has since been removed. Section 9 describes version 2, and section 10 what is live now. Where they differ, the later section is right.

## 1. What the data can and cannot support

Checked on 2027-01-01, before design.

| Source | Claimed | Found | Effect on the design |
|---|---|---|---|
| Kaggle `wyattowalsh/basketball` | Updated daily | Games end **2023-06-12**; `nba.duckdb` is an empty 12 KB file | Train on 2019-20 to 2021-22, test on 2022-23 |
| Play-by-play | 13M+ rows | Each event has a wall-clock time (`wctimestring`, Eastern) | Game moments can be joined to pageview hours |
| Wikimedia hourly dumps | Through Dec 2026 | Confirmed, about 40 MB per hour, whole-file download only | Sample game nights at random instead of fetching every hour |
| Wikimedia daily API | - | One request per article for any date range | Use it for long histories |
| Cricsheet IPL | Updated 2026 | Confirmed, 5 MB, no ball timestamps | Recent-data check of the game engine, no attention join |

**There is no public data on ad prices, bids or minute-level audience.** Pageviews are a second-screen proxy for attention, not viewing. So:

- Models of games and attention are fitted and tested on real data.
- Revenue results are **simulations** that replay real games through a stated bidder model. They are always reported with a sensitivity range.
- A pilot with real bid logs is needed before anyone quotes an uplift figure to a customer.

## 2. Problems solved

| # | Business question | Method | Measured by | Baseline to beat |
|---|---|---|---|---|
| 1 | How much attention does excitement buy, and a blowout lose? | Mixed-frequency state-space model (5-minute latent attention, hourly observations), plus a game fixed-effects regression | Held-out nights; permutation test on shuffled games | Same model without game state |
| 2 | Will the break airing in 5 or 10 minutes land in garbage time? | Gradient boosting on win-probability path features | PR-AUC, Brier score, warning lead time on the 2022-23 season | Current win probability alone |
| 3 | What should this break cost? | Posted price scaled by forecast attention, with a floor and ceiling | Revenue per break, wasted impressions | The best possible single static price |
| 4 | How many impressions can be guaranteed before tip-off? | Quantile forecast of delivery, then a newsvendor split between guaranteed and spot | Shortfall cost plus spot revenue | Guarantee the average |
| 5 | Which campaign runs in which city's break? | Linear programme with budget and frequency caps | Value delivered | First come, first served |
| 6 | Which matchups should be sold at a premium, by city? | Regression on Elo, stars, rest and weekday | Error on the 2022-23 season | City average |
| 7 | Which player is worth sponsoring now? | Abnormal pageviews after a performance, shrunk towards the mean | Next-game persistence | Points per game |

**Portability check.** Problem 2 is re-run on IPL run chases (2008-2026). If the engine works on a different sport with only a new adapter, it can be deployed for a different customer.

## 3. Architecture

```
Kaggle play-by-play ─┐                         ┌─ 2 garbage-time alarm ─┐
                     ├─ minute panel ─ win prob ┤                        ├─ 3 price ─┬─ API ─ court UI
Kaggle games ─ Elo ──┘                         └─ excitement ─ 1 attention┘          │
Wikimedia hourly ─────────────────────────────────────────────┘    4 guarantee, 5 allocation
Wikimedia daily ───────────────────────────────── 6 city demand, 7 player momentum
Cricsheet ─ IPL adapter ─ win prob ─ garbage-time alarm
```

One Python package, no database and no frontend build step. `python -m bnb.pipeline` writes `artifacts/*.json` and the API serves them.

## 4. Method notes

**Win probability.** One row per wall-clock minute. Compare a logistic model on `margin / sqrt(seconds left)` with gradient boosting that is constrained to rise with margin. Pick on 2021-22, report on 2022-23.

**Excitement.** Two parts: closeness `4p(1-p)`, and volatility, the sum of `|Δp|` over the last 10 minutes.

**Garbage time.** Win probability is at least 97% for one side while the game is live. The alarm predicts that state 5 and 10 minutes ahead, because that is the time a programmatic desk needs to re-price.

**Attention state-space model.** Latent log attention `a` moves every 5 minutes: `a[t] = φ·a[t-1] + β·x[t] + noise`. Pageviews only exist per hour, so a cumulator state averages `a` within each hour and the Kalman filter updates once per hour. `φ` gives the speed at which attention fades.

**Pricing.** An impression has the same value in every break, but a break with 30% fewer viewers delivers 30% fewer impressions. Bidder values are log-normal and scale with attention. The static price is tuned on training games, so the uplift is not measured against a straw man. An oracle that knows true attention gives the upper bound.

## 5. Build steps

| Step | Output | Depends on | Exit check |
|---|---|---|---|
| 1 | `wiki.py`, `data.py` | - | Minute panel for 4,000+ games; dump hour convention verified on a dated event |
| 2 | `winprob.py` | 1 | Beats Elo-only log loss; calibration error under 2 points |
| 3 | `attention.py` | 1, 2 | Kalman filter recovers known parameters from synthetic data |
| 4 | `pricing.py` | 2, 3 | Dynamic never beats the oracle; allocation respects every cap |
| 5 | `markets.py` | 1 | Beats the city average out of sample, or says that it does not |
| 6 | `ipl.py` | 2 | Same metrics reported for IPL chases |
| 7 | `api.py`, `web/` | 1-6 | Every number on screen comes from an artifact |

Steps 5 and 6 are independent of steps 3 and 4.

**Rollback.** Every step only adds files, so reverting its commit is enough. Raw data is never committed.

## 6. Left out on purpose

- **Deep sequence models.** A few hundred sampled games with hourly labels cannot support one.
- **Kafka, a feature store, Kubernetes.** The replay is a batch job. The live path is one function call behind an HTTP endpoint.
- **Player tracking data.** Not public at this depth.
- **Fitting price sensitivity.** Impossible without bids. It is an input with a sensitivity sweep.

## 7. Ways this could be wrong

| Risk | Guard |
|---|---|
| Pageviews may peak after the game, not during it | Post-game term in the model; report the result even if the sign is unexpected |
| Popular teams play more exciting games | Every game is compared only with its own pre-game hour |
| Future information leaks into the alarm | Season split; features use only minutes up to the present |
| Uplift is an artefact of the bidder model | Sweep bidder count and value spread; report the range |

## 8. Outcome

Built on 2027-01-01. Current numbers are in the [README](../README.md).

| Step | Exit check | Met? |
|---|---|---|
| 1 | Minute panel for 4,000+ games, hour convention verified | Yes. 4,456 games, final margin agrees with the official score in 99.96%. Dump files turned out to be named by the **end** of the hour |
| 2 | Beats Elo-only log loss, calibration error under 2 points | Log loss yes (0.489 against 0.656). Calibration narrowly missed at 2.1 points: home teams won more in 2022-23 than in the training seasons |
| 3 | Recovers known parameters from synthetic data | Yes |
| 4 | Dynamic never beats the oracle, allocation respects every cap | Yes |
| 5 | Beats the city average out of sample | Yes |
| 6 | Same metrics reported for IPL chases | Yes, and the alarm did not beat its baseline there |
| 7 | Every number on screen comes from an artifact | Yes |

### Changes made while building

- **Attention is driven by win-probability swing alone.** Daily views over 4,456 games showed closeness and garbage time add nothing reliable once swing is included. The hourly model was then fitted with swing only, so the choice was not made on the data that tests it.
- **Price only the difference from a typical game at the same minute.** The first version showed a 6.9% uplift, mostly because audiences build through every game. A rate card already prices that. The corrected uplift is 1.4%.
- **No Kalman filter loop.** Every game shares one time window, so the likelihood has a single 8x8 covariance and the effects have a closed form.
- **A collapse counts only with at least 3 minutes of game clock left.** Otherwise the final seconds of almost every game count as a success.
- **City demand uses the three days before a game** instead of the previous game's lift, which leaked game-day views on back-to-backs.
- **IPL models retrain on the last two seasons**, chosen on 2015-2022.

## 9. Version 2

Goal: a public demo, basketball only, that covers the main decisions in streaming a live game, with an analyst that visitors can question using their own Gemini key.

### Decisions

| Decision | Choice | Why |
|---|---|---|
| Data source | ESPN play-by-play through SportsDataverse | The first source stopped in June 2023. This one runs to the current week, has a wall-clock time on nearly every play, and names the broadcaster |
| Split | Learn up to 2024-25, score on 2025-26, watch 2026-27 | The test season is recent, and the season in progress shows drift |
| Second league | WNBA instead of cricket | It tests transfer without leaving basketball |
| Hosting | Static files, models run in the browser | No server to attack, pay for or keep awake. Python stays the reference, and a test compares the two engines on 150 random game states |
| Gemini key | Held in one variable in the visitor's tab, sent straight to Google | A proxy would see every visitor's key. Google allows calls from a browser, so none is needed |
| Retrieval | BM25 first, embeddings to re-order, word search if that fails | Search works without a key, costs one embedding call per question, and can be tested without one |
| Knowledge base | Written by the training run from its own results | A number in an answer cannot be older than the number on the page |

### New problems

End of game and slot overruns, time to the next ad break, choice of main-screen game, highlight reel, nightly capacity, rights package, and streaming-only against broadcast attention. Each is scored against a rule that someone could use today.

### Mistakes caught while building

- **The game picker first scored games that end within ten minutes as having no drama left.** That punished close finishes and flattered the model. The label now counts every swing up to the last play.
- **The rights package first chose from all games.** Broadcast and cable pick before a streamer does, so it now chooses only from the games they left.
- **Free throws in the 2018-19 feed are worth 0 points.** Point totals did not match the official scores until this was fixed.
- **Games whose plays do not end on the official score are dropped.** About 40 of 10,700.

### Known weak spot

The attention effect is checked on only five nights of 2025-26 (40 games). Eight were planned, and the download was stopped early because the mirror slowed to 0.3 MB/s. Nights are used in the order they were drawn, so the five are still a random sample, but the error is wide. The effect came out smaller than in earlier seasons, and more nights would show whether that is real.

### Left out on purpose

- **Churn and subscriber models.** No public data has subscribers. Inventing some would prove nothing.
- **A vector database.** The knowledge base has under 200 short documents and fits in the page.
- **A server that holds a shared Gemini key.** It would need accounts, rate limits and abuse handling to stay free.

## 10. Version 3: the whole country, and which ads to show where

The five cities became all 209 TV markets that can be built from the 2016 county lists, and the 29 NBA teams that play in the USA.

### Decisions

| Decision | Choice | Why |
|---|---|---|
| Zone | TV market, built from whole counties | Ads are bought by TV market, and every census file has counties |
| Spending by market | Regression on household interviews, poststratified to census homes by age and income, totals fixed to state accounts | No public file has spending by county. Each part is published, and the parts can be checked against sales |
| Value of an ad view | Spending per home on that category, against the national average | Advertisers pay one national price per view, so a view is worth more where homes spend more |
| National ad mix | Spending times the industry's advertising share of sales (IRS) | The only public measure of who buys ads |
| Goals | Profit: what homes spend. New customers: spending by homes that bought nothing the quarter before. Keeping customers: spending by homes that buy nothing the quarter after | The interviews follow the same homes, so both can be measured |
| Plan | Linear programme with fixed national volumes, full slots, and half to double the usual share | With fixed volumes the gain comes from placement alone, not from buying more ads |
| Subscribers | Census survey on cable, smart TVs and internet | It replaces a churn model, which would need private data |

### What was removed

The ten sample campaigns, the 2% viewing share and the Nielsen home counts. The campaigns and the share were invented, and census counts replace the last.

### Mistakes caught while building

- **The survey alone does not place ads well.** It promised 2.3% and delivered 0.3% on real sales. Matching it to state accounts fixed that, and the README says where the gain comes from.
- **The county lists contain spelling errors and counties filed under the wrong state.** They are corrected in `geo.py`. Connecticut replaced its counties in 2022 and needs its own rule.

### Left out on purpose

- **Betting ads.** A plan that finds where people are most likely to start gambling should not be built by default.
- **Prescription drugs.** The survey only sees what patients pay themselves, which says little about the market.

### Limits

Spending reached is not sales caused. The plan uses no data on individuals, and no race or religion. Age and income are used for areas only, never to pick a household.
