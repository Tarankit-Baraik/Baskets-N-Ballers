"""The analyst's knowledge base: short documents written from the results, so no number can go stale."""
from bnb.data import CITIES, NOW, TEST, label

pct = lambda v, d=0: f"{v * 100:.{d}f}%"
sign = lambda v, d=1: f"{v * 100:+.{d}f}%"


def problems(s):
    """One document per business problem: question, answer, evidence, limit."""
    al, at, pr = s["alarm"]["10"], s["attention"], s["pricing"]["10"]["policies"]
    en, bk, sw, rl, ld, rt = s["end"], s["break"], s["switch"], s["reel"], s["load"], s["rights"]
    gu, el, cd, mo = s["guarantee"]["plans"], s["elasticity"]["effects"], s["city_demand"], s["momentum"]
    test, wn, d = label(TEST), s["wnba"], s["data"]
    full = {x["truth"]: x["over_rate_card"] for x in s["pricing"]["sweep"]["full_belief"]}
    rows = [
        ("excitement", "Does an exciting game hold attention?", "evidence",
         f"Yes. When win probability swings, people look the teams and players up. The state-space attention model was fitted to hourly Wikipedia pageviews for {at['games']} games on {at['nights']} nights. "
         f"Attention has a half-life of {at['half_life_min']:.0f} minutes. In fourth-quarter garbage time it is {pct(-at['fourth_quarter_gap'])} lower than in fourth quarters still in doubt. "
         f"A shuffled game does as well {pct(at['permutation_p']['volatility'], 1)} of the time. Fitted on each season alone, the effect of swing is " + ", ".join(f"{x['beta']:.3f} (give or take {x['se']:.3f}) in {x['season']}" for x in at["by_season"]) + "."),
        ("garbage-alarm", "Can garbage time be seen coming?", "evidence",
         f"Garbage time (also called a blowout, or audience tune-out) means one team is at least 97% likely to win. A gradient-boosted alarm warns ten minutes ahead. On {test} it flagged {pct(al['warned_5min'])} of {al['collapse_games']} collapses 5 to 20 minutes early, "
         f"and {pct(al['precision'])} of its alarms were right. Precision-recall area {al['scores']['model']['pr_auc']:.3f}, against {al['scores']['win prob + clock']['pr_auc']:.3f} for win probability and the clock."),
        ("dynamic-price", "Does re-pricing ad breaks pay?", "desk",
         f"Dynamic pricing (dynamic CPM) sets each break from the audience forecast ten minutes ahead. In a simulation over {s['pricing']['breaks']:,} real breaks of {test} it earns {sign(pr['dynamic']['over_rate_card'])} more than a rate card tuned for each quarter. "
         f"Wasted spend, audience paid for but not delivered, falls from {pct(pr['rate card']['wasted_share'], 1)} to {pct(pr['dynamic']['wasted_share'], 1)}. Buyers and their bids are modelled, because no public data holds ad bids."),
        ("pricing-risk", "When does dynamic pricing lose money?", "evidence",
         f"If viewers do not react to the game at all, pricing at full strength changes revenue by {sign(full[0.0])}. If they react half as strongly as Wikipedia readers it changes by {sign(full[0.5])}, and if they react the same by {sign(full[1.0])}. "
         "Start at half strength, run an A/B test on real bid logs, and raise the strength only when the data supports it."),
        ("guarantee", "How much audience should be guaranteed before tip-off?", "evidence",
         f"Upfront sales promise an audience, and a shortfall must be made good. A quantile model picks the promise (a newsvendor problem). It guarantees {pct(gu['quantile model']['guaranteed_share'])} of delivery and earns "
         f"{sign(gu['quantile model']['income_per_game'] / gu['guarantee the average']['income_per_game'] - 1)} over guaranteeing the average. One fixed quantile for every game earns {sign(gu['same quantile for all']['income_per_game'] / gu['guarantee the average']['income_per_game'] - 1)}, so the model adds little. Simulated prices."),
        ("allocation", "Which campaign should run in which city and break?", "evidence",
         f"An integer programme places ten sample campaigns across the five cities within budgets, frequency caps (spots per game) and break length. Buyer value is {sign(s['allocation']['mean_gain'])} against first come, first served, on {len(s['allocation']['nights'])} random nights. The campaigns are illustrative."),
        ("matchups", "Which matchups deserve a premium price?", "upcoming",
         f"A ridge model forecasts how far a team's attention will rise above normal before tip-off. Error {cd['mae_model']:.3f} against {cd['mae_city_average']:.3f} for the city's average on {cd['test_games']} team games of {test}. "
         f"The top fifth of forecasts drew {pct(cd['premium_lift'])} more attention than the rest. The strongest signal is attention in the three days before."),
        ("sponsorship", "Which player should a brand sponsor next?", "players",
         f"Forecasts a player's attention for the next two weeks. Error {mo['mae_model']:.3f} against {mo['mae_last_two_weeks']:.3f} for repeating the last two weeks, over {mo['players']} players in {test}. Value compares a player with others who score as much."),
        ("end-time", "When will the game end, and will it overrun its slot?", "desk",
         f"A quantile model forecasts the real minutes left, so the next programme and its ads can move in time. Average error {en['mae']:.1f} minutes against {en['mae_usual']:.1f} for the usual time left at that point. The 80% range held {pct(en['coverage'])} of outcomes (conformal calibration). "
         f"{pct(en['overrun_rate'])} of games ran past 150 minutes. At the start of the fourth quarter the model catches {pct(en['overrun']['model']['recall'])} of those overruns and is right {pct(en['overrun']['model']['precision'])} of the time; the usual time catches {pct(en['overrun']['usual time']['recall'])}."),
        ("break-timing", "When will the next ad break start?", "desk",
         f"Server-side ad insertion (SSAI) needs a warning to run auctions and fetch ads for every stream before a timeout. The model gives the chance of a break within two minutes. Set to catch {pct(bk['alert']['caught'])} of breaks, {pct(bk['alert']['right'])} of its calls are right, against {pct(bk['alert_clock']['right'])} for the game clock alone. "
         f"Precision-recall area {bk['scores']['model']['pr_auc']:.3f} against {bk['scores']['clock only']['pr_auc']:.3f}."),
        ("switcher", "Which live game should be on the main screen?", "evidence",
         f"With several games on, a learning-to-rank model (LambdaMART) picks the one with the most drama in the next ten minutes, like a whip-around or RedZone channel. It catches {pct(sw['captured']['model'])} of the drama a perfect picker would, against {pct(sw['captured'][sw['best_rule']])} for the best simple rule ({sw['best_rule']}) and {pct(sw['captured']['random'])} for a random game. "
         f"{sw['decisions']:,} decisions on {sw['nights']} nights of {test}."),
        ("highlights", "Which plays belong in the highlight reel?", "replays",
         f"Every scoring play is valued by how far it moved win probability (win probability added). Ten clips picked this way hold {pct(rl['by swing'])} of a game's scoring drama, against {pct(rl['ten random baskets'])} for ten random baskets and {pct(rl['last ten baskets'])} for the last ten. A reel can be cut the moment the game ends."),
        ("capacity", "How much streaming capacity should be reserved tonight?", "evidence",
         f"A quantile regression sets capacity (CDN or server headroom) to hold 19 nights in 20. On {ld['nights']} nights of {test} it fell short on {pct(ld['plans']['model']['over'], 1)} with {pct(ld['plans']['model']['spare'])} spare on the other nights. One fixed headroom fell short on {pct(ld['plans']['one headroom for all']['over'], 1)} with {pct(ld['plans']['one headroom for all']['spare'])} spare. "
         "Load is Wikipedia attention to all 30 teams, a stand-in for concurrent streams."),
        ("rights", "Which games should a streaming service buy?", "rights",
         f"Before the season starts, a model forecasts each game's attention and an integer programme picks a package of {rt['games']} games from those broadcast and cable left over. In {test} the package drew {rt['drawn']['model']:.2f}x the average game's attention, against {rt['drawn']['actual streaming-only games']:.2f}x for the games that really were streaming-only and {rt['drawn']['best teams']:.2f}x for simply picking the best teams. "
         "The comparison is not like for like: real packages also follow league rules, travel and shared picks."),
        ("streaming-vs-tv", "Do streaming-only games draw less attention than games on TV?", "evidence",
         f"Compared with a team's own local games in the same season, games only on Prime Video or Peacock drew {sign(el['streamed']['effect'], 0)} attention (t = {el['streamed']['t']:.1f}) and games on broadcast or cable drew {sign(el['on_tv']['effect'], 0)} (t = {el['on_tv']['t']:.1f}), after controls for opponent, form and recent interest. Networks choose good games, so this is a comparison and not a cause."),
        ("wnba", "Do the models work for the WNBA?", "evidence",
         f"Tested without refitting on {wn['games']} WNBA games. Win probability transfers: log loss {wn['win_prob']['log_loss']:.3f} against {wn['win_prob']['elo_only']:.3f} for team strength alone, and the garbage-time alarm scores {wn['alarm']['pr_auc']:.3f} against {wn['alarm']['win_prob_only']:.3f} for win probability alone. "
         f"Break timing does not transfer: {wn['breaks']['pr_auc']:.3f}, because the WNBA has other timeout rules. Retrain that one."),
        ("deep-learning", "Was deep learning tried?", "evidence",
         f"Yes. A recurrent neural network (GRU, {s['gru']['parameters']:,} parameters) read the last 20 minutes of each game for the garbage-time alarm. It scored {s['gru']['test']['pr_auc']:.3f} and gradient-boosted trees scored {al['scores']['model']['pr_auc']:.3f} on the same rows, so the simpler model ships."),
        ("drift", "Are the models still accurate this season?", "evidence",
         f"The models never saw {label(NOW)}. On its games so far, win probability has a calibration error of {pct(s['win_prob']['now']['ece'], 1)} (it was {pct(s['win_prob']['models']['logistic']['test_ece'], 1)} in {test}), the alarm scores {al['now']['pr_auc']:.3f} (was {al['scores']['model']['pr_auc']:.3f}), "
         f"break timing scores {bk['now']['pr_auc']:.3f} (was {bk['scores']['model']['pr_auc']:.3f}) and the end-time range holds {pct(en['coverage_now'])} of outcomes (target 80%)."),
        ("data", "What data is behind this?", "evidence",
         f"{d['games']:,} NBA games with {d['events'] / 1e6:.1f} million plays from {d['first_game']} to {d['last_game']} (ESPN play-by-play through SportsDataverse), English Wikipedia pageviews by the hour and by the day (Wikimedia), and TV homes per market (Nielsen estimates for 2022-23). "
         f"Every result is measured on {test}, which no model was trained on."),
        ("limits", "What are the limits and assumptions?", "evidence",
         "No public source has ad bids or minute-by-minute ratings. Wikipedia attention stands in for the audience. Revenue is simulated with a $30 CPM for the average break and 2% of a market's TV homes watching, both assumptions. Treat revenue figures as a case for a pilot, not as proven income."),
        ("method", "How were the models tested?", "evidence",
         f"By season. Models learn from seasons up to 2024-25, are scored once on {test}, and are then watched on {label(NOW)}. Each result is set against a simple rule that someone could use today. Intervals resample whole games or nights."),
    ]
    return [{"id": i, "title": t, "at": a, "text": x} for i, t, a, x in rows]


def build(s, cities, players, upcoming, rights, replays):
    docs = problems(s)
    test = label(TEST)
    for c in cities:
        best = "; ".join(f"{p['date']} {'against' if p['home'] else 'at'} {p['opponent']} ({sign(p['predicted'], 0)})" for p in c["premium"])
        docs.append({"id": f"team-{c['team'].lower()}", "title": f"{c['name']} ({c['team']}), {c['city']}", "at": "cities",
                     "text": f"{c['city']} has {c['tv_homes']:,} TV homes. In {test} the {c['name']} played {c['games']} games and {pct(c['breaks_in_garbage'], 1)} of their ad breaks aired in garbage time. "
                             f"Matchups forecast to draw the most extra attention that season: {best}."})
    worst = sorted(cities, key=lambda c: -c["breaks_in_garbage"])
    docs.append({"id": "garbage-by-city", "title": "Which city sees the most garbage time?", "at": "cities",
                 "text": f"Share of ad breaks that aired in garbage time in {test}, highest first: " + "; ".join(f"{c['name']} ({c['city']}) {pct(c['breaks_in_garbage'], 1)}" for c in worst) + "."})
    for g in upcoming:
        docs.append({"id": f"next-{g['date']}-{g['team'].lower()}", "title": f"Upcoming: {g['name']} {'vs' if g['home'] else 'at'} {g['opponent_name']}, {g['date']}", "at": "upcoming",
                     "text": f"Next game on {g['date']} for {g['city']}: {g['name']} {'at home against' if g['home'] else 'away at'} {g['opponent_name']}. Forecast attention {sign(g['predicted'], 0)} against a normal day. "
                             f"Home win chance before tip-off {pct(g['home_win'])}. {'Shown on ' + g['network'] + '.' if g['network'] else 'Local broadcast.'}"})
    for p in players:
        docs.append({"id": "player-" + p["player"].lower().replace(" ", "-").replace(".", "").replace("'", ""), "title": f"{p['player']}, {p['team']}, {p['city']}", "at": "players",
                     "text": f"{p['player']} averages {p['ppg']} points over the last 20 games. Wikipedia readers per day: {p['views_now']:,} now and {p['views_next']:,} forecast for the next two weeks (as of {p['as_of']}). "
                             f"That is {1 + p['value_gap']:.1f}x what players with the same scoring usually get, a sponsorship value signal."})
    for r in replays:
        plays = "; ".join(f"{k['player']} ({k['team']}) at {k['when']}, {abs(k['shift']) * 100:.0f} points of win probability" for k in r["plays"])
        dead = sum(r["garbage"])
        docs.append({"id": f"game-{r['id']}", "title": f"{r['away_name']} at {r['home_name']}, {r['date']}", "at": "replays",
                     "text": f"Final score {r['home_name']} {r['score'][0]}, {r['away_name']} {r['score'][1]}. Garbage time lasted {dead} real minutes. {len(r['breaks'])} ad breaks, priced from {min(b['price'] for b in r['breaks']):.2f} to {max(b['price'] for b in r['breaks']):.2f} times the average break. Biggest plays: {plays}."})
    docs.append({"id": "rights-next", "title": f"Games left in {label(NOW)} most worth buying", "at": "rights",
                 "text": "Forecast attention against the average game: " + "; ".join(f"{r['date']} {r['away_name']} at {r['home_name']} {r['index']:.1f}x{' (' + r['network'] + ')' if r['network'] else ''}" for r in rights) + "."})
    docs.append({"id": "markets", "title": "The five city markets", "at": "cities",
                 "text": "The five largest US cities after New York, by TV homes: " + "; ".join(f"{c} {v['tv_homes']:,} ({', '.join(v['teams'])})" for c, v in CITIES.items()) + "."})
    ids = [d["id"] for d in docs]
    assert len(ids) == len(set(ids)), "document ids must be unique"
    return docs
