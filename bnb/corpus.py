"""The analyst's knowledge base: short documents written from the results, so no number can go stale."""
import re

from bnb.data import NOW, TEST, label

pct = lambda v, d=0: f"{v * 100:.{d}f}%"
sign = lambda v, d=1: f"{v * 100:+.{d}f}%"


def problems(s):
    """One document per business problem: question, answer, evidence, limit."""
    al, at, pr = s["alarm"]["10"], s["attention"], s["pricing"]["10"]["policies"]
    en, bk, sw, rl, ld, rt = s["end"], s["break"], s["switch"], s["reel"], s["load"], s["rights"]
    gu, el, cd, mo = s["guarantee"]["plans"], s["elasticity"]["effects"], s["city_demand"], s["momentum"]
    test, wn, d = label(TEST), s["wnba"], s["data"]
    zo, ck, tv = s["zones"], s["zones"]["check"], s["zones"]["tv"]["by_year"]["2025"]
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
        ("ad-plan", "Which ads should run in which market for the most profit?", "markets",
         f"A spending model covers {zo['markets']} TV markets and all {zo['counties']:,} US counties. A linear programme then gives every market its own mix of {len(zo['ad_share_of_sales'])} ad categories. Every advertiser keeps the same national number of views, and a market gets between half and double the usual share of a category. "
         f"For profit, the average view then meets customers who spend {pct(zo['gain']['profit'], 1)} more on what is advertised than under the same mix everywhere. Each market has its own page with the ads to run more and less."),
        ("new-and-lost-customers", "How do I win new customers and keep the customers I have?", "markets",
         f"The survey interviews the same homes up to four quarters in a row. Customer acquisition counts spending by homes that bought nothing in a category the quarter before. Customer retention counts spending by homes that buy nothing the quarter after (churn). The ad plan for acquisition reaches {pct(zo['gain']['acquisition'], 1)} more of that spending per view, and the plan for retention {pct(zo['gain']['retention'], 1)} more. "
         "Rare purchases such as cars, furniture, flights and hotels are left out of retention. Who starts and stops is much harder to predict than who spends, so trust these two plans less than the profit plan."),
        ("ad-plan-check", "Was the ad plan for each market tested on real sales?", "evidence",
         f"Yes, on sales by county from the 2022 Economic Census, which the plan never sees. In the {ck['markets']} markets with published sales for {' and '.join([', '.join(n.lower() for n in ck['categories'][:-1]), ck['categories'][-1].lower()])} ({pct(ck['home_share'])} of US homes), the plan put ads in front of {pct(ck['plan']['real'], 1)} more real sales per view. "
         f"It had promised {pct(ck['plan']['promised'], 1)}. Shuffled plans reach {pct(ck['shuffled_p95'], 1)} at best (95th percentile) and a perfect plan {pct(ck['best_possible'], 1)}. Most of the gain comes from state accounts: state averages alone reach {pct(ck['state_only']['real'], 1)}, and the household survey alone only {pct(ck['survey_only']['real'], 1)}. "
         "The state accounts themselves use the Economic Census, so the test is not fully independent. Stores also sell to visitors, which matters for hotels."),
        ("cable-homes", "Where do people still have cable, and where do they stream?", "markets",
         f"In November 2025, {pct(tv['cable'])} of US homes had cable or satellite and home internet, {pct(tv['first_stream'])} had internet but neither cable nor a smart TV, and {pct(tv['streamer'])} streamed without cable. In 2021 cable homes were {pct(zo['tv']['by_year']['2021']['cable'])}. "
         f"A model by age, income and state estimates the three groups in every market. Trained on 2021 and 2023, it ranked the states of 2025 with a correlation of {zo['tv']['state_corr']['cable']:.2f} for cable and {zo['tv']['state_corr']['streamer']:.2f} for streaming homes. Cord cutting offers fit the first group, a first streaming plan the second, and loyalty offers the third."),
        ("matchups", "Which matchups deserve a premium price?", "upcoming",
         f"A ridge model forecasts how far a team's attention will rise above normal before tip-off. Error {cd['mae_model']:.3f} against {cd['mae_city_average']:.3f} for the team's market average on {cd['test_games']} team games of {test}. "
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
         f"{d['games']:,} NBA games with {d['events'] / 1e6:.1f} million plays from {d['first_game']} to {d['last_game']} (ESPN play-by-play through SportsDataverse), English Wikipedia pageviews by the hour and by the day (Wikimedia), and US government files for the ad plan: the American Community Survey, the Consumer Expenditure Survey ({zo['survey_rows']:,} household interviews), the Current Population Survey, state consumption accounts, IRS corporation returns and the Economic Census. Google Trends gives interest in the NBA by market. "
         f"Nothing is generated. "
         f"Results on games are measured on {test}, which no model was trained on."),
        ("limits", "What are the limits and assumptions?", "evidence",
         "No public source has ad bids or minute-by-minute ratings. Wikipedia attention stands in for the audience. Revenue is simulated with a $30 CPM for the average break, an assumption. The ad plan measures spending reached per view, not sales caused by an ad. It assumes that a market can take half to double the usual share of a category. The household survey is from 2014 to 2016, search interest is from 2017, and ad budgets are industry averages. Treat revenue figures as a case for a pilot, not as proven income."),
        ("method", "How were the models tested?", "evidence",
         f"By season. Models learn from seasons up to 2024-25, are scored once on {test}, and are then watched on {label(NOW)}. Each result is set against a simple rule that someone could use today. Intervals resample whole games or nights."),
    ]
    return [{"id": i, "title": t, "at": a, "text": x} for i, t, a, x in rows]


AIM = {"profit": "For the most profit", "acquisition": "To win new customers", "retention": "To keep customers"}
OFFER = {"cable": "homes that still pay for cable (offer: drop cable, keep the games)", "first_stream": "homes with internet but no cable or smart TV (offer: a first streaming plan)",
         "streamer": "homes that already stream without cable (offer: loyalty and annual plans)"}


def market_doc(i, m, zone):
    parts = []
    for goal, g in zone["goals"].items():
        order = sorted(range(len(g["share"])), key=lambda c: -g["index"][i][c])
        times = [g["mix"][i][c] / g["share"][c] for c in range(len(g["share"]))]
        more, less = ([g["categories"][c] for c in order if test(times[c])] for test in (lambda t: t > 1.5, lambda t: t < 0.75))
        parts.append(f"{AIM[goal]}, run more ads for {', '.join(more[:5]) or 'nothing'} and fewer for {', '.join(less[::-1][:5]) or 'nothing'} ({sign(g['gain'][i])} spending reached per view).")
    lead = max(range(3), key=lambda k: m["tv"][k] / zone["tv"]["nation"][k])
    team = f"Local team: {' and '.join(zone['team_names'][t] for t in m['teams'])}." if m["local"] else f"No local team. The nearest is the {zone['team_names'][m['teams'][0]]}, {m['miles']:,} miles away."
    return {"id": f"market-{re.sub('[^a-z0-9]+', '-', m['name'].lower()).strip('-')}", "title": f"Ads to show in {m['name']}", "at": "markets",
            "text": f"TV market (zone) with {m['homes']:,} homes. {team} {' '.join(parts)} For the streaming service's own ads: {pct(m['tv'][0])} of homes have cable and internet, {pct(m['tv'][1])} have internet but no cable or smart TV, and {pct(m['tv'][2])} stream without cable. "
                    f"Compared with the nation this market has most {OFFER[zone['tv']['segments'][lead]]}."}


def build(s, teams, zone, players, upcoming, rights, replays):
    docs = problems(s)
    test = label(TEST)
    docs += [market_doc(i, m, zone) for i, m in enumerate(zone["markets"])]
    for c in teams:
        best = "; ".join(f"{p['date']} {'against' if p['home'] else 'at'} {p['opponent']} ({sign(p['predicted'], 0)})" for p in c["premium"])
        docs.append({"id": f"team-{c['team'].lower()}", "title": f"{c['name']} ({c['team']}), {c['city']}", "at": "teams",
                     "text": f"The {c['city']} TV market has {c['homes']:,} homes. In {test} the {c['name']} played {c['games']} games and {pct(c['breaks_in_garbage'], 1)} of their ad breaks aired in garbage time. "
                             f"Matchups forecast to draw the most extra attention that season: {best}."})
    worst = sorted(teams, key=lambda c: -c["breaks_in_garbage"])
    docs.append({"id": "garbage-by-team", "title": "Which team and city sees the most garbage time?", "at": "teams",
                 "text": f"Share of ad breaks that aired in garbage time (blowouts) in {test}, highest first: " + "; ".join(f"{c['name']} {pct(c['breaks_in_garbage'], 1)}" for c in worst) + "."})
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
    big = sorted(zone["markets"], key=lambda m: -m["homes"])[:15]
    docs.append({"id": "markets", "title": "The biggest TV markets in the USA", "at": "markets",
                 "text": f"{len(zone['markets'])} TV markets cover the whole country. The largest by homes: " + "; ".join(f"{m['name']} {m['homes']:,}" for m in big) + "."})
    ids = [d["id"] for d in docs]
    assert len(ids) == len(set(ids)), "document ids must be unique"
    return docs
