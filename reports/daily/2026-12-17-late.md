# NHL model report: 2026-12-17 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-17 21:06 UTC · model `20261216-840b20` · probability source `online_platt` · bankroll $962.57 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: ALERT.** recent log loss worse than elo baseline by 0.0181 (>2 SE); feature drift: h_early_w. Recommendations are suspended.

*Odds snapshot: 2026-12-17T21:03:20+00:00 · API credits left: 229*

*Player props: 3 game(s) priced*

## Summary

- 8 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| STL @ BOS (19:00 ET) | J. Hofer / J. Swayman (probable) | 57.9% | 58.5% | STL 2.34 | +0.5% | - | - | no bet |
| CGY @ TBL (19:00 ET) | D. Wolf / A. Vasilevskiy (probable) | 67.0% | 68.3% | CGY 3.04 | +1.3% | - | - | no bet |
| LAK @ PIT (19:00 ET) | D. Kuemper / A. Silovs (probable) | 51.0% | 52.2% | LAK 2.03 | +1.3% | - | - | no bet |
| DET @ WSH (19:00 ET) | D. Tarasov / L. Thompson (probable) | 58.8% | 61.6% | DET 2.51 | +2.8% | - | - | no bet |
| SEA @ CBJ (19:00 ET) | J. Daccord / C. Talbot (probable) | 58.6% | 63.5% | SEA 2.68 | +4.9% | - | - | no bet |
| TOR @ NJD (19:30 ET) | A. Stolarz / C. Hellebuyck (probable) | 65.2% | 65.5% | TOR 2.85 | +0.4% | - | - | no bet |
| DAL @ EDM (20:00 ET) | J. Oettinger / D. Levi (probable) | 48.9% | 51.4% | DAL 2.00 | +2.5% | - | - | no bet |
| CAR @ UTA (21:00 ET) | P. Kochetkov / K. Vejmelka (probable) | 35.9% | 36.5% | CAR 1.54 | +0.5% | - | - | no bet |

## Why

**STL @ BOS (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: BOS have the clearly better goal differential this season (gap 0.45 goals/game). Goaltending edge to BOS (goals saved above expected).

**CGY @ TBL (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: TBL have the clearly better goal differential this season (gap 0.99 goals/game). TBL are creating the better share of expected goals recently.

**LAK @ PIT (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended

**DET @ WSH (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: WSH have the clearly better goal differential this season (gap 0.75 goals/game).

**SEA @ CBJ (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: CBJ are creating the better share of expected goals recently. Goaltending edge to CBJ (goals saved above expected).

**TOR @ NJD (19:30 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: NJD have the clearly better goal differential this season (gap 1.22 goals/game). NJD are creating the better share of expected goals recently.

**DAL @ EDM (20:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: DAL travelled 2,661 km across 1 time zone(s) since their last game. DAL are creating the better share of expected goals recently.

**CAR @ UTA (21:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: CAR have the clearly better goal differential this season (gap 1.57 goals/game). CAR are creating the better share of expected goals recently. Goaltending edge to CAR (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **545** (bet on 23, passed on 96%); model log loss 0.6617, Brier 0.2347 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (545 games with odds): model log loss 0.6617 vs market 0.6495 (market better)
- Bets: 23 · staked $64.91 · profit $-37.43 · **ROI -57.7%** · win rate 17.4% · avg price 2.42
- Bankroll $962.57 · max drawdown 5.0% · current drawdown 3.7%
- **CLV**: mean -1.36% per $1 (95% CI -2.54% to -0.01%), beat the close on 26% of 23 bets
- ⚠️ 23 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 34.8% | 69 |
| 46.4% | 41.2% | 68 |
| 49.9% | 39.7% | 68 |
| 52.8% | 51.5% | 68 |
| 55.4% | 48.5% | 68 |
| 58.3% | 55.9% | 68 |
| 61.7% | 67.7% | 68 |
| 68.3% | 76.5% | 68 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| CAR @ UTA (21:00 ET) | Puck line | CAR -1.5 | 50.6% | 41.3% | +9.3 pts | +19.4% | 2.36 |
| SEA @ CBJ (19:00 ET) | Puck line | SEA +1.5 | 66.6% | 59.2% | +7.4 pts | +10.6% | 1.66 |
| DAL @ EDM (20:00 ET) | Total | Over 5.5 | 59.4% | 52.5% | +6.8 pts | +11.6% | 1.88 |
| STL @ BOS (19:00 ET) | Total | Under 6.5 | 54.7% | 50.4% | +4.3 pts | +4.9% | 1.92 |
| CGY @ TBL (19:00 ET) | Total | Under 6.5 | 54.0% | 50.1% | +3.9 pts | +4.2% | 1.93 |
| CAR @ UTA (21:00 ET) | Total | Under 6.5 | 53.6% | 50.0% | +3.6 pts | +5.0% | 1.96 |
| CGY @ TBL (19:00 ET) | Puck line | CGY +1.5 | 56.4% | 53.5% | +3.0 pts | +2.2% | 1.81 |
| SEA @ CBJ (19:00 ET) | Total | Under 6.5 | 54.1% | 51.2% | +2.9 pts | +2.8% | 1.90 |
| LAK @ PIT (19:00 ET) | Puck line | LAK +1.5 | 71.3% | 68.9% | +2.4 pts | +2.0% | 1.43 |
| DAL @ EDM (20:00 ET) | Puck line | DAL +1.5 | 72.3% | 70.6% | +1.7 pts | -0.2% | 1.38 |
| LAK @ PIT (19:00 ET) | Total | Under 6.5 | 54.3% | 52.8% | +1.4 pts | -0.7% | 1.83 |
| DET @ WSH (19:00 ET) | Total | Over 6 | 52.4% | 51.0% | +1.4 pts | +0.1% | 1.91 |
| TOR @ NJD (19:30 ET) | Puck line | NJD -1.5 | 44.2% | 43.5% | +0.6 pts | -0.6% | 2.25 |
| STL @ BOS (19:00 ET) | Puck line | BOS -1.5 | 36.4% | 35.9% | +0.4 pts | -1.8% | 2.70 |
| DET @ WSH (19:00 ET) | Puck line | WSH -1.5 | 39.8% | 39.6% | +0.3 pts | -2.8% | 2.44 |
| TOR @ NJD (19:30 ET) | Total | Under 6 | 47.6% | 47.5% | +0.1 pts | -2.5% | 2.04 |
| TOR @ NJD (19:30 ET) | Total | Over 6 | 52.4% | 52.5% | -0.1 pts | -3.6% | 1.83 |
| DET @ WSH (19:00 ET) | Puck line | DET +1.5 | 60.2% | 60.4% | -0.3 pts | -2.5% | 1.62 |
| STL @ BOS (19:00 ET) | Puck line | STL +1.5 | 63.6% | 64.1% | -0.4 pts | -1.4% | 1.55 |
| TOR @ NJD (19:30 ET) | Puck line | TOR +1.5 | 55.8% | 56.5% | -0.6 pts | -1.2% | 1.77 |
| DET @ WSH (19:00 ET) | Total | Under 6 | 47.6% | 49.0% | -1.4 pts | -5.1% | 1.98 |
| LAK @ PIT (19:00 ET) | Total | Over 6.5 | 45.7% | 47.2% | -1.4 pts | -4.0% | 2.10 |
| DAL @ EDM (20:00 ET) | Puck line | EDM -1.5 | 27.7% | 29.4% | -1.7 pts | -10.0% | 3.25 |
| LAK @ PIT (19:00 ET) | Puck line | PIT -1.5 | 28.7% | 31.1% | -2.4 pts | -11.1% | 3.10 |
| SEA @ CBJ (19:00 ET) | Total | Over 6.5 | 45.9% | 48.8% | -2.9 pts | -9.6% | 1.97 |
| CGY @ TBL (19:00 ET) | Puck line | TBL -1.5 | 43.6% | 46.5% | -3.0 pts | -8.5% | 2.10 |
| CAR @ UTA (21:00 ET) | Total | Over 6.5 | 46.4% | 50.0% | -3.6 pts | -9.4% | 1.95 |
| CGY @ TBL (19:00 ET) | Total | Over 6.5 | 46.0% | 49.9% | -3.9 pts | -11.2% | 1.93 |
| STL @ BOS (19:00 ET) | Total | Over 6.5 | 45.3% | 49.6% | -4.3 pts | -11.6% | 1.95 |
| DAL @ EDM (20:00 ET) | Total | Under 5.5 | 40.6% | 47.5% | -6.8 pts | -15.1% | 2.09 |
| SEA @ CBJ (19:00 ET) | Puck line | CBJ -1.5 | 33.4% | 40.8% | -7.4 pts | -20.5% | 2.38 |
| CAR @ UTA (21:00 ET) | Puck line | UTA +1.5 | 49.4% | 58.7% | -9.3 pts | -17.0% | 1.68 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| Z. Parekh | CGY @ TBL (19:00 ET) | sog 1.5 | Under | 1.26 | 35.3% | 51.8% | +16.4 pts | +29.3% | 1 0 5 0 0 1 1 2 2 1 | 1.7 |
| V. Hedman | CGY @ TBL (19:00 ET) | pts 0.5 | Under | 0.20 | 17.8% | 37.4% | +19.6 pts | +29.0% | 0 0 0 0 0 0 0 0 0 0 | 0.2 |
| M. Frost | CGY @ TBL (19:00 ET) | pts 0.5 | Under | 0.37 | 31.1% | 46.7% | +15.7 pts | +24.1% | 0 1 0 0 0 0 0 1 0 0 | 0.5 |
| D. Pastrnak | STL @ BOS (19:00 ET) | sog 3.5 | Under | 2.87 | 32.5% | 48.2% | +15.7 pts | +23.5% | 3 3 6 4 6 4 1 0 1 0 | 3.3 |
| K. Johnson | SEA @ CBJ (19:00 ET) | pts 0.5 | Under | 0.76 | 53.4% | 63.3% | +9.9 pts | +21.2% | 1 0 1 2 0 1 0 0 0 0 | 0.8 |
| Z. Parekh | CGY @ TBL (19:00 ET) | pts 0.5 | Under | 0.28 | 24.4% | 39.6% | +15.2 pts | +20.2% | 1 0 0 0 0 0 1 1 0 0 | 0.4 |
| M. Khusnutdinov | STL @ BOS (19:00 ET) | sog 1.5 | Over | 1.80 | 52.0% | 40.7% | +11.3 pts | +18.6% | 1 0 3 1 0 2 4 2 4 3 | 1.4 |
| J. Carlson | CGY @ TBL (19:00 ET) | pts 0.5 | Under | 0.55 | 42.5% | 53.7% | +11.2 pts | +17.9% | 0 0 0 1 0 0 0 0 3 0 | 0.8 |
| B. Point | CGY @ TBL (19:00 ET) | pts 0.5 | Under | 0.85 | 57.4% | 66.4% | +9.0 pts | +17.2% | 0 0 1 1 0 0 0 0 4 0 | 0.8 |
| D. Mateychuk | SEA @ CBJ (19:00 ET) | sog 1.5 | Under | 1.10 | 29.9% | 42.7% | +12.8 pts | +17.1% | 1 1 0 1 1 1 1 1 1 1 | 1.4 |
| J. Hagens | STL @ BOS (19:00 ET) | sog 1.5 | Under | 1.74 | 50.3% | 58.3% | +8.0 pts | +14.3% | 3 4 2 1 3 3 1 2 1 1 | 2.0 |
| M. Coronato | CGY @ TBL (19:00 ET) | pts 0.5 | Under | 0.50 | 39.1% | 47.9% | +8.7 pts | +13.8% | 1 1 0 0 0 0 1 1 0 0 | 0.6 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 508 | -3.2% | -11% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 463 | -2.7% | -12% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +11% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -8% to +17% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -43% to -3% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -12% to +7% | 64% | - |  |
| `edge_1pct` | 78 | -23.6% | -48% to +0% | 35% | -1.57% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 530 | -0.9% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 529 | -7.1% | -14% to -1% | 60% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 508 | -3.6% | -12% to +4% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 530 | -16.4% | -26% to -7% | 39% | -2.67% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -15% to +18% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -49% to +29% | 14% | - |  |
| `home_ml_control` | 483 | -7.9% | -16% to +0% | 51% | -2.49% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 530 | +4.1% | -3% to +11% | 63% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 38 | -37.6% | -70% to -3% | 26% | -1.36% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 78 | -24.3% | -48% to -0% | 36% | -2.27% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 122 | -2.0% | -19% to +15% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 67 | -6.5% | -48% to +36% | 22% | - |  |
| `parlay_players3` | 40 | +12.2% | -100% to +215% | 5% | - |  |
| `parlay_top2` | 65 | -56.6% | -88% to -20% | 9% | - |  |
| `parlay_top3` | 65 | -81.6% | -100% to -50% | 3% | - |  |
| `pts_edge` | 403 | -13.1% | -23% to -4% | 46% | - |  |
| `pts_over_control` | 410 | -0.2% | -9% to +9% | 58% | - |  |
| `pts_over_edge` | 349 | -22.1% | -34% to -11% | 36% | - |  |
| `pts_under_edge` | 396 | -5.8% | -15% to +4% | 52% | - |  |
| `puckline_dog_control` | 482 | -6.5% | -13% to +0% | 60% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 171 | -8.5% | -20% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 237 | -9.5% | -22% to +4% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 116 | -13.4% | -36% to +11% | 32% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 458 | -2.2% | -11% to +7% | 52% | - |  |
| `sog_over_control` | 462 | -3.3% | -13% to +6% | 48% | - |  |
| `sog_over_edge` | 353 | -8.3% | -18% to +2% | 46% | - |  |
| `sog_under_edge` | 419 | -3.1% | -12% to +6% | 52% | - |  |
| `totals_edge` | 296 | -5.2% | -17% to +5% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 207 | -4.6% | -18% to +9% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 254 | -23.3% | -37% to -8% | 31% | -2.75% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 483 | -13.5% | -24% to -3% | 37% | -2.75% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
