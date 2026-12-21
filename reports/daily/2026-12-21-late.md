# NHL model report: 2026-12-21 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-21 16:05 UTC · model `20261220-6afe6e` · probability source `online_platt` · bankroll $962.57 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: ALERT.** recent log loss worse than elo baseline by 0.0177 (>2 SE); feature drift: h_early_w. Recommendations are suspended.

*Odds snapshot: 2026-12-21T16:03:31+00:00 · API credits left: 179*

*Player props: 1 game(s) priced*

## Summary

- 5 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| WSH @ TOR (14:00 ET) | L. Thompson / A. Stolarz (probable) | 43.1% | 42.0% | TOR 2.33 | +1.1% | - | - | no bet |
| STL @ FLA (19:00 ET) | J. Hofer / J. Markstrom (probable) | 56.8% | 64.3% | STL 2.80 | +7.5% | - | - | no bet |
| CBJ @ PHI (19:00 ET) | J. Greaves / J. Woll (probable) | 49.0% | 49.5% | CBJ 1.93 | +0.5% | - | - | no bet |
| UTA @ VAN (21:00 ET) | K. Vejmelka / L. Meriläinen (probable) | 39.0% | 27.7% | VAN 3.42 | +11.3% | - | - | no bet |
| CAR @ VGK (22:00 ET) | P. Kochetkov / C. Hart (probable) | 40.7% | 39.9% | VGK 2.45 | +0.8% | - | - | no bet |

## Why

**WSH @ TOR (14:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: WSH have the clearly better goal differential this season (gap 0.61 goals/game). WSH are creating the better share of expected goals recently.

**STL @ FLA (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: FLA have the clearly better goal differential this season (gap 0.30 goals/game). FLA are creating the better share of expected goals recently.

**CBJ @ PHI (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: PHI is on the second night of a back-to-back. PHI are creating the better share of expected goals recently. Division/rival game.

**UTA @ VAN (21:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: UTA have the clearly better goal differential this season (gap 1.44 goals/game). UTA are creating the better share of expected goals recently. Goaltending edge to UTA (goals saved above expected).

**CAR @ VGK (22:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: CAR have the clearly better goal differential this season (gap 1.19 goals/game). CAR are creating the better share of expected goals recently. Goaltending edge to CAR (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **578** (bet on 23, passed on 96%); model log loss 0.6623, Brier 0.2350 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (578 games with odds): model log loss 0.6623 vs market 0.6512 (market better)
- Bets: 23 · staked $64.91 · profit $-37.43 · **ROI -57.7%** · win rate 17.4% · avg price 2.42
- Bankroll $962.57 · max drawdown 5.0% · current drawdown 3.7%
- **CLV**: mean -1.36% per $1 (95% CI -2.54% to -0.05%), beat the close on 26% of 23 bets
- ⚠️ 23 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 35.6% | 73 |
| 46.4% | 41.7% | 72 |
| 49.9% | 40.3% | 72 |
| 52.7% | 51.4% | 72 |
| 55.5% | 50.0% | 72 |
| 58.4% | 54.2% | 72 |
| 61.6% | 68.1% | 72 |
| 68.2% | 76.7% | 73 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| CAR @ VGK (22:00 ET) | Puck line | CAR -1.5 | 45.6% | 37.5% | +8.1 pts | +16.8% | 2.56 |
| STL @ FLA (19:00 ET) | Puck line | STL +1.5 | 64.9% | 57.9% | +7.0 pts | +10.4% | 1.70 |
| WSH @ TOR (14:00 ET) | Puck line | WSH -1.5 | 41.5% | 35.4% | +6.1 pts | +14.9% | 2.77 |
| CBJ @ PHI (19:00 ET) | Total | Over 5.5 | 58.2% | 54.6% | +3.6 pts | +3.1% | 1.77 |
| UTA @ VAN (21:00 ET) | Puck line | VAN +1.5 | 52.2% | 48.9% | +3.3 pts | +4.4% | 2.00 |
| UTA @ VAN (21:00 ET) | Total | Under 6.5 | 53.8% | 51.5% | +2.4 pts | +1.2% | 1.88 |
| STL @ FLA (19:00 ET) | Total | Under 6.5 | 54.9% | 52.6% | +2.3 pts | +0.5% | 1.83 |
| WSH @ TOR (14:00 ET) | Total | Under 6.5 | 54.2% | 52.3% | +2.0 pts | +0.3% | 1.85 |
| CAR @ VGK (22:00 ET) | Total | Under 6.5 | 54.3% | 52.8% | +1.5 pts | +0.5% | 1.85 |
| CBJ @ PHI (19:00 ET) | Puck line | PHI +1.5 | 71.9% | 70.9% | +1.0 pts | -0.8% | 1.38 |
| CBJ @ PHI (19:00 ET) | Puck line | CBJ -1.5 | 28.1% | 29.1% | -1.0 pts | -8.9% | 3.24 |
| CAR @ VGK (22:00 ET) | Total | Over 6.5 | 45.7% | 47.2% | -1.5 pts | -4.6% | 2.09 |
| WSH @ TOR (14:00 ET) | Total | Over 6.5 | 45.8% | 47.7% | -2.0 pts | -7.1% | 2.03 |
| STL @ FLA (19:00 ET) | Total | Over 6.5 | 45.1% | 47.4% | -2.3 pts | -8.1% | 2.04 |
| UTA @ VAN (21:00 ET) | Total | Over 6.5 | 46.2% | 48.5% | -2.4 pts | -7.7% | 2.00 |
| UTA @ VAN (21:00 ET) | Puck line | UTA -1.5 | 47.8% | 51.1% | -3.3 pts | -8.7% | 1.91 |
| CBJ @ PHI (19:00 ET) | Total | Under 5.5 | 41.8% | 45.4% | -3.6 pts | -11.0% | 2.13 |
| WSH @ TOR (14:00 ET) | Puck line | TOR +1.5 | 58.5% | 64.6% | -6.1 pts | -10.5% | 1.53 |
| STL @ FLA (19:00 ET) | Puck line | FLA -1.5 | 35.1% | 42.1% | -7.0 pts | -18.3% | 2.33 |
| CAR @ VGK (22:00 ET) | Puck line | VGK +1.5 | 54.4% | 62.5% | -8.1 pts | -15.2% | 1.56 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| A. Matthews | WSH @ TOR (14:00 ET) | pts 0.5 | Under | 0.74 | 52.1% | 66.9% | +14.8 pts | +34.1% | 0 2 1 0 0 0 1 0 0 0 | 1.1 |
| A. Ovechkin | WSH @ TOR (14:00 ET) | sog 1.5 | Under | 1.58 | 45.7% | 61.0% | +15.3 pts | +28.7% | 0 0 0 1 2 2 1 3 2 4 | 1.6 |
| W. Nylander | WSH @ TOR (14:00 ET) | pts 0.5 | Under | 0.53 | 41.2% | 54.0% | +12.8 pts | +21.1% | 0 0 0 0 0 1 0 1 1 0 | 0.7 |
| K. Marchenko | WSH @ TOR (14:00 ET) | pts 0.5 | Under | 0.58 | 43.8% | 54.9% | +11.1 pts | +20.9% | 1 0 0 0 0 2 0 0 1 0 | 0.7 |
| A. Ovechkin | WSH @ TOR (14:00 ET) | pts 0.5 | Under | 0.33 | 28.2% | 39.6% | +11.4 pts | +18.5% | 0 0 0 2 0 1 0 1 0 0 | 0.3 |
| P. Dubois | WSH @ TOR (14:00 ET) | sog 1.5 | Under | 1.40 | 39.9% | 50.8% | +10.8 pts | +17.1% | 1 1 1 1 0 0 1 0 0 1 | 1.5 |
| C. Hutson | WSH @ TOR (14:00 ET) | pts 0.5 | Under | 0.72 | 51.3% | 60.3% | +9.0 pts | +16.8% | 1 1 2 4 2 2 1 1 0 1 | 1.0 |
| C. Hutson | WSH @ TOR (14:00 ET) | sog 2.5 | Under | 2.16 | 36.2% | 46.4% | +10.1 pts | +16.7% | 2 2 3 1 4 3 2 4 1 3 | 2.4 |
| R. Leonard | WSH @ TOR (14:00 ET) | sog 2.5 | Under | 2.38 | 41.7% | 51.3% | +9.6 pts | +16.6% | 3 2 5 2 2 1 5 1 2 4 | 2.8 |
| J. Kyrou | WSH @ TOR (14:00 ET) | sog 1.5 | Under | 1.63 | 47.3% | 57.1% | +9.8 pts | +16.0% | 1 1 0 1 1 1 5 0 3 1 | 1.6 |
| G. McKenna | WSH @ TOR (14:00 ET) | sog 1.5 | Under | 1.31 | 37.1% | 45.7% | +8.6 pts | +15.0% | 3 0 0 1 3 1 1 0 1 1 | 1.5 |
| W. Nylander | WSH @ TOR (14:00 ET) | sog 2.5 | Under | 1.93 | 30.6% | 39.6% | +9.0 pts | +12.4% | 3 2 4 1 2 2 3 1 4 0 | 2.3 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 508 | -3.2% | -12% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 463 | -2.7% | -12% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +10% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -7% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -43% to -4% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -11% to +7% | 64% | - |  |
| `edge_1pct` | 78 | -23.6% | -47% to +1% | 35% | -1.57% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 530 | -0.9% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 529 | -7.1% | -14% to -1% | 60% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 508 | -3.6% | -12% to +5% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 530 | -16.4% | -26% to -7% | 39% | -2.67% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -14% to +18% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -47% to +28% | 14% | - |  |
| `home_ml_control` | 483 | -7.9% | -16% to +0% | 51% | -2.49% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 530 | +4.1% | -3% to +11% | 63% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 38 | -37.6% | -70% to -3% | 26% | -1.36% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 78 | -24.3% | -47% to -1% | 36% | -2.27% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 122 | -2.0% | -19% to +16% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 71 | -6.2% | -46% to +35% | 23% | - |  |
| `parlay_players3` | 40 | +12.2% | -100% to +215% | 5% | - |  |
| `parlay_top2` | 65 | -56.6% | -87% to -21% | 9% | - |  |
| `parlay_top3` | 65 | -81.6% | -100% to -50% | 3% | - |  |
| `pts_edge` | 403 | -13.1% | -22% to -4% | 46% | - |  |
| `pts_over_control` | 410 | -0.2% | -9% to +9% | 58% | - |  |
| `pts_over_edge` | 349 | -22.1% | -33% to -11% | 36% | - |  |
| `pts_under_edge` | 396 | -5.8% | -15% to +3% | 52% | - |  |
| `puckline_dog_control` | 482 | -6.5% | -13% to +0% | 60% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 171 | -8.5% | -20% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 237 | -9.5% | -22% to +3% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 116 | -13.4% | -36% to +10% | 32% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 458 | -2.2% | -11% to +6% | 52% | - |  |
| `sog_over_control` | 462 | -3.3% | -13% to +6% | 48% | - |  |
| `sog_over_edge` | 353 | -8.3% | -18% to +2% | 46% | - |  |
| `sog_under_edge` | 419 | -3.1% | -12% to +6% | 52% | - |  |
| `totals_edge` | 296 | -5.2% | -16% to +6% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 207 | -4.6% | -18% to +9% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 254 | -23.3% | -37% to -9% | 31% | -2.75% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 483 | -13.5% | -24% to -3% | 37% | -2.75% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
