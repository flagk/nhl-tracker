# NHL model report: 2026-12-31 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-31 16:05 UTC · model `20261230-a40b8a` · probability source `online_platt` · bankroll $955.87 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: ALERT.** recent log loss worse than elo baseline by 0.0149 (>2 SE); feature drift: h_early_w. Recommendations are suspended.

*Odds snapshot: 2026-12-31T16:03:08+00:00 · API credits left: 90*

*Player props: 0 game(s) priced; **unavailable**: only 90 odds credits left: player prices skipped to protect moneylines*

## Summary

- 8 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| PIT @ OTT (14:00 ET) | S. Murashov / L. Ullmark (probable) | 60.8% | 64.8% | PIT 2.75 | +4.0% | - | - | no bet |
| CAR @ DET (14:00 ET) | P. Kochetkov / D. Tarasov (probable) | 36.3% | 28.2% | DET 3.40 | +8.1% | - | - | no bet |
| MTL @ TBL (14:00 ET) | J. Fowler / A. Vasilevskiy (probable) | 53.3% | 48.6% | TBL 2.01 | +4.7% | - | - | no bet |
| WSH @ CBJ (14:00 ET) | L. Thompson / J. Greaves (probable) | 48.7% | 49.6% | WSH 1.93 | +0.9% | - | - | no bet |
| STL @ VGK (15:00 ET) | J. Hofer / A. Hill (probable) | 59.4% | 58.1% | VGK 1.68 | +1.2% | - | - | no bet |
| COL @ UTA (18:00 ET) | S. Wedgewood / K. Vejmelka (probable) | 44.8% | 45.9% | COL 1.80 | +1.1% | - | - | no bet |
| WPG @ CGY (20:00 ET) | S. Skinner / D. Wolf (probable) | 48.9% | 44.8% | CGY 2.17 | +4.1% | - | - | no bet |
| NYR @ DAL (21:00 ET) | J. Korpisalo / J. Oettinger (probable) | 62.0% | 58.3% | DAL 1.68 | +3.7% | - | - | no bet |

## Why

**PIT @ OTT (14:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: OTT have the clearly better goal differential this season (gap 0.76 goals/game). Goaltending edge to OTT (goals saved above expected).

**CAR @ DET (14:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: CAR have the clearly better goal differential this season (gap 1.84 goals/game). CAR are creating the better share of expected goals recently.

**MTL @ TBL (14:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: Division/rival game.

**WSH @ CBJ (14:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: WSH have the clearly better goal differential this season (gap 0.66 goals/game). WSH is on the second night of a back-to-back. WSH are creating the better share of expected goals recently. Division/rival game.

**STL @ VGK (15:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: VGK have the clearly better goal differential this season (gap 0.35 goals/game). VGK are creating the better share of expected goals recently.

**COL @ UTA (18:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: COL have the clearly better goal differential this season (gap 0.96 goals/game). COL are creating the better share of expected goals recently. Goaltending edge to COL (goals saved above expected). Division/rival game.

**WPG @ CGY (20:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: WPG have the clearly better goal differential this season (gap 0.63 goals/game).

**NYR @ DAL (21:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: DAL have the clearly better goal differential this season (gap 0.50 goals/game). DAL are creating the better share of expected goals recently.

## Track record (all logged recommendations that have resolved)

- Resolved games: **635** (bet on 25, passed on 96%); model log loss 0.6648, Brier 0.2363 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (635 games with odds): model log loss 0.6648 vs market 0.6553 (market better)
- Bets: 25 · staked $71.61 · profit $-44.13 · **ROI -61.6%** · win rate 16.0% · avg price 2.41
- Bankroll $955.87 · max drawdown 5.0% · current drawdown 4.4%
- **CLV**: mean -1.39% per $1 (95% CI -2.51% to -0.08%), beat the close on 24% of 25 bets
- ⚠️ 25 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 37.5% | 80 |
| 46.1% | 43.0% | 79 |
| 49.8% | 43.0% | 79 |
| 52.6% | 52.5% | 80 |
| 55.4% | 49.4% | 79 |
| 58.2% | 55.7% | 79 |
| 61.6% | 67.1% | 79 |
| 68.0% | 76.2% | 80 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| MTL @ TBL (14:00 ET) | Total | Over 5.5 | 57.8% | 48.6% | +9.3 pts | +15.7% | 2.00 |
| WSH @ CBJ (14:00 ET) | Puck line | WSH -1.5 | 39.5% | 30.2% | +9.3 pts | +24.9% | 3.16 |
| WSH @ CBJ (14:00 ET) | Total | Under 6.5 | 55.5% | 47.2% | +8.2 pts | +14.2% | 2.06 |
| COL @ UTA (18:00 ET) | Puck line | COL -1.5 | 38.7% | 32.4% | +6.3 pts | +14.5% | 2.96 |
| COL @ UTA (18:00 ET) | Total | Under 6.5 | 55.1% | 49.0% | +6.2 pts | +9.7% | 1.99 |
| NYR @ DAL (21:00 ET) | Total | Over 5.5 | 58.4% | 52.3% | +6.1 pts | +8.0% | 1.85 |
| PIT @ OTT (14:00 ET) | Puck line | PIT +1.5 | 63.0% | 57.7% | +5.2 pts | +5.8% | 1.68 |
| STL @ VGK (15:00 ET) | Total | Under 6.5 | 55.0% | 51.2% | +3.9 pts | +5.1% | 1.91 |
| NYR @ DAL (21:00 ET) | Puck line | DAL -1.5 | 37.8% | 34.8% | +3.0 pts | +4.7% | 2.77 |
| PIT @ OTT (14:00 ET) | Total | Under 6.5 | 55.4% | 52.5% | +2.9 pts | +1.3% | 1.83 |
| CAR @ DET (14:00 ET) | Total | Under 6.5 | 54.8% | 52.8% | +2.0 pts | +0.3% | 1.83 |
| WPG @ CGY (20:00 ET) | Puck line | WPG -1.5 | 34.5% | 32.7% | +1.7 pts | +0.7% | 2.92 |
| MTL @ TBL (14:00 ET) | Puck line | MTL -1.5 | 30.1% | 28.3% | +1.7 pts | +2.2% | 3.40 |
| STL @ VGK (15:00 ET) | Puck line | VGK -1.5 | 36.9% | 36.0% | +0.9 pts | -1.1% | 2.68 |
| WPG @ CGY (20:00 ET) | Total | Under 6 | 48.5% | 48.1% | +0.3 pts | -2.2% | 2.01 |
| CAR @ DET (14:00 ET) | Puck line | DET +1.5 | 50.3% | 50.1% | +0.3 pts | -2.3% | 1.94 |
| CAR @ DET (14:00 ET) | Puck line | CAR -1.5 | 49.7% | 49.9% | -0.3 pts | -1.7% | 1.98 |
| WPG @ CGY (20:00 ET) | Total | Over 6 | 51.5% | 51.9% | -0.3 pts | -3.2% | 1.87 |
| STL @ VGK (15:00 ET) | Puck line | STL +1.5 | 63.1% | 64.0% | -0.9 pts | -3.4% | 1.53 |
| MTL @ TBL (14:00 ET) | Puck line | TBL +1.5 | 69.9% | 71.7% | -1.7 pts | -3.5% | 1.38 |
| WPG @ CGY (20:00 ET) | Puck line | CGY +1.5 | 65.5% | 67.3% | -1.7 pts | -5.0% | 1.45 |
| CAR @ DET (14:00 ET) | Total | Over 6.5 | 45.2% | 47.2% | -2.0 pts | -7.3% | 2.05 |
| PIT @ OTT (14:00 ET) | Total | Over 6.5 | 44.6% | 47.5% | -2.9 pts | -9.0% | 2.04 |
| NYR @ DAL (21:00 ET) | Puck line | NYR +1.5 | 62.2% | 65.2% | -3.0 pts | -6.7% | 1.50 |
| STL @ VGK (15:00 ET) | Total | Over 6.5 | 45.0% | 48.8% | -3.9 pts | -11.0% | 1.98 |
| PIT @ OTT (14:00 ET) | Puck line | OTT -1.5 | 37.0% | 42.3% | -5.2 pts | -14.9% | 2.30 |
| NYR @ DAL (21:00 ET) | Total | Under 5.5 | 41.6% | 47.7% | -6.1 pts | -16.0% | 2.02 |
| COL @ UTA (18:00 ET) | Total | Over 6.5 | 44.9% | 51.0% | -6.2 pts | -13.0% | 1.94 |
| COL @ UTA (18:00 ET) | Puck line | UTA +1.5 | 61.3% | 67.6% | -6.3 pts | -11.1% | 1.45 |
| WSH @ CBJ (14:00 ET) | Total | Over 6.5 | 44.5% | 52.8% | -8.2 pts | -18.5% | 1.83 |
| WSH @ CBJ (14:00 ET) | Puck line | CBJ +1.5 | 60.5% | 69.8% | -9.3 pts | -15.3% | 1.40 |
| MTL @ TBL (14:00 ET) | Total | Under 5.5 | 42.2% | 51.4% | -9.3 pts | -20.7% | 1.88 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 537 | -3.4% | -12% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 492 | -2.6% | -12% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +10% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -8% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -43% to -4% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -11% to +7% | 64% | - |  |
| `edge_1pct` | 86 | -23.3% | -45% to -1% | 35% | -1.60% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 560 | -1.2% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 559 | -6.6% | -13% to -1% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 537 | -2.0% | -10% to +6% | 51% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 560 | -16.3% | -25% to -7% | 39% | -2.70% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -15% to +18% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -47% to +28% | 14% | - |  |
| `home_ml_control` | 513 | -7.0% | -15% to +1% | 52% | -2.48% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 560 | +3.4% | -3% to +10% | 62% | -2.11% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 40 | -40.7% | -70% to -5% | 25% | -1.38% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 88 | -25.7% | -47% to -5% | 35% | -2.40% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 128 | -2.1% | -19% to +14% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 78 | -8.4% | -47% to +35% | 22% | - |  |
| `parlay_players3` | 42 | +15.5% | -100% to +209% | 7% | - |  |
| `parlay_top2` | 69 | -59.1% | -88% to -25% | 9% | - |  |
| `parlay_top3` | 69 | -82.7% | -100% to -53% | 3% | - |  |
| `pts_edge` | 433 | -11.9% | -21% to -3% | 47% | - |  |
| `pts_over_control` | 442 | +0.5% | -8% to +9% | 59% | - |  |
| `pts_over_edge` | 369 | -20.6% | -32% to -9% | 37% | - |  |
| `pts_under_edge` | 426 | -4.3% | -13% to +5% | 52% | - |  |
| `puckline_dog_control` | 512 | -6.0% | -13% to +1% | 61% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 183 | -7.7% | -19% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 255 | -9.7% | -23% to +3% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 124 | -15.0% | -37% to +7% | 31% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 490 | -1.0% | -10% to +8% | 52% | - |  |
| `sog_over_control` | 494 | -2.8% | -12% to +6% | 49% | - |  |
| `sog_over_edge` | 379 | -5.7% | -16% to +5% | 47% | - |  |
| `sog_under_edge` | 451 | -1.4% | -10% to +8% | 53% | - |  |
| `totals_edge` | 315 | -4.1% | -15% to +7% | 50% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 222 | -3.1% | -16% to +10% | 50% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 270 | -22.6% | -37% to -9% | 31% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 513 | -12.9% | -23% to -3% | 37% | -2.78% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
