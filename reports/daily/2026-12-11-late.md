# NHL model report: 2026-12-11 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-11 21:07 UTC · model `20261210-a4925d` · probability source `online_platt` · bankroll $950.22 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-11T21:03:43+00:00 · API credits left: 321*

*Player props: 3 game(s) priced*

## Summary

- 4 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| NYR @ DET (19:00 ET) | D. Garand / J. Gibson (probable) | 53.2% | 53.6% | NYR 2.13 | +0.4% | - | - | no bet |
| CGY @ PHI (19:00 ET) | D. Wolf / J. Woll (probable) | 66.5% | 64.7% | PHI 1.51 | +1.8% | - | - | no bet |
| NYI @ CAR (19:00 ET) | I. Sorokin / P. Kochetkov (probable) | 76.8% | 78.2% | NYI 4.30 | +1.4% | - | - | no bet |
| LAK @ SJS (22:00 ET) | D. Kuemper / Y. Askarov (probable) | 45.1% | 44.5% | SJS 2.18 | +0.6% | - | - | no bet |

## Why

**NYR @ DET (19:00 ET)**: No bet: edge +0.4% below the 4% minimum (starting goalie unconfirmed)
  - Context: NYR have the clearly better goal differential this season (gap 0.26 goals/game). Goaltending edge to NYR (goals saved above expected).

**CGY @ PHI (19:00 ET)**: No bet: edge +1.8% below the 4% minimum (starting goalie unconfirmed)
  - Context: CGY is on the second night of a back-to-back. PHI are creating the better share of expected goals recently. Goaltending edge to CGY (goals saved above expected).

**NYI @ CAR (19:00 ET)**: No bet: edge +1.4% below the 4% minimum (starting goalie unconfirmed); model win probability 23.2% below the 40% confidence floor; price 4.30 above the 4.0 long-shot cap
  - Context: CAR have the clearly better goal differential this season (gap 1.44 goals/game). NYI is on the second night of a back-to-back. CAR are creating the better share of expected goals recently. Division/rival game.

**LAK @ SJS (22:00 ET)**: No bet: edge +0.6% below the 4% minimum (starting goalie unconfirmed)
  - Context: LAK have the clearly better goal differential this season (gap 0.78 goals/game). LAK are creating the better share of expected goals recently. Goaltending edge to LAK (goals saved above expected). Division/rival game.

## Track record (all logged recommendations that have resolved)

- Resolved games: **504** (bet on 20, passed on 96%); model log loss 0.6620, Brier 0.2348 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (504 games with odds): model log loss 0.6620 vs market 0.6482 (market better)
- Bets: 20 · staked $54.66 · profit $-49.78 · **ROI -91.1%** · win rate 5.0% · avg price 2.44
- Bankroll $950.22 · max drawdown 5.0% · current drawdown 5.0%
- **CLV**: mean -1.98% per $1 (95% CI -2.94% to -0.93%), beat the close on 20% of 20 bets
- ⚠️ 20 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.5% | 38.1% | 63 |
| 46.3% | 38.1% | 63 |
| 49.8% | 39.7% | 63 |
| 52.6% | 54.0% | 63 |
| 55.2% | 44.4% | 63 |
| 58.1% | 55.6% | 63 |
| 61.4% | 73.0% | 63 |
| 68.1% | 74.6% | 63 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| LAK @ SJS (22:00 ET) | Puck line | LAK -1.5 | 38.0% | 33.1% | +4.9 pts | +9.5% | 2.88 |
| LAK @ SJS (22:00 ET) | Total | Under 6.5 | 54.1% | 49.9% | +4.2 pts | +7.0% | 1.98 |
| NYR @ DET (19:00 ET) | Total | Over 6 | 53.0% | 50.0% | +3.0 pts | +2.0% | 1.93 |
| CGY @ PHI (19:00 ET) | Total | Over 6 | 52.7% | 49.8% | +3.0 pts | +2.0% | 1.94 |
| NYI @ CAR (19:00 ET) | Puck line | NYI +1.5 | 44.0% | 41.2% | +2.7 pts | +3.3% | 2.35 |
| CGY @ PHI (19:00 ET) | Puck line | CGY +1.5 | 59.4% | 57.9% | +1.5 pts | -0.3% | 1.68 |
| NYI @ CAR (19:00 ET) | Total | Under 6.5 | 53.2% | 52.0% | +1.2 pts | -1.5% | 1.85 |
| NYR @ DET (19:00 ET) | Puck line | NYR +1.5 | 69.8% | 69.2% | +0.6 pts | -0.2% | 1.43 |
| NYR @ DET (19:00 ET) | Puck line | DET -1.5 | 30.2% | 30.8% | -0.6 pts | -6.4% | 3.10 |
| NYI @ CAR (19:00 ET) | Total | Over 6.5 | 46.8% | 48.0% | -1.2 pts | -3.7% | 2.06 |
| CGY @ PHI (19:00 ET) | Puck line | PHI -1.5 | 40.6% | 42.1% | -1.5 pts | -6.5% | 2.30 |
| NYI @ CAR (19:00 ET) | Puck line | CAR -1.5 | 56.0% | 58.8% | -2.7 pts | -6.4% | 1.67 |
| CGY @ PHI (19:00 ET) | Total | Under 6 | 47.3% | 50.2% | -3.0 pts | -8.5% | 1.91 |
| NYR @ DET (19:00 ET) | Total | Under 6 | 47.0% | 50.0% | -3.0 pts | -8.1% | 1.93 |
| LAK @ SJS (22:00 ET) | Total | Over 6.5 | 45.9% | 50.1% | -4.2 pts | -10.9% | 1.94 |
| LAK @ SJS (22:00 ET) | Puck line | SJS +1.5 | 62.0% | 66.9% | -4.9 pts | -10.1% | 1.45 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| Z. Whitecloud | CGY @ PHI (19:00 ET) | goal 0.5 | Over | 0.10 | 9.2% | 6.9% | +2.2 pts | +46.5% | 0 0 0 1 0 1 0 0 0 0 | 0.1 |
| T. Zegras | CGY @ PHI (19:00 ET) | pts 0.5 | Under | 0.48 | 38.3% | 57.1% | +18.8 pts | +38.8% | 0 0 0 0 0 1 0 0 0 0 | 0.5 |
| A. Pelech | NYI @ CAR (19:00 ET) | goal 0.5 | Over | 0.07 | 6.4% | 4.9% | +1.6 pts | +34.9% | 0 0 0 0 0 1 0 0 0 0 | 0.1 |
| S. Gostisbehere | NYI @ CAR (19:00 ET) | pts 0.5 | Under | 0.52 | 40.6% | 57.3% | +16.7 pts | +33.7% | 2 0 2 1 0 1 1 0 2 1 | 0.8 |
| M. Pospisil | CGY @ PHI (19:00 ET) | goal 0.5 | Over | 0.15 | 13.9% | 12.4% | +1.5 pts | +31.8% | 0 1 0 0 0 0 0 1 0 1 | 0.2 |
| S. Holmstrom | NYI @ CAR (19:00 ET) | goal 0.5 | Over | 0.26 | 22.9% | 18.1% | +4.8 pts | +31.6% | 1 0 0 0 0 0 1 0 0 0 | 0.4 |
| J. Pageau | NYI @ CAR (19:00 ET) | goal 0.5 | Over | 0.16 | 14.5% | 12.1% | +2.4 pts | +30.3% | 0 0 1 0 0 0 0 0 0 0 | 0.1 |
| A. Svechnikov | NYI @ CAR (19:00 ET) | pts 0.5 | Under | 0.73 | 52.0% | 64.8% | +12.9 pts | +27.3% | 2 1 2 0 2 0 0 1 0 1 | 0.9 |
| A. DeBrincat | NYR @ DET (19:00 ET) | pts 0.5 | Under | 0.66 | 48.5% | 61.3% | +12.8 pts | +27.3% | 0 0 1 0 1 0 1 0 0 0 | 0.6 |
| C. York | CGY @ PHI (19:00 ET) | goal 0.5 | Over | 0.10 | 9.7% | 9.1% | +0.6 pts | +26.7% | 0 2 0 0 0 1 0 0 0 0 | 0.1 |
| M. Backlund | CGY @ PHI (19:00 ET) | ast 0.5 | Over | 0.36 | 30.1% | 22.4% | +7.7 pts | +26.3% | 1 0 1 0 0 0 0 0 2 0 | 0.3 |
| S. Gostisbehere | NYI @ CAR (19:00 ET) | ast 0.5 | Under | 0.40 | 32.6% | 48.4% | +15.8 pts | +26.0% | 2 0 2 1 0 1 1 0 1 1 | 0.7 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 483 | -2.9% | -11% to +6% | 51% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 438 | -2.8% | -12% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 235 | -3.5% | -15% to +9% | 58% | - |  |
| `ast_over_control` | 238 | +5.1% | -7% to +18% | 54% | - |  |
| `ast_over_edge` | 179 | -22.1% | -43% to -0% | 27% | - |  |
| `ast_under_edge` | 234 | -6.5% | -17% to +3% | 62% | - |  |
| `edge_1pct` | 73 | -30.0% | -53% to -5% | 32% | -1.73% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 504 | -0.6% | -8% to +7% | 60% | -2.11% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 503 | -7.3% | -14% to -1% | 60% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 483 | -4.9% | -13% to +4% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 504 | -17.2% | -27% to -8% | 39% | -2.70% | $10 on every game where the model sees any positive edge |
| `goal_control` | 238 | -2.4% | -19% to +16% | 34% | - |  |
| `goal_edge` | 141 | -17.8% | -55% to +22% | 13% | - |  |
| `home_ml_control` | 457 | -7.1% | -16% to +2% | 52% | -2.52% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 504 | +4.6% | -3% to +12% | 63% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 35 | -51.4% | -81% to -17% | 20% | -1.71% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 72 | -27.3% | -51% to -4% | 35% | -2.49% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 113 | -6.0% | -24% to +11% | 50% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 61 | -2.5% | -46% to +43% | 23% | - |  |
| `parlay_players3` | 38 | +18.1% | -100% to +232% | 5% | - |  |
| `parlay_top2` | 61 | -53.7% | -88% to -13% | 10% | - |  |
| `parlay_top3` | 61 | -80.4% | -100% to -46% | 3% | - |  |
| `pts_edge` | 372 | -12.9% | -22% to -3% | 46% | - |  |
| `pts_over_control` | 379 | -0.4% | -10% to +9% | 58% | - |  |
| `pts_over_edge` | 322 | -20.0% | -32% to -8% | 37% | - |  |
| `pts_under_edge` | 365 | -5.7% | -15% to +4% | 52% | - |  |
| `puckline_dog_control` | 456 | -6.8% | -14% to +0% | 60% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 161 | -8.3% | -20% to +4% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 225 | -8.9% | -22% to +5% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 110 | -11.6% | -35% to +12% | 33% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 428 | -4.2% | -13% to +4% | 51% | - |  |
| `sog_over_control` | 431 | -3.9% | -13% to +6% | 48% | - |  |
| `sog_over_edge` | 328 | -9.1% | -19% to +2% | 46% | - |  |
| `sog_under_edge` | 388 | -4.5% | -14% to +4% | 51% | - |  |
| `totals_edge` | 285 | -7.0% | -19% to +4% | 48% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 200 | -6.1% | -19% to +8% | 48% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 245 | -24.8% | -39% to -9% | 31% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 457 | -14.3% | -25% to -4% | 37% | -2.75% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| NYR @ DET | Moneyline | DET moneyline | $10.00 | 1.85 | 53.2% | 53.6% |
| CGY @ PHI | Moneyline | PHI moneyline | $10.00 | 1.51 | 66.5% | 64.7% |
| NYI @ CAR | Moneyline | CAR moneyline | $10.00 | 1.25 | 76.8% | 78.2% |
| LAK @ SJS | Moneyline | LAK moneyline | $10.00 | 1.76 | 54.9% | 55.5% |
| NYR @ DET | Total | Over 6 | $10.00 | 1.93 | 53.0% | 50.0% |
| CGY @ PHI | Total | Over 6 | $10.00 | 1.94 | 52.7% | 49.8% |
| NYI @ CAR | Total | Under 6.5 | $10.00 | 1.85 | 53.2% | 52.0% |
| LAK @ SJS | Total | Under 6.5 | $10.00 | 1.98 | 54.1% | 49.9% |
| NYR @ DET | Puck line | NYR +1.5 | $10.00 | 1.43 | 69.8% | 69.2% |
| CGY @ PHI | Puck line | CGY +1.5 | $10.00 | 1.68 | 59.4% | 57.9% |
| NYI @ CAR | Puck line | CAR -1.5 | $10.00 | 1.67 | 56.0% | 58.8% |
| LAK @ SJS | Puck line | SJS +1.5 | $10.00 | 1.45 | 62.0% | 66.9% |

Total pretend stake $120.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
