# NHL model report: 2026-12-09 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-09 21:06 UTC · model `20261208-db4983` · probability source `online_platt` · bankroll $953.19 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-09T21:03:39+00:00 · API credits left: 355*

*Player props: 3 game(s) priced*

## Summary

- 3 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| DET @ NJD (19:00 ET) | J. Gibson / C. Hellebuyck (probable) | 59.5% | 64.3% | DET 2.70 | +4.8% | - | - | no bet |
| TOR @ DAL (19:30 ET) | A. Stolarz / J. Oettinger (probable) | 62.6% | 62.9% | TOR 2.60 | +0.3% | - | - | no bet |
| SJS @ LAK (21:30 ET) | Y. Askarov / D. Kuemper (probable) | 64.4% | 66.4% | SJS 2.86 | +2.0% | - | - | no bet |

## Why

**DET @ NJD (19:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.4% (< 1%)
  - Context: NJD have the clearly better goal differential this season (gap 1.13 goals/game). Goaltending edge to NJD (goals saved above expected).

**TOR @ DAL (19:30 ET)**: No bet: edge +0.3% below the 4% minimum (starting goalie unconfirmed); model win probability 37.4% below the 40% confidence floor
  - Context: DAL have the clearly better goal differential this season (gap 0.67 goals/game). DAL are creating the better share of expected goals recently. Goaltending edge to DAL (goals saved above expected).

**SJS @ LAK (21:30 ET)**: No bet: edge +2.0% below the 4% minimum (starting goalie unconfirmed); model win probability 35.6% below the 40% confidence floor
  - Context: LAK have the clearly better goal differential this season (gap 0.67 goals/game). SJS is on the second night of a back-to-back. LAK are creating the better share of expected goals recently. Goaltending edge to LAK (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **490** (bet on 19, passed on 96%); model log loss 0.6632, Brier 0.2354 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (490 games with odds): model log loss 0.6632 vs market 0.6496 (market better)
- Bets: 19 · staked $51.69 · profit $-46.81 · **ROI -90.6%** · win rate 5.3% · avg price 2.46
- Bankroll $953.19 · max drawdown 4.7% · current drawdown 4.7%
- **CLV**: mean -1.95% per $1 (95% CI -3.00% to -0.87%), beat the close on 21% of 19 bets
- ⚠️ 19 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 38.7% | 62 |
| 46.4% | 37.7% | 61 |
| 49.7% | 41.0% | 61 |
| 52.5% | 52.5% | 61 |
| 55.1% | 44.3% | 61 |
| 58.0% | 55.7% | 61 |
| 61.4% | 72.1% | 61 |
| 68.2% | 74.2% | 62 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| DET @ NJD (19:00 ET) | Total | Over 6 | 52.7% | 47.4% | +5.2 pts | +7.9% | 2.07 |
| TOR @ DAL (19:30 ET) | Total | Over 6 | 53.2% | 49.5% | +3.8 pts | +3.3% | 1.95 |
| SJS @ LAK (21:30 ET) | Total | Under 6.5 | 54.1% | 51.8% | +2.4 pts | +2.3% | 1.89 |
| TOR @ DAL (19:30 ET) | Puck line | TOR +1.5 | 61.0% | 59.4% | +1.6 pts | +0.7% | 1.65 |
| SJS @ LAK (21:30 ET) | Puck line | SJS +1.5 | 57.3% | 55.8% | +1.5 pts | +1.9% | 1.78 |
| DET @ NJD (19:00 ET) | Puck line | DET +1.5 | 59.3% | 57.9% | +1.4 pts | -0.4% | 1.68 |
| DET @ NJD (19:00 ET) | Puck line | NJD -1.5 | 40.7% | 42.1% | -1.4 pts | -6.4% | 2.30 |
| SJS @ LAK (21:30 ET) | Puck line | LAK -1.5 | 42.7% | 44.2% | -1.5 pts | -6.0% | 2.20 |
| TOR @ DAL (19:30 ET) | Puck line | DAL -1.5 | 39.0% | 40.6% | -1.6 pts | -8.0% | 2.36 |
| SJS @ LAK (21:30 ET) | Total | Over 6.5 | 45.9% | 48.2% | -2.4 pts | -6.0% | 2.05 |
| TOR @ DAL (19:30 ET) | Total | Under 6 | 46.8% | 50.5% | -3.8 pts | -9.3% | 1.91 |
| DET @ NJD (19:00 ET) | Total | Under 6 | 47.3% | 52.6% | -5.2 pts | -10.1% | 1.87 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| T. Blueger | TOR @ DAL (19:30 ET) | goal 0.5 | Over | 0.14 | 13.4% | 8.6% | +4.8 pts | +87.8% | 0 1 0 1 0 0 0 0 0 0 | 0.1 |
| A. Copp | DET @ NJD (19:00 ET) | goal 0.5 | Over | 0.31 | 26.8% | 16.7% | +10.2 pts | +60.9% | 0 0 0 0 0 0 1 0 0 2 | 0.2 |
| J. McCabe | TOR @ DAL (19:30 ET) | goal 0.5 | Over | 0.07 | 7.0% | 5.2% | +1.8 pts | +60.8% | 0 0 0 1 0 0 0 0 0 0 | 0.0 |
| C. Sissons | TOR @ DAL (19:30 ET) | goal 0.5 | Over | 0.17 | 15.9% | 11.5% | +4.3 pts | +58.7% | 0 0 0 0 0 1 0 0 0 1 | 0.2 |
| J. Siegenthaler | DET @ NJD (19:00 ET) | goal 0.5 | Over | 0.08 | 7.7% | 6.9% | +0.9 pts | +54.4% | 0 0 0 0 0 0 0 0 0 1 | 0.0 |
| B. Duhaime | TOR @ DAL (19:30 ET) | goal 0.5 | Over | 0.11 | 10.2% | 8.0% | +2.2 pts | +53.1% | 0 0 0 0 0 0 0 0 0 1 | 0.1 |
| T. Stecher | TOR @ DAL (19:30 ET) | goal 0.5 | Over | 0.05 | 5.3% | 4.7% | +0.6 pts | +44.4% | 0 0 0 0 0 0 0 0 0 0 | 0.1 |
| J. Compher | DET @ NJD (19:00 ET) | goal 0.5 | Over | 0.21 | 19.0% | 14.5% | +4.6 pts | +38.0% | 1 0 0 0 1 1 0 0 0 0 | 0.2 |
| E. Cowan | TOR @ DAL (19:30 ET) | goal 0.5 | Over | 0.24 | 21.2% | 15.5% | +5.7 pts | +37.5% | 0 1 0 0 1 0 0 0 0 0 | 0.3 |
| O. Bäck | TOR @ DAL (19:30 ET) | goal 0.5 | Over | 0.11 | 10.4% | 8.8% | +1.6 pts | +35.6% | 0 0 0 0 0 0 0 0 0 0 | 0.0 |
| S. Steel | TOR @ DAL (19:30 ET) | goal 0.5 | Over | 0.16 | 14.9% | 11.6% | +3.3 pts | +34.0% | 0 0 0 0 0 0 0 0 0 0 | 0.0 |
| N. Lundkvist | TOR @ DAL (19:30 ET) | goal 0.5 | Over | 0.07 | 6.7% | 6.4% | +0.3 pts | +33.4% | 0 1 0 0 0 0 0 0 0 0 | 0.0 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 469 | -3.2% | -12% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 424 | -2.3% | -12% to +7% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 220 | -3.3% | -15% to +9% | 58% | - |  |
| `ast_over_control` | 222 | +5.6% | -7% to +18% | 54% | - |  |
| `ast_over_edge` | 168 | -21.1% | -41% to +0% | 27% | - |  |
| `ast_under_edge` | 219 | -6.5% | -17% to +3% | 62% | - |  |
| `edge_1pct` | 69 | -33.2% | -56% to -9% | 30% | -1.68% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 490 | -0.6% | -8% to +7% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 489 | -5.9% | -13% to +1% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 469 | -5.7% | -14% to +3% | 49% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 490 | -17.1% | -27% to -8% | 39% | -2.72% | $10 on every game where the model sees any positive edge |
| `goal_control` | 223 | -3.1% | -21% to +15% | 34% | - |  |
| `goal_edge` | 133 | -12.9% | -52% to +29% | 14% | - |  |
| `home_ml_control` | 443 | -7.2% | -16% to +2% | 51% | -2.52% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 490 | +4.4% | -2% to +12% | 63% | -2.12% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 34 | -50.0% | -80% to -14% | 21% | -1.69% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 67 | -25.7% | -50% to -2% | 36% | -2.50% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 107 | -7.8% | -26% to +10% | 49% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 59 | -5.2% | -51% to +45% | 22% | - |  |
| `parlay_players3` | 36 | +24.6% | -100% to +274% | 6% | - |  |
| `parlay_top2` | 59 | -52.2% | -86% to -12% | 10% | - |  |
| `parlay_top3` | 59 | -79.8% | -100% to -45% | 3% | - |  |
| `pts_edge` | 356 | -15.2% | -25% to -5% | 45% | - |  |
| `pts_over_control` | 363 | -1.4% | -10% to +8% | 57% | - |  |
| `pts_over_edge` | 306 | -18.7% | -31% to -6% | 37% | - |  |
| `pts_under_edge` | 349 | -7.8% | -17% to +2% | 51% | - |  |
| `puckline_dog_control` | 442 | -5.2% | -12% to +2% | 61% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 156 | -7.4% | -19% to +5% | 59% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 219 | -7.9% | -21% to +6% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 109 | -10.8% | -35% to +13% | 33% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 412 | -5.3% | -15% to +4% | 50% | - |  |
| `sog_over_control` | 415 | -2.8% | -13% to +7% | 49% | - |  |
| `sog_over_edge` | 312 | -10.3% | -22% to +1% | 45% | - |  |
| `sog_under_edge` | 372 | -5.2% | -14% to +5% | 51% | - |  |
| `totals_edge` | 274 | -8.1% | -20% to +3% | 47% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 194 | -6.2% | -20% to +7% | 48% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 236 | -24.0% | -39% to -8% | 31% | -2.88% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 443 | -13.8% | -25% to -3% | 37% | -2.77% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| DET @ NJD | Moneyline | NJD moneyline | $10.00 | 1.53 | 59.5% | 64.3% |
| TOR @ DAL | Moneyline | DAL moneyline | $10.00 | 1.56 | 62.6% | 62.9% |
| SJS @ LAK | Moneyline | LAK moneyline | $10.00 | 1.48 | 64.4% | 66.4% |
| DET @ NJD | Total | Over 6 | $10.00 | 2.07 | 52.7% | 47.4% |
| TOR @ DAL | Total | Over 6 | $10.00 | 1.95 | 53.2% | 49.5% |
| SJS @ LAK | Total | Under 6.5 | $10.00 | 1.89 | 54.1% | 51.8% |
| DET @ NJD | Puck line | DET +1.5 | $10.00 | 1.68 | 59.3% | 57.9% |
| TOR @ DAL | Puck line | TOR +1.5 | $10.00 | 1.65 | 61.0% | 59.4% |
| SJS @ LAK | Puck line | SJS +1.5 | $10.00 | 1.78 | 57.3% | 55.8% |

Total pretend stake $90.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
