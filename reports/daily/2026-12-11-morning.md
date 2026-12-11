# NHL model report: 2026-12-11 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-11 13:03 UTC · model `20261210-a4925d` · probability source `online_platt` · bankroll $950.22 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-11T13:02:30+00:00 · API credits left: 324*

## Summary

- 4 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| NYR @ DET (19:00 ET) | D. Garand / J. Gibson (probable) | 53.2% | 51.8% | DET 1.87 | +1.4% | - | - | no bet |
| CGY @ PHI (19:00 ET) | D. Wolf / J. Woll (probable) | 66.5% | 63.7% | PHI 1.53 | +2.9% | - | - | no bet |
| NYI @ CAR (19:00 ET) | I. Sorokin / P. Kochetkov (probable) | 76.8% | 78.3% | NYI 4.50 | +1.5% | - | - | no bet |
| LAK @ SJS (22:00 ET) | D. Kuemper / Y. Askarov (probable) | 45.1% | 44.5% | SJS 2.20 | +0.6% | - | - | no bet |

## Why

**NYR @ DET (19:00 ET)**: No bet: edge +1.4% below the 4% minimum (starting goalie unconfirmed)
  - Context: NYR have the clearly better goal differential this season (gap 0.26 goals/game). Goaltending edge to NYR (goals saved above expected).

**CGY @ PHI (19:00 ET)**: No bet: edge +2.9% below the 4% minimum (starting goalie unconfirmed)
  - Context: CGY is on the second night of a back-to-back. PHI are creating the better share of expected goals recently. Goaltending edge to CGY (goals saved above expected).

**NYI @ CAR (19:00 ET)**: No bet: edge +1.5% below the 4% minimum (starting goalie unconfirmed); model win probability 23.2% below the 40% confidence floor; price 4.50 above the 4.0 long-shot cap
  - Context: CAR have the clearly better goal differential this season (gap 1.44 goals/game). NYI is on the second night of a back-to-back. CAR are creating the better share of expected goals recently. Division/rival game.

**LAK @ SJS (22:00 ET)**: No bet: edge +0.6% below the 4% minimum (starting goalie unconfirmed)
  - Context: LAK have the clearly better goal differential this season (gap 0.78 goals/game). LAK are creating the better share of expected goals recently. Goaltending edge to LAK (goals saved above expected). Division/rival game.

## Track record (all logged recommendations that have resolved)

- Resolved games: **504** (bet on 20, passed on 96%); model log loss 0.6620, Brier 0.2348 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (504 games with odds): model log loss 0.6620 vs market 0.6482 (market better)
- Bets: 20 · staked $54.66 · profit $-49.78 · **ROI -91.1%** · win rate 5.0% · avg price 2.44
- Bankroll $950.22 · max drawdown 5.0% · current drawdown 5.0%
- **CLV**: mean -1.98% per $1 (95% CI -2.94% to -0.94%), beat the close on 20% of 20 bets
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

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 483 | -2.9% | -12% to +5% | 51% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 438 | -2.8% | -12% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 235 | -3.5% | -15% to +8% | 58% | - |  |
| `ast_over_control` | 238 | +5.1% | -8% to +18% | 54% | - |  |
| `ast_over_edge` | 179 | -22.1% | -42% to -1% | 27% | - |  |
| `ast_under_edge` | 234 | -6.5% | -16% to +3% | 62% | - |  |
| `edge_1pct` | 73 | -30.0% | -53% to -5% | 32% | -1.73% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 504 | -0.6% | -7% to +7% | 60% | -2.11% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 503 | -7.3% | -14% to -1% | 60% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 483 | -4.9% | -13% to +3% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 504 | -17.2% | -27% to -8% | 39% | -2.70% | $10 on every game where the model sees any positive edge |
| `goal_control` | 238 | -2.4% | -20% to +15% | 34% | - |  |
| `goal_edge` | 141 | -17.8% | -54% to +23% | 13% | - |  |
| `home_ml_control` | 457 | -7.1% | -15% to +2% | 52% | -2.52% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 504 | +4.6% | -2% to +11% | 63% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 35 | -51.4% | -81% to -17% | 20% | -1.71% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 72 | -27.3% | -50% to -4% | 35% | -2.49% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 113 | -6.0% | -25% to +11% | 50% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 61 | -2.5% | -46% to +43% | 23% | - |  |
| `parlay_players3` | 38 | +18.1% | -100% to +232% | 5% | - |  |
| `parlay_top2` | 61 | -53.7% | -88% to -13% | 10% | - |  |
| `parlay_top3` | 61 | -80.4% | -100% to -46% | 3% | - |  |
| `pts_edge` | 372 | -12.9% | -22% to -3% | 46% | - |  |
| `pts_over_control` | 379 | -0.4% | -10% to +9% | 58% | - |  |
| `pts_over_edge` | 322 | -20.0% | -32% to -8% | 37% | - |  |
| `pts_under_edge` | 365 | -5.7% | -16% to +4% | 52% | - |  |
| `puckline_dog_control` | 456 | -6.8% | -14% to +0% | 60% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 161 | -8.3% | -22% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 225 | -8.9% | -22% to +4% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 110 | -11.6% | -35% to +12% | 33% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 428 | -4.2% | -13% to +4% | 51% | - |  |
| `sog_over_control` | 431 | -3.9% | -13% to +5% | 48% | - |  |
| `sog_over_edge` | 328 | -9.1% | -20% to +2% | 46% | - |  |
| `sog_under_edge` | 388 | -4.5% | -14% to +5% | 51% | - |  |
| `totals_edge` | 285 | -7.0% | -18% to +4% | 48% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 200 | -6.1% | -20% to +7% | 48% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 245 | -24.8% | -39% to -10% | 31% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 457 | -14.3% | -25% to -4% | 37% | -2.75% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| NYR @ DET | Moneyline | DET moneyline | $10.00 | 1.87 | 53.2% | 51.8% |
| CGY @ PHI | Moneyline | PHI moneyline | $10.00 | 1.53 | 66.5% | 63.7% |
| NYI @ CAR | Moneyline | CAR moneyline | $10.00 | 1.26 | 76.8% | 78.3% |
| LAK @ SJS | Moneyline | LAK moneyline | $10.00 | 1.77 | 54.9% | 55.5% |

Total pretend stake $40.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
