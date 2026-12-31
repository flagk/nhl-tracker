# NHL model report: 2026-12-31 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-31 13:06 UTC · model `20261230-a40b8a` · probability source `online_platt` · bankroll $955.87 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: ALERT.** recent log loss worse than elo baseline by 0.0149 (>2 SE); feature drift: h_early_w. Recommendations are suspended.

*Odds snapshot: 2026-12-31T13:04:50+00:00 · API credits left: 93*

## Summary

- 8 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| PIT @ OTT (14:00 ET) | S. Murashov / L. Ullmark (probable) | 60.8% | 65.0% | PIT 2.76 | +4.3% | - | - | no bet |
| CAR @ DET (14:00 ET) | P. Kochetkov / D. Tarasov (probable) | 36.3% | 28.0% | DET 3.40 | +8.3% | - | - | no bet |
| MTL @ TBL (14:00 ET) | J. Fowler / A. Vasilevskiy (probable) | 53.3% | 49.2% | TBL 1.98 | +4.2% | - | - | no bet |
| WSH @ CBJ (14:00 ET) | L. Thompson / J. Greaves (probable) | 48.7% | 48.9% | WSH 1.91 | +0.2% | - | - | no bet |
| STL @ VGK (15:00 ET) | J. Hofer / A. Hill (probable) | 59.4% | 58.6% | VGK 1.67 | +0.8% | - | - | no bet |
| COL @ UTA (18:00 ET) | S. Wedgewood / K. Vejmelka (probable) | 44.8% | 45.6% | COL 1.78 | +0.8% | - | - | no bet |
| WPG @ CGY (20:00 ET) | S. Skinner / D. Wolf (probable) | 48.9% | 45.0% | CGY 2.16 | +3.9% | - | - | no bet |
| NYR @ DAL (21:00 ET) | J. Korpisalo / J. Oettinger (probable) | 62.0% | 58.6% | DAL 1.68 | +3.4% | - | - | no bet |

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
- **CLV**: mean -1.39% per $1 (95% CI -2.50% to -0.08%), beat the close on 24% of 25 bets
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

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 537 | -3.4% | -12% to +4% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 492 | -2.6% | -11% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +11% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -7% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -43% to -4% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -12% to +6% | 64% | - |  |
| `edge_1pct` | 86 | -23.3% | -45% to -1% | 35% | -1.60% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 560 | -1.2% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 559 | -6.6% | -13% to -1% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 537 | -2.0% | -11% to +6% | 51% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 560 | -16.3% | -25% to -7% | 39% | -2.70% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -14% to +18% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -48% to +27% | 14% | - |  |
| `home_ml_control` | 513 | -7.0% | -15% to +1% | 52% | -2.48% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 560 | +3.4% | -3% to +10% | 62% | -2.11% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 40 | -40.7% | -70% to -4% | 25% | -1.38% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 88 | -25.7% | -47% to -5% | 35% | -2.40% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 128 | -2.1% | -19% to +14% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 78 | -8.4% | -47% to +35% | 22% | - |  |
| `parlay_players3` | 42 | +15.5% | -100% to +209% | 7% | - |  |
| `parlay_top2` | 69 | -59.1% | -88% to -25% | 9% | - |  |
| `parlay_top3` | 69 | -82.7% | -100% to -53% | 3% | - |  |
| `pts_edge` | 433 | -11.9% | -21% to -3% | 47% | - |  |
| `pts_over_control` | 442 | +0.5% | -8% to +9% | 59% | - |  |
| `pts_over_edge` | 369 | -20.6% | -32% to -9% | 37% | - |  |
| `pts_under_edge` | 426 | -4.3% | -13% to +4% | 52% | - |  |
| `puckline_dog_control` | 512 | -6.0% | -13% to +1% | 61% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 183 | -7.7% | -19% to +4% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 255 | -9.7% | -22% to +3% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 124 | -15.0% | -37% to +8% | 31% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 490 | -1.0% | -9% to +8% | 52% | - |  |
| `sog_over_control` | 494 | -2.8% | -12% to +6% | 49% | - |  |
| `sog_over_edge` | 379 | -5.7% | -16% to +4% | 47% | - |  |
| `sog_under_edge` | 451 | -1.4% | -10% to +8% | 53% | - |  |
| `totals_edge` | 315 | -4.1% | -14% to +6% | 50% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 222 | -3.1% | -16% to +9% | 50% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 270 | -22.6% | -36% to -8% | 31% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 513 | -12.9% | -23% to -3% | 37% | -2.78% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
