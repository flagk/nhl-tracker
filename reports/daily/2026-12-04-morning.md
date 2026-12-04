# NHL model report: 2026-12-04 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-04 13:05 UTC · model `20261203-4caf15` · probability source `online_platt` · bankroll $963.23 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-04T13:04:34+00:00 · API credits left: 442*

## Summary

- 4 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| SJS @ NYI (19:00 ET) | Y. Askarov / I. Sorokin (probable) | 58.9% | 61.9% | SJS 2.54 | +3.1% | - | - | no bet |
| CHI @ STL (20:00 ET) | S. Knight / J. Hofer (probable) | 68.0% | 71.9% | CHI 3.40 | +3.9% | - | - | no bet |
| BUF @ VAN (21:00 ET) | U. Luukkonen / L. Meriläinen (probable) | 43.8% | 34.4% | VAN 2.80 | +9.4% | - | - | no bet |
| SEA @ ANA (22:00 ET) | P. Grubauer / L. Brossoit (probable) | 63.1% | 63.9% | SEA 2.73 | +0.7% | - | - | no bet |

## Why

**SJS @ NYI (19:00 ET)**: No bet: edge +3.1% below the 4% minimum (starting goalie unconfirmed)
  - Context: NYI have the clearly better goal differential this season (gap 1.03 goals/game). NYI and SJS are on the second night of a back-to-back. Goaltending edge to NYI (goals saved above expected).

**CHI @ STL (20:00 ET)**: No bet: edge +3.9% below the 4% minimum (starting goalie unconfirmed); model win probability 32.0% below the 40% confidence floor
  - Context: STL have the clearly better goal differential this season (gap 0.87 goals/game). CHI is on the second night of a back-to-back. STL are creating the better share of expected goals recently. Goaltending edge to CHI (goals saved above expected).

**BUF @ VAN (21:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.1% (< 1%)
  - Context: BUF have the clearly better goal differential this season (gap 1.29 goals/game). BUF is on the second night of a back-to-back. BUF are creating the better share of expected goals recently. Goaltending edge to BUF (goals saved above expected).

**SEA @ ANA (22:00 ET)**: No bet: edge +0.7% below the 4% minimum (starting goalie unconfirmed); model win probability 36.9% below the 40% confidence floor
  - Context: SEA is on the second night of a back-to-back. ANA are creating the better share of expected goals recently. Division/rival game.

## Track record (all logged recommendations that have resolved)

- Resolved games: **454** (bet on 16, passed on 96%); model log loss 0.6675, Brier 0.2375 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (454 games with odds): model log loss 0.6675 vs market 0.6561 (market better)
- Bets: 16 · staked $41.65 · profit $-36.77 · **ROI -88.3%** · win rate 6.2% · avg price 2.45
- Bankroll $963.23 · max drawdown 3.7% · current drawdown 3.7%
- **CLV**: mean -2.23% per $1 (95% CI -3.34% to -0.93%), beat the close on 12% of 16 bets
- ⚠️ 16 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.7% | 42.1% | 57 |
| 46.6% | 36.8% | 57 |
| 49.9% | 37.5% | 56 |
| 52.6% | 54.4% | 57 |
| 55.2% | 42.1% | 57 |
| 58.0% | 55.4% | 56 |
| 61.5% | 71.9% | 57 |
| 68.2% | 71.9% | 57 |

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 436 | -4.7% | -14% to +4% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 391 | -0.6% | -10% to +10% | 51% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 181 | -1.4% | -15% to +13% | 58% | - |  |
| `ast_over_control` | 182 | +4.8% | -10% to +20% | 54% | - |  |
| `ast_over_edge` | 150 | -15.1% | -37% to +9% | 29% | - |  |
| `ast_under_edge` | 180 | -6.8% | -18% to +4% | 61% | - |  |
| `edge_1pct` | 61 | -28.3% | -54% to -1% | 33% | -1.58% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 454 | -1.9% | -10% to +6% | 58% | -2.09% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 453 | -4.9% | -12% to +2% | 62% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 436 | -4.7% | -14% to +4% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 454 | -14.3% | -24% to -5% | 40% | -2.67% | $10 on every game where the model sees any positive edge |
| `goal_control` | 183 | -4.6% | -23% to +15% | 34% | - |  |
| `goal_edge` | 116 | -11.8% | -51% to +36% | 14% | - |  |
| `home_ml_control` | 407 | -7.8% | -17% to +1% | 51% | -2.59% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 454 | +2.7% | -5% to +10% | 61% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 31 | -45.1% | -78% to -8% | 23% | -1.81% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 62 | -23.6% | -49% to +1% | 37% | -2.60% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 98 | -9.1% | -27% to +9% | 48% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 54 | -6.0% | -52% to +42% | 22% | - |  |
| `parlay_players3` | 32 | +40.2% | -100% to +294% | 6% | - |  |
| `parlay_top2` | 54 | -47.7% | -86% to -0% | 11% | - |  |
| `parlay_top3` | 54 | -77.9% | -100% to -35% | 4% | - |  |
| `pts_edge` | 318 | -15.6% | -26% to -5% | 45% | - |  |
| `pts_over_control` | 323 | -1.9% | -11% to +8% | 57% | - |  |
| `pts_over_edge` | 276 | -19.2% | -32% to -6% | 37% | - |  |
| `pts_under_edge` | 313 | -8.3% | -19% to +2% | 50% | - |  |
| `puckline_dog_control` | 406 | -3.8% | -11% to +4% | 62% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 136 | -2.9% | -16% to +10% | 62% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 196 | -4.9% | -19% to +9% | 50% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 101 | -11.9% | -35% to +13% | 33% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 373 | -5.2% | -15% to +4% | 50% | - |  |
| `sog_over_control` | 375 | -2.2% | -13% to +8% | 49% | - |  |
| `sog_over_edge` | 280 | -12.4% | -24% to -1% | 45% | - |  |
| `sog_under_edge` | 332 | -4.8% | -15% to +5% | 51% | - |  |
| `totals_edge` | 257 | -6.7% | -19% to +6% | 48% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 178 | -3.3% | -17% to +11% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 214 | -19.4% | -34% to -4% | 33% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 407 | -10.6% | -21% to +1% | 38% | -2.77% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| SJS @ NYI | Moneyline | NYI moneyline | $10.00 | 1.57 | 58.9% | 61.9% |
| CHI @ STL | Moneyline | STL moneyline | $10.00 | 1.36 | 68.0% | 71.9% |
| BUF @ VAN | Moneyline | BUF moneyline | $10.00 | 1.49 | 56.2% | 65.6% |
| SEA @ ANA | Moneyline | ANA moneyline | $10.00 | 1.54 | 63.1% | 63.9% |

Total pretend stake $40.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
