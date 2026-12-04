# NHL model report: 2026-12-04 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-04 21:07 UTC · model `20261203-4caf15` · probability source `online_platt` · bankroll $963.23 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-04T21:03:53+00:00 · API credits left: 439*

*Player props: 3 game(s) priced*

## Summary

- 4 games · **1 recommended bet(s)** · total stake $2.35 (0.24% of bankroll)

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| SJS @ NYI (19:00 ET) | Y. Askarov / I. Sorokin (probable) | 58.9% | 59.8% | SJS 2.43 | +0.9% | - | - | no bet |
| CHI @ STL (20:00 ET) | S. Knight / J. Hofer (probable) | 68.0% | 71.8% | CHI 3.40 | +3.8% | - | - | no bet |
| BUF @ VAN (21:00 ET) | U. Luukkonen / L. Meriläinen (probable) | 43.8% | 36.5% | VAN 2.68 | +7.4% | +17.5% | $2.35 | **BET VAN** |
| SEA @ ANA (22:00 ET) | P. Grubauer / L. Brossoit (probable) | 63.1% | 64.6% | SEA 2.75 | +1.4% | - | - | no bet |

## Why

**SJS @ NYI (19:00 ET)**: No bet: edge +0.9% below the 4% minimum (starting goalie unconfirmed)
  - Context: NYI have the clearly better goal differential this season (gap 1.03 goals/game). NYI and SJS are on the second night of a back-to-back. Goaltending edge to NYI (goals saved above expected).

**CHI @ STL (20:00 ET)**: No bet: edge +3.8% below the 4% minimum (starting goalie unconfirmed); model win probability 32.0% below the 40% confidence floor
  - Context: STL have the clearly better goal differential this season (gap 0.87 goals/game). CHI is on the second night of a back-to-back. STL are creating the better share of expected goals recently. Goaltending edge to CHI (goals saved above expected).

**BUF @ VAN (21:00 ET)**: Bet $2.35 (0.24% of bankroll) on VAN at 2.68. The model gives VAN 43.8% vs the market's no-vig 36.5% (edge +7.4%); after shrinking toward the market the working probability is 37.9%, worth +1.6% per $1 at that price.
  - Context: BUF have the clearly better goal differential this season (gap 1.29 goals/game). BUF is on the second night of a back-to-back. BUF are creating the better share of expected goals recently. Goaltending edge to BUF (goals saved above expected).

**SEA @ ANA (22:00 ET)**: No bet: edge +1.4% below the 4% minimum (starting goalie unconfirmed); model win probability 36.9% below the 40% confidence floor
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

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| SEA @ ANA (22:00 ET) | Total | Under 6.5 | 55.3% | 46.2% | +9.1 pts | +16.1% | 2.10 |
| CHI @ STL (20:00 ET) | Puck line | CHI +1.5 | 58.0% | 49.4% | +8.6 pts | +14.3% | 1.97 |
| BUF @ VAN (21:00 ET) | Total | Under 6.5 | 54.5% | 47.4% | +7.1 pts | +12.9% | 2.07 |
| SJS @ NYI (19:00 ET) | Total | Under 6.5 | 55.2% | 48.2% | +7.0 pts | +10.4% | 2.00 |
| SEA @ ANA (22:00 ET) | Puck line | SEA +1.5 | 61.9% | 56.8% | +5.1 pts | +5.8% | 1.71 |
| CHI @ STL (20:00 ET) | Total | Over 6 | 51.7% | 50.4% | +1.3 pts | -0.2% | 1.93 |
| SJS @ NYI (19:00 ET) | Puck line | SJS +1.5 | 62.4% | 61.3% | +1.1 pts | -0.2% | 1.60 |
| BUF @ VAN (21:00 ET) | Puck line | BUF -1.5 | 42.7% | 42.4% | +0.3 pts | -3.9% | 2.25 |
| BUF @ VAN (21:00 ET) | Puck line | VAN +1.5 | 57.3% | 57.6% | -0.3 pts | -3.1% | 1.69 |
| SJS @ NYI (19:00 ET) | Puck line | NYI -1.5 | 37.6% | 38.7% | -1.1 pts | -6.0% | 2.50 |
| CHI @ STL (20:00 ET) | Total | Under 6 | 48.3% | 49.6% | -1.3 pts | -5.1% | 1.95 |
| SEA @ ANA (22:00 ET) | Puck line | ANA -1.5 | 38.1% | 43.2% | -5.1 pts | -14.2% | 2.25 |
| SJS @ NYI (19:00 ET) | Total | Over 6.5 | 44.8% | 51.8% | -7.0 pts | -16.2% | 1.87 |
| BUF @ VAN (21:00 ET) | Total | Over 6.5 | 45.5% | 52.6% | -7.1 pts | -15.9% | 1.85 |
| CHI @ STL (20:00 ET) | Puck line | STL -1.5 | 42.0% | 50.6% | -8.6 pts | -19.8% | 1.91 |
| SEA @ ANA (22:00 ET) | Total | Over 6.5 | 44.7% | 53.8% | -9.1 pts | -19.1% | 1.81 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| W. Kaiser | CHI @ STL (20:00 ET) | goal 0.5 | Over | 0.11 | 10.4% | 6.5% | +3.9 pts | +98.4% | 0 0 0 0 0 0 0 1 1 0 | 0.2 |
| C. Smith | CHI @ STL (20:00 ET) | goal 0.5 | Over | 0.19 | 17.1% | 10.7% | +6.4 pts | +70.7% | 0 0 1 0 0 1 0 0 0 0 | 0.1 |
| I. Cole | CHI @ STL (20:00 ET) | goal 0.5 | Over | 0.07 | 6.5% | 5.3% | +1.2 pts | +48.6% | 0 0 0 0 0 0 0 0 0 0 | 0.0 |
| A. Wennberg | SJS @ NYI (19:00 ET) | sog 1.5 | Over | 1.94 | 55.8% | 34.5% | +21.2 pts | +47.8% | 1 1 1 3 2 1 4 0 3 4 | 1.8 |
| A. Wennberg | SJS @ NYI (19:00 ET) | sog 1.5 | Over | 1.94 | 55.8% | 35.4% | +20.3 pts | +45.0% | 1 1 1 3 2 1 4 0 3 4 | 1.8 |
| M. McTavish | CHI @ STL (20:00 ET) | pts 0.5 | Under | 0.47 | 37.2% | 55.8% | +18.6 pts | +36.8% | 0 0 0 0 1 1 1 0 0 0 | 0.5 |
| A. Pelech | SJS @ NYI (19:00 ET) | goal 0.5 | Over | 0.09 | 8.5% | 7.5% | +0.9 pts | +35.8% | 0 0 0 0 0 0 0 0 1 0 | 0.1 |
| J. Greenway | CHI @ STL (20:00 ET) | goal 0.5 | Over | 0.11 | 10.3% | 8.8% | +1.6 pts | +34.5% | 0 0 0 0 0 0 0 0 0 0 | 0.0 |
| M. Barzal | SJS @ NYI (19:00 ET) | pts 0.5 | Under | 0.72 | 51.2% | 65.4% | +14.2 pts | +34.2% | 1 2 0 0 1 0 0 1 1 0 | 0.6 |
| L. Cagnoni | SJS @ NYI (19:00 ET) | pts 0.5 | Under | 0.20 | 18.5% | 40.7% | +22.2 pts | +33.7% | 0 0 0 0 0 0 0 0 0 0 | 0.2 |
| A. Wennberg | SJS @ NYI (19:00 ET) | goal 0.5 | Over | 0.29 | 25.3% | 20.4% | +4.8 pts | +32.6% | 0 0 0 0 1 0 0 0 1 1 | 0.2 |
| L. Glendening | CHI @ STL (20:00 ET) | goal 0.5 | Over | 0.11 | 10.1% | 8.8% | +1.2 pts | +30.8% | 0 0 0 0 0 0 0 0 0 0 | 0.0 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 436 | -4.7% | -14% to +4% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 391 | -0.6% | -10% to +9% | 51% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 181 | -1.4% | -15% to +13% | 58% | - |  |
| `ast_over_control` | 182 | +4.8% | -10% to +19% | 54% | - |  |
| `ast_over_edge` | 150 | -15.1% | -38% to +10% | 29% | - |  |
| `ast_under_edge` | 180 | -6.8% | -18% to +4% | 61% | - |  |
| `edge_1pct` | 61 | -28.3% | -54% to -0% | 33% | -1.58% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 454 | -1.9% | -10% to +6% | 58% | -2.09% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 453 | -4.9% | -12% to +2% | 62% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 436 | -4.7% | -14% to +5% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 454 | -14.3% | -24% to -4% | 40% | -2.67% | $10 on every game where the model sees any positive edge |
| `goal_control` | 183 | -4.6% | -23% to +16% | 34% | - |  |
| `goal_edge` | 116 | -11.8% | -52% to +35% | 14% | - |  |
| `home_ml_control` | 407 | -7.8% | -16% to +2% | 51% | -2.59% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 454 | +2.7% | -5% to +10% | 61% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 31 | -45.1% | -78% to -8% | 23% | -1.81% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 62 | -23.6% | -48% to +1% | 37% | -2.60% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 98 | -9.1% | -27% to +9% | 48% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 54 | -6.0% | -52% to +42% | 22% | - |  |
| `parlay_players3` | 32 | +40.2% | -100% to +294% | 6% | - |  |
| `parlay_top2` | 54 | -47.7% | -86% to -0% | 11% | - |  |
| `parlay_top3` | 54 | -77.9% | -100% to -35% | 4% | - |  |
| `pts_edge` | 318 | -15.6% | -26% to -5% | 45% | - |  |
| `pts_over_control` | 323 | -1.9% | -12% to +8% | 57% | - |  |
| `pts_over_edge` | 276 | -19.2% | -32% to -6% | 37% | - |  |
| `pts_under_edge` | 313 | -8.3% | -19% to +2% | 50% | - |  |
| `puckline_dog_control` | 406 | -3.8% | -11% to +3% | 62% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 136 | -2.9% | -17% to +10% | 62% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 196 | -4.9% | -19% to +10% | 50% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 101 | -11.9% | -36% to +13% | 33% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 373 | -5.2% | -15% to +5% | 50% | - |  |
| `sog_over_control` | 375 | -2.2% | -13% to +8% | 49% | - |  |
| `sog_over_edge` | 280 | -12.4% | -24% to -0% | 45% | - |  |
| `sog_under_edge` | 332 | -4.8% | -15% to +5% | 51% | - |  |
| `totals_edge` | 257 | -6.7% | -19% to +6% | 48% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 178 | -3.3% | -17% to +12% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 214 | -19.4% | -36% to -4% | 33% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 407 | -10.6% | -22% to +0% | 38% | -2.77% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| SJS @ NYI | Moneyline | NYI moneyline | $10.00 | 1.65 | 58.9% | 59.8% |
| CHI @ STL | Moneyline | STL moneyline | $10.00 | 1.37 | 68.0% | 71.8% |
| BUF @ VAN | Moneyline | BUF moneyline | $10.00 | 1.55 | 56.2% | 63.5% |
| SEA @ ANA | Moneyline | ANA moneyline | $10.00 | 1.51 | 63.1% | 64.6% |
| SJS @ NYI | Total | Under 6.5 | $10.00 | 2.00 | 55.2% | 48.2% |
| CHI @ STL | Total | Over 6 | $10.00 | 1.93 | 51.7% | 50.4% |
| BUF @ VAN | Total | Under 6.5 | $10.00 | 2.07 | 54.5% | 47.4% |
| SEA @ ANA | Total | Under 6.5 | $10.00 | 2.10 | 55.3% | 46.2% |
| SJS @ NYI | Puck line | SJS +1.5 | $10.00 | 1.60 | 62.4% | 61.3% |
| CHI @ STL | Puck line | CHI +1.5 | $10.00 | 1.97 | 58.0% | 49.4% |
| BUF @ VAN | Puck line | VAN +1.5 | $10.00 | 1.69 | 57.3% | 57.6% |
| SEA @ ANA | Puck line | SEA +1.5 | $10.00 | 1.71 | 61.9% | 56.8% |

Total pretend stake $120.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
