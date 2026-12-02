# NHL model report: 2026-12-02 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-02 21:36 UTC · model `20261201-cbc89b` · probability source `online_platt` · bankroll $965.18 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-02T21:33:53+00:00 · API credits left: 474*

*Player props: 3 game(s) priced*

## Summary

- 3 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| TBL @ MTL (19:30 ET) | A. Vasilevskiy / J. Fowler (probable) | 47.7% | 56.5% | TBL 2.23 | +8.8% | - | - | no bet |
| PIT @ STL (20:00 ET) | A. Silovs / J. Hofer (probable) | 52.8% | 55.7% | PIT 2.20 | +2.8% | - | - | no bet |
| WPG @ UTA (21:30 ET) | S. Skinner / K. Vejmelka (probable) | 59.1% | 54.5% | UTA 1.80 | +4.6% | - | - | no bet |

## Why

**TBL @ MTL (19:30 ET)**: No bet: expected value after shrinkage toward the market is only +0.1% (< 1%)
  - Context: TBL have the clearly better goal differential this season (gap 0.48 goals/game). TBL are creating the better share of expected goals recently. Division/rival game.

**PIT @ STL (20:00 ET)**: No bet: edge +2.8% below the 4% minimum (starting goalie unconfirmed)
  - Context: STL have the clearly better goal differential this season (gap 0.33 goals/game). PIT are creating the better share of expected goals recently. Goaltending edge to STL (goals saved above expected).

**WPG @ UTA (21:30 ET)**: No bet: expected value after shrinkage toward the market is only +0.6% (< 1%)
  - Context: UTA are creating the better share of expected goals recently. Goaltending edge to WPG (goals saved above expected). Division/rival game.

## Track record (all logged recommendations that have resolved)

- Resolved games: **439** (bet on 15, passed on 97%); model log loss 0.6672, Brier 0.2374 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (439 games with odds): model log loss 0.6672 vs market 0.6546 (market better)
- Bets: 15 · staked $39.70 · profit $-34.82 · **ROI -87.7%** · win rate 6.7% · avg price 2.44
- Bankroll $965.18 · max drawdown 3.5% · current drawdown 3.5%
- **CLV**: mean -2.11% per $1 (95% CI -3.28% to -0.80%), beat the close on 13% of 15 bets
- ⚠️ 15 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.7% | 41.8% | 55 |
| 46.7% | 38.2% | 55 |
| 50.0% | 40.0% | 55 |
| 52.7% | 54.5% | 55 |
| 55.2% | 42.6% | 54 |
| 58.0% | 52.7% | 55 |
| 61.6% | 70.9% | 55 |
| 68.2% | 74.6% | 55 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| TBL @ MTL (19:30 ET) | Puck line | TBL +1.5 | 78.1% | 66.4% | +11.7 pts | +17.2% | 1.50 |
| TBL @ MTL (19:30 ET) | Total | Over 6 | 52.4% | 47.7% | +4.7 pts | +6.9% | 2.06 |
| PIT @ STL (20:00 ET) | Total | Under 6.5 | 55.0% | 50.7% | +4.3 pts | +5.0% | 1.91 |
| PIT @ STL (20:00 ET) | Puck line | PIT +1.5 | 70.1% | 66.1% | +4.0 pts | +5.2% | 1.50 |
| WPG @ UTA (21:30 ET) | Puck line | UTA -1.5 | 34.3% | 32.8% | +1.5 pts | +0.0% | 2.92 |
| WPG @ UTA (21:30 ET) | Total | Under 6 | 47.9% | 46.9% | +1.1 pts | +0.1% | 2.09 |
| WPG @ UTA (21:30 ET) | Total | Over 6 | 52.1% | 53.1% | -1.1 pts | -3.2% | 1.85 |
| WPG @ UTA (21:30 ET) | Puck line | WPG +1.5 | 65.7% | 67.2% | -1.5 pts | -4.7% | 1.45 |
| PIT @ STL (20:00 ET) | Puck line | STL -1.5 | 29.9% | 33.9% | -4.0 pts | -15.2% | 2.84 |
| PIT @ STL (20:00 ET) | Total | Over 6.5 | 45.0% | 49.3% | -4.3 pts | -12.2% | 1.95 |
| TBL @ MTL (19:30 ET) | Total | Under 6 | 47.6% | 52.3% | -4.7 pts | -7.9% | 1.91 |
| TBL @ MTL (19:30 ET) | Puck line | MTL -1.5 | 21.9% | 33.6% | -11.7 pts | -37.6% | 2.85 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| S. Girard | PIT @ STL (20:00 ET) | goal 0.5 | Over | 0.10 | 9.8% | 6.8% | +3.0 pts | +67.4% | 0 1 0 0 1 0 0 0 0 1 | 0.2 |
| J. Evans | TBL @ MTL (19:30 ET) | goal 0.5 | Over | 0.22 | 19.4% | 14.1% | +5.2 pts | +54.9% | 1 0 0 1 0 0 0 0 0 0 | 0.1 |
| B. Carlo | PIT @ STL (20:00 ET) | goal 0.5 | Over | 0.07 | 6.6% | 6.2% | +0.4 pts | +51.4% | 0 0 0 0 0 0 0 0 1 0 | 0.0 |
| P. Danault | TBL @ MTL (19:30 ET) | goal 0.5 | Over | 0.21 | 18.9% | 12.6% | +6.2 pts | +50.9% | 1 0 1 0 0 0 0 0 0 0 | 0.1 |
| Z. Jones | WPG @ UTA (21:30 ET) | pts 0.5 | Under | 0.21 | 19.3% | 45.7% | +26.4 pts | +40.4% | 0 2 0 0 0 0 0 0 1 0 | 0.3 |
| D. Guenther | WPG @ UTA (21:30 ET) | sog 2.5 | Under | 2.30 | 39.7% | 57.9% | +18.2 pts | +35.8% | 0 4 2 1 0 3 3 2 1 3 | 2.5 |
| A. Kaskimaki | PIT @ STL (20:00 ET) | pts 0.5 | Over | 0.45 | 36.4% | 24.8% | +11.5 pts | +30.9% | 0 0 0 0 0 1 0 0 2 1 | 0.4 |
| A. Kaskimaki | PIT @ STL (20:00 ET) | ast 0.5 | Over | 0.27 | 23.7% | 15.2% | +8.5 pts | +30.5% | 0 0 0 0 0 1 0 0 1 1 | 0.2 |
| A. Kaskimaki | PIT @ STL (20:00 ET) | goal 0.5 | Over | 0.19 | 17.4% | 13.6% | +3.8 pts | +25.8% | 0 0 0 0 0 0 0 0 1 0 | 0.1 |
| A. Carrier | TBL @ MTL (19:30 ET) | goal 0.5 | Over | 0.06 | 6.0% | 6.4% | -0.4 pts | +25.6% | 0 0 0 0 0 0 0 0 0 0 | 0.0 |
| J. Anderson | TBL @ MTL (19:30 ET) | goal 0.5 | Over | 0.23 | 20.5% | 15.9% | +4.6 pts | +23.0% | 0 0 0 0 2 1 0 0 1 0 | 0.4 |
| B. Kindel | PIT @ STL (20:00 ET) | ast 0.5 | Over | 0.43 | 35.1% | 25.6% | +9.4 pts | +22.7% | 0 0 1 0 1 0 1 1 1 0 | 0.4 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 422 | -4.3% | -13% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 377 | -1.0% | -11% to +9% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 166 | -6.3% | -19% to +7% | 57% | - |  |
| `ast_over_control` | 167 | +3.9% | -12% to +19% | 54% | - |  |
| `ast_over_edge` | 138 | -18.0% | -40% to +7% | 28% | - |  |
| `ast_under_edge` | 165 | -7.9% | -20% to +4% | 61% | - |  |
| `edge_1pct` | 58 | -27.7% | -53% to -0% | 33% | -1.43% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 439 | -2.5% | -10% to +6% | 58% | -2.08% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 438 | -4.1% | -12% to +3% | 63% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 422 | -5.1% | -14% to +4% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 439 | -16.0% | -26% to -6% | 39% | -2.66% | $10 on every game where the model sees any positive edge |
| `goal_control` | 168 | +0.3% | -21% to +22% | 36% | - |  |
| `goal_edge` | 105 | -7.2% | -52% to +41% | 14% | - |  |
| `home_ml_control` | 392 | -7.2% | -17% to +3% | 51% | -2.59% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 439 | +2.8% | -5% to +11% | 62% | -2.12% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 30 | -43.3% | -77% to -4% | 23% | -1.73% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 57 | -24.0% | -50% to +3% | 37% | -2.49% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 91 | -8.4% | -28% to +10% | 48% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 52 | -2.4% | -50% to +48% | 23% | - |  |
| `parlay_players3` | 30 | +49.6% | -100% to +320% | 7% | - |  |
| `parlay_top2` | 52 | -53.5% | -88% to -10% | 10% | - |  |
| `parlay_top3` | 52 | -94.0% | -100% to -82% | 2% | - |  |
| `pts_edge` | 302 | -18.3% | -29% to -7% | 43% | - |  |
| `pts_over_control` | 307 | -0.2% | -10% to +10% | 58% | - |  |
| `pts_over_edge` | 260 | -21.2% | -36% to -8% | 36% | - |  |
| `pts_under_edge` | 297 | -10.0% | -20% to +1% | 49% | - |  |
| `puckline_dog_control` | 391 | -3.3% | -11% to +5% | 63% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 130 | -1.9% | -15% to +12% | 62% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 188 | -6.2% | -21% to +8% | 49% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 98 | -15.0% | -41% to +10% | 32% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 357 | -5.4% | -15% to +4% | 50% | - |  |
| `sog_over_control` | 360 | +0.9% | -10% to +11% | 50% | - |  |
| `sog_over_edge` | 264 | -13.3% | -25% to -2% | 44% | - |  |
| `sog_under_edge` | 316 | -5.4% | -16% to +4% | 51% | - |  |
| `totals_edge` | 249 | -6.0% | -17% to +6% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 175 | -3.8% | -19% to +11% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 205 | -22.3% | -38% to -7% | 32% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 392 | -11.1% | -23% to +0% | 38% | -2.79% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| TBL @ MTL | Moneyline | TBL moneyline | $10.00 | 2.23 | 52.3% | 43.5% |
| PIT @ STL | Moneyline | STL moneyline | $10.00 | 1.75 | 52.8% | 55.7% |
| WPG @ UTA | Moneyline | UTA moneyline | $10.00 | 1.80 | 59.1% | 54.5% |
| TBL @ MTL | Total | Over 6 | $10.00 | 2.06 | 52.4% | 47.7% |
| PIT @ STL | Total | Under 6.5 | $10.00 | 1.91 | 55.0% | 50.7% |
| WPG @ UTA | Total | Over 6 | $10.00 | 1.85 | 52.1% | 53.1% |
| TBL @ MTL | Puck line | TBL +1.5 | $10.00 | 1.50 | 78.1% | 66.4% |
| PIT @ STL | Puck line | PIT +1.5 | $10.00 | 1.50 | 70.1% | 66.1% |
| WPG @ UTA | Puck line | WPG +1.5 | $10.00 | 1.45 | 65.7% | 67.2% |

Total pretend stake $90.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
