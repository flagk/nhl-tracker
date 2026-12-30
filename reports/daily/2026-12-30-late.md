# NHL model report: 2026-12-30 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-30 18:04 UTC · model `20261229-990b97` · probability source `online_platt` · bankroll $959.74 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-30T18:02:28+00:00 · API credits left: 101*

*Player props: 1 game(s) priced*

## Summary

- 5 games · **1 recommended bet(s)** · total stake $3.87 (0.40% of bankroll)

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| WSH @ NYI (16:00 ET) | L. Thompson / I. Sorokin (probable) | 44.7% | 43.2% | NYI 2.27 | +1.5% | - | - | no bet |
| BUF @ FLA (19:00 ET) | U. Luukkonen / J. Markstrom (probable) | 55.9% | 60.7% | BUF 2.46 | +4.9% | - | - | no bet |
| EDM @ BOS (19:30 ET) | D. Levi / J. Swayman (probable) | 50.4% | 44.4% | BOS 2.22 | +5.9% | +11.8% | $3.87 | **BET BOS** |
| SEA @ VAN (21:30 ET) | P. Grubauer / L. Meriläinen (probable) | 53.2% | 49.0% | VAN 1.97 | +4.2% | - | - | no bet |
| TOR @ LAK (22:00 ET) | A. Stolarz / D. Kuemper (probable) | 64.2% | 59.1% | LAK 1.66 | +5.1% | - | - | no bet |

## Why

**WSH @ NYI (16:00 ET)**: No bet: edge +1.5% below the 4% minimum (starting goalie unconfirmed)
  - Context: WSH have the clearly better goal differential this season (gap 0.27 goals/game). WSH are creating the better share of expected goals recently. Goaltending edge to NYI (goals saved above expected). Division/rival game.

**BUF @ FLA (19:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.2% (< 1%)
  - Context: Goaltending edge to FLA (goals saved above expected). Division/rival game.

**EDM @ BOS (19:30 ET)**: Bet $3.87 (0.40% of bankroll) on BOS at 2.22. The model gives BOS 50.4% vs the market's no-vig 44.4% (edge +5.9%); after shrinking toward the market the working probability is 45.9%, worth +2.0% per $1 at that price.
  - Context: EDM have the clearly better goal differential this season (gap 0.43 goals/game).

**SEA @ VAN (21:30 ET)**: No bet: expected value after shrinkage toward the market is only -0.8% (< 1%)
  - Context: SEA have the clearly better goal differential this season (gap 1.09 goals/game). SEA is on the second night of a back-to-back. Goaltending edge to SEA (goals saved above expected). Division/rival game.

**TOR @ LAK (22:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.5% (< 1%)
  - Context: LAK have the clearly better goal differential this season (gap 0.40 goals/game). TOR is on the second night of a back-to-back. Goaltending edge to LAK (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **630** (bet on 24, passed on 96%); model log loss 0.6654, Brier 0.2366 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (630 games with odds): model log loss 0.6654 vs market 0.6560 (market better)
- Bets: 24 · staked $67.74 · profit $-40.26 · **ROI -59.4%** · win rate 16.7% · avg price 2.42
- Bankroll $959.74 · max drawdown 5.0% · current drawdown 4.0%
- **CLV**: mean -1.32% per $1 (95% CI -2.46% to -0.04%), beat the close on 25% of 24 bets
- ⚠️ 24 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 36.7% | 79 |
| 46.1% | 44.3% | 79 |
| 49.8% | 43.6% | 78 |
| 52.6% | 51.9% | 79 |
| 55.4% | 49.4% | 79 |
| 58.3% | 55.1% | 78 |
| 61.6% | 67.1% | 79 |
| 68.1% | 75.9% | 79 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| SEA @ VAN (21:30 ET) | Total | Under 6.5 | 54.9% | 48.4% | +6.5 pts | +12.0% | 2.04 |
| WSH @ NYI (16:00 ET) | Puck line | WSH -1.5 | 39.3% | 33.7% | +5.6 pts | +11.7% | 2.84 |
| BUF @ FLA (19:00 ET) | Total | Under 6.5 | 55.3% | 50.0% | +5.2 pts | +7.3% | 1.94 |
| BUF @ FLA (19:00 ET) | Puck line | BUF +1.5 | 65.5% | 61.1% | +4.4 pts | +6.1% | 1.62 |
| SEA @ VAN (21:30 ET) | Puck line | SEA -1.5 | 34.0% | 30.2% | +3.8 pts | +8.7% | 3.20 |
| WSH @ NYI (16:00 ET) | Total | Over 6 | 52.5% | 48.9% | +3.6 pts | +3.0% | 1.97 |
| EDM @ BOS (19:30 ET) | Total | Under 6.5 | 55.3% | 52.4% | +3.0 pts | +2.4% | 1.85 |
| TOR @ LAK (22:00 ET) | Total | Under 6.5 | 55.5% | 53.6% | +1.9 pts | +0.5% | 1.81 |
| EDM @ BOS (19:30 ET) | Puck line | EDM -1.5 | 33.7% | 32.9% | +0.7 pts | -1.7% | 2.92 |
| TOR @ LAK (22:00 ET) | Puck line | LAK -1.5 | 37.7% | 37.6% | +0.1 pts | -3.4% | 2.56 |
| TOR @ LAK (22:00 ET) | Puck line | TOR +1.5 | 62.3% | 62.4% | -0.1 pts | -2.9% | 1.56 |
| EDM @ BOS (19:30 ET) | Puck line | BOS +1.5 | 66.3% | 67.1% | -0.7 pts | -2.5% | 1.47 |
| TOR @ LAK (22:00 ET) | Total | Over 6.5 | 44.5% | 46.4% | -1.9 pts | -6.6% | 2.10 |
| EDM @ BOS (19:30 ET) | Total | Over 6.5 | 44.7% | 47.6% | -3.0 pts | -9.8% | 2.02 |
| WSH @ NYI (16:00 ET) | Total | Under 6 | 47.5% | 51.1% | -3.6 pts | -8.1% | 1.91 |
| SEA @ VAN (21:30 ET) | Puck line | VAN +1.5 | 66.0% | 69.8% | -3.8 pts | -6.9% | 1.41 |
| BUF @ FLA (19:00 ET) | Puck line | FLA -1.5 | 34.5% | 38.9% | -4.4 pts | -14.1% | 2.49 |
| BUF @ FLA (19:00 ET) | Total | Over 6.5 | 44.7% | 50.0% | -5.2 pts | -12.8% | 1.95 |
| WSH @ NYI (16:00 ET) | Puck line | NYI +1.5 | 60.7% | 66.3% | -5.6 pts | -10.8% | 1.47 |
| SEA @ VAN (21:30 ET) | Total | Over 6.5 | 45.1% | 51.6% | -6.5 pts | -15.7% | 1.87 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| I. Protas | WSH @ NYI (16:00 ET) | sog 1.5 | Over | 1.75 | 50.6% | 40.9% | +9.7 pts | +18.4% | 2 2 2 3 0 1 1 1 5 4 | 1.2 |
| R. Leonard | WSH @ NYI (16:00 ET) | sog 2.5 | Under | 2.37 | 41.4% | 52.6% | +11.2 pts | +17.1% | 2 2 1 5 1 2 4 5 2 2 | 2.8 |
| M. Maccelli | WSH @ NYI (16:00 ET) | pts 0.5 | Under | 0.38 | 31.5% | 41.7% | +10.3 pts | +13.1% | 0 0 0 0 1 0 0 0 1 0 | 0.5 |
| C. Hutson | WSH @ NYI (16:00 ET) | pts 0.5 | Under | 0.59 | 44.6% | 53.2% | +8.5 pts | +11.8% | 4 2 2 1 1 0 1 0 1 0 | 0.9 |
| A. Ovechkin | WSH @ NYI (16:00 ET) | sog 1.5 | Under | 1.64 | 47.4% | 55.2% | +7.7 pts | +10.4% | 1 2 2 1 3 2 4 3 1 3 | 1.7 |
| O. Palat | WSH @ NYI (16:00 ET) | pts 0.5 | Under | 0.34 | 28.5% | 35.2% | +6.7 pts | +9.4% | 0 0 1 0 2 0 1 1 0 0 | 0.3 |
| S. Holmstrom | WSH @ NYI (16:00 ET) | sog 1.5 | Over | 2.19 | 61.9% | 57.0% | +4.9 pts | +7.8% | 1 4 1 2 3 2 2 4 3 3 | 1.9 |
| A. Protas | WSH @ NYI (16:00 ET) | sog 1.5 | Over | 2.34 | 65.2% | 59.5% | +5.7 pts | +7.6% | 1 0 0 4 2 3 3 4 4 4 | 2.0 |
| A. Ovechkin | WSH @ NYI (16:00 ET) | pts 0.5 | Under | 0.35 | 29.8% | 36.0% | +6.2 pts | +7.4% | 2 0 1 0 1 0 0 0 1 1 | 0.4 |
| J. Chychrun | WSH @ NYI (16:00 ET) | pts 0.5 | Under | 0.52 | 40.6% | 46.6% | +6.0 pts | +6.9% | 1 0 1 0 0 2 1 0 0 1 | 0.7 |
| B. Schenn | WSH @ NYI (16:00 ET) | pts 0.5 | Under | 0.45 | 36.5% | 43.2% | +6.7 pts | +6.0% | 0 0 0 1 0 0 0 1 0 0 | 0.5 |
| O. Palat | WSH @ NYI (16:00 ET) | sog 1.5 | Under | 1.14 | 31.2% | 38.8% | +7.6 pts | +5.9% | 1 2 1 1 2 0 2 0 3 0 | 1.1 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 533 | -2.7% | -11% to +6% | 51% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 488 | -3.3% | -12% to +5% | 49% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +10% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -7% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -43% to -4% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -12% to +6% | 64% | - |  |
| `edge_1pct` | 84 | -23.4% | -45% to -0% | 35% | -1.58% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 555 | -1.6% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 554 | -6.6% | -13% to -0% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 533 | -2.7% | -11% to +5% | 51% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 555 | -16.2% | -25% to -7% | 39% | -2.67% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -15% to +18% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -47% to +28% | 14% | - |  |
| `home_ml_control` | 508 | -7.1% | -15% to +2% | 52% | -2.48% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 555 | +3.2% | -3% to +10% | 62% | -2.12% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 39 | -39.2% | -71% to -5% | 26% | -1.34% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 84 | -26.5% | -48% to -5% | 35% | -2.27% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 128 | -2.1% | -18% to +14% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 77 | -13.5% | -52% to +25% | 21% | - |  |
| `parlay_players3` | 42 | +15.5% | -100% to +200% | 7% | - |  |
| `parlay_top2` | 68 | -58.5% | -88% to -24% | 9% | - |  |
| `parlay_top3` | 68 | -82.5% | -100% to -52% | 3% | - |  |
| `pts_edge` | 425 | -12.8% | -22% to -4% | 46% | - |  |
| `pts_over_control` | 434 | +0.8% | -7% to +9% | 59% | - |  |
| `pts_over_edge` | 368 | -21.0% | -32% to -10% | 37% | - |  |
| `pts_under_edge` | 418 | -5.0% | -14% to +4% | 52% | - |  |
| `puckline_dog_control` | 507 | -6.0% | -13% to +1% | 61% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 182 | -8.1% | -20% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 252 | -10.3% | -22% to +2% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 122 | -16.0% | -38% to +7% | 31% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 482 | -0.5% | -9% to +8% | 52% | - |  |
| `sog_over_control` | 486 | -3.6% | -13% to +5% | 48% | - |  |
| `sog_over_edge` | 374 | -6.1% | -16% to +5% | 47% | - |  |
| `sog_under_edge` | 443 | -0.7% | -9% to +8% | 53% | - |  |
| `totals_edge` | 313 | -4.8% | -16% to +6% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 219 | -4.5% | -18% to +8% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 267 | -22.4% | -36% to -8% | 31% | -2.79% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 508 | -12.4% | -22% to -2% | 37% | -2.76% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| WSH @ NYI | Moneyline | WSH moneyline | $10.00 | 1.72 | 55.3% | 56.8% |
| BUF @ FLA | Moneyline | FLA moneyline | $10.00 | 1.61 | 55.9% | 60.7% |
| EDM @ BOS | Moneyline | BOS moneyline | $10.00 | 2.22 | 50.4% | 44.4% |
| SEA @ VAN | Moneyline | VAN moneyline | $10.00 | 1.97 | 53.2% | 49.0% |
| TOR @ LAK | Moneyline | LAK moneyline | $10.00 | 1.66 | 64.2% | 59.1% |
| WSH @ NYI | Total | Over 6 | $10.00 | 1.97 | 52.5% | 48.9% |
| BUF @ FLA | Total | Under 6.5 | $10.00 | 1.94 | 55.3% | 50.0% |
| EDM @ BOS | Total | Under 6.5 | $10.00 | 1.85 | 55.3% | 52.4% |
| SEA @ VAN | Total | Under 6.5 | $10.00 | 2.04 | 54.9% | 48.4% |
| TOR @ LAK | Total | Under 6.5 | $10.00 | 1.81 | 55.5% | 53.6% |
| WSH @ NYI | Puck line | NYI +1.5 | $10.00 | 1.47 | 60.7% | 66.3% |
| BUF @ FLA | Puck line | BUF +1.5 | $10.00 | 1.62 | 65.5% | 61.1% |
| EDM @ BOS | Puck line | BOS +1.5 | $10.00 | 1.47 | 66.3% | 67.1% |
| SEA @ VAN | Puck line | VAN +1.5 | $10.00 | 1.41 | 66.0% | 69.8% |
| TOR @ LAK | Puck line | TOR +1.5 | $10.00 | 1.56 | 62.3% | 62.4% |

Total pretend stake $150.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
