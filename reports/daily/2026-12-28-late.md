# NHL model report: 2026-12-28 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-28 16:04 UTC · model `20261227-b8c65c` · probability source `online_platt` · bankroll $962.57 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-28T16:01:40+00:00 · API credits left: 125*

*Player props: 1 game(s) priced*

## Summary

- 7 games · **1 recommended bet(s)** · total stake $2.83 (0.29% of bankroll)

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| VGK @ MIN (14:00 ET) | A. Hill / J. Wallstedt (probable) | 59.5% | 57.4% | MIN 1.69 | +2.1% | - | - | no bet |
| DET @ BUF (19:00 ET) | D. Tarasov / U. Luukkonen (probable) | 54.3% | 55.7% | DET 2.20 | +1.4% | - | - | no bet |
| NSH @ FLA (19:00 ET) | J. Saros / J. Markstrom (probable) | 54.6% | 61.3% | NSH 2.53 | +6.6% | +14.8% | $2.83 | **BET NSH** |
| EDM @ WSH (19:00 ET) | D. Levi / L. Thompson (probable) | 58.2% | 58.8% | EDM 2.35 | +0.6% | - | - | no bet |
| TBL @ CAR (19:00 ET) | A. Vasilevskiy / P. Kochetkov (probable) | 64.2% | 66.5% | TBL 2.85 | +2.3% | - | - | no bet |
| SJS @ WPG (19:00 ET) | Y. Askarov / S. Skinner (probable) | 52.9% | 56.5% | SJS 2.22 | +3.6% | - | - | no bet |
| LAK @ VAN (21:30 ET) | D. Kuemper / L. Meriläinen (probable) | 39.4% | 31.6% | VAN 3.05 | +7.8% | - | - | no bet |

## Why

**VGK @ MIN (14:00 ET)**: No bet: edge +2.1% below the 4% minimum (starting goalie unconfirmed)
  - Context: VGK travelled 2,540 km across 2 time zone(s) since their last game. MIN are creating the better share of expected goals recently.

**DET @ BUF (19:00 ET)**: No bet: edge +1.4% below the 4% minimum (starting goalie unconfirmed)
  - Context: BUF have the clearly better goal differential this season (gap 0.48 goals/game). Division/rival game.

**NSH @ FLA (19:00 ET)**: Bet $2.83 (0.29% of bankroll) on NSH at 2.53. The model gives NSH 45.4% vs the market's no-vig 38.7% (edge +6.6%); after shrinking toward the market the working probability is 40.2%, worth +1.8% per $1 at that price.

**EDM @ WSH (19:00 ET)**: No bet: edge +0.6% below the 4% minimum (starting goalie unconfirmed)
  - Context: EDM have the clearly better goal differential this season (gap 0.43 goals/game). EDM is on the second night of a back-to-back. WSH are creating the better share of expected goals recently. Goaltending edge to EDM (goals saved above expected).

**TBL @ CAR (19:00 ET)**: No bet: edge +2.3% below the 4% minimum (starting goalie unconfirmed); model win probability 35.8% below the 40% confidence floor
  - Context: CAR have the clearly better goal differential this season (gap 1.39 goals/game). CAR are creating the better share of expected goals recently. Goaltending edge to CAR (goals saved above expected).

**SJS @ WPG (19:00 ET)**: No bet: edge +3.6% below the 4% minimum (starting goalie unconfirmed)
  - Context: WPG have the clearly better goal differential this season (gap 0.54 goals/game). Goaltending edge to WPG (goals saved above expected).

**LAK @ VAN (21:30 ET)**: No bet: model win probability 39.4% below the 40% confidence floor
  - Context: LAK have the clearly better goal differential this season (gap 1.22 goals/game). LAK are creating the better share of expected goals recently. Goaltending edge to LAK (goals saved above expected). Division/rival game.

## Track record (all logged recommendations that have resolved)

- Resolved games: **612** (bet on 23, passed on 96%); model log loss 0.6661, Brier 0.2369 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (612 games with odds): model log loss 0.6661 vs market 0.6580 (market better)
- Bets: 23 · staked $64.91 · profit $-37.43 · **ROI -57.7%** · win rate 17.4% · avg price 2.42
- Bankroll $962.57 · max drawdown 5.0% · current drawdown 3.7%
- **CLV**: mean -1.36% per $1 (95% CI -2.56% to -0.03%), beat the close on 26% of 23 bets
- ⚠️ 23 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 37.7% | 77 |
| 46.1% | 44.7% | 76 |
| 49.7% | 44.2% | 77 |
| 52.5% | 51.3% | 76 |
| 55.4% | 48.7% | 76 |
| 58.3% | 54.5% | 77 |
| 61.7% | 67.1% | 76 |
| 68.1% | 75.3% | 77 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| NSH @ FLA (19:00 ET) | Puck line | NSH +1.5 | 69.0% | 60.9% | +8.1 pts | +11.0% | 1.61 |
| SJS @ WPG (19:00 ET) | Total | Under 6.5 | 55.1% | 49.7% | +5.4 pts | +6.9% | 1.94 |
| EDM @ WSH (19:00 ET) | Puck line | EDM +1.5 | 68.5% | 63.7% | +4.8 pts | +4.8% | 1.53 |
| NSH @ FLA (19:00 ET) | Total | Under 6.5 | 55.9% | 52.2% | +3.7 pts | +3.4% | 1.85 |
| SJS @ WPG (19:00 ET) | Puck line | SJS +1.5 | 68.9% | 65.2% | +3.6 pts | +3.3% | 1.50 |
| DET @ BUF (19:00 ET) | Total | Under 6.5 | 55.7% | 52.4% | +3.3 pts | +4.2% | 1.87 |
| VGK @ MIN (14:00 ET) | Total | Under 6.5 | 55.9% | 53.0% | +3.0 pts | +2.3% | 1.83 |
| DET @ BUF (19:00 ET) | Puck line | DET +1.5 | 68.3% | 66.3% | +2.0 pts | +1.1% | 1.48 |
| VGK @ MIN (14:00 ET) | Puck line | VGK +1.5 | 66.8% | 64.9% | +1.9 pts | +0.2% | 1.50 |
| TBL @ CAR (19:00 ET) | Puck line | CAR -1.5 | 45.4% | 43.7% | +1.8 pts | -0.0% | 2.20 |
| EDM @ WSH (19:00 ET) | Total | Under 6.5 | 55.6% | 53.9% | +1.7 pts | +0.1% | 1.80 |
| TBL @ CAR (19:00 ET) | Total | Over 6 | 51.8% | 51.1% | +0.7 pts | -0.9% | 1.91 |
| LAK @ VAN (21:30 ET) | Puck line | VAN +1.5 | 54.5% | 54.1% | +0.4 pts | -1.8% | 1.80 |
| LAK @ VAN (21:30 ET) | Total | Over 6 | 52.7% | 52.3% | +0.4 pts | -2.2% | 1.85 |
| LAK @ VAN (21:30 ET) | Total | Under 6 | 47.3% | 47.7% | -0.4 pts | -4.3% | 2.01 |
| LAK @ VAN (21:30 ET) | Puck line | LAK -1.5 | 45.5% | 45.9% | -0.4 pts | -4.5% | 2.10 |
| TBL @ CAR (19:00 ET) | Total | Under 6 | 48.2% | 48.9% | -0.7 pts | -4.0% | 1.98 |
| EDM @ WSH (19:00 ET) | Total | Over 6.5 | 44.4% | 46.1% | -1.7 pts | -6.8% | 2.10 |
| TBL @ CAR (19:00 ET) | Puck line | TBL +1.5 | 54.6% | 56.3% | -1.8 pts | -5.1% | 1.74 |
| VGK @ MIN (14:00 ET) | Puck line | MIN -1.5 | 33.2% | 35.1% | -1.9 pts | -9.8% | 2.72 |
| DET @ BUF (19:00 ET) | Puck line | BUF -1.5 | 31.7% | 33.7% | -2.0 pts | -11.2% | 2.80 |
| VGK @ MIN (14:00 ET) | Total | Over 6.5 | 44.1% | 47.0% | -3.0 pts | -9.7% | 2.05 |
| DET @ BUF (19:00 ET) | Total | Over 6.5 | 44.3% | 47.6% | -3.3 pts | -9.6% | 2.04 |
| SJS @ WPG (19:00 ET) | Puck line | WPG -1.5 | 31.1% | 34.8% | -3.6 pts | -13.4% | 2.78 |
| NSH @ FLA (19:00 ET) | Total | Over 6.5 | 44.1% | 47.8% | -3.7 pts | -11.8% | 2.00 |
| EDM @ WSH (19:00 ET) | Puck line | WSH -1.5 | 31.5% | 36.3% | -4.8 pts | -16.5% | 2.65 |
| SJS @ WPG (19:00 ET) | Total | Over 6.5 | 44.9% | 50.3% | -5.4 pts | -13.4% | 1.93 |
| NSH @ FLA (19:00 ET) | Puck line | FLA -1.5 | 31.0% | 39.1% | -8.1 pts | -23.0% | 2.48 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| B. Faber | VGK @ MIN (14:00 ET) | sog 1.5 | Over | 2.52 | 68.8% | 54.3% | +14.4 pts | +21.7% | 2 2 5 5 6 3 1 7 2 1 | 2.5 |
| T. Hertl | VGK @ MIN (14:00 ET) | sog 1.5 | Under | 1.62 | 46.9% | 59.0% | +12.1 pts | +19.4% | 1 2 2 0 3 0 4 0 1 1 | 2.2 |
| Q. Hughes | VGK @ MIN (14:00 ET) | sog 2.5 | Over | 2.82 | 51.5% | 41.4% | +10.1 pts | +15.8% | 0 3 4 1 2 7 1 2 3 6 | 2.7 |
| M. Stone | VGK @ MIN (14:00 ET) | pts 0.5 | Under | 0.69 | 49.8% | 59.1% | +9.3 pts | +15.5% | 0 0 3 1 2 1 0 1 0 0 | 0.9 |
| T. Hertl | VGK @ MIN (14:00 ET) | pts 0.5 | Under | 0.51 | 39.9% | 49.8% | +9.9 pts | +14.8% | 0 1 0 0 1 0 1 0 1 1 | 0.8 |
| S. Theodore | VGK @ MIN (14:00 ET) | sog 1.5 | Under | 1.54 | 44.6% | 52.0% | +7.3 pts | +13.5% | 5 3 0 2 2 3 3 0 4 3 | 1.8 |
| T. Connelly | VGK @ MIN (14:00 ET) | sog 2.5 | Under | 1.83 | 28.1% | 38.8% | +10.7 pts | +12.9% | 3 1 1 0 2 7 1 0 0 3 | 2.1 |
| B. Coleman | VGK @ MIN (14:00 ET) | pts 0.5 | Over | 0.62 | 46.1% | 40.6% | +5.5 pts | +10.5% | 0 0 1 1 1 1 0 1 0 0 | 0.6 |
| M. Stone | VGK @ MIN (14:00 ET) | sog 1.5 | Under | 1.59 | 46.2% | 53.3% | +7.2 pts | +10.3% | 1 3 1 3 2 1 3 2 0 0 | 1.7 |
| K. Kaprizov | VGK @ MIN (14:00 ET) | sog 2.5 | Under | 2.35 | 41.0% | 49.8% | +8.8 pts | +10.3% | 0 1 5 0 1 0 3 4 1 1 | 2.6 |
| M. Marner | VGK @ MIN (14:00 ET) | sog 2.5 | Over | 2.69 | 48.7% | 43.9% | +4.9 pts | +9.6% | 0 4 3 1 3 3 7 3 4 4 | 2.5 |
| B. Faber | VGK @ MIN (14:00 ET) | pts 0.5 | Over | 0.56 | 42.6% | 38.7% | +3.9 pts | +6.5% | 2 0 0 0 0 1 0 0 0 1 | 0.5 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 515 | -3.8% | -13% to +4% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 470 | -2.1% | -11% to +7% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -11% to +11% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -7% to +17% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -44% to -3% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -11% to +6% | 64% | - |  |
| `edge_1pct` | 81 | -20.6% | -44% to +3% | 36% | -1.58% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 537 | -1.9% | -9% to +5% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 536 | -6.3% | -13% to +0% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 515 | -3.7% | -12% to +4% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 537 | -15.1% | -24% to -5% | 39% | -2.68% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -14% to +19% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -48% to +29% | 14% | - |  |
| `home_ml_control` | 490 | -7.2% | -15% to +1% | 51% | -2.50% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 537 | +3.0% | -4% to +10% | 62% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 38 | -37.6% | -69% to -2% | 26% | -1.36% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 80 | -22.8% | -45% to +0% | 36% | -2.28% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 125 | -4.4% | -21% to +13% | 50% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 75 | -11.2% | -48% to +29% | 21% | - |  |
| `parlay_players3` | 41 | +18.3% | -100% to +225% | 7% | - |  |
| `parlay_top2` | 66 | -57.2% | -86% to -23% | 9% | - |  |
| `parlay_top3` | 66 | -81.9% | -100% to -50% | 3% | - |  |
| `pts_edge` | 411 | -12.1% | -21% to -3% | 47% | - |  |
| `pts_over_control` | 418 | -0.5% | -9% to +8% | 58% | - |  |
| `pts_over_edge` | 357 | -21.6% | -33% to -10% | 36% | - |  |
| `pts_under_edge` | 404 | -5.2% | -14% to +4% | 52% | - |  |
| `puckline_dog_control` | 489 | -5.6% | -12% to +1% | 61% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 173 | -7.7% | -19% to +4% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 241 | -9.7% | -23% to +3% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 119 | -15.6% | -38% to +6% | 31% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 466 | -0.8% | -9% to +8% | 52% | - |  |
| `sog_over_control` | 470 | -2.5% | -11% to +7% | 49% | - |  |
| `sog_over_edge` | 360 | -6.7% | -17% to +4% | 47% | - |  |
| `sog_under_edge` | 427 | -1.0% | -10% to +8% | 53% | - |  |
| `totals_edge` | 302 | -5.8% | -17% to +5% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 210 | -4.0% | -17% to +10% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 259 | -20.9% | -35% to -6% | 32% | -2.77% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 490 | -11.8% | -22% to -1% | 38% | -2.75% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| VGK @ MIN | Moneyline | MIN moneyline | $10.00 | 1.69 | 59.5% | 57.4% |
| DET @ BUF | Moneyline | BUF moneyline | $10.00 | 1.75 | 54.3% | 55.7% |
| NSH @ FLA | Moneyline | FLA moneyline | $10.00 | 1.61 | 54.6% | 61.3% |
| EDM @ WSH | Moneyline | WSH moneyline | $10.00 | 1.66 | 58.2% | 58.8% |
| TBL @ CAR | Moneyline | CAR moneyline | $10.00 | 1.47 | 64.2% | 66.5% |
| SJS @ WPG | Moneyline | WPG moneyline | $10.00 | 1.73 | 52.9% | 56.5% |
| LAK @ VAN | Moneyline | LAK moneyline | $10.00 | 1.43 | 60.6% | 68.4% |
| VGK @ MIN | Total | Under 6.5 | $10.00 | 1.83 | 55.9% | 53.0% |
| DET @ BUF | Total | Under 6.5 | $10.00 | 1.87 | 55.7% | 52.4% |
| NSH @ FLA | Total | Under 6.5 | $10.00 | 1.85 | 55.9% | 52.2% |
| EDM @ WSH | Total | Under 6.5 | $10.00 | 1.80 | 55.6% | 53.9% |
| TBL @ CAR | Total | Over 6 | $10.00 | 1.91 | 51.8% | 51.1% |
| SJS @ WPG | Total | Under 6.5 | $10.00 | 1.94 | 55.1% | 49.7% |
| LAK @ VAN | Total | Over 6 | $10.00 | 1.85 | 52.7% | 52.3% |
| VGK @ MIN | Puck line | VGK +1.5 | $10.00 | 1.50 | 66.8% | 64.9% |
| DET @ BUF | Puck line | DET +1.5 | $10.00 | 1.48 | 68.3% | 66.3% |
| NSH @ FLA | Puck line | NSH +1.5 | $10.00 | 1.61 | 69.0% | 60.9% |
| EDM @ WSH | Puck line | EDM +1.5 | $10.00 | 1.53 | 68.5% | 63.7% |
| TBL @ CAR | Puck line | TBL +1.5 | $10.00 | 1.74 | 54.6% | 56.3% |
| SJS @ WPG | Puck line | SJS +1.5 | $10.00 | 1.50 | 68.9% | 65.2% |
| LAK @ VAN | Puck line | VAN +1.5 | $10.00 | 1.80 | 54.5% | 54.1% |

Total pretend stake $210.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
