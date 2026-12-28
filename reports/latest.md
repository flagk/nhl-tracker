# NHL model report: 2026-12-28 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-28 13:05 UTC · model `20261227-b8c65c` · probability source `online_platt` · bankroll $962.57 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-28T13:03:24+00:00 · API credits left: 128*

## Summary

- 7 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| VGK @ MIN (14:00 ET) | A. Hill / J. Wallstedt (probable) | 59.5% | 57.2% | MIN 1.71 | +2.2% | - | - | no bet |
| DET @ BUF (19:00 ET) | D. Tarasov / U. Luukkonen (probable) | 54.3% | 56.0% | DET 2.23 | +1.7% | - | - | no bet |
| NSH @ FLA (19:00 ET) | J. Saros / J. Markstrom (probable) | 54.6% | 60.7% | NSH 2.45 | +6.1% | - | - | no bet |
| EDM @ WSH (19:00 ET) | D. Levi / L. Thompson (probable) | 58.2% | 58.6% | EDM 2.35 | +0.3% | - | - | no bet |
| TBL @ CAR (19:00 ET) | A. Vasilevskiy / P. Kochetkov (probable) | 64.2% | 66.2% | TBL 2.85 | +2.0% | - | - | no bet |
| SJS @ WPG (19:00 ET) | Y. Askarov / S. Skinner (probable) | 52.9% | 56.2% | SJS 2.22 | +3.3% | - | - | no bet |
| LAK @ VAN (21:30 ET) | D. Kuemper / L. Meriläinen (probable) | 39.4% | 31.6% | VAN 3.05 | +7.8% | - | - | no bet |

## Why

**VGK @ MIN (14:00 ET)**: No bet: edge +2.2% below the 4% minimum (starting goalie unconfirmed)
  - Context: VGK travelled 2,540 km across 2 time zone(s) since their last game. MIN are creating the better share of expected goals recently.

**DET @ BUF (19:00 ET)**: No bet: edge +1.7% below the 4% minimum (starting goalie unconfirmed)
  - Context: BUF have the clearly better goal differential this season (gap 0.48 goals/game). Division/rival game.

**NSH @ FLA (19:00 ET)**: No bet: expected value after shrinkage toward the market is only -0.1% (< 1%)

**EDM @ WSH (19:00 ET)**: No bet: edge +0.3% below the 4% minimum (starting goalie unconfirmed)
  - Context: EDM have the clearly better goal differential this season (gap 0.43 goals/game). EDM is on the second night of a back-to-back. WSH are creating the better share of expected goals recently. Goaltending edge to EDM (goals saved above expected).

**TBL @ CAR (19:00 ET)**: No bet: edge +2.0% below the 4% minimum (starting goalie unconfirmed); model win probability 35.8% below the 40% confidence floor
  - Context: CAR have the clearly better goal differential this season (gap 1.39 goals/game). CAR are creating the better share of expected goals recently. Goaltending edge to CAR (goals saved above expected).

**SJS @ WPG (19:00 ET)**: No bet: edge +3.3% below the 4% minimum (starting goalie unconfirmed)
  - Context: WPG have the clearly better goal differential this season (gap 0.54 goals/game). Goaltending edge to WPG (goals saved above expected).

**LAK @ VAN (21:30 ET)**: No bet: model win probability 39.4% below the 40% confidence floor
  - Context: LAK have the clearly better goal differential this season (gap 1.22 goals/game). LAK are creating the better share of expected goals recently. Goaltending edge to LAK (goals saved above expected). Division/rival game.

## Track record (all logged recommendations that have resolved)

- Resolved games: **612** (bet on 23, passed on 96%); model log loss 0.6661, Brier 0.2369 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (612 games with odds): model log loss 0.6661 vs market 0.6580 (market better)
- Bets: 23 · staked $64.91 · profit $-37.43 · **ROI -57.7%** · win rate 17.4% · avg price 2.42
- Bankroll $962.57 · max drawdown 5.0% · current drawdown 3.7%
- **CLV**: mean -1.36% per $1 (95% CI -2.54% to -0.01%), beat the close on 26% of 23 bets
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

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 515 | -3.8% | -12% to +4% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 470 | -2.1% | -11% to +7% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -11% to +11% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -7% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -44% to -3% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -12% to +6% | 64% | - |  |
| `edge_1pct` | 81 | -20.6% | -44% to +3% | 36% | -1.58% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 537 | -1.9% | -9% to +5% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 536 | -6.3% | -13% to +0% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 515 | -3.7% | -12% to +4% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 537 | -15.1% | -24% to -6% | 39% | -2.68% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -15% to +18% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -48% to +29% | 14% | - |  |
| `home_ml_control` | 490 | -7.2% | -16% to +1% | 51% | -2.50% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 537 | +3.0% | -4% to +10% | 62% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 38 | -37.6% | -69% to -2% | 26% | -1.36% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 80 | -22.8% | -45% to +1% | 36% | -2.28% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 125 | -4.4% | -21% to +12% | 50% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 75 | -11.2% | -48% to +29% | 21% | - |  |
| `parlay_players3` | 41 | +18.3% | -100% to +225% | 7% | - |  |
| `parlay_top2` | 66 | -57.2% | -86% to -23% | 9% | - |  |
| `parlay_top3` | 66 | -81.9% | -100% to -50% | 3% | - |  |
| `pts_edge` | 411 | -12.1% | -21% to -2% | 47% | - |  |
| `pts_over_control` | 418 | -0.5% | -9% to +8% | 58% | - |  |
| `pts_over_edge` | 357 | -21.6% | -33% to -10% | 36% | - |  |
| `pts_under_edge` | 404 | -5.2% | -15% to +4% | 52% | - |  |
| `puckline_dog_control` | 489 | -5.6% | -13% to +1% | 61% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 173 | -7.7% | -19% to +4% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 241 | -9.7% | -22% to +3% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 119 | -15.6% | -38% to +8% | 31% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 466 | -0.8% | -10% to +8% | 52% | - |  |
| `sog_over_control` | 470 | -2.5% | -11% to +7% | 49% | - |  |
| `sog_over_edge` | 360 | -6.7% | -16% to +4% | 47% | - |  |
| `sog_under_edge` | 427 | -1.0% | -10% to +7% | 53% | - |  |
| `totals_edge` | 302 | -5.8% | -17% to +5% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 210 | -4.0% | -17% to +9% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 259 | -20.9% | -35% to -5% | 32% | -2.77% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 490 | -11.8% | -22% to -2% | 38% | -2.75% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| VGK @ MIN | Moneyline | MIN moneyline | $10.00 | 1.71 | 59.5% | 57.2% |
| DET @ BUF | Moneyline | BUF moneyline | $10.00 | 1.75 | 54.3% | 56.0% |
| NSH @ FLA | Moneyline | FLA moneyline | $10.00 | 1.61 | 54.6% | 60.7% |
| EDM @ WSH | Moneyline | WSH moneyline | $10.00 | 1.67 | 58.2% | 58.6% |
| TBL @ CAR | Moneyline | CAR moneyline | $10.00 | 1.50 | 64.2% | 66.2% |
| SJS @ WPG | Moneyline | WPG moneyline | $10.00 | 1.74 | 52.9% | 56.2% |
| LAK @ VAN | Moneyline | LAK moneyline | $10.00 | 1.43 | 60.6% | 68.4% |

Total pretend stake $70.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
