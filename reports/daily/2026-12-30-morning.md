# NHL model report: 2026-12-30 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-30 13:05 UTC · model `20261229-990b97` · probability source `online_platt` · bankroll $959.74 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-30T13:03:40+00:00 · API credits left: 104*

## Summary

- 5 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| WSH @ NYI (16:00 ET) | L. Thompson / I. Sorokin (probable) | 44.7% | 43.6% | NYI 2.23 | +1.1% | - | - | no bet |
| BUF @ FLA (19:00 ET) | U. Luukkonen / J. Markstrom (probable) | 55.9% | 60.4% | BUF 2.46 | +4.6% | - | - | no bet |
| EDM @ BOS (19:30 ET) | D. Levi / J. Swayman (probable) | 50.4% | 45.2% | BOS 2.14 | +5.2% | - | - | no bet |
| SEA @ VAN (21:30 ET) | P. Grubauer / L. Meriläinen (probable) | 53.2% | 49.3% | VAN 1.97 | +3.9% | - | - | no bet |
| TOR @ LAK (22:00 ET) | A. Stolarz / D. Kuemper (probable) | 64.2% | 61.6% | LAK 1.60 | +2.6% | - | - | no bet |

## Why

**WSH @ NYI (16:00 ET)**: No bet: edge +1.1% below the 4% minimum (starting goalie unconfirmed)
  - Context: WSH have the clearly better goal differential this season (gap 0.27 goals/game). WSH are creating the better share of expected goals recently. Goaltending edge to NYI (goals saved above expected). Division/rival game.

**BUF @ FLA (19:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.9% (< 1%)
  - Context: Goaltending edge to FLA (goals saved above expected). Division/rival game.

**EDM @ BOS (19:30 ET)**: No bet: expected value after shrinkage toward the market is only -0.1% (< 1%)
  - Context: EDM have the clearly better goal differential this season (gap 0.43 goals/game).

**SEA @ VAN (21:30 ET)**: No bet: edge +3.9% below the 4% minimum (starting goalie unconfirmed)
  - Context: SEA have the clearly better goal differential this season (gap 1.09 goals/game). SEA is on the second night of a back-to-back. Goaltending edge to SEA (goals saved above expected). Division/rival game.

**TOR @ LAK (22:00 ET)**: No bet: edge +2.6% below the 4% minimum (starting goalie unconfirmed)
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

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 533 | -2.7% | -11% to +5% | 51% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 488 | -3.3% | -12% to +5% | 49% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +10% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -8% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -44% to -5% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -11% to +7% | 64% | - |  |
| `edge_1pct` | 84 | -23.4% | -47% to -2% | 35% | -1.58% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 555 | -1.6% | -9% to +5% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 554 | -6.6% | -13% to -1% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 533 | -2.7% | -11% to +5% | 51% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 555 | -16.2% | -25% to -8% | 39% | -2.67% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -14% to +18% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -48% to +27% | 14% | - |  |
| `home_ml_control` | 508 | -7.1% | -16% to +1% | 52% | -2.48% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 555 | +3.2% | -4% to +10% | 62% | -2.12% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 39 | -39.2% | -71% to -5% | 26% | -1.34% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 84 | -26.5% | -47% to -4% | 35% | -2.27% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 128 | -2.1% | -18% to +13% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 77 | -13.5% | -52% to +25% | 21% | - |  |
| `parlay_players3` | 42 | +15.5% | -100% to +200% | 7% | - |  |
| `parlay_top2` | 68 | -58.5% | -88% to -24% | 9% | - |  |
| `parlay_top3` | 68 | -82.5% | -100% to -52% | 3% | - |  |
| `pts_edge` | 425 | -12.8% | -22% to -4% | 46% | - |  |
| `pts_over_control` | 434 | +0.8% | -8% to +9% | 59% | - |  |
| `pts_over_edge` | 368 | -21.0% | -31% to -9% | 37% | - |  |
| `pts_under_edge` | 418 | -5.0% | -14% to +4% | 52% | - |  |
| `puckline_dog_control` | 507 | -6.0% | -13% to +1% | 61% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 182 | -8.1% | -20% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 252 | -10.3% | -22% to +2% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 122 | -16.0% | -38% to +6% | 31% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 482 | -0.5% | -9% to +8% | 52% | - |  |
| `sog_over_control` | 486 | -3.6% | -13% to +5% | 48% | - |  |
| `sog_over_edge` | 374 | -6.1% | -16% to +4% | 47% | - |  |
| `sog_under_edge` | 443 | -0.7% | -9% to +8% | 53% | - |  |
| `totals_edge` | 313 | -4.8% | -15% to +6% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 219 | -4.5% | -18% to +9% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 267 | -22.4% | -36% to -8% | 31% | -2.79% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 508 | -12.4% | -22% to -3% | 37% | -2.76% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| WSH @ NYI | Moneyline | WSH moneyline | $10.00 | 1.77 | 55.3% | 56.4% |
| BUF @ FLA | Moneyline | FLA moneyline | $10.00 | 1.62 | 55.9% | 60.4% |
| EDM @ BOS | Moneyline | BOS moneyline | $10.00 | 2.14 | 50.4% | 45.2% |
| SEA @ VAN | Moneyline | VAN moneyline | $10.00 | 1.97 | 53.2% | 49.3% |
| TOR @ LAK | Moneyline | LAK moneyline | $10.00 | 1.60 | 64.2% | 61.6% |

Total pretend stake $50.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
