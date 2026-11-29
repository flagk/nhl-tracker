# NHL model report: 2026-11-29 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-11-29 16:04 UTC · model `20261128-6342c2` · probability source `online_platt` · bankroll $971.84 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-11-29T16:03:28+00:00 · API credits left: 89*

*Player props: 0 game(s) priced; **unavailable**: only 89 odds credits left: player prices skipped to protect moneylines*

## Summary

- 2 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| MIN @ CHI (14:00 ET) | J. Wallstedt / S. Knight (probable) | 34.1% | 30.9% | CHI 3.10 | +3.2% | - | - | no bet |
| VAN @ BOS (17:00 ET) | L. Meriläinen / J. Swayman (probable) | 70.1% | 73.3% | VAN 3.65 | +3.1% | - | - | no bet |

## Why

**MIN @ CHI (14:00 ET)**: No bet: edge +3.2% below the 4% minimum (starting goalie unconfirmed); model win probability 34.1% below the 40% confidence floor
  - Context: MIN have the clearly better goal differential this season (gap 1.72 goals/game). MIN are creating the better share of expected goals recently. Goaltending edge to MIN (goals saved above expected). Division/rival game.

**VAN @ BOS (17:00 ET)**: No bet: edge +3.1% below the 4% minimum (starting goalie unconfirmed); model win probability 29.9% below the 40% confidence floor
  - Context: BOS have the clearly better goal differential this season (gap 1.79 goals/game). BOS are creating the better share of expected goals recently. Goaltending edge to BOS (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **422** (bet on 12, passed on 97%); model log loss 0.6678, Brier 0.2377 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (422 games with odds): model log loss 0.6678 vs market 0.6552 (market better)
- Bets: 12 · staked $33.04 · profit $-28.16 · **ROI -85.2%** · win rate 8.3% · avg price 2.48
- Bankroll $971.84 · max drawdown 2.8% · current drawdown 2.8%
- **CLV**: mean -2.06% per $1 (95% CI -3.27% to -0.54%), beat the close on 8% of 12 bets
- ⚠️ 12 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.9% | 41.5% | 53 |
| 46.9% | 39.6% | 53 |
| 50.1% | 38.5% | 52 |
| 52.7% | 56.6% | 53 |
| 55.3% | 41.5% | 53 |
| 58.1% | 53.8% | 52 |
| 61.4% | 71.7% | 53 |
| 68.2% | 73.6% | 53 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| VAN @ BOS (17:00 ET) | Total | Under 6.5 | 54.0% | 50.2% | +3.8 pts | +5.3% | 1.95 |
| MIN @ CHI (14:00 ET) | Total | Over 6 | 53.3% | 49.9% | +3.4 pts | +2.5% | 1.93 |
| MIN @ CHI (14:00 ET) | Puck line | MIN -1.5 | 49.5% | 46.7% | +2.8 pts | +2.5% | 2.07 |
| VAN @ BOS (17:00 ET) | Puck line | VAN +1.5 | 49.2% | 47.7% | +1.5 pts | -0.5% | 2.02 |
| VAN @ BOS (17:00 ET) | Puck line | BOS -1.5 | 50.8% | 52.3% | -1.5 pts | -6.1% | 1.85 |
| MIN @ CHI (14:00 ET) | Puck line | CHI +1.5 | 50.5% | 53.3% | -2.8 pts | -7.6% | 1.83 |
| MIN @ CHI (14:00 ET) | Total | Under 6 | 46.7% | 50.1% | -3.4 pts | -8.6% | 1.93 |
| VAN @ BOS (17:00 ET) | Total | Over 6.5 | 46.0% | 49.8% | -3.8 pts | -9.9% | 1.96 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 406 | -3.9% | -13% to +6% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 361 | -1.5% | -12% to +8% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 158 | -8.6% | -22% to +5% | 56% | - |  |
| `ast_over_control` | 159 | +7.8% | -7% to +23% | 56% | - |  |
| `ast_over_edge` | 130 | -17.9% | -42% to +7% | 28% | - |  |
| `ast_under_edge` | 157 | -9.4% | -21% to +2% | 60% | - |  |
| `edge_1pct` | 53 | -20.8% | -50% to +9% | 36% | -1.38% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 422 | -2.7% | -11% to +6% | 58% | -2.06% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 421 | -3.9% | -11% to +3% | 63% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 406 | -4.2% | -14% to +5% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 422 | -15.2% | -26% to -5% | 40% | -2.66% | $10 on every game where the model sees any positive edge |
| `goal_control` | 160 | +0.9% | -20% to +23% | 36% | - |  |
| `goal_edge` | 99 | -12.7% | -58% to +37% | 14% | - |  |
| `home_ml_control` | 375 | -6.9% | -16% to +3% | 51% | -2.59% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 422 | +2.3% | -5% to +10% | 61% | -2.10% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 27 | -37.0% | -74% to +5% | 26% | -1.67% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 53 | -21.8% | -50% to +7% | 38% | -2.35% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 85 | -8.7% | -29% to +12% | 48% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 49 | +3.6% | -45% to +57% | 24% | - |  |
| `parlay_players3` | 29 | -70.3% | -100% to -11% | 3% | - |  |
| `parlay_top2` | 49 | -64.2% | -94% to -25% | 8% | - |  |
| `parlay_top3` | 49 | -93.7% | -100% to -81% | 2% | - |  |
| `pts_edge` | 294 | -18.9% | -29% to -8% | 43% | - |  |
| `pts_over_control` | 299 | -0.1% | -10% to +10% | 58% | - |  |
| `pts_over_edge` | 252 | -21.2% | -35% to -8% | 36% | - |  |
| `pts_under_edge` | 289 | -10.3% | -21% to +1% | 49% | - |  |
| `puckline_dog_control` | 374 | -3.6% | -11% to +4% | 63% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 126 | -1.5% | -15% to +12% | 63% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 179 | -8.2% | -23% to +7% | 49% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 89 | -18.6% | -45% to +9% | 30% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 349 | -5.5% | -15% to +5% | 50% | - |  |
| `sog_over_control` | 352 | +1.7% | -9% to +13% | 51% | - |  |
| `sog_over_edge` | 256 | -12.9% | -25% to -1% | 45% | - |  |
| `sog_under_edge` | 308 | -5.6% | -17% to +5% | 51% | - |  |
| `totals_edge` | 237 | -6.0% | -18% to +7% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 168 | -3.2% | -18% to +12% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 195 | -22.8% | -39% to -7% | 32% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 375 | -10.5% | -22% to +2% | 38% | -2.82% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| MIN @ CHI | Moneyline | MIN moneyline | $10.00 | 1.42 | 65.9% | 69.1% |
| VAN @ BOS | Moneyline | BOS moneyline | $10.00 | 1.34 | 70.1% | 73.3% |
| MIN @ CHI | Total | Over 6 | $10.00 | 1.93 | 53.3% | 49.9% |
| VAN @ BOS | Total | Under 6.5 | $10.00 | 1.95 | 54.0% | 50.2% |
| MIN @ CHI | Puck line | CHI +1.5 | $10.00 | 1.83 | 50.5% | 53.3% |
| VAN @ BOS | Puck line | BOS -1.5 | $10.00 | 1.85 | 50.8% | 52.3% |

Total pretend stake $60.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
