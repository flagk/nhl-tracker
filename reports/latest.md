# NHL model report: 2026-12-02 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-02 13:04 UTC · model `20261201-cbc89b` · probability source `online_platt` · bankroll $965.18 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-02T13:03:25+00:00 · API credits left: 477*

## Summary

- 3 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| TBL @ MTL (19:30 ET) | A. Vasilevskiy / J. Fowler (probable) | 47.7% | 55.5% | TBL 2.17 | +7.8% | - | - | no bet |
| PIT @ STL (20:00 ET) | A. Silovs / J. Hofer (probable) | 52.8% | 55.6% | PIT 2.20 | +2.8% | - | - | no bet |
| WPG @ UTA (21:30 ET) | S. Skinner / K. Vejmelka (probable) | 59.1% | 54.5% | UTA 1.80 | +4.6% | - | - | no bet |

## Why

**TBL @ MTL (19:30 ET)**: No bet: expected value after shrinkage toward the market is only -0.2% (< 1%)
  - Context: TBL have the clearly better goal differential this season (gap 0.48 goals/game). TBL are creating the better share of expected goals recently. Division/rival game.

**PIT @ STL (20:00 ET)**: No bet: edge +2.8% below the 4% minimum (starting goalie unconfirmed)
  - Context: STL have the clearly better goal differential this season (gap 0.33 goals/game). PIT are creating the better share of expected goals recently. Goaltending edge to STL (goals saved above expected).

**WPG @ UTA (21:30 ET)**: No bet: expected value after shrinkage toward the market is only +0.7% (< 1%)
  - Context: UTA are creating the better share of expected goals recently. Goaltending edge to WPG (goals saved above expected). Division/rival game.

## Track record (all logged recommendations that have resolved)

- Resolved games: **439** (bet on 15, passed on 97%); model log loss 0.6672, Brier 0.2374 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (439 games with odds): model log loss 0.6672 vs market 0.6546 (market better)
- Bets: 15 · staked $39.70 · profit $-34.82 · **ROI -87.7%** · win rate 6.7% · avg price 2.44
- Bankroll $965.18 · max drawdown 3.5% · current drawdown 3.5%
- **CLV**: mean -2.11% per $1 (95% CI -3.25% to -0.72%), beat the close on 13% of 15 bets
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

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 422 | -4.3% | -13% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 377 | -1.0% | -11% to +9% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 166 | -6.3% | -20% to +8% | 57% | - |  |
| `ast_over_control` | 167 | +3.9% | -11% to +19% | 54% | - |  |
| `ast_over_edge` | 138 | -18.0% | -41% to +7% | 28% | - |  |
| `ast_under_edge` | 165 | -7.9% | -20% to +3% | 61% | - |  |
| `edge_1pct` | 58 | -27.7% | -54% to -1% | 33% | -1.43% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 439 | -2.5% | -10% to +5% | 58% | -2.08% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 438 | -4.1% | -11% to +3% | 63% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 422 | -5.1% | -14% to +4% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 439 | -16.0% | -26% to -6% | 39% | -2.66% | $10 on every game where the model sees any positive edge |
| `goal_control` | 168 | +0.3% | -21% to +21% | 36% | - |  |
| `goal_edge` | 105 | -7.2% | -52% to +43% | 14% | - |  |
| `home_ml_control` | 392 | -7.2% | -17% to +2% | 51% | -2.59% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 439 | +2.8% | -5% to +10% | 62% | -2.12% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 30 | -43.3% | -77% to -4% | 23% | -1.73% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 57 | -24.0% | -50% to +4% | 37% | -2.49% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 91 | -8.4% | -28% to +10% | 48% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 52 | -2.4% | -50% to +48% | 23% | - |  |
| `parlay_players3` | 30 | +49.6% | -100% to +320% | 7% | - |  |
| `parlay_top2` | 52 | -53.5% | -88% to -10% | 10% | - |  |
| `parlay_top3` | 52 | -94.0% | -100% to -82% | 2% | - |  |
| `pts_edge` | 302 | -18.3% | -29% to -7% | 43% | - |  |
| `pts_over_control` | 307 | -0.2% | -9% to +10% | 58% | - |  |
| `pts_over_edge` | 260 | -21.2% | -35% to -7% | 36% | - |  |
| `pts_under_edge` | 297 | -10.0% | -21% to +1% | 49% | - |  |
| `puckline_dog_control` | 391 | -3.3% | -11% to +4% | 63% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 130 | -1.9% | -15% to +12% | 62% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 188 | -6.2% | -21% to +9% | 49% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 98 | -15.0% | -41% to +10% | 32% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 357 | -5.4% | -15% to +4% | 50% | - |  |
| `sog_over_control` | 360 | +0.9% | -10% to +11% | 50% | - |  |
| `sog_over_edge` | 264 | -13.3% | -25% to -2% | 44% | - |  |
| `sog_under_edge` | 316 | -5.4% | -16% to +5% | 51% | - |  |
| `totals_edge` | 249 | -6.0% | -18% to +6% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 175 | -3.8% | -18% to +11% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 205 | -22.3% | -38% to -7% | 32% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 392 | -11.1% | -23% to +1% | 38% | -2.79% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| TBL @ MTL | Moneyline | TBL moneyline | $10.00 | 2.17 | 52.3% | 44.5% |
| PIT @ STL | Moneyline | STL moneyline | $10.00 | 1.77 | 52.8% | 55.6% |
| WPG @ UTA | Moneyline | UTA moneyline | $10.00 | 1.80 | 59.1% | 54.5% |

Total pretend stake $30.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
