# NHL model report: 2026-12-14 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-14 13:04 UTC · model `20261213-0f4513` · probability source `online_platt` · bankroll $953.48 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-14T13:03:08+00:00 · API credits left: 276*

## Summary

- 5 games · **1 recommended bet(s)** · total stake $3.72 (0.39% of bankroll)

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| BUF @ OTT (14:00 ET) | U. Luukkonen / L. Ullmark (probable) | 57.9% | 62.5% | BUF 2.63 | +4.6% | +10.8% | $3.72 | **BET BUF** |
| FLA @ PHI (19:00 ET) | J. Markstrom / J. Woll (probable) | 49.8% | 44.2% | PHI 2.20 | +5.6% | - | - | no bet |
| EDM @ MTL (19:30 ET) | D. Levi / J. Fowler (probable) | 53.3% | 50.7% | MTL 1.92 | +2.6% | - | - | no bet |
| UTA @ COL (21:00 ET) | K. Vejmelka / M. Blackwood (probable) | 61.0% | 57.7% | COL 1.69 | +3.3% | - | - | no bet |
| VAN @ SJS (22:00 ET) | L. Meriläinen / Y. Askarov (probable) | 61.3% | 67.2% | VAN 2.95 | +5.9% | - | - | no bet |

## Why

**BUF @ OTT (14:00 ET)**: Bet $3.72 (0.39% of bankroll) on BUF at 2.63. The model gives BUF 42.1% vs the market's no-vig 37.5% (edge +4.6%); after shrinking toward the market the working probability is 39.0%, worth +2.5% per $1 at that price.
  - Context: OTT have the clearly better goal differential this season (gap 0.51 goals/game). Goaltending edge to OTT (goals saved above expected). Division/rival game.

**FLA @ PHI (19:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.5% (< 1%)
  - Context: FLA have the clearly better goal differential this season (gap 0.75 goals/game). Goaltending edge to FLA (goals saved above expected).

**EDM @ MTL (19:30 ET)**: No bet: edge +2.6% below the 4% minimum (starting goalie unconfirmed)
  - Context: EDM have the clearly better goal differential this season (gap 0.76 goals/game). MTL are creating the better share of expected goals recently.

**UTA @ COL (21:00 ET)**: No bet: edge +3.3% below the 4% minimum (starting goalie unconfirmed)
  - Context: COL have the clearly better goal differential this season (gap 0.94 goals/game). Goaltending edge to COL (goals saved above expected). Division/rival game.

**VAN @ SJS (22:00 ET)**: No bet: model win probability 38.7% below the 40% confidence floor
  - Context: SJS have the clearly better goal differential this season (gap 0.56 goals/game). SJS are creating the better share of expected goals recently. Goaltending edge to SJS (goals saved above expected). Division/rival game.

## Track record (all logged recommendations that have resolved)

- Resolved games: **525** (bet on 21, passed on 96%); model log loss 0.6609, Brier 0.2344 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (525 games with odds): model log loss 0.6609 vs market 0.6473 (market better)
- Bets: 21 · staked $58.41 · profit $-46.52 · **ROI -79.6%** · win rate 9.5% · avg price 2.42
- Bankroll $953.48 · max drawdown 5.0% · current drawdown 4.7%
- **CLV**: mean -2.04% per $1 (95% CI -2.98% to -1.02%), beat the close on 19% of 21 bets
- ⚠️ 21 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 34.8% | 66 |
| 46.2% | 40.9% | 66 |
| 49.8% | 38.5% | 65 |
| 52.6% | 51.5% | 66 |
| 55.3% | 47.7% | 65 |
| 58.1% | 53.0% | 66 |
| 61.5% | 72.3% | 65 |
| 68.3% | 75.8% | 66 |

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 503 | -3.3% | -12% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 458 | -2.5% | -11% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 259 | -3.5% | -14% to +8% | 58% | - |  |
| `ast_over_control` | 262 | +5.6% | -6% to +18% | 54% | - |  |
| `ast_over_edge` | 193 | -26.3% | -45% to -5% | 25% | - |  |
| `ast_under_edge` | 258 | -4.2% | -13% to +5% | 63% | - |  |
| `edge_1pct` | 76 | -27.9% | -51% to -5% | 33% | -1.77% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 525 | -0.6% | -8% to +7% | 60% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 524 | -7.1% | -14% to -1% | 60% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 503 | -3.7% | -12% to +4% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 525 | -16.9% | -26% to -7% | 39% | -2.72% | $10 on every game where the model sees any positive edge |
| `goal_control` | 262 | +1.0% | -16% to +19% | 35% | - |  |
| `goal_edge` | 148 | -12.4% | -48% to +27% | 14% | - |  |
| `home_ml_control` | 478 | -8.1% | -17% to +0% | 51% | -2.51% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 525 | +4.4% | -3% to +11% | 63% | -2.12% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 36 | -47.6% | -78% to -14% | 22% | -1.76% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 76 | -28.6% | -51% to -4% | 34% | -2.49% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 120 | -3.5% | -20% to +13% | 51% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 64 | -7.1% | -50% to +41% | 22% | - |  |
| `parlay_players3` | 40 | +12.2% | -100% to +215% | 5% | - |  |
| `parlay_top2` | 64 | -55.9% | -87% to -18% | 9% | - |  |
| `parlay_top3` | 64 | -81.4% | -100% to -49% | 3% | - |  |
| `pts_edge` | 395 | -14.4% | -24% to -5% | 46% | - |  |
| `pts_over_control` | 402 | +0.1% | -9% to +9% | 58% | - |  |
| `pts_over_edge` | 344 | -22.2% | -34% to -11% | 36% | - |  |
| `pts_under_edge` | 388 | -6.7% | -16% to +3% | 51% | - |  |
| `puckline_dog_control` | 477 | -6.5% | -13% to +0% | 60% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 168 | -7.8% | -20% to +4% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 233 | -8.6% | -22% to +4% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 115 | -12.7% | -36% to +11% | 32% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 450 | -2.2% | -11% to +7% | 52% | - |  |
| `sog_over_control` | 454 | -3.9% | -13% to +5% | 48% | - |  |
| `sog_over_edge` | 348 | -7.5% | -18% to +3% | 47% | - |  |
| `sog_under_edge` | 411 | -3.1% | -13% to +5% | 52% | - |  |
| `totals_edge` | 292 | -5.9% | -18% to +5% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 205 | -4.6% | -18% to +8% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 251 | -24.3% | -39% to -9% | 31% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 478 | -14.1% | -24% to -4% | 37% | -2.77% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| BUF @ OTT | Moneyline | OTT moneyline | $10.00 | 1.57 | 57.9% | 62.5% |
| FLA @ PHI | Moneyline | FLA moneyline | $10.00 | 1.74 | 50.2% | 55.8% |
| EDM @ MTL | Moneyline | MTL moneyline | $10.00 | 1.92 | 53.3% | 50.7% |
| UTA @ COL | Moneyline | COL moneyline | $10.00 | 1.69 | 61.0% | 57.7% |
| VAN @ SJS | Moneyline | SJS moneyline | $10.00 | 1.47 | 61.3% | 67.2% |

Total pretend stake $50.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
