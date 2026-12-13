# NHL model report: 2026-12-13 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-13 13:05 UTC · model `20261212-5fbc0c` · probability source `online_platt` · bankroll $950.22 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-13T13:04:20+00:00 · API credits left: 288*

## Summary

- 4 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| BOS @ CAR (13:00 ET) | J. Swayman / P. Kochetkov (probable) | 71.6% | 78.4% | BOS 4.40 | +6.8% | - | - | no bet |
| CBJ @ NYR (18:00 ET) | C. Talbot / D. Garand (probable) | 58.8% | 56.2% | NYR 1.74 | +2.5% | - | - | no bet |
| ANA @ TOR (19:00 ET) | L. Dostal / A. Stolarz (probable) | 52.4% | 54.2% | ANA 2.12 | +1.8% | - | - | no bet |
| TBL @ STL (20:00 ET) | A. Vasilevskiy / J. Hofer (probable) | 41.7% | 46.3% | TBL 1.82 | +4.6% | - | - | no bet |

## Why

**BOS @ CAR (13:00 ET)**: No bet: model win probability 28.4% below the 40% confidence floor; price 4.40 above the 4.0 long-shot cap
  - Context: CAR have the clearly better goal differential this season (gap 1.04 goals/game). BOS is on the second night of a back-to-back. CAR are creating the better share of expected goals recently.

**CBJ @ NYR (18:00 ET)**: No bet: edge +2.5% below the 4% minimum (starting goalie unconfirmed)
  - Context: CBJ is on the second night of a back-to-back. Division/rival game.

**ANA @ TOR (19:00 ET)**: No bet: edge +1.8% below the 4% minimum (starting goalie unconfirmed)
  - Context: TOR and ANA are on the second night of a back-to-back. Goaltending edge to TOR (goals saved above expected).

**TBL @ STL (20:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.3% (< 1%)
  - Context: STL and TBL are on the second night of a back-to-back. TBL are creating the better share of expected goals recently. Goaltending edge to TBL (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **521** (bet on 20, passed on 96%); model log loss 0.6619, Brier 0.2348 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (521 games with odds): model log loss 0.6619 vs market 0.6478 (market better)
- Bets: 20 · staked $54.66 · profit $-49.78 · **ROI -91.1%** · win rate 5.0% · avg price 2.44
- Bankroll $950.22 · max drawdown 5.0% · current drawdown 5.0%
- **CLV**: mean -1.98% per $1 (95% CI -2.95% to -0.94%), beat the close on 20% of 20 bets
- ⚠️ 20 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 36.4% | 66 |
| 46.3% | 40.0% | 65 |
| 49.8% | 38.5% | 65 |
| 52.6% | 52.3% | 65 |
| 55.3% | 47.7% | 65 |
| 58.1% | 52.3% | 65 |
| 61.5% | 72.3% | 65 |
| 68.2% | 75.4% | 65 |

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 500 | -3.1% | -12% to +6% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 455 | -2.7% | -12% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 251 | -2.4% | -14% to +9% | 59% | - |  |
| `ast_over_control` | 254 | +6.4% | -6% to +19% | 54% | - |  |
| `ast_over_edge` | 187 | -23.9% | -43% to -4% | 26% | - |  |
| `ast_under_edge` | 250 | -4.1% | -14% to +5% | 63% | - |  |
| `edge_1pct` | 74 | -30.9% | -53% to -6% | 31% | -1.72% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 521 | -0.8% | -8% to +6% | 60% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 520 | -7.3% | -14% to -1% | 60% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 500 | -3.9% | -12% to +4% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 521 | -17.3% | -27% to -8% | 39% | -2.70% | $10 on every game where the model sees any positive edge |
| `goal_control` | 254 | +1.7% | -16% to +19% | 36% | - |  |
| `goal_edge` | 147 | -11.8% | -49% to +30% | 14% | - |  |
| `home_ml_control` | 474 | -7.9% | -16% to +1% | 51% | -2.52% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 521 | +4.3% | -3% to +11% | 63% | -2.12% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 35 | -51.4% | -82% to -16% | 20% | -1.71% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 75 | -30.2% | -52% to -7% | 33% | -2.48% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 120 | -3.5% | -20% to +13% | 51% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 63 | -5.6% | -49% to +40% | 22% | - |  |
| `parlay_players3` | 40 | +12.2% | -100% to +216% | 5% | - |  |
| `parlay_top2` | 63 | -55.2% | -86% to -17% | 10% | - |  |
| `parlay_top3` | 63 | -81.1% | -100% to -48% | 3% | - |  |
| `pts_edge` | 387 | -13.6% | -23% to -3% | 46% | - |  |
| `pts_over_control` | 394 | +0.9% | -8% to +9% | 58% | - |  |
| `pts_over_edge` | 337 | -20.6% | -33% to -9% | 37% | - |  |
| `pts_under_edge` | 380 | -6.7% | -17% to +3% | 51% | - |  |
| `puckline_dog_control` | 473 | -6.3% | -13% to +0% | 60% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 166 | -7.6% | -19% to +4% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 230 | -9.4% | -23% to +4% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 114 | -14.7% | -37% to +9% | 32% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 443 | -2.9% | -12% to +6% | 51% | - |  |
| `sog_over_control` | 446 | -4.4% | -14% to +5% | 48% | - |  |
| `sog_over_edge` | 344 | -7.6% | -18% to +4% | 47% | - |  |
| `sog_under_edge` | 403 | -3.5% | -13% to +5% | 52% | - |  |
| `totals_edge` | 292 | -5.9% | -18% to +5% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 204 | -5.0% | -18% to +8% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 250 | -24.0% | -38% to -9% | 31% | -2.81% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 474 | -13.9% | -24% to -3% | 37% | -2.76% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| BOS @ CAR | Moneyline | CAR moneyline | $10.00 | 1.25 | 71.6% | 78.4% |
| CBJ @ NYR | Moneyline | NYR moneyline | $10.00 | 1.74 | 58.8% | 56.2% |
| ANA @ TOR | Moneyline | TOR moneyline | $10.00 | 1.81 | 52.4% | 54.2% |
| TBL @ STL | Moneyline | TBL moneyline | $10.00 | 1.82 | 58.3% | 53.7% |

Total pretend stake $40.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
