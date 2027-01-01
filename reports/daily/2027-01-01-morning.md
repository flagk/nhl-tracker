# NHL model report: 2027-01-01 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2027-01-01 13:03 UTC · model `20261231-de7dec` · probability source `online_platt` · bankroll $955.87 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2027-01-01T13:02:37+00:00 · API credits left: 497*

## Summary

- 5 games · **1 recommended bet(s)** · total stake $2.98 (0.31% of bankroll)

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| FLA @ NSH (14:00 ET) | J. Markstrom / J. Saros (probable) | 51.3% | 46.4% | NSH 2.12 | +4.9% | +8.7% | $2.98 | **BET NSH** |
| BOS @ CHI (15:00 ET) | J. Swayman / S. Knight (probable) | 46.0% | 41.9% | CHI 2.30 | +4.1% | - | - | no bet |
| NJD @ ANA (16:00 ET) | C. Hellebuyck / V. Husso (probable) | 46.2% | 43.1% | ANA 2.24 | +3.1% | - | - | no bet |
| PHI @ SJS (16:00 ET) | J. Woll / Y. Askarov (probable) | 48.6% | 50.2% | PHI 1.95 | +1.6% | - | - | no bet |
| MIN @ PIT (18:00 ET) | J. Wallstedt / A. Silovs (probable) | 33.7% | 34.1% | MIN 1.49 | +0.4% | - | - | no bet |

## Why

**FLA @ NSH (14:00 ET)**: Bet $2.98 (0.31% of bankroll) on NSH at 2.12. The model gives NSH 51.3% vs the market's no-vig 46.4% (edge +4.9%); after shrinking toward the market the working probability is 47.8%, worth +1.4% per $1 at that price.

**BOS @ CHI (15:00 ET)**: No bet: expected value after shrinkage toward the market is only -0.5% (< 1%)
  - Context: BOS have the clearly better goal differential this season (gap 1.18 goals/game).

**NJD @ ANA (16:00 ET)**: No bet: edge +3.1% below the 4% minimum (starting goalie unconfirmed)
  - Context: NJD have the clearly better goal differential this season (gap 0.68 goals/game). Goaltending edge to NJD (goals saved above expected).

**PHI @ SJS (16:00 ET)**: No bet: edge +1.6% below the 4% minimum (starting goalie unconfirmed)
  - Context: PHI are creating the better share of expected goals recently.

**MIN @ PIT (18:00 ET)**: No bet: edge +0.4% below the 4% minimum (starting goalie unconfirmed)
  - Context: MIN have the clearly better goal differential this season (gap 0.95 goals/game). PIT is on the second night of a back-to-back. MIN are creating the better share of expected goals recently.

## Track record (all logged recommendations that have resolved)

- Resolved games: **643** (bet on 25, passed on 96%); model log loss 0.6655, Brier 0.2366 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (643 games with odds): model log loss 0.6655 vs market 0.6555 (market better)
- Bets: 25 · staked $71.61 · profit $-44.13 · **ROI -61.6%** · win rate 16.0% · avg price 2.41
- Bankroll $955.87 · max drawdown 5.0% · current drawdown 4.4%
- **CLV**: mean -1.39% per $1 (95% CI -2.51% to -0.08%), beat the close on 24% of 25 bets
- ⚠️ 25 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 37.0% | 81 |
| 46.1% | 43.8% | 80 |
| 49.7% | 43.8% | 80 |
| 52.5% | 51.8% | 81 |
| 55.3% | 48.8% | 80 |
| 58.3% | 55.0% | 80 |
| 61.6% | 66.2% | 80 |
| 68.0% | 76.5% | 81 |

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 537 | -3.4% | -11% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 492 | -2.6% | -12% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +10% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -8% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -44% to -4% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -12% to +6% | 64% | - |  |
| `edge_1pct` | 86 | -23.3% | -45% to -1% | 35% | -1.60% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 560 | -1.2% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 559 | -6.6% | -13% to -0% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 537 | -2.0% | -10% to +7% | 51% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 560 | -16.3% | -25% to -7% | 39% | -2.70% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -15% to +20% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -48% to +29% | 14% | - |  |
| `home_ml_control` | 513 | -7.0% | -15% to +1% | 52% | -2.48% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 560 | +3.4% | -3% to +10% | 62% | -2.11% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 40 | -40.7% | -70% to -5% | 25% | -1.38% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 88 | -25.7% | -47% to -5% | 35% | -2.40% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 128 | -2.1% | -18% to +14% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 79 | -4.7% | -42% to +36% | 23% | - |  |
| `parlay_players3` | 42 | +15.5% | -100% to +209% | 7% | - |  |
| `parlay_top2` | 69 | -59.1% | -88% to -25% | 9% | - |  |
| `parlay_top3` | 69 | -82.7% | -100% to -53% | 3% | - |  |
| `pts_edge` | 433 | -11.9% | -21% to -3% | 47% | - |  |
| `pts_over_control` | 442 | +0.5% | -8% to +9% | 59% | - |  |
| `pts_over_edge` | 369 | -20.6% | -32% to -9% | 37% | - |  |
| `pts_under_edge` | 426 | -4.3% | -13% to +5% | 52% | - |  |
| `puckline_dog_control` | 512 | -6.0% | -13% to +1% | 61% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 183 | -7.7% | -20% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 255 | -9.7% | -23% to +3% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 124 | -15.0% | -36% to +8% | 31% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 490 | -1.0% | -10% to +7% | 52% | - |  |
| `sog_over_control` | 494 | -2.8% | -12% to +6% | 49% | - |  |
| `sog_over_edge` | 379 | -5.7% | -16% to +4% | 47% | - |  |
| `sog_under_edge` | 451 | -1.4% | -10% to +7% | 53% | - |  |
| `totals_edge` | 315 | -4.1% | -15% to +7% | 50% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 222 | -3.1% | -16% to +10% | 50% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 270 | -22.6% | -37% to -9% | 31% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 513 | -12.9% | -23% to -3% | 37% | -2.78% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| FLA @ NSH | Moneyline | NSH moneyline | $10.00 | 2.12 | 51.3% | 46.4% |
| BOS @ CHI | Moneyline | BOS moneyline | $10.00 | 1.68 | 54.0% | 58.1% |
| NJD @ ANA | Moneyline | NJD moneyline | $10.00 | 1.71 | 53.8% | 56.9% |
| PHI @ SJS | Moneyline | PHI moneyline | $10.00 | 1.95 | 51.4% | 49.8% |
| MIN @ PIT | Moneyline | MIN moneyline | $10.00 | 1.49 | 66.3% | 65.9% |

Total pretend stake $50.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
