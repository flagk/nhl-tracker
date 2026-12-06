# NHL model report: 2026-12-06 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-06 13:04 UTC · model `20261205-6f76ad` · probability source `online_platt` · bankroll $955.24 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-06T13:03:00+00:00 · API credits left: 403*

## Summary

- 6 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| SJS @ PIT (15:00 ET) | Y. Askarov / A. Silovs (probable) | 53.1% | 55.7% | SJS 2.21 | +2.6% | - | - | no bet |
| NSH @ STL (17:00 ET) | J. Saros / J. Hofer (probable) | 56.6% | 58.3% | NSH 2.33 | +1.8% | - | - | no bet |
| OTT @ MTL (19:00 ET) | L. Ullmark / J. Fowler (probable) | 48.8% | 52.0% | OTT 2.05 | +3.2% | - | - | no bet |
| EDM @ CHI (19:00 ET) | D. Levi / S. Knight (probable) | 38.6% | 33.3% | CHI 2.90 | +5.3% | - | - | no bet |
| WPG @ ANA (20:00 ET) | S. Skinner / L. Dostal (probable) | 59.2% | 57.2% | ANA 1.71 | +2.0% | - | - | no bet |
| BUF @ SEA (20:00 ET) | U. Luukkonen / J. Daccord (probable) | 44.4% | 40.3% | SEA 2.42 | +4.1% | - | - | no bet |

## Why

**SJS @ PIT (15:00 ET)**: No bet: edge +2.6% below the 4% minimum (starting goalie unconfirmed)
  - Context: PIT have the clearly better goal differential this season (gap 0.56 goals/game). PIT is on the second night of a back-to-back. PIT are creating the better share of expected goals recently.

**NSH @ STL (17:00 ET)**: No bet: edge +1.8% below the 4% minimum (starting goalie unconfirmed)
  - Context: NSH is on the second night of a back-to-back. Division/rival game.

**OTT @ MTL (19:00 ET)**: No bet: edge +3.2% below the 4% minimum (starting goalie unconfirmed)
  - Context: OTT have the clearly better goal differential this season (gap 0.38 goals/game). MTL and OTT are on the second night of a back-to-back. OTT are creating the better share of expected goals recently. Division/rival game.

**EDM @ CHI (19:00 ET)**: No bet: model win probability 38.6% below the 40% confidence floor
  - Context: EDM have the clearly better goal differential this season (gap 1.46 goals/game). EDM are creating the better share of expected goals recently.

**WPG @ ANA (20:00 ET)**: No bet: edge +2.0% below the 4% minimum (starting goalie unconfirmed)
  - Context: WPG is on the second night of a back-to-back. Goaltending edge to WPG (goals saved above expected).

**BUF @ SEA (20:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.9% (< 1%)
  - Context: BUF have the clearly better goal differential this season (gap 0.27 goals/game). BUF are creating the better share of expected goals recently.

## Track record (all logged recommendations that have resolved)

- Resolved games: **470** (bet on 18, passed on 96%); model log loss 0.6646, Brier 0.2361 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (470 games with odds): model log loss 0.6646 vs market 0.6518 (market better)
- Bets: 18 · staked $49.64 · profit $-44.76 · **ROI -90.2%** · win rate 5.6% · avg price 2.46
- Bankroll $955.24 · max drawdown 4.5% · current drawdown 4.5%
- **CLV**: mean -2.07% per $1 (95% CI -3.10% to -0.90%), beat the close on 17% of 18 bets
- ⚠️ 18 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 40.7% | 59 |
| 46.5% | 33.9% | 59 |
| 49.8% | 41.4% | 58 |
| 52.6% | 54.2% | 59 |
| 55.2% | 42.4% | 59 |
| 58.1% | 55.2% | 58 |
| 61.5% | 72.9% | 59 |
| 68.2% | 72.9% | 59 |

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 451 | -4.5% | -13% to +4% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 406 | -0.9% | -10% to +8% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 197 | -2.8% | -16% to +10% | 58% | - |  |
| `ast_over_control` | 198 | +5.5% | -7% to +20% | 54% | - |  |
| `ast_over_edge` | 155 | -17.9% | -39% to +5% | 28% | - |  |
| `ast_under_edge` | 196 | -7.8% | -19% to +3% | 61% | - |  |
| `edge_1pct` | 65 | -32.7% | -57% to -6% | 31% | -1.67% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 470 | -0.8% | -8% to +7% | 59% | -2.06% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 469 | -6.1% | -13% to +1% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 451 | -5.8% | -15% to +3% | 49% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 470 | -16.3% | -26% to -7% | 39% | -2.70% | $10 on every game where the model sees any positive edge |
| `goal_control` | 199 | -3.4% | -21% to +16% | 34% | - |  |
| `goal_edge` | 125 | -13.3% | -54% to +31% | 14% | - |  |
| `home_ml_control` | 423 | -7.9% | -17% to +2% | 51% | -2.55% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 470 | +4.0% | -4% to +11% | 62% | -2.11% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 33 | -48.5% | -80% to -9% | 21% | -1.75% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 64 | -26.0% | -50% to -1% | 36% | -2.55% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 102 | -9.0% | -27% to +10% | 48% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 56 | -9.4% | -51% to +39% | 21% | - |  |
| `parlay_players3` | 34 | +32.0% | -100% to +245% | 6% | - |  |
| `parlay_top2` | 56 | -49.6% | -84% to -7% | 11% | - |  |
| `parlay_top3` | 56 | -78.7% | -100% to -42% | 4% | - |  |
| `pts_edge` | 334 | -14.3% | -25% to -3% | 46% | - |  |
| `pts_over_control` | 339 | -2.6% | -12% to +7% | 57% | - |  |
| `pts_over_edge` | 291 | -20.2% | -33% to -7% | 36% | - |  |
| `pts_under_edge` | 329 | -7.3% | -17% to +3% | 51% | - |  |
| `puckline_dog_control` | 422 | -5.0% | -12% to +2% | 61% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 145 | -6.6% | -19% to +6% | 59% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 205 | -6.9% | -21% to +8% | 49% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 103 | -11.0% | -36% to +15% | 33% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 388 | -3.3% | -13% to +6% | 51% | - |  |
| `sog_over_control` | 391 | -4.3% | -14% to +6% | 48% | - |  |
| `sog_over_edge` | 294 | -9.8% | -22% to +2% | 46% | - |  |
| `sog_under_edge` | 348 | -3.3% | -13% to +7% | 52% | - |  |
| `totals_edge` | 265 | -7.3% | -19% to +5% | 48% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 186 | -4.4% | -18% to +9% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 223 | -22.7% | -38% to -7% | 31% | -2.88% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 423 | -12.9% | -24% to -2% | 37% | -2.79% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| SJS @ PIT | Moneyline | PIT moneyline | $10.00 | 1.75 | 53.1% | 55.7% |
| NSH @ STL | Moneyline | STL moneyline | $10.00 | 1.67 | 56.6% | 58.3% |
| OTT @ MTL | Moneyline | OTT moneyline | $10.00 | 2.05 | 51.2% | 48.0% |
| EDM @ CHI | Moneyline | EDM moneyline | $10.00 | 1.47 | 61.4% | 66.7% |
| WPG @ ANA | Moneyline | ANA moneyline | $10.00 | 1.71 | 59.2% | 57.2% |
| BUF @ SEA | Moneyline | BUF moneyline | $10.00 | 1.65 | 55.6% | 59.7% |

Total pretend stake $60.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
