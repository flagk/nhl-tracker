# NHL model report: 2026-11-30 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-11-30 13:05 UTC · model `20261129-a6ef78` · probability source `online_platt` · bankroll $971.84 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-11-30T13:04:17+00:00 · API credits left: 86*

## Summary

- 6 games · **1 recommended bet(s)** · total stake $3.39 (0.35% of bankroll)

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| OTT @ NSH (13:00 ET) | L. Ullmark / J. Saros (probable) | 47.6% | 44.2% | NSH 2.22 | +3.3% | - | - | no bet |
| CAR @ NYR (19:00 ET) | P. Kochetkov / D. Garand (probable) | 38.1% | 34.6% | NYR 2.81 | +3.5% | - | - | no bet |
| CBJ @ PIT (19:00 ET) | C. Talbot / A. Silovs (probable) | 55.7% | 51.8% | PIT 1.87 | +3.9% | - | - | no bet |
| PHI @ TOR (19:30 ET) | J. Woll / S. Bobrovsky (probable) | 48.3% | 55.9% | PHI 2.23 | +7.5% | +15.2% | $3.39 | **BET PHI** |
| CHI @ WPG (19:30 ET) | S. Knight / S. Skinner (probable) | 64.8% | 71.8% | CHI 3.50 | +7.0% | - | - | no bet |
| MTL @ UTA (21:30 ET) | J. Fowler / K. Vejmelka (probable) | 55.7% | 50.3% | UTA 1.91 | +5.4% | - | - | no bet |

## Why

**OTT @ NSH (13:00 ET)**: No bet: edge +3.3% below the 4% minimum (starting goalie unconfirmed)
  - Context: OTT have the clearly better goal differential this season (gap 0.26 goals/game). OTT are creating the better share of expected goals recently.

**CAR @ NYR (19:00 ET)**: No bet: edge +3.5% below the 4% minimum (starting goalie unconfirmed); model win probability 38.1% below the 40% confidence floor
  - Context: CAR have the clearly better goal differential this season (gap 1.30 goals/game). CAR are creating the better share of expected goals recently. Division/rival game.

**CBJ @ PIT (19:00 ET)**: No bet: edge +3.9% below the 4% minimum (starting goalie unconfirmed)
  - Context: PIT are creating the better share of expected goals recently. Goaltending edge to CBJ (goals saved above expected). Division/rival game.

**PHI @ TOR (19:30 ET)**: Bet $3.39 (0.35% of bankroll) on PHI at 2.23. The model gives PHI 51.7% vs the market's no-vig 44.1% (edge +7.5%); after shrinking toward the market the working probability is 45.6%, worth +1.7% per $1 at that price.

**CHI @ WPG (19:30 ET)**: No bet: model win probability 35.2% below the 40% confidence floor
  - Context: WPG have the clearly better goal differential this season (gap 0.69 goals/game). CHI is on the second night of a back-to-back. WPG are creating the better share of expected goals recently. Division/rival game.

**MTL @ UTA (21:30 ET)**: No bet: expected value after shrinkage toward the market is only -1.1% (< 1%)
  - Context: UTA are creating the better share of expected goals recently. Goaltending edge to MTL (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **424** (bet on 12, passed on 97%); model log loss 0.6681, Brier 0.2378 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (424 games with odds): model log loss 0.6681 vs market 0.6555 (market better)
- Bets: 12 · staked $33.04 · profit $-28.16 · **ROI -85.2%** · win rate 8.3% · avg price 2.48
- Bankroll $971.84 · max drawdown 2.8% · current drawdown 2.8%
- **CLV**: mean -2.06% per $1 (95% CI -3.31% to -0.57%), beat the close on 8% of 12 bets
- ⚠️ 12 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.7% | 43.4% | 53 |
| 46.9% | 37.7% | 53 |
| 50.1% | 39.6% | 53 |
| 52.7% | 56.6% | 53 |
| 55.3% | 41.5% | 53 |
| 58.1% | 54.7% | 53 |
| 61.5% | 71.7% | 53 |
| 68.3% | 73.6% | 53 |

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 408 | -3.9% | -13% to +6% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 363 | -1.5% | -12% to +8% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 158 | -8.6% | -22% to +5% | 56% | - |  |
| `ast_over_control` | 159 | +7.8% | -7% to +23% | 56% | - |  |
| `ast_over_edge` | 130 | -17.9% | -42% to +8% | 28% | - |  |
| `ast_under_edge` | 157 | -9.4% | -21% to +3% | 60% | - |  |
| `edge_1pct` | 53 | -20.8% | -50% to +9% | 36% | -1.38% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 424 | -2.9% | -11% to +5% | 58% | -2.06% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 423 | -3.9% | -11% to +3% | 63% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 408 | -4.7% | -14% to +4% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 424 | -14.8% | -25% to -5% | 40% | -2.66% | $10 on every game where the model sees any positive edge |
| `goal_control` | 160 | +0.9% | -20% to +22% | 36% | - |  |
| `goal_edge` | 99 | -12.7% | -57% to +38% | 14% | - |  |
| `home_ml_control` | 377 | -6.2% | -16% to +3% | 52% | -2.59% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 424 | +2.1% | -6% to +10% | 61% | -2.10% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 27 | -37.0% | -74% to +5% | 26% | -1.67% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 53 | -21.8% | -49% to +6% | 38% | -2.35% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 86 | -9.7% | -29% to +10% | 48% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 50 | +1.5% | -47% to +54% | 24% | - |  |
| `parlay_players3` | 29 | -70.3% | -100% to -11% | 3% | - |  |
| `parlay_top2` | 50 | -65.0% | -94% to -26% | 8% | - |  |
| `parlay_top3` | 50 | -93.8% | -100% to -81% | 2% | - |  |
| `pts_edge` | 294 | -18.9% | -30% to -8% | 43% | - |  |
| `pts_over_control` | 299 | -0.1% | -10% to +10% | 58% | - |  |
| `pts_over_edge` | 252 | -21.2% | -35% to -7% | 36% | - |  |
| `pts_under_edge` | 289 | -10.3% | -21% to +1% | 49% | - |  |
| `puckline_dog_control` | 376 | -3.1% | -11% to +5% | 63% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 126 | -1.5% | -15% to +12% | 63% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 179 | -8.2% | -22% to +7% | 49% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 90 | -19.5% | -46% to +6% | 30% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 349 | -5.5% | -15% to +5% | 50% | - |  |
| `sog_over_control` | 352 | +1.7% | -9% to +12% | 51% | - |  |
| `sog_over_edge` | 256 | -12.9% | -25% to -0% | 45% | - |  |
| `sog_under_edge` | 308 | -5.6% | -17% to +5% | 51% | - |  |
| `totals_edge` | 239 | -6.8% | -19% to +6% | 48% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 169 | -3.8% | -18% to +11% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 197 | -22.0% | -38% to -5% | 32% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 377 | -10.1% | -21% to +2% | 38% | -2.82% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| OTT @ NSH | Moneyline | OTT moneyline | $10.00 | 1.78 | 52.4% | 55.8% |
| CAR @ NYR | Moneyline | CAR moneyline | $10.00 | 1.50 | 61.9% | 65.4% |
| CBJ @ PIT | Moneyline | PIT moneyline | $10.00 | 1.87 | 55.7% | 51.8% |
| PHI @ TOR | Moneyline | PHI moneyline | $10.00 | 2.23 | 51.7% | 44.1% |
| CHI @ WPG | Moneyline | WPG moneyline | $10.00 | 1.36 | 64.8% | 71.8% |
| MTL @ UTA | Moneyline | UTA moneyline | $10.00 | 1.91 | 55.7% | 50.3% |

Total pretend stake $60.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
