# NHL model report: 2026-11-30 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-11-30 15:02 UTC · model `20261129-a6ef78` · probability source `online_platt` · bankroll $971.84 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-11-30T15:01:47+00:00 · API credits left: 83*

*Player props: 0 game(s) priced; **unavailable**: only 83 odds credits left: player prices skipped to protect moneylines*

## Summary

- 6 games · **2 recommended bet(s)** · total stake $5.02 (0.52% of bankroll)

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| OTT @ NSH (13:00 ET) | L. Ullmark / J. Saros (probable) | 47.6% | 43.8% | NSH 2.23 | +3.8% | - | - | no bet |
| CAR @ NYR (19:00 ET) | P. Kochetkov / D. Garand (probable) | 38.1% | 34.5% | NYR 2.81 | +3.6% | - | - | no bet |
| CBJ @ PIT (19:00 ET) | C. Talbot / A. Silovs (probable) | 55.7% | 51.2% | PIT 1.92 | +4.5% | +7.0% | $2.89 | **BET PIT** |
| PHI @ TOR (19:30 ET) | J. Woll / S. Bobrovsky (probable) | 48.3% | 55.5% | PHI 2.20 | +7.2% | +13.6% | $2.13 | **BET PHI** |
| CHI @ WPG (19:30 ET) | S. Knight / S. Skinner (probable) | 64.8% | 71.5% | CHI 3.50 | +6.6% | - | - | no bet |
| MTL @ UTA (21:30 ET) | J. Fowler / K. Vejmelka (probable) | 55.7% | 50.3% | UTA 1.91 | +5.4% | - | - | no bet |

## Why

**OTT @ NSH (13:00 ET)**: No bet: edge +3.8% below the 4% minimum (starting goalie unconfirmed)
  - Context: OTT have the clearly better goal differential this season (gap 0.26 goals/game). OTT are creating the better share of expected goals recently.

**CAR @ NYR (19:00 ET)**: No bet: edge +3.6% below the 4% minimum (starting goalie unconfirmed); model win probability 38.1% below the 40% confidence floor
  - Context: CAR have the clearly better goal differential this season (gap 1.30 goals/game). CAR are creating the better share of expected goals recently. Division/rival game.

**CBJ @ PIT (19:00 ET)**: Bet $2.89 (0.30% of bankroll) on PIT at 1.92. The model gives PIT 55.7% vs the market's no-vig 51.2% (edge +4.5%); after shrinking toward the market the working probability is 52.7%, worth +1.1% per $1 at that price.
  - Context: PIT are creating the better share of expected goals recently. Goaltending edge to CBJ (goals saved above expected). Division/rival game.

**PHI @ TOR (19:30 ET)**: Bet $2.13 (0.22% of bankroll) on PHI at 2.20. The model gives PHI 51.7% vs the market's no-vig 44.5% (edge +7.2%); after shrinking toward the market the working probability is 45.9%, worth +1.1% per $1 at that price.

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

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| CHI @ WPG (19:30 ET) | Puck line | CHI +1.5 | 59.4% | 50.2% | +9.2 pts | +15.8% | 1.95 |
| MTL @ UTA (21:30 ET) | Total | Under 6.5 | 55.3% | 49.5% | +5.8 pts | +7.2% | 1.94 |
| PHI @ TOR (19:30 ET) | Puck line | PHI +1.5 | 72.0% | 66.6% | +5.4 pts | +6.5% | 1.48 |
| CAR @ NYR (19:00 ET) | Puck line | CAR -1.5 | 47.6% | 42.6% | +5.0 pts | +9.5% | 2.30 |
| OTT @ NSH (13:00 ET) | Total | Over 5.5 | 58.5% | 53.8% | +4.7 pts | +5.9% | 1.81 |
| MTL @ UTA (21:30 ET) | Puck line | UTA -1.5 | 33.7% | 29.7% | +4.0 pts | +7.7% | 3.20 |
| CBJ @ PIT (19:00 ET) | Total | Under 6.5 | 55.4% | 52.7% | +2.7 pts | +1.3% | 1.83 |
| CBJ @ PIT (19:00 ET) | Puck line | PIT -1.5 | 33.1% | 30.5% | +2.6 pts | +3.2% | 3.12 |
| CAR @ NYR (19:00 ET) | Total | Over 6 | 52.8% | 51.5% | +1.3 pts | -0.6% | 1.88 |
| OTT @ NSH (13:00 ET) | Puck line | OTT -1.5 | 34.5% | 33.1% | +1.3 pts | -0.7% | 2.88 |
| PHI @ TOR (19:30 ET) | Total | Over 6 | 51.8% | 50.9% | +0.9 pts | -0.9% | 1.91 |
| CHI @ WPG (19:30 ET) | Total | Under 6 | 48.2% | 47.5% | +0.6 pts | -1.5% | 2.04 |
| CHI @ WPG (19:30 ET) | Total | Over 6 | 51.8% | 52.5% | -0.6 pts | -4.5% | 1.83 |
| PHI @ TOR (19:30 ET) | Total | Under 6 | 48.2% | 49.1% | -0.9 pts | -4.0% | 1.98 |
| OTT @ NSH (13:00 ET) | Puck line | NSH +1.5 | 65.5% | 66.9% | -1.3 pts | -3.0% | 1.48 |
| CAR @ NYR (19:00 ET) | Total | Under 6 | 47.2% | 48.5% | -1.3 pts | -5.0% | 2.00 |
| CBJ @ PIT (19:00 ET) | Puck line | CBJ +1.5 | 66.9% | 69.5% | -2.6 pts | -5.7% | 1.41 |
| CBJ @ PIT (19:00 ET) | Total | Over 6.5 | 44.6% | 47.3% | -2.7 pts | -8.0% | 2.06 |
| MTL @ UTA (21:30 ET) | Puck line | MTL +1.5 | 66.3% | 70.3% | -4.0 pts | -7.1% | 1.40 |
| OTT @ NSH (13:00 ET) | Total | Under 5.5 | 41.5% | 46.2% | -4.7 pts | -12.0% | 2.12 |
| CAR @ NYR (19:00 ET) | Puck line | NYR +1.5 | 52.4% | 57.4% | -5.0 pts | -10.4% | 1.71 |
| PHI @ TOR (19:30 ET) | Puck line | TOR -1.5 | 28.0% | 33.4% | -5.4 pts | -18.8% | 2.90 |
| MTL @ UTA (21:30 ET) | Total | Over 6.5 | 44.7% | 50.5% | -5.8 pts | -14.6% | 1.91 |
| CHI @ WPG (19:30 ET) | Puck line | WPG -1.5 | 40.6% | 49.8% | -9.2 pts | -20.8% | 1.95 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 408 | -3.9% | -13% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 363 | -1.5% | -12% to +8% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 158 | -8.6% | -22% to +5% | 56% | - |  |
| `ast_over_control` | 159 | +7.8% | -7% to +22% | 56% | - |  |
| `ast_over_edge` | 130 | -17.9% | -41% to +8% | 28% | - |  |
| `ast_under_edge` | 157 | -9.4% | -22% to +2% | 60% | - |  |
| `edge_1pct` | 53 | -20.8% | -49% to +8% | 36% | -1.38% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 424 | -2.9% | -12% to +5% | 58% | -2.06% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 423 | -3.9% | -11% to +3% | 63% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 408 | -4.7% | -14% to +4% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 424 | -14.8% | -25% to -4% | 40% | -2.66% | $10 on every game where the model sees any positive edge |
| `goal_control` | 160 | +0.9% | -19% to +22% | 36% | - |  |
| `goal_edge` | 99 | -12.7% | -55% to +36% | 14% | - |  |
| `home_ml_control` | 377 | -6.2% | -16% to +4% | 52% | -2.59% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 424 | +2.1% | -6% to +10% | 61% | -2.10% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 27 | -37.0% | -74% to +5% | 26% | -1.67% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 53 | -21.8% | -50% to +8% | 38% | -2.35% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 86 | -9.7% | -29% to +10% | 48% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 50 | +1.5% | -47% to +54% | 24% | - |  |
| `parlay_players3` | 29 | -70.3% | -100% to -11% | 3% | - |  |
| `parlay_top2` | 50 | -65.0% | -94% to -26% | 8% | - |  |
| `parlay_top3` | 50 | -93.8% | -100% to -81% | 2% | - |  |
| `pts_edge` | 294 | -18.9% | -30% to -8% | 43% | - |  |
| `pts_over_control` | 299 | -0.1% | -10% to +11% | 58% | - |  |
| `pts_over_edge` | 252 | -21.2% | -35% to -7% | 36% | - |  |
| `pts_under_edge` | 289 | -10.3% | -20% to +0% | 49% | - |  |
| `puckline_dog_control` | 376 | -3.1% | -11% to +5% | 63% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 126 | -1.5% | -15% to +12% | 63% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 179 | -8.2% | -23% to +7% | 49% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 90 | -19.5% | -44% to +6% | 30% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 349 | -5.5% | -15% to +5% | 50% | - |  |
| `sog_over_control` | 352 | +1.7% | -9% to +13% | 51% | - |  |
| `sog_over_edge` | 256 | -12.9% | -26% to -1% | 45% | - |  |
| `sog_under_edge` | 308 | -5.6% | -16% to +5% | 51% | - |  |
| `totals_edge` | 239 | -6.8% | -19% to +6% | 48% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 169 | -3.8% | -18% to +11% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 197 | -22.0% | -38% to -5% | 32% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 377 | -10.1% | -22% to +2% | 38% | -2.82% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| OTT @ NSH | Moneyline | OTT moneyline | $10.00 | 1.74 | 52.4% | 56.2% |
| CAR @ NYR | Moneyline | CAR moneyline | $10.00 | 1.49 | 61.9% | 65.5% |
| CBJ @ PIT | Moneyline | PIT moneyline | $10.00 | 1.92 | 55.7% | 51.2% |
| PHI @ TOR | Moneyline | PHI moneyline | $10.00 | 2.20 | 51.7% | 44.5% |
| CHI @ WPG | Moneyline | WPG moneyline | $10.00 | 1.38 | 64.8% | 71.5% |
| MTL @ UTA | Moneyline | UTA moneyline | $10.00 | 1.91 | 55.7% | 50.3% |
| OTT @ NSH | Total | Over 5.5 | $10.00 | 1.81 | 58.5% | 53.8% |
| CAR @ NYR | Total | Over 6 | $10.00 | 1.88 | 52.8% | 51.5% |
| CBJ @ PIT | Total | Under 6.5 | $10.00 | 1.83 | 55.4% | 52.7% |
| PHI @ TOR | Total | Over 6 | $10.00 | 1.91 | 51.8% | 50.9% |
| CHI @ WPG | Total | Over 6 | $10.00 | 1.83 | 51.8% | 52.5% |
| MTL @ UTA | Total | Under 6.5 | $10.00 | 1.94 | 55.3% | 49.5% |
| OTT @ NSH | Puck line | NSH +1.5 | $10.00 | 1.48 | 65.5% | 66.9% |
| CAR @ NYR | Puck line | NYR +1.5 | $10.00 | 1.71 | 52.4% | 57.4% |
| CBJ @ PIT | Puck line | CBJ +1.5 | $10.00 | 1.41 | 66.9% | 69.5% |
| PHI @ TOR | Puck line | PHI +1.5 | $10.00 | 1.48 | 72.0% | 66.6% |
| CHI @ WPG | Puck line | CHI +1.5 | $10.00 | 1.95 | 59.4% | 50.2% |
| MTL @ UTA | Puck line | MTL +1.5 | $10.00 | 1.40 | 66.3% | 70.3% |

Total pretend stake $180.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
