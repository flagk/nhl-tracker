# NHL model report: 2026-12-18 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-18 15:05 UTC · model `20261217-efd12d` · probability source `online_platt` · bankroll $962.57 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: ALERT.** recent log loss worse than elo baseline by 0.0183 (>2 SE); feature drift: h_early_w. Recommendations are suspended.

*Odds snapshot: 2026-12-18T15:03:03+00:00 · API credits left: 215*

*Player props: 1 game(s) priced*

## Summary

- 8 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| CHI @ OTT (13:00 ET) | S. Knight / L. Ullmark (probable) | 68.5% | 76.5% | CHI 4.03 | +8.0% | - | - | no bet |
| NSH @ NYR (19:00 ET) | J. Saros / D. Garand (probable) | 49.5% | 49.3% | NYR 1.96 | +0.2% | - | - | no bet |
| DET @ PHI (19:00 ET) | D. Tarasov / J. Woll (probable) | 60.0% | 60.2% | DET 2.43 | +0.3% | - | - | no bet |
| SEA @ PIT (19:00 ET) | J. Daccord / S. Murashov (probable) | 60.0% | 63.6% | SEA 2.66 | +3.6% | - | - | no bet |
| MTL @ BUF (19:30 ET) | J. Fowler / U. Luukkonen (probable) | 50.5% | 47.3% | BUF 2.07 | +3.2% | - | - | no bet |
| ANA @ MIN (20:00 ET) | L. Dostal / J. Wallstedt (probable) | 62.1% | 62.8% | ANA 2.60 | +0.6% | - | - | no bet |
| CAR @ COL (21:00 ET) | P. Kochetkov / M. Blackwood (probable) | 52.5% | 48.0% | COL 2.02 | +4.5% | - | - | no bet |
| NYI @ VGK (22:00 ET) | I. Sorokin / A. Hill (probable) | 62.3% | 62.0% | VGK 1.61 | +0.3% | - | - | no bet |

## Why

**CHI @ OTT (13:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: OTT have the clearly better goal differential this season (gap 1.53 goals/game). OTT are creating the better share of expected goals recently. Goaltending edge to OTT (goals saved above expected).

**NSH @ NYR (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: NSH have the clearly better goal differential this season (gap 0.26 goals/game).

**DET @ PHI (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: DET is on the second night of a back-to-back.

**SEA @ PIT (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: PIT and SEA are on the second night of a back-to-back. PIT are creating the better share of expected goals recently.

**MTL @ BUF (19:30 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: Goaltending edge to MTL (goals saved above expected). Division/rival game.

**ANA @ MIN (20:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: MIN have the clearly better goal differential this season (gap 0.77 goals/game). MIN are creating the better share of expected goals recently. Goaltending edge to MIN (goals saved above expected).

**CAR @ COL (21:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: CAR have the clearly better goal differential this season (gap 0.59 goals/game). CAR is on the second night of a back-to-back. Goaltending edge to CAR (goals saved above expected).

**NYI @ VGK (22:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: VGK have the clearly better goal differential this season (gap 0.38 goals/game). VGK are creating the better share of expected goals recently. Goaltending edge to NYI (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **553** (bet on 23, passed on 96%); model log loss 0.6622, Brier 0.2350 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (553 games with odds): model log loss 0.6622 vs market 0.6500 (market better)
- Bets: 23 · staked $64.91 · profit $-37.43 · **ROI -57.7%** · win rate 17.4% · avg price 2.42
- Bankroll $962.57 · max drawdown 5.0% · current drawdown 3.7%
- **CLV**: mean -1.36% per $1 (95% CI -2.54% to -0.05%), beat the close on 26% of 23 bets
- ⚠️ 23 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 35.7% | 70 |
| 46.4% | 42.0% | 69 |
| 49.9% | 39.1% | 69 |
| 52.8% | 50.7% | 69 |
| 55.5% | 49.3% | 69 |
| 58.3% | 55.1% | 69 |
| 61.7% | 68.1% | 69 |
| 68.2% | 76.8% | 69 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| CHI @ OTT (13:00 ET) | Puck line | CHI +1.5 | 52.5% | 45.2% | +7.3 pts | +12.9% | 2.15 |
| SEA @ PIT (19:00 ET) | Total | Under 6.5 | 54.8% | 47.9% | +6.8 pts | +12.8% | 2.06 |
| CHI @ OTT (13:00 ET) | Total | Over 5.5 | 59.0% | 52.2% | +6.8 pts | +10.3% | 1.87 |
| CAR @ COL (21:00 ET) | Total | Under 6.5 | 55.0% | 48.7% | +6.3 pts | +8.8% | 1.98 |
| SEA @ PIT (19:00 ET) | Puck line | SEA +1.5 | 64.2% | 58.2% | +6.0 pts | +7.9% | 1.68 |
| ANA @ MIN (20:00 ET) | Total | Under 6.5 | 54.6% | 49.2% | +5.4 pts | +9.8% | 2.01 |
| ANA @ MIN (20:00 ET) | Puck line | ANA +1.5 | 64.0% | 59.3% | +4.7 pts | +5.7% | 1.65 |
| DET @ PHI (19:00 ET) | Total | Over 5.5 | 58.4% | 54.0% | +4.4 pts | +5.0% | 1.80 |
| NSH @ NYR (19:00 ET) | Puck line | NSH -1.5 | 33.5% | 29.3% | +4.2 pts | +9.0% | 3.25 |
| MTL @ BUF (19:30 ET) | Total | Under 6.5 | 54.9% | 51.0% | +3.9 pts | +4.9% | 1.91 |
| CAR @ COL (21:00 ET) | Puck line | CAR -1.5 | 34.9% | 31.1% | +3.8 pts | +6.4% | 3.05 |
| DET @ PHI (19:00 ET) | Puck line | DET +1.5 | 65.6% | 62.9% | +2.7 pts | +2.3% | 1.56 |
| NSH @ NYR (19:00 ET) | Total | Under 6.5 | 55.0% | 52.6% | +2.4 pts | +1.7% | 1.85 |
| MTL @ BUF (19:30 ET) | Puck line | MTL -1.5 | 32.6% | 30.9% | +1.7 pts | +1.8% | 3.12 |
| NYI @ VGK (22:00 ET) | Total | Over 6 | 52.1% | 51.2% | +0.8 pts | -1.9% | 1.88 |
| NYI @ VGK (22:00 ET) | Puck line | VGK -1.5 | 39.7% | 38.9% | +0.8 pts | -2.0% | 2.47 |
| NYI @ VGK (22:00 ET) | Puck line | NYI +1.5 | 60.3% | 61.1% | -0.8 pts | -2.9% | 1.61 |
| NYI @ VGK (22:00 ET) | Total | Under 6 | 47.9% | 48.8% | -0.8 pts | -4.4% | 1.98 |
| MTL @ BUF (19:30 ET) | Puck line | BUF +1.5 | 67.4% | 69.1% | -1.7 pts | -5.0% | 1.41 |
| NSH @ NYR (19:00 ET) | Total | Over 6.5 | 45.0% | 47.4% | -2.4 pts | -6.8% | 2.07 |
| DET @ PHI (19:00 ET) | Puck line | PHI -1.5 | 34.4% | 37.1% | -2.7 pts | -10.1% | 2.61 |
| CAR @ COL (21:00 ET) | Puck line | COL +1.5 | 65.1% | 68.9% | -3.8 pts | -7.5% | 1.42 |
| MTL @ BUF (19:30 ET) | Total | Over 6.5 | 45.1% | 49.0% | -3.9 pts | -10.8% | 1.98 |
| NSH @ NYR (19:00 ET) | Puck line | NYR +1.5 | 66.5% | 70.7% | -4.2 pts | -8.3% | 1.38 |
| DET @ PHI (19:00 ET) | Total | Under 5.5 | 41.6% | 46.0% | -4.4 pts | -12.5% | 2.10 |
| ANA @ MIN (20:00 ET) | Puck line | MIN -1.5 | 36.0% | 40.7% | -4.7 pts | -14.4% | 2.38 |
| ANA @ MIN (20:00 ET) | Total | Over 6.5 | 45.4% | 50.8% | -5.4 pts | -12.4% | 1.93 |
| SEA @ PIT (19:00 ET) | Puck line | PIT -1.5 | 35.8% | 41.8% | -6.0 pts | -17.7% | 2.30 |
| CAR @ COL (21:00 ET) | Total | Over 6.5 | 45.0% | 51.3% | -6.3 pts | -15.3% | 1.88 |
| CHI @ OTT (13:00 ET) | Total | Under 5.5 | 41.0% | 47.8% | -6.8 pts | -16.3% | 2.04 |
| SEA @ PIT (19:00 ET) | Total | Over 6.5 | 45.2% | 52.1% | -6.8 pts | -14.5% | 1.89 |
| CHI @ OTT (13:00 ET) | Puck line | OTT -1.5 | 47.5% | 54.8% | -7.3 pts | -15.5% | 1.78 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| D. Batherson | CHI @ OTT (13:00 ET) | pts 0.5 | Under | 0.56 | 42.8% | 60.8% | +18.0 pts | +37.3% | 0 0 0 1 0 0 1 1 0 0 | 0.7 |
| A. Burakovsky | CHI @ OTT (13:00 ET) | sog 1.5 | Under | 0.94 | 24.2% | 46.3% | +22.1 pts | +31.9% | 1 1 0 3 0 0 2 1 1 0 | 0.6 |
| J. Sanderson | CHI @ OTT (13:00 ET) | pts 0.5 | Under | 0.54 | 41.6% | 55.8% | +14.2 pts | +28.5% | 1 0 0 0 1 0 1 0 0 0 | 0.6 |
| T. Chabot | CHI @ OTT (13:00 ET) | sog 1.5 | Under | 1.38 | 39.4% | 53.1% | +13.8 pts | +24.3% | 1 1 1 1 0 1 1 0 1 1 | 1.5 |
| A. Burakovsky | CHI @ OTT (13:00 ET) | pts 0.5 | Under | 0.26 | 22.7% | 40.2% | +17.5 pts | +22.9% | 0 0 0 0 0 1 0 1 0 0 | 0.1 |
| S. Halliday | CHI @ OTT (13:00 ET) | sog 1.5 | Under | 1.22 | 34.2% | 48.9% | +14.6 pts | +20.3% | 0 2 2 0 0 4 1 1 1 0 | 1.4 |
| R. Greig | CHI @ OTT (13:00 ET) | sog 1.5 | Under | 1.70 | 49.2% | 57.9% | +8.7 pts | +17.0% | 2 2 0 3 1 0 0 0 0 0 | 1.7 |
| T. Stützle | CHI @ OTT (13:00 ET) | pts 1.5 | Under | 1.00 | 26.6% | 38.9% | +12.3 pts | +15.3% | 2 0 1 0 2 1 2 0 0 2 | 1.1 |
| S. Pinto | CHI @ OTT (13:00 ET) | sog 1.5 | Over | 2.50 | 68.5% | 60.3% | +8.2 pts | +8.9% | 3 3 1 2 3 4 3 1 3 3 | 2.1 |
| C. Giroux | CHI @ OTT (13:00 ET) | pts 0.5 | Under | 0.56 | 43.1% | 49.3% | +6.2 pts | +8.8% | 2 0 0 0 0 0 2 1 0 1 | 0.5 |
| A. Frondell | CHI @ OTT (13:00 ET) | sog 2.5 | Under | 1.89 | 29.4% | 37.5% | +8.1 pts | +8.7% | 2 1 3 1 0 1 2 4 5 1 | 1.8 |
| J. Spence | CHI @ OTT (13:00 ET) | sog 1.5 | Under | 1.01 | 26.9% | 35.8% | +8.9 pts | +8.2% | 1 2 2 2 0 1 2 0 0 0 | 0.9 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 508 | -3.2% | -12% to +6% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 463 | -2.7% | -11% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +10% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -7% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -43% to -4% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -12% to +7% | 64% | - |  |
| `edge_1pct` | 78 | -23.6% | -47% to -0% | 35% | -1.57% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 530 | -0.9% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 529 | -7.1% | -14% to -1% | 60% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 508 | -3.6% | -11% to +5% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 530 | -16.4% | -26% to -7% | 39% | -2.67% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -15% to +18% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -48% to +27% | 14% | - |  |
| `home_ml_control` | 483 | -7.9% | -16% to -0% | 51% | -2.49% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 530 | +4.1% | -3% to +12% | 63% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 38 | -37.6% | -70% to -3% | 26% | -1.36% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 78 | -24.3% | -47% to -1% | 36% | -2.27% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 122 | -2.0% | -18% to +14% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 68 | -7.8% | -49% to +35% | 22% | - |  |
| `parlay_players3` | 40 | +12.2% | -100% to +215% | 5% | - |  |
| `parlay_top2` | 65 | -56.6% | -87% to -22% | 9% | - |  |
| `parlay_top3` | 65 | -81.6% | -100% to -49% | 3% | - |  |
| `pts_edge` | 403 | -13.1% | -22% to -4% | 46% | - |  |
| `pts_over_control` | 410 | -0.2% | -9% to +9% | 58% | - |  |
| `pts_over_edge` | 349 | -22.1% | -34% to -10% | 36% | - |  |
| `pts_under_edge` | 396 | -5.8% | -15% to +3% | 52% | - |  |
| `puckline_dog_control` | 482 | -6.5% | -13% to +0% | 60% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 171 | -8.5% | -20% to +4% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 237 | -9.5% | -22% to +3% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 116 | -13.4% | -36% to +11% | 32% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 458 | -2.2% | -11% to +7% | 52% | - |  |
| `sog_over_control` | 462 | -3.3% | -13% to +6% | 48% | - |  |
| `sog_over_edge` | 353 | -8.3% | -19% to +2% | 46% | - |  |
| `sog_under_edge` | 419 | -3.1% | -12% to +6% | 52% | - |  |
| `totals_edge` | 296 | -5.2% | -17% to +6% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 207 | -4.6% | -18% to +9% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 254 | -23.3% | -37% to -8% | 31% | -2.75% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 483 | -13.5% | -24% to -3% | 37% | -2.75% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
