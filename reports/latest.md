# NHL model report: 2026-12-16 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-16 21:34 UTC · model `20261215-19d479` · probability source `online_platt` · bankroll $962.57 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: ALERT.** recent log loss worse than elo baseline by 0.0148 (>2 SE); feature drift: h_early_w. Recommendations are suspended.

*Odds snapshot: 2026-12-16T21:31:39+00:00 · API credits left: 242*

*Player props: 3 game(s) priced*

## Summary

- 4 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| NYR @ PHI (19:30 ET) | J. Korpisalo / J. Woll (probable) | 59.1% | 58.9% | PHI 1.65 | +0.2% | - | - | no bet |
| NYI @ COL (21:00 ET) | I. Sorokin / M. Blackwood (probable) | 71.3% | 70.3% | COL 1.39 | +1.0% | - | - | no bet |
| VAN @ ANA (21:00 ET) | L. Meriläinen / L. Dostal (probable) | 63.7% | 70.9% | VAN 3.30 | +7.2% | - | - | no bet |
| SJS @ VGK (22:00 ET) | Y. Askarov / A. Hill (probable) | 62.1% | 68.5% | SJS 3.05 | +6.4% | - | - | no bet |

## Why

**NYR @ PHI (19:30 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: NYR have the clearly better goal differential this season (gap 0.27 goals/game). NYR is on the second night of a back-to-back. Goaltending edge to NYR (goals saved above expected). Division/rival game.

**NYI @ COL (21:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: COL have the clearly better goal differential this season (gap 0.90 goals/game). NYI is on the second night of a back-to-back. COL are creating the better share of expected goals recently.

**VAN @ ANA (21:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: ANA have the clearly better goal differential this season (gap 1.35 goals/game). ANA are creating the better share of expected goals recently. Division/rival game.

**SJS @ VGK (22:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: VGK have the clearly better goal differential this season (gap 1.13 goals/game). VGK are creating the better share of expected goals recently. Goaltending edge to VGK (goals saved above expected). Division/rival game.

## Track record (all logged recommendations that have resolved)

- Resolved games: **541** (bet on 23, passed on 96%); model log loss 0.6624, Brier 0.2351 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (541 games with odds): model log loss 0.6624 vs market 0.6499 (market better)
- Bets: 23 · staked $64.91 · profit $-37.43 · **ROI -57.7%** · win rate 17.4% · avg price 2.42
- Bankroll $962.57 · max drawdown 5.0% · current drawdown 3.7%
- **CLV**: mean -1.36% per $1 (95% CI -2.56% to -0.03%), beat the close on 26% of 23 bets
- ⚠️ 23 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.5% | 35.3% | 68 |
| 46.3% | 39.7% | 68 |
| 49.9% | 40.3% | 67 |
| 52.7% | 51.5% | 68 |
| 55.3% | 49.2% | 67 |
| 58.2% | 52.9% | 68 |
| 61.6% | 68.7% | 67 |
| 68.2% | 76.5% | 68 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| VAN @ ANA (21:00 ET) | Total | Under 7 | 64.5% | 53.4% | +11.1 pts | +13.9% | 1.81 |
| SJS @ VGK (22:00 ET) | Total | Under 6.5 | 53.4% | 45.4% | +8.0 pts | +14.3% | 2.14 |
| SJS @ VGK (22:00 ET) | Puck line | SJS +1.5 | 58.8% | 52.5% | +6.3 pts | +8.8% | 1.85 |
| VAN @ ANA (21:00 ET) | Puck line | VAN +1.5 | 55.5% | 49.4% | +6.1 pts | +8.3% | 1.95 |
| NYI @ COL (21:00 ET) | Puck line | NYI +1.5 | 53.7% | 51.3% | +2.4 pts | +1.5% | 1.89 |
| NYR @ PHI (19:30 ET) | Total | Over 6 | 52.0% | 49.7% | +2.4 pts | +1.2% | 1.95 |
| NYR @ PHI (19:30 ET) | Puck line | NYR +1.5 | 65.9% | 64.1% | +1.8 pts | +1.5% | 1.54 |
| NYI @ COL (21:00 ET) | Total | Under 6.5 | 54.3% | 53.5% | +0.8 pts | -1.1% | 1.82 |
| NYI @ COL (21:00 ET) | Total | Over 6.5 | 45.7% | 46.5% | -0.8 pts | -4.6% | 2.09 |
| NYR @ PHI (19:30 ET) | Puck line | PHI -1.5 | 34.1% | 35.9% | -1.8 pts | -7.9% | 2.70 |
| NYR @ PHI (19:30 ET) | Total | Under 6 | 48.0% | 50.3% | -2.4 pts | -6.5% | 1.93 |
| NYI @ COL (21:00 ET) | Puck line | COL -1.5 | 46.3% | 48.7% | -2.4 pts | -7.4% | 2.00 |
| VAN @ ANA (21:00 ET) | Puck line | ANA -1.5 | 44.5% | 50.6% | -6.1 pts | -14.2% | 1.93 |
| SJS @ VGK (22:00 ET) | Puck line | VGK -1.5 | 41.2% | 47.5% | -6.3 pts | -15.6% | 2.05 |
| SJS @ VGK (22:00 ET) | Total | Over 6.5 | 46.6% | 54.6% | -8.0 pts | -16.6% | 1.79 |
| VAN @ ANA (21:00 ET) | Total | Over 7 | 35.5% | 46.6% | -11.1 pts | -21.6% | 2.08 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| B. Nelson | NYI @ COL (21:00 ET) | sog 2.5 | Over | 2.85 | 52.1% | 39.5% | +12.7 pts | +25.1% | 5 2 4 3 5 0 2 6 2 4 | 2.2 |
| J. LaCombe | VAN @ ANA (21:00 ET) | pts 0.5 | Under | 0.77 | 53.9% | 65.3% | +11.4 pts | +24.4% | 1 1 0 1 2 1 0 2 0 2 | 1.0 |
| T. Zegras | NYR @ PHI (19:30 ET) | pts 0.5 | Under | 0.52 | 40.5% | 52.9% | +12.4 pts | +22.1% | 0 0 0 1 0 0 0 0 0 1 | 0.5 |
| C. Gauthier | VAN @ ANA (21:00 ET) | sog 4.5 | Under | 3.37 | 26.2% | 42.3% | +16.1 pts | +21.8% | 2 5 4 3 7 2 2 3 3 3 | 4.0 |
| J. Lekkerimäki | VAN @ ANA (21:00 ET) | pts 0.5 | Under | 0.46 | 36.6% | 47.4% | +10.8 pts | +18.6% | 0 1 0 0 3 1 0 0 0 0 | 0.6 |
| J. LaCombe | VAN @ ANA (21:00 ET) | sog 1.5 | Under | 1.15 | 31.7% | 44.7% | +12.9 pts | +18.1% | 1 2 0 1 0 1 0 2 0 1 | 0.9 |
| C. Gauthier | VAN @ ANA (21:00 ET) | pts 1.5 | Under | 1.01 | 26.7% | 39.8% | +13.1 pts | +18.1% | 1 0 1 0 2 2 0 1 1 2 | 1.2 |
| D. Toews | NYI @ COL (21:00 ET) | sog 1.5 | Over | 2.12 | 60.4% | 52.2% | +8.2 pts | +15.4% | 3 1 3 4 1 4 0 3 1 3 | 1.9 |
| A. Lehkonen | NYI @ COL (21:00 ET) | sog 2.5 | Over | 2.64 | 47.6% | 38.7% | +8.9 pts | +14.2% | 2 5 4 3 2 2 2 3 3 1 | 2.3 |
| L. Carlsson | VAN @ ANA (21:00 ET) | pts 1.5 | Under | 0.86 | 21.4% | 33.7% | +12.4 pts | +13.3% | 0 1 0 1 1 0 0 0 1 3 | 1.1 |
| D. Barkey | NYR @ PHI (19:30 ET) | sog 1.5 | Over | 1.57 | 45.3% | 36.7% | +8.6 pts | +13.2% | 1 2 0 2 0 1 1 4 3 0 | 1.1 |
| A. Fox | NYR @ PHI (19:30 ET) | pts 0.5 | Under | 0.62 | 46.1% | 54.5% | +8.3 pts | +13.1% | 1 1 0 0 2 1 0 2 0 1 | 1.1 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 508 | -3.2% | -11% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 463 | -2.7% | -11% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +10% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -8% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -44% to -4% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -11% to +6% | 64% | - |  |
| `edge_1pct` | 78 | -23.6% | -47% to +1% | 35% | -1.57% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 530 | -0.9% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 529 | -7.1% | -14% to -1% | 60% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 508 | -3.6% | -12% to +5% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 530 | -16.4% | -26% to -7% | 39% | -2.67% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -15% to +20% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -49% to +32% | 14% | - |  |
| `home_ml_control` | 483 | -7.9% | -17% to +1% | 51% | -2.49% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 530 | +4.1% | -3% to +11% | 63% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 38 | -37.6% | -70% to -3% | 26% | -1.36% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 78 | -24.3% | -47% to -1% | 36% | -2.27% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 122 | -2.0% | -19% to +13% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 66 | -9.9% | -49% to +34% | 21% | - |  |
| `parlay_players3` | 40 | +12.2% | -100% to +215% | 5% | - |  |
| `parlay_top2` | 65 | -56.6% | -87% to -19% | 9% | - |  |
| `parlay_top3` | 65 | -81.6% | -100% to -50% | 3% | - |  |
| `pts_edge` | 403 | -13.1% | -23% to -4% | 46% | - |  |
| `pts_over_control` | 410 | -0.2% | -9% to +9% | 58% | - |  |
| `pts_over_edge` | 349 | -22.1% | -33% to -10% | 36% | - |  |
| `pts_under_edge` | 396 | -5.8% | -15% to +3% | 52% | - |  |
| `puckline_dog_control` | 482 | -6.5% | -13% to +0% | 60% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 171 | -8.5% | -20% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 237 | -9.5% | -22% to +4% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 116 | -13.4% | -36% to +10% | 32% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 458 | -2.2% | -11% to +7% | 52% | - |  |
| `sog_over_control` | 462 | -3.3% | -13% to +5% | 48% | - |  |
| `sog_over_edge` | 353 | -8.3% | -18% to +2% | 46% | - |  |
| `sog_under_edge` | 419 | -3.1% | -12% to +6% | 52% | - |  |
| `totals_edge` | 296 | -5.2% | -16% to +6% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 207 | -4.6% | -18% to +9% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 254 | -23.3% | -37% to -9% | 31% | -2.75% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 483 | -13.5% | -24% to -3% | 37% | -2.75% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
