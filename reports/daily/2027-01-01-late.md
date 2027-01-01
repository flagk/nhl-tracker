# NHL model report: 2027-01-01 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2027-01-01 16:06 UTC · model `20261231-de7dec` · probability source `online_platt` · bankroll $955.87 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2027-01-01T16:04:02+00:00 · API credits left: 494*

*Player props: 3 game(s) priced*

## Summary

- 5 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| FLA @ NSH (14:00 ET) | J. Markstrom / J. Saros (probable) | 51.3% | 43.7% | NSH 2.23 | +7.6% | - | - | no bet |
| BOS @ CHI (15:00 ET) | J. Swayman / S. Knight (probable) | 46.0% | 43.7% | CHI 2.23 | +2.3% | - | - | no bet |
| NJD @ ANA (16:00 ET) | C. Hellebuyck / V. Husso (probable) | 46.2% | 43.2% | ANA 2.24 | +3.0% | - | - | no bet |
| PHI @ SJS (16:00 ET) | J. Woll / Y. Askarov (probable) | 48.6% | 51.8% | PHI 2.03 | +3.3% | - | - | no bet |
| MIN @ PIT (18:00 ET) | J. Wallstedt / A. Silovs (probable) | 33.7% | 33.2% | PIT 2.91 | +0.5% | - | - | no bet |

## Why

**FLA @ NSH (14:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.6% (< 1%)

**BOS @ CHI (15:00 ET)**: No bet: edge +2.3% below the 4% minimum (starting goalie unconfirmed)
  - Context: BOS have the clearly better goal differential this season (gap 1.18 goals/game).

**NJD @ ANA (16:00 ET)**: No bet: edge +3.0% below the 4% minimum (starting goalie unconfirmed)
  - Context: NJD have the clearly better goal differential this season (gap 0.68 goals/game). Goaltending edge to NJD (goals saved above expected).

**PHI @ SJS (16:00 ET)**: No bet: edge +3.3% below the 4% minimum (starting goalie unconfirmed)
  - Context: PHI are creating the better share of expected goals recently.

**MIN @ PIT (18:00 ET)**: No bet: edge +0.5% below the 4% minimum (starting goalie unconfirmed); model win probability 33.7% below the 40% confidence floor
  - Context: MIN have the clearly better goal differential this season (gap 0.95 goals/game). PIT is on the second night of a back-to-back. MIN are creating the better share of expected goals recently.

## Track record (all logged recommendations that have resolved)

- Resolved games: **643** (bet on 25, passed on 96%); model log loss 0.6655, Brier 0.2366 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (643 games with odds): model log loss 0.6655 vs market 0.6555 (market better)
- Bets: 25 · staked $71.61 · profit $-44.13 · **ROI -61.6%** · win rate 16.0% · avg price 2.41
- Bankroll $955.87 · max drawdown 5.0% · current drawdown 4.4%
- **CLV**: mean -1.39% per $1 (95% CI -2.51% to -0.14%), beat the close on 24% of 25 bets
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

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| NJD @ ANA (16:00 ET) | Total | Under 6.5 | 55.3% | 45.7% | +9.6 pts | +17.1% | 2.12 |
| MIN @ PIT (18:00 ET) | Total | Under 6.5 | 54.9% | 49.6% | +5.3 pts | +7.6% | 1.96 |
| PHI @ SJS (16:00 ET) | Puck line | PHI +1.5 | 73.9% | 69.8% | +4.2 pts | +3.5% | 1.40 |
| BOS @ CHI (15:00 ET) | Puck line | BOS -1.5 | 38.0% | 34.3% | +3.6 pts | +8.2% | 2.85 |
| MIN @ PIT (18:00 ET) | Puck line | MIN -1.5 | 47.4% | 45.0% | +2.4 pts | +1.9% | 2.15 |
| FLA @ NSH (14:00 ET) | Puck line | NSH +1.5 | 67.4% | 65.9% | +1.4 pts | +0.4% | 1.49 |
| BOS @ CHI (15:00 ET) | Total | Under 6.5 | 54.8% | 53.6% | +1.2 pts | +1.3% | 1.85 |
| PHI @ SJS (16:00 ET) | Total | Under 6 | 48.6% | 48.1% | +0.5 pts | -2.4% | 2.00 |
| NJD @ ANA (16:00 ET) | Puck line | ANA +1.5 | 64.6% | 64.5% | +0.1 pts | -1.8% | 1.52 |
| FLA @ NSH (14:00 ET) | Total | Over 6 | 52.2% | 52.1% | +0.1 pts | -2.6% | 1.86 |
| FLA @ NSH (14:00 ET) | Total | Under 6 | 47.8% | 47.9% | -0.1 pts | -3.0% | 2.02 |
| NJD @ ANA (16:00 ET) | Puck line | NJD -1.5 | 35.4% | 35.5% | -0.1 pts | -3.4% | 2.73 |
| PHI @ SJS (16:00 ET) | Total | Over 6 | 51.4% | 51.9% | -0.5 pts | -3.4% | 1.87 |
| BOS @ CHI (15:00 ET) | Total | Over 6.5 | 45.2% | 46.4% | -1.2 pts | -5.0% | 2.10 |
| FLA @ NSH (14:00 ET) | Puck line | FLA -1.5 | 32.6% | 34.1% | -1.4 pts | -6.0% | 2.88 |
| MIN @ PIT (18:00 ET) | Puck line | PIT +1.5 | 52.6% | 55.0% | -2.4 pts | -6.9% | 1.77 |
| BOS @ CHI (15:00 ET) | Puck line | CHI +1.5 | 62.0% | 65.7% | -3.6 pts | -7.0% | 1.50 |
| PHI @ SJS (16:00 ET) | Puck line | SJS -1.5 | 26.1% | 30.2% | -4.2 pts | -17.6% | 3.16 |
| MIN @ PIT (18:00 ET) | Total | Over 6.5 | 45.1% | 50.4% | -5.3 pts | -13.4% | 1.92 |
| NJD @ ANA (16:00 ET) | Total | Over 6.5 | 44.7% | 54.3% | -9.6 pts | -19.5% | 1.80 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| J. Struble | FLA @ NSH (14:00 ET) | goal 0.5 | Over | 0.11 | 10.0% | 6.4% | +3.6 pts | +129.5% | 1 0 0 0 0 0 0 0 0 1 | 0.2 |
| A. Wilsby | FLA @ NSH (14:00 ET) | goal 0.5 | Over | 0.11 | 10.4% | 6.6% | +3.8 pts | +86.8% | 0 0 0 0 1 1 0 0 0 0 | 0.1 |
| I. Cole | BOS @ CHI (15:00 ET) | goal 0.5 | Over | 0.06 | 5.7% | 4.8% | +0.9 pts | +66.6% | 0 0 0 0 0 0 0 0 0 0 | 0.0 |
| J. Drury | FLA @ NSH (14:00 ET) | goal 0.5 | Over | 0.19 | 17.5% | 11.1% | +6.4 pts | +66.3% | 0 0 0 0 1 0 0 0 1 0 | 0.1 |
| L. Glendening | BOS @ CHI (15:00 ET) | goal 0.5 | Over | 0.15 | 13.6% | 9.4% | +4.3 pts | +63.8% | 0 0 0 0 0 0 0 0 0 0 | 0.0 |
| A. Kerfoot | FLA @ NSH (14:00 ET) | goal 0.5 | Over | 0.20 | 17.8% | 12.4% | +5.4 pts | +55.6% | 0 0 1 0 0 0 0 0 0 1 | 0.1 |
| N. Mikkola | FLA @ NSH (14:00 ET) | goal 0.5 | Over | 0.09 | 8.5% | 6.4% | +2.1 pts | +53.1% | 0 0 0 0 0 0 0 0 1 0 | 0.1 |
| J. Aspirot | BOS @ CHI (15:00 ET) | goal 0.5 | Over | 0.10 | 9.1% | 8.0% | +1.1 pts | +45.7% | 0 0 1 0 1 0 0 1 0 0 | 0.2 |
| A. Vlasic | BOS @ CHI (15:00 ET) | goal 0.5 | Over | 0.07 | 6.8% | 6.7% | +0.1 pts | +43.2% | 0 0 0 0 0 0 0 0 0 0 | 0.0 |
| G. Forsling | FLA @ NSH (14:00 ET) | goal 0.5 | Over | 0.10 | 9.9% | 7.3% | +2.6 pts | +39.1% | 0 0 1 0 0 0 1 0 0 0 | 0.1 |
| E. Luostarinen | FLA @ NSH (14:00 ET) | goal 0.5 | Over | 0.18 | 16.8% | 13.0% | +3.7 pts | +38.2% | 2 0 0 0 0 0 0 0 0 0 | 0.2 |
| J. Bratt | NJD @ ANA (16:00 ET) | pts 0.5 | Under | 0.42 | 34.5% | 53.4% | +18.8 pts | +34.2% | 0 1 0 0 0 0 1 1 0 0 | 0.7 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 537 | -3.4% | -12% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 492 | -2.6% | -11% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +11% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -8% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -43% to -4% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -11% to +7% | 64% | - |  |
| `edge_1pct` | 86 | -23.3% | -45% to -2% | 35% | -1.60% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 560 | -1.2% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 559 | -6.6% | -13% to -0% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 537 | -2.0% | -10% to +6% | 51% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 560 | -16.3% | -25% to -7% | 39% | -2.70% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -15% to +19% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -48% to +27% | 14% | - |  |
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
| `pts_over_edge` | 369 | -20.6% | -31% to -9% | 37% | - |  |
| `pts_under_edge` | 426 | -4.3% | -13% to +5% | 52% | - |  |
| `puckline_dog_control` | 512 | -6.0% | -13% to +1% | 61% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 183 | -7.7% | -19% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 255 | -9.7% | -23% to +3% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 124 | -15.0% | -37% to +7% | 31% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 490 | -1.0% | -10% to +8% | 52% | - |  |
| `sog_over_control` | 494 | -2.8% | -12% to +6% | 49% | - |  |
| `sog_over_edge` | 379 | -5.7% | -16% to +5% | 47% | - |  |
| `sog_under_edge` | 451 | -1.4% | -10% to +8% | 53% | - |  |
| `totals_edge` | 315 | -4.1% | -15% to +6% | 50% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 222 | -3.1% | -16% to +10% | 50% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 270 | -22.6% | -37% to -9% | 31% | -2.83% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 513 | -12.9% | -23% to -3% | 37% | -2.78% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| FLA @ NSH | Moneyline | NSH moneyline | $10.00 | 2.23 | 51.3% | 43.7% |
| BOS @ CHI | Moneyline | BOS moneyline | $10.00 | 1.74 | 54.0% | 56.3% |
| NJD @ ANA | Moneyline | NJD moneyline | $10.00 | 1.71 | 53.8% | 56.8% |
| PHI @ SJS | Moneyline | PHI moneyline | $10.00 | 2.03 | 51.4% | 48.2% |
| MIN @ PIT | Moneyline | MIN moneyline | $10.00 | 1.48 | 66.3% | 66.8% |
| FLA @ NSH | Total | Over 6 | $10.00 | 1.86 | 52.2% | 52.1% |
| BOS @ CHI | Total | Under 6.5 | $10.00 | 1.85 | 54.8% | 53.6% |
| NJD @ ANA | Total | Under 6.5 | $10.00 | 2.12 | 55.3% | 45.7% |
| PHI @ SJS | Total | Over 6 | $10.00 | 1.87 | 51.4% | 51.9% |
| MIN @ PIT | Total | Under 6.5 | $10.00 | 1.96 | 54.9% | 49.6% |
| FLA @ NSH | Puck line | NSH +1.5 | $10.00 | 1.49 | 67.4% | 65.9% |
| BOS @ CHI | Puck line | CHI +1.5 | $10.00 | 1.50 | 62.0% | 65.7% |
| NJD @ ANA | Puck line | ANA +1.5 | $10.00 | 1.52 | 64.6% | 64.5% |
| PHI @ SJS | Puck line | PHI +1.5 | $10.00 | 1.40 | 73.9% | 69.8% |
| MIN @ PIT | Puck line | PIT +1.5 | $10.00 | 1.77 | 52.6% | 55.0% |

Total pretend stake $150.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
