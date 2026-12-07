# NHL model report: 2026-12-07 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-07 15:05 UTC · model `20261206-cc7624` · probability source `online_platt` · bankroll $955.24 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-07T15:02:52+00:00 · API credits left: 384*

*Player props: 1 game(s) priced*

## Summary

- 4 games · **1 recommended bet(s)** · total stake $2.05 (0.21% of bankroll)

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| COL @ NYI (13:00 ET) | M. Blackwood / I. Sorokin (probable) | 39.7% | 41.0% | COL 1.67 | +1.3% | - | - | no bet |
| CBJ @ TBL (19:00 ET) | C. Talbot / A. Vasilevskiy (probable) | 61.4% | 57.4% | TBL 1.71 | +3.9% | - | - | no bet |
| NJD @ NYR (19:00 ET) | C. Hellebuyck / D. Garand (probable) | 47.1% | 41.4% | NYR 2.36 | +5.7% | +11.1% | $2.05 | **BET NYR** |
| WSH @ VAN (21:00 ET) | L. Thompson / L. Meriläinen (probable) | 37.4% | 27.3% | VAN 3.60 | +10.1% | - | - | no bet |

## Why

**COL @ NYI (13:00 ET)**: No bet: edge +1.3% below the 4% minimum (starting goalie unconfirmed)
  - Context: COL have the clearly better goal differential this season (gap 1.05 goals/game). COL are creating the better share of expected goals recently.

**CBJ @ TBL (19:00 ET)**: No bet: edge +3.9% below the 4% minimum (starting goalie unconfirmed)
  - Context: TBL have the clearly better goal differential this season (gap 0.63 goals/game). TBL are creating the better share of expected goals recently.

**NJD @ NYR (19:00 ET)**: Bet $2.05 (0.21% of bankroll) on NYR at 2.36. The model gives NYR 47.1% vs the market's no-vig 41.4% (edge +5.7%); after shrinking toward the market the working probability is 42.9%, worth +1.2% per $1 at that price.
  - Context: NJD have the clearly better goal differential this season (gap 0.57 goals/game). Division/rival game.

**WSH @ VAN (21:00 ET)**: No bet: model win probability 37.4% below the 40% confidence floor
  - Context: WSH have the clearly better goal differential this season (gap 1.50 goals/game). WSH are creating the better share of expected goals recently. Goaltending edge to WSH (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **476** (bet on 18, passed on 96%); model log loss 0.6639, Brier 0.2358 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (476 games with odds): model log loss 0.6639 vs market 0.6515 (market better)
- Bets: 18 · staked $49.64 · profit $-44.76 · **ROI -90.2%** · win rate 5.6% · avg price 2.46
- Bankroll $955.24 · max drawdown 4.5% · current drawdown 4.5%
- **CLV**: mean -2.07% per $1 (95% CI -3.10% to -0.90%), beat the close on 17% of 18 bets
- ⚠️ 18 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 40.0% | 60 |
| 46.4% | 33.9% | 59 |
| 49.8% | 41.7% | 60 |
| 52.6% | 54.2% | 59 |
| 55.1% | 42.4% | 59 |
| 58.0% | 56.7% | 60 |
| 61.4% | 72.9% | 59 |
| 68.2% | 73.3% | 60 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| COL @ NYI (13:00 ET) | Puck line | COL -1.5 | 45.0% | 36.3% | +8.7 pts | +19.2% | 2.65 |
| WSH @ VAN (21:00 ET) | Total | Under 6.5 | 53.5% | 47.5% | +6.0 pts | +9.1% | 2.04 |
| CBJ @ TBL (19:00 ET) | Total | Over 6 | 52.7% | 48.0% | +4.7 pts | +6.1% | 2.03 |
| CBJ @ TBL (19:00 ET) | Puck line | TBL -1.5 | 38.9% | 35.2% | +3.7 pts | +7.9% | 2.77 |
| WSH @ VAN (21:00 ET) | Puck line | VAN +1.5 | 50.6% | 48.2% | +2.4 pts | +1.2% | 2.00 |
| NJD @ NYR (19:00 ET) | Total | Over 6 | 52.6% | 51.2% | +1.4 pts | -0.9% | 1.88 |
| COL @ NYI (13:00 ET) | Total | Over 6 | 53.6% | 52.6% | +1.0 pts | -1.7% | 1.83 |
| NJD @ NYR (19:00 ET) | Puck line | NJD -1.5 | 36.1% | 36.1% | +0.0 pts | -2.4% | 2.70 |
| NJD @ NYR (19:00 ET) | Puck line | NYR +1.5 | 63.9% | 63.9% | -0.0 pts | -1.7% | 1.54 |
| COL @ NYI (13:00 ET) | Total | Under 6 | 46.4% | 47.4% | -1.0 pts | -4.6% | 2.04 |
| NJD @ NYR (19:00 ET) | Total | Under 6 | 47.4% | 48.8% | -1.4 pts | -5.5% | 1.98 |
| WSH @ VAN (21:00 ET) | Puck line | WSH -1.5 | 49.4% | 51.8% | -2.4 pts | -7.6% | 1.87 |
| CBJ @ TBL (19:00 ET) | Puck line | CBJ +1.5 | 61.1% | 64.8% | -3.7 pts | -6.6% | 1.53 |
| CBJ @ TBL (19:00 ET) | Total | Under 6 | 47.3% | 52.0% | -4.7 pts | -8.4% | 1.91 |
| WSH @ VAN (21:00 ET) | Total | Over 6.5 | 46.5% | 52.5% | -6.0 pts | -13.5% | 1.86 |
| COL @ NYI (13:00 ET) | Puck line | NYI +1.5 | 55.0% | 63.7% | -8.7 pts | -15.3% | 1.54 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| L. Stanley | COL @ NYI (13:00 ET) | goal 0.5 | Over | 0.07 | 6.9% | 6.3% | +0.7 pts | +35.2% | 0 0 0 0 0 1 0 0 0 0 | 0.0 |
| A. Pelech | COL @ NYI (13:00 ET) | goal 0.5 | Over | 0.08 | 7.9% | 7.0% | +1.0 pts | +27.1% | 0 0 0 0 0 0 0 1 0 0 | 0.1 |
| L. O'Connor | COL @ NYI (13:00 ET) | goal 0.5 | Over | 0.15 | 14.0% | 12.2% | +1.8 pts | +26.1% | 0 0 0 0 1 0 0 0 1 0 | 0.1 |
| D. Toews | COL @ NYI (13:00 ET) | goal 0.5 | Over | 0.20 | 17.9% | 15.4% | +2.5 pts | +25.4% | 0 0 0 1 2 1 0 0 0 0 | 0.3 |
| C. Cizikas | COL @ NYI (13:00 ET) | goal 0.5 | Over | 0.14 | 12.7% | 10.8% | +1.9 pts | +20.9% | 0 0 0 0 0 0 0 0 1 0 | 0.1 |
| O. Palat | COL @ NYI (13:00 ET) | goal 0.5 | Over | 0.14 | 13.2% | 12.3% | +0.9 pts | +18.8% | 0 0 2 0 0 0 0 0 0 0 | 0.1 |
| S. Holmstrom | COL @ NYI (13:00 ET) | ast 0.5 | Over | 0.42 | 33.9% | 27.7% | +6.2 pts | +18.6% | 1 1 0 0 0 0 1 2 0 0 | 0.4 |
| C. Makar | COL @ NYI (13:00 ET) | pts 0.5 | Under | 0.80 | 55.0% | 64.1% | +9.1 pts | +17.0% | 0 3 2 0 3 1 0 2 0 0 | 1.2 |
| P. Engvall | COL @ NYI (13:00 ET) | goal 0.5 | Over | 0.17 | 15.5% | 13.8% | +1.7 pts | +16.5% | 0 0 0 0 0 0 0 0 0 0 | - |
| T. Hughes | COL @ NYI (13:00 ET) | sog 2.5 | Under | 1.90 | 29.8% | 41.0% | +11.2 pts | +15.8% | 0 3 1 2 3 6 1 3 0 1 | 2.2 |
| B. Horvat | COL @ NYI (13:00 ET) | sog 2.5 | Under | 2.63 | 47.4% | 54.8% | +7.4 pts | +15.7% | 4 0 2 2 2 4 3 1 2 1 | 2.8 |
| S. Holmstrom | COL @ NYI (13:00 ET) | goal 0.5 | Over | 0.31 | 26.2% | 23.0% | +3.3 pts | +15.4% | 0 0 1 0 0 0 0 0 1 0 | 0.4 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 456 | -4.3% | -13% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 411 | -1.2% | -10% to +9% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 204 | -2.4% | -15% to +11% | 58% | - |  |
| `ast_over_control` | 206 | +8.0% | -6% to +22% | 55% | - |  |
| `ast_over_edge` | 158 | -16.1% | -38% to +7% | 28% | - |  |
| `ast_under_edge` | 203 | -8.1% | -19% to +2% | 61% | - |  |
| `edge_1pct` | 65 | -32.7% | -57% to -7% | 31% | -1.67% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 476 | -0.3% | -8% to +7% | 59% | -2.08% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 475 | -5.7% | -12% to +1% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 456 | -6.0% | -14% to +3% | 49% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 476 | -16.1% | -26% to -6% | 39% | -2.69% | $10 on every game where the model sees any positive edge |
| `goal_control` | 207 | -4.2% | -22% to +14% | 34% | - |  |
| `goal_edge` | 127 | -14.7% | -51% to +28% | 13% | - |  |
| `home_ml_control` | 429 | -7.4% | -16% to +1% | 51% | -2.56% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 476 | +4.1% | -3% to +11% | 62% | -2.11% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 33 | -48.5% | -79% to -12% | 21% | -1.75% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 65 | -23.4% | -48% to +1% | 37% | -2.54% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 103 | -9.9% | -28% to +9% | 48% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 57 | -11.0% | -55% to +37% | 21% | - |  |
| `parlay_players3` | 35 | +28.2% | -100% to +260% | 6% | - |  |
| `parlay_top2` | 57 | -50.5% | -84% to -11% | 11% | - |  |
| `parlay_top3` | 57 | -79.1% | -100% to -43% | 4% | - |  |
| `pts_edge` | 341 | -14.5% | -24% to -4% | 45% | - |  |
| `pts_over_control` | 347 | -1.0% | -10% to +8% | 58% | - |  |
| `pts_over_edge` | 295 | -18.8% | -31% to -6% | 37% | - |  |
| `pts_under_edge` | 336 | -8.2% | -18% to +2% | 50% | - |  |
| `puckline_dog_control` | 428 | -4.6% | -12% to +2% | 62% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 148 | -5.4% | -18% to +6% | 60% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 207 | -6.3% | -20% to +7% | 49% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 104 | -9.6% | -34% to +16% | 34% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 396 | -3.9% | -13% to +5% | 51% | - |  |
| `sog_over_control` | 399 | -5.3% | -15% to +5% | 47% | - |  |
| `sog_over_edge` | 301 | -11.2% | -22% to +0% | 45% | - |  |
| `sog_under_edge` | 356 | -3.9% | -14% to +5% | 51% | - |  |
| `totals_edge` | 269 | -7.9% | -19% to +4% | 48% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 189 | -4.8% | -19% to +9% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 228 | -22.4% | -38% to -7% | 32% | -2.87% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 429 | -13.1% | -24% to -1% | 37% | -2.79% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| COL @ NYI | Moneyline | COL moneyline | $10.00 | 1.67 | 60.3% | 59.0% |
| CBJ @ TBL | Moneyline | TBL moneyline | $10.00 | 1.71 | 61.4% | 57.4% |
| NJD @ NYR | Moneyline | NJD moneyline | $10.00 | 1.67 | 52.9% | 58.6% |
| WSH @ VAN | Moneyline | WSH moneyline | $10.00 | 1.35 | 62.6% | 72.7% |
| COL @ NYI | Total | Over 6 | $10.00 | 1.83 | 53.6% | 52.6% |
| CBJ @ TBL | Total | Over 6 | $10.00 | 2.03 | 52.7% | 48.0% |
| NJD @ NYR | Total | Over 6 | $10.00 | 1.88 | 52.6% | 51.2% |
| WSH @ VAN | Total | Under 6.5 | $10.00 | 2.04 | 53.5% | 47.5% |
| COL @ NYI | Puck line | NYI +1.5 | $10.00 | 1.54 | 55.0% | 63.7% |
| CBJ @ TBL | Puck line | CBJ +1.5 | $10.00 | 1.53 | 61.1% | 64.8% |
| NJD @ NYR | Puck line | NYR +1.5 | $10.00 | 1.54 | 63.9% | 63.9% |
| WSH @ VAN | Puck line | VAN +1.5 | $10.00 | 2.00 | 50.6% | 48.2% |

Total pretend stake $120.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
