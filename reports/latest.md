# NHL model report: 2026-12-27 (late run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-27 17:04 UTC · model `20261226-175cc0` · probability source `online_platt` · bankroll $962.57 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-27T17:02:51+00:00 · API credits left: 138*

*Player props: 2 game(s) priced*

## Summary

- 7 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| PHI @ CHI (15:00 ET) | J. Woll / S. Knight (probable) | 43.5% | 42.1% | CHI 2.32 | +1.3% | - | - | no bet |
| NYR @ STL (17:00 ET) | J. Korpisalo / J. Hofer (probable) | 51.9% | 55.6% | NYR 2.20 | +3.7% | - | - | no bet |
| EDM @ CBJ (18:00 ET) | D. Levi / J. Greaves (probable) | 41.7% | 38.2% | CBJ 2.53 | +3.5% | - | - | no bet |
| DAL @ MTL (19:00 ET) | J. Oettinger / J. Fowler (probable) | 42.5% | 47.8% | DAL 1.88 | +5.3% | - | - | no bet |
| BOS @ NJD (19:00 ET) | J. Swayman / C. Hellebuyck (probable) | 57.6% | 64.0% | BOS 2.68 | +6.4% | - | - | no bet |
| OTT @ NYI (19:00 ET) | L. Ullmark / I. Sorokin (probable) | 38.5% | 36.4% | NYI 2.64 | +2.1% | - | - | no bet |
| COL @ ANA (20:00 ET) | M. Blackwood / V. Husso (probable) | 42.0% | 38.3% | ANA 2.55 | +3.7% | - | - | no bet |

## Why

**PHI @ CHI (15:00 ET)**: No bet: edge +1.3% below the 4% minimum (starting goalie unconfirmed)
  - Context: PHI have the clearly better goal differential this season (gap 0.78 goals/game). PHI are creating the better share of expected goals recently.

**NYR @ STL (17:00 ET)**: No bet: edge +3.7% below the 4% minimum (starting goalie unconfirmed)
  - Context: STL have the clearly better goal differential this season (gap 0.31 goals/game). NYR are creating the better share of expected goals recently.

**EDM @ CBJ (18:00 ET)**: No bet: edge +3.5% below the 4% minimum (starting goalie unconfirmed)
  - Context: EDM have the clearly better goal differential this season (gap 1.03 goals/game). CBJ is on the second night of a back-to-back. EDM travelled 2,738 km across 2 time zone(s) since their last game. Goaltending edge to EDM (goals saved above expected).

**DAL @ MTL (19:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.8% (< 1%)
  - Context: DAL have the clearly better goal differential this season (gap 0.41 goals/game). MTL is on the second night of a back-to-back. DAL are creating the better share of expected goals recently.

**BOS @ NJD (19:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.5% (< 1%)
  - Context: NJD have the clearly better goal differential this season (gap 0.58 goals/game). NJD and BOS are on the second night of a back-to-back.

**OTT @ NYI (19:00 ET)**: No bet: edge +2.1% below the 4% minimum (starting goalie unconfirmed); model win probability 38.5% below the 40% confidence floor
  - Context: OTT have the clearly better goal differential this season (gap 0.38 goals/game). NYI is on the second night of a back-to-back. OTT are creating the better share of expected goals recently.

**COL @ ANA (20:00 ET)**: No bet: edge +3.7% below the 4% minimum (starting goalie unconfirmed)
  - Context: COL have the clearly better goal differential this season (gap 0.93 goals/game). COL are creating the better share of expected goals recently. Goaltending edge to COL (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **605** (bet on 23, passed on 96%); model log loss 0.6645, Brier 0.2361 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (605 games with odds): model log loss 0.6645 vs market 0.6559 (market better)
- Bets: 23 · staked $64.91 · profit $-37.43 · **ROI -57.7%** · win rate 17.4% · avg price 2.42
- Bankroll $962.57 · max drawdown 5.0% · current drawdown 3.7%
- **CLV**: mean -1.36% per $1 (95% CI -2.54% to -0.01%), beat the close on 26% of 23 bets
- ⚠️ 23 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.7% | 38.2% | 76 |
| 46.3% | 40.8% | 76 |
| 49.8% | 44.0% | 75 |
| 52.6% | 52.6% | 76 |
| 55.5% | 49.3% | 75 |
| 58.4% | 56.6% | 76 |
| 61.7% | 66.7% | 75 |
| 68.2% | 75.0% | 76 |

## Other markets: totals and puck line (experimental, paper-trading only)

The goals model prices the over/under and the puck line. **No real stakes are suggested here**: this model has no track record against the market yet, so it is only paper-traded (see below) until results, not backtests, say otherwise.

| Game | Market | Side | Model | Market (no-vig) | Edge | EV per $1 | Best price |
|---|---|---|---|---|---|---|---|
| DAL @ MTL (19:00 ET) | Total | Over 5.5 | 58.4% | 46.5% | +11.9 pts | +23.7% | 2.12 |
| COL @ ANA (20:00 ET) | Total | Under 6.5 | 55.2% | 45.4% | +9.8 pts | +18.6% | 2.15 |
| DAL @ MTL (19:00 ET) | Puck line | DAL -1.5 | 38.4% | 28.8% | +9.6 pts | +30.4% | 3.40 |
| BOS @ NJD (19:00 ET) | Total | Under 6.5 | 54.8% | 45.9% | +8.9 pts | +16.1% | 2.12 |
| OTT @ NYI (19:00 ET) | Total | Over 5.5 | 58.4% | 51.8% | +6.7 pts | +10.4% | 1.89 |
| PHI @ CHI (15:00 ET) | Puck line | PHI -1.5 | 40.6% | 34.9% | +5.7 pts | +13.6% | 2.80 |
| BOS @ NJD (19:00 ET) | Puck line | BOS +1.5 | 62.9% | 57.3% | +5.6 pts | +6.4% | 1.69 |
| PHI @ CHI (15:00 ET) | Total | Over 6 | 52.3% | 47.7% | +4.6 pts | +5.0% | 2.02 |
| NYR @ STL (17:00 ET) | Total | Under 6.5 | 55.2% | 51.4% | +3.8 pts | +5.4% | 1.91 |
| NYR @ STL (17:00 ET) | Puck line | NYR +1.5 | 70.0% | 66.7% | +3.3 pts | +3.6% | 1.48 |
| EDM @ CBJ (18:00 ET) | Puck line | EDM -1.5 | 41.0% | 38.3% | +2.7 pts | +3.7% | 2.53 |
| EDM @ CBJ (18:00 ET) | Total | Over 6 | 51.7% | 50.1% | +1.7 pts | -0.1% | 1.93 |
| COL @ ANA (20:00 ET) | Puck line | ANA +1.5 | 61.2% | 60.0% | +1.2 pts | +1.0% | 1.65 |
| OTT @ NYI (19:00 ET) | Puck line | NYI +1.5 | 61.0% | 60.4% | +0.6 pts | -1.8% | 1.61 |
| OTT @ NYI (19:00 ET) | Puck line | OTT -1.5 | 39.0% | 39.6% | -0.6 pts | -4.4% | 2.45 |
| COL @ ANA (20:00 ET) | Puck line | COL -1.5 | 38.8% | 40.0% | -1.2 pts | -5.0% | 2.45 |
| EDM @ CBJ (18:00 ET) | Total | Under 6 | 48.3% | 49.9% | -1.7 pts | -6.0% | 1.93 |
| EDM @ CBJ (18:00 ET) | Puck line | CBJ +1.5 | 59.0% | 61.7% | -2.7 pts | -5.0% | 1.61 |
| NYR @ STL (17:00 ET) | Puck line | STL -1.5 | 30.0% | 33.3% | -3.3 pts | -13.5% | 2.88 |
| NYR @ STL (17:00 ET) | Total | Over 6.5 | 44.8% | 48.6% | -3.8 pts | -10.4% | 2.00 |
| PHI @ CHI (15:00 ET) | Total | Under 6 | 47.7% | 52.3% | -4.6 pts | -10.3% | 1.85 |
| BOS @ NJD (19:00 ET) | Puck line | NJD -1.5 | 37.1% | 42.7% | -5.6 pts | -15.8% | 2.27 |
| PHI @ CHI (15:00 ET) | Puck line | CHI +1.5 | 59.4% | 65.1% | -5.7 pts | -10.2% | 1.51 |
| OTT @ NYI (19:00 ET) | Total | Under 5.5 | 41.6% | 48.2% | -6.7 pts | -16.8% | 2.00 |
| BOS @ NJD (19:00 ET) | Total | Over 6.5 | 45.2% | 54.1% | -8.9 pts | -18.6% | 1.80 |
| DAL @ MTL (19:00 ET) | Puck line | MTL +1.5 | 61.6% | 71.2% | -9.6 pts | -14.9% | 1.38 |
| COL @ ANA (20:00 ET) | Total | Over 6.5 | 44.8% | 54.6% | -9.8 pts | -19.3% | 1.80 |
| DAL @ MTL (19:00 ET) | Total | Under 5.5 | 41.6% | 53.5% | -11.9 pts | -23.8% | 1.83 |


## Player props: shots, points, assists, anytime goals (experimental, paper-trading only)

A player-level model (own recent shot rate, opponent, home ice, ice time, rest) against the market's over/under. **Experimental, no real stakes suggested.** "Take" is a lean to check against your own app's price.

| Player | Game | Stat / line | Take | Model expects | Model P(over) | Market P(over) | Edge on take | EV per $1 | Last 10 | Season avg |
|---|---|---|---|---|---|---|---|---|---|---|
| T. Zegras | PHI @ CHI (15:00 ET) | pts 0.5 | Under | 0.50 | 39.1% | 52.7% | +13.6 pts | +24.9% | 0 0 0 0 0 1 0 1 1 1 | 0.5 |
| D. Holloway | NYR @ STL (17:00 ET) | sog 2.5 | Over | 2.71 | 49.1% | 38.9% | +10.3 pts | +18.9% | 1 1 3 2 1 6 1 1 4 7 | 2.5 |
| W. Cuylle | NYR @ STL (17:00 ET) | pts 0.5 | Over | 0.67 | 48.9% | 39.1% | +9.7 pts | +16.8% | 2 0 0 3 1 1 0 0 1 0 | 0.6 |
| A. Fox | NYR @ STL (17:00 ET) | sog 1.5 | Under | 1.46 | 42.0% | 52.2% | +10.2 pts | +16.0% | 0 2 0 1 3 1 1 2 1 0 | 1.4 |
| W. Cuylle | NYR @ STL (17:00 ET) | sog 1.5 | Over | 2.35 | 65.4% | 53.9% | +11.5 pts | +15.8% | 4 3 0 2 5 3 2 5 2 0 | 2.2 |
| M. Zibanejad | NYR @ STL (17:00 ET) | sog 2.5 | Over | 2.66 | 48.0% | 39.3% | +8.8 pts | +15.3% | 2 1 0 1 3 5 4 2 4 3 | 2.1 |
| M. Michkov | PHI @ CHI (15:00 ET) | sog 1.5 | Under | 1.71 | 49.6% | 59.0% | +9.3 pts | +14.3% | 0 3 2 1 4 3 3 2 0 1 | 1.6 |
| J. Miller | NYR @ STL (17:00 ET) | sog 1.5 | Over | 2.54 | 69.1% | 58.5% | +10.7 pts | +14.0% | 3 1 2 0 3 2 3 1 3 3 | 2.1 |
| V. Tarasenko | NYR @ STL (17:00 ET) | pts 0.5 | Over | 0.57 | 43.7% | 37.2% | +6.5 pts | +13.5% | 1 0 0 2 1 1 0 0 0 1 | 0.6 |
| T. Kartye | NYR @ STL (17:00 ET) | pts 0.5 | Over | 0.56 | 42.8% | 36.4% | +6.4 pts | +13.5% | 0 1 0 0 0 1 0 0 0 1 | 0.5 |
| T. Konecny | PHI @ CHI (15:00 ET) | pts 0.5 | Under | 0.60 | 45.3% | 54.2% | +8.9 pts | +12.2% | 1 0 1 0 0 0 0 0 0 2 | 0.7 |
| T. Bertuzzi | PHI @ CHI (15:00 ET) | pts 0.5 | Under | 0.58 | 43.9% | 50.7% | +6.7 pts | +12.1% | 1 3 0 0 0 1 0 0 1 0 | 0.5 |


## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 508 | -3.2% | -12% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 463 | -2.7% | -11% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +11% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -7% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -42% to -3% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -12% to +6% | 64% | - |  |
| `edge_1pct` | 78 | -23.6% | -46% to -0% | 35% | -1.57% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 530 | -0.9% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 529 | -7.1% | -14% to -1% | 60% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 508 | -3.6% | -12% to +5% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 530 | -16.4% | -25% to -7% | 39% | -2.67% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -14% to +19% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -48% to +29% | 14% | - |  |
| `home_ml_control` | 483 | -7.9% | -16% to +0% | 51% | -2.49% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 530 | +4.1% | -3% to +11% | 63% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 38 | -37.6% | -70% to -3% | 26% | -1.36% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 78 | -24.3% | -47% to -1% | 36% | -2.27% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 122 | -2.0% | -19% to +15% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 74 | -10.0% | -48% to +35% | 22% | - |  |
| `parlay_players3` | 40 | +12.2% | -100% to +215% | 5% | - |  |
| `parlay_top2` | 65 | -56.6% | -87% to -21% | 9% | - |  |
| `parlay_top3` | 65 | -81.6% | -100% to -50% | 3% | - |  |
| `pts_edge` | 403 | -13.1% | -22% to -3% | 46% | - |  |
| `pts_over_control` | 410 | -0.2% | -9% to +8% | 58% | - |  |
| `pts_over_edge` | 349 | -22.1% | -34% to -10% | 36% | - |  |
| `pts_under_edge` | 396 | -5.8% | -15% to +4% | 52% | - |  |
| `puckline_dog_control` | 482 | -6.5% | -13% to +0% | 60% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 171 | -8.5% | -20% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 237 | -9.5% | -23% to +4% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 116 | -13.4% | -37% to +11% | 32% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 458 | -2.2% | -11% to +7% | 52% | - |  |
| `sog_over_control` | 462 | -3.3% | -13% to +6% | 48% | - |  |
| `sog_over_edge` | 353 | -8.3% | -18% to +2% | 46% | - |  |
| `sog_under_edge` | 419 | -3.1% | -12% to +6% | 52% | - |  |
| `totals_edge` | 296 | -5.2% | -16% to +6% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 207 | -4.6% | -18% to +8% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 254 | -23.3% | -37% to -8% | 31% | -2.75% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 483 | -13.5% | -24% to -3% | 37% | -2.75% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| PHI @ CHI | Moneyline | PHI moneyline | $10.00 | 1.69 | 56.5% | 57.9% |
| NYR @ STL | Moneyline | STL moneyline | $10.00 | 1.75 | 51.9% | 55.6% |
| EDM @ CBJ | Moneyline | EDM moneyline | $10.00 | 1.60 | 58.3% | 61.8% |
| DAL @ MTL | Moneyline | DAL moneyline | $10.00 | 1.88 | 57.5% | 52.2% |
| BOS @ NJD | Moneyline | NJD moneyline | $10.00 | 1.53 | 57.6% | 64.0% |
| OTT @ NYI | Moneyline | OTT moneyline | $10.00 | 1.54 | 61.5% | 63.6% |
| COL @ ANA | Moneyline | COL moneyline | $10.00 | 1.58 | 58.0% | 61.7% |
| PHI @ CHI | Total | Over 6 | $10.00 | 2.02 | 52.3% | 47.7% |
| NYR @ STL | Total | Under 6.5 | $10.00 | 1.91 | 55.2% | 51.4% |
| EDM @ CBJ | Total | Over 6 | $10.00 | 1.93 | 51.7% | 50.1% |
| DAL @ MTL | Total | Over 5.5 | $10.00 | 2.12 | 58.4% | 46.5% |
| BOS @ NJD | Total | Under 6.5 | $10.00 | 2.12 | 54.8% | 45.9% |
| OTT @ NYI | Total | Over 5.5 | $10.00 | 1.89 | 58.4% | 51.8% |
| COL @ ANA | Total | Under 6.5 | $10.00 | 2.15 | 55.2% | 45.4% |
| PHI @ CHI | Puck line | CHI +1.5 | $10.00 | 1.51 | 59.4% | 65.1% |
| NYR @ STL | Puck line | NYR +1.5 | $10.00 | 1.48 | 70.0% | 66.7% |
| EDM @ CBJ | Puck line | CBJ +1.5 | $10.00 | 1.61 | 59.0% | 61.7% |
| DAL @ MTL | Puck line | MTL +1.5 | $10.00 | 1.38 | 61.6% | 71.2% |
| BOS @ NJD | Puck line | BOS +1.5 | $10.00 | 1.69 | 62.9% | 57.3% |
| OTT @ NYI | Puck line | NYI +1.5 | $10.00 | 1.61 | 61.0% | 60.4% |
| COL @ ANA | Puck line | ANA +1.5 | $10.00 | 1.65 | 61.2% | 60.0% |

Total pretend stake $210.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
