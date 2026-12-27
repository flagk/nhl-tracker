# NHL model report: 2026-12-27 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-27 13:06 UTC · model `20261226-175cc0` · probability source `online_platt` · bankroll $962.57 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-27T13:04:20+00:00 · API credits left: 141*

## Summary

- 7 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| PHI @ CHI (15:00 ET) | J. Woll / S. Knight (probable) | 43.5% | 41.6% | CHI 2.33 | +1.9% | - | - | no bet |
| NYR @ STL (17:00 ET) | J. Korpisalo / J. Hofer (probable) | 51.9% | 54.5% | NYR 2.15 | +2.6% | - | - | no bet |
| EDM @ CBJ (18:00 ET) | D. Levi / J. Greaves (probable) | 41.7% | 38.7% | CBJ 2.53 | +3.1% | - | - | no bet |
| DAL @ MTL (19:00 ET) | J. Oettinger / J. Fowler (probable) | 42.5% | 48.1% | DAL 1.88 | +5.6% | - | - | no bet |
| BOS @ NJD (19:00 ET) | J. Swayman / C. Hellebuyck (probable) | 57.6% | 64.8% | BOS 2.73 | +7.2% | - | - | no bet |
| OTT @ NYI (19:00 ET) | L. Ullmark / I. Sorokin (probable) | 38.5% | 36.1% | NYI 2.65 | +2.3% | - | - | no bet |
| COL @ ANA (20:00 ET) | M. Blackwood / V. Husso (probable) | 42.0% | 37.8% | ANA 2.55 | +4.2% | - | - | no bet |

## Why

**PHI @ CHI (15:00 ET)**: No bet: edge +1.9% below the 4% minimum (starting goalie unconfirmed)
  - Context: PHI have the clearly better goal differential this season (gap 0.78 goals/game). PHI are creating the better share of expected goals recently.

**NYR @ STL (17:00 ET)**: No bet: edge +2.6% below the 4% minimum (starting goalie unconfirmed)
  - Context: STL have the clearly better goal differential this season (gap 0.31 goals/game). NYR are creating the better share of expected goals recently.

**EDM @ CBJ (18:00 ET)**: No bet: edge +3.1% below the 4% minimum (starting goalie unconfirmed)
  - Context: EDM have the clearly better goal differential this season (gap 1.03 goals/game). CBJ is on the second night of a back-to-back. EDM travelled 2,738 km across 2 time zone(s) since their last game. Goaltending edge to EDM (goals saved above expected).

**DAL @ MTL (19:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.4% (< 1%)
  - Context: DAL have the clearly better goal differential this season (gap 0.41 goals/game). MTL is on the second night of a back-to-back. DAL are creating the better share of expected goals recently.

**BOS @ NJD (19:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.1% (< 1%)
  - Context: NJD have the clearly better goal differential this season (gap 0.58 goals/game). NJD and BOS are on the second night of a back-to-back.

**OTT @ NYI (19:00 ET)**: No bet: edge +2.3% below the 4% minimum (starting goalie unconfirmed); model win probability 38.5% below the 40% confidence floor
  - Context: OTT have the clearly better goal differential this season (gap 0.38 goals/game). NYI is on the second night of a back-to-back. OTT are creating the better share of expected goals recently.

**COL @ ANA (20:00 ET)**: No bet: expected value after shrinkage toward the market is only -0.0% (< 1%)
  - Context: COL have the clearly better goal differential this season (gap 0.93 goals/game). COL are creating the better share of expected goals recently. Goaltending edge to COL (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **605** (bet on 23, passed on 96%); model log loss 0.6645, Brier 0.2361 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (605 games with odds): model log loss 0.6645 vs market 0.6559 (market better)
- Bets: 23 · staked $64.91 · profit $-37.43 · **ROI -57.7%** · win rate 17.4% · avg price 2.42
- Bankroll $962.57 · max drawdown 5.0% · current drawdown 3.7%
- **CLV**: mean -1.36% per $1 (95% CI -2.55% to -0.04%), beat the close on 26% of 23 bets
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

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 508 | -3.2% | -11% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 463 | -2.7% | -11% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +11% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -8% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -43% to -3% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -12% to +6% | 64% | - |  |
| `edge_1pct` | 78 | -23.6% | -46% to -0% | 35% | -1.57% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 530 | -0.9% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 529 | -7.1% | -14% to -1% | 60% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 508 | -3.6% | -12% to +5% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 530 | -16.4% | -25% to -7% | 39% | -2.67% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -14% to +19% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -46% to +28% | 14% | - |  |
| `home_ml_control` | 483 | -7.9% | -16% to +1% | 51% | -2.49% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 530 | +4.1% | -3% to +11% | 63% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 38 | -37.6% | -70% to -3% | 26% | -1.36% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 78 | -24.3% | -47% to -2% | 36% | -2.27% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 122 | -2.0% | -19% to +15% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 74 | -10.0% | -48% to +35% | 22% | - |  |
| `parlay_players3` | 40 | +12.2% | -100% to +215% | 5% | - |  |
| `parlay_top2` | 65 | -56.6% | -87% to -21% | 9% | - |  |
| `parlay_top3` | 65 | -81.6% | -100% to -50% | 3% | - |  |
| `pts_edge` | 403 | -13.1% | -23% to -4% | 46% | - |  |
| `pts_over_control` | 410 | -0.2% | -10% to +8% | 58% | - |  |
| `pts_over_edge` | 349 | -22.1% | -33% to -11% | 36% | - |  |
| `pts_under_edge` | 396 | -5.8% | -15% to +4% | 52% | - |  |
| `puckline_dog_control` | 482 | -6.5% | -14% to +0% | 60% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 171 | -8.5% | -21% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 237 | -9.5% | -22% to +4% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 116 | -13.4% | -36% to +11% | 32% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 458 | -2.2% | -11% to +7% | 52% | - |  |
| `sog_over_control` | 462 | -3.3% | -13% to +6% | 48% | - |  |
| `sog_over_edge` | 353 | -8.3% | -19% to +2% | 46% | - |  |
| `sog_under_edge` | 419 | -3.1% | -12% to +6% | 52% | - |  |
| `totals_edge` | 296 | -5.2% | -16% to +6% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 207 | -4.6% | -18% to +9% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 254 | -23.3% | -37% to -8% | 31% | -2.75% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 483 | -13.5% | -24% to -3% | 37% | -2.75% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| PHI @ CHI | Moneyline | PHI moneyline | $10.00 | 1.67 | 56.5% | 58.4% |
| NYR @ STL | Moneyline | STL moneyline | $10.00 | 1.80 | 51.9% | 54.5% |
| EDM @ CBJ | Moneyline | EDM moneyline | $10.00 | 1.60 | 58.3% | 61.3% |
| DAL @ MTL | Moneyline | DAL moneyline | $10.00 | 1.88 | 57.5% | 51.9% |
| BOS @ NJD | Moneyline | NJD moneyline | $10.00 | 1.52 | 57.6% | 64.8% |
| OTT @ NYI | Moneyline | OTT moneyline | $10.00 | 1.54 | 61.5% | 63.9% |
| COL @ ANA | Moneyline | COL moneyline | $10.00 | 1.57 | 58.0% | 62.2% |

Total pretend stake $70.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
