# NHL model report: 2026-12-07 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-07 13:02 UTC · model `20261206-cc7624` · probability source `online_platt` · bankroll $955.24 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: WARN.** feature drift: h_early_w. Treat picks with extra scepticism.

*Odds snapshot: 2026-12-07T13:01:55+00:00 · API credits left: 387*

## Summary

- 4 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| COL @ NYI (13:00 ET) | M. Blackwood / I. Sorokin (probable) | 39.7% | 41.2% | COL 1.67 | +1.5% | - | - | no bet |
| CBJ @ TBL (19:00 ET) | C. Talbot / A. Vasilevskiy (probable) | 61.4% | 58.1% | TBL 1.68 | +3.3% | - | - | no bet |
| NJD @ NYR (19:00 ET) | C. Hellebuyck / D. Garand (probable) | 47.1% | 41.2% | NYR 2.36 | +5.9% | - | - | no bet |
| WSH @ VAN (21:00 ET) | L. Thompson / L. Meriläinen (probable) | 37.4% | 27.4% | VAN 3.60 | +10.0% | - | - | no bet |

## Why

**COL @ NYI (13:00 ET)**: No bet: edge +1.5% below the 4% minimum (starting goalie unconfirmed)
  - Context: COL have the clearly better goal differential this season (gap 1.05 goals/game). COL are creating the better share of expected goals recently.

**CBJ @ TBL (19:00 ET)**: No bet: edge +3.3% below the 4% minimum (starting goalie unconfirmed)
  - Context: TBL have the clearly better goal differential this season (gap 0.63 goals/game). TBL are creating the better share of expected goals recently.

**NJD @ NYR (19:00 ET)**: No bet: expected value after shrinkage toward the market is only +0.7% (< 1%)
  - Context: NJD have the clearly better goal differential this season (gap 0.57 goals/game). Division/rival game.

**WSH @ VAN (21:00 ET)**: No bet: model win probability 37.4% below the 40% confidence floor
  - Context: WSH have the clearly better goal differential this season (gap 1.50 goals/game). WSH are creating the better share of expected goals recently. Goaltending edge to WSH (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **476** (bet on 18, passed on 96%); model log loss 0.6639, Brier 0.2358 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (476 games with odds): model log loss 0.6639 vs market 0.6515 (market better)
- Bets: 18 · staked $49.64 · profit $-44.76 · **ROI -90.2%** · win rate 5.6% · avg price 2.46
- Bankroll $955.24 · max drawdown 4.5% · current drawdown 4.5%
- **CLV**: mean -2.07% per $1 (95% CI -3.10% to -0.91%), beat the close on 17% of 18 bets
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

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 456 | -4.3% | -13% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 411 | -1.2% | -10% to +9% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 204 | -2.4% | -15% to +11% | 58% | - |  |
| `ast_over_control` | 206 | +8.0% | -6% to +21% | 55% | - |  |
| `ast_over_edge` | 158 | -16.1% | -39% to +6% | 28% | - |  |
| `ast_under_edge` | 203 | -8.1% | -19% to +2% | 61% | - |  |
| `edge_1pct` | 65 | -32.7% | -57% to -7% | 31% | -1.67% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 476 | -0.3% | -8% to +7% | 59% | -2.08% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 475 | -5.7% | -13% to +1% | 61% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 456 | -6.0% | -14% to +2% | 49% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 476 | -16.1% | -26% to -7% | 39% | -2.69% | $10 on every game where the model sees any positive edge |
| `goal_control` | 207 | -4.2% | -22% to +16% | 34% | - |  |
| `goal_edge` | 127 | -14.7% | -52% to +31% | 13% | - |  |
| `home_ml_control` | 429 | -7.4% | -16% to +2% | 51% | -2.56% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 476 | +4.1% | -3% to +12% | 62% | -2.11% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 33 | -48.5% | -79% to -12% | 21% | -1.75% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 65 | -23.4% | -47% to +3% | 37% | -2.54% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 103 | -9.9% | -28% to +8% | 48% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 57 | -11.0% | -55% to +37% | 21% | - |  |
| `parlay_players3` | 35 | +28.2% | -100% to +260% | 6% | - |  |
| `parlay_top2` | 57 | -50.5% | -84% to -11% | 11% | - |  |
| `parlay_top3` | 57 | -79.1% | -100% to -43% | 4% | - |  |
| `pts_edge` | 341 | -14.5% | -25% to -4% | 45% | - |  |
| `pts_over_control` | 347 | -1.0% | -10% to +8% | 58% | - |  |
| `pts_over_edge` | 295 | -18.8% | -31% to -5% | 37% | - |  |
| `pts_under_edge` | 336 | -8.2% | -19% to +1% | 50% | - |  |
| `puckline_dog_control` | 428 | -4.6% | -12% to +3% | 62% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 148 | -5.4% | -18% to +7% | 60% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 207 | -6.3% | -20% to +8% | 49% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 104 | -9.6% | -34% to +15% | 34% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 396 | -3.9% | -13% to +5% | 51% | - |  |
| `sog_over_control` | 399 | -5.3% | -15% to +5% | 47% | - |  |
| `sog_over_edge` | 301 | -11.2% | -23% to -0% | 45% | - |  |
| `sog_under_edge` | 356 | -3.9% | -14% to +6% | 51% | - |  |
| `totals_edge` | 269 | -7.9% | -19% to +4% | 48% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 189 | -4.8% | -18% to +10% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 228 | -22.4% | -37% to -7% | 32% | -2.87% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 429 | -13.1% | -24% to -2% | 37% | -2.79% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

### Today's fake bets on every game (pretend money, NOT recommendations)

| Game | Type | Pretend pick | Pretend stake | Price | Model | Market |
|---|---|---|---|---|---|---|
| COL @ NYI | Moneyline | COL moneyline | $10.00 | 1.67 | 60.3% | 58.8% |
| CBJ @ TBL | Moneyline | TBL moneyline | $10.00 | 1.68 | 61.4% | 58.1% |
| NJD @ NYR | Moneyline | NJD moneyline | $10.00 | 1.66 | 52.9% | 58.8% |
| WSH @ VAN | Moneyline | WSH moneyline | $10.00 | 1.35 | 62.6% | 72.6% |

Total pretend stake $40.00. Settled results feed the `every_*` rows above; real bets follow the normal policy only.

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
