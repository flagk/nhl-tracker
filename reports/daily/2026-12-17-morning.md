# NHL model report: 2026-12-17 (morning run)

> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.

*Generated 2026-12-17 13:03 UTC · model `20261216-840b20` · probability source `online_platt` · bankroll $962.57 · quarter-Kelly x1, per-bet cap 2%, daily cap 5%*

> **Model health: ALERT.** recent log loss worse than elo baseline by 0.0181 (>2 SE); feature drift: h_early_w. Recommendations are suspended.

*Odds snapshot: 2026-12-17T13:02:07+00:00 · API credits left: 232*

## Summary

- 8 games · **0 recommended bet(s)** · total stake $0.00 (0.00% of bankroll)
- **No bets today.** Passing is the normal, expected outcome: the model only bets when it sees a sizeable, not-too-good-to-be-true edge over the market's no-vig price.

## Games

| Game | Goalies (away / home) | Model home win | Market no-vig home | Best price | Edge | EV per $1 | Stake | Decision |
|---|---|---|---|---|---|---|---|---|
| STL @ BOS (19:00 ET) | J. Hofer / J. Swayman (probable) | 57.9% | 54.4% | BOS 1.78 | +3.6% | - | - | no bet |
| CGY @ TBL (19:00 ET) | D. Wolf / A. Vasilevskiy (probable) | 67.0% | 68.4% | CGY 3.06 | +1.4% | - | - | no bet |
| LAK @ PIT (19:00 ET) | D. Kuemper / A. Silovs (probable) | 51.0% | 52.1% | LAK 2.02 | +1.1% | - | - | no bet |
| DET @ WSH (19:00 ET) | D. Tarasov / L. Thompson (probable) | 58.8% | 64.0% | DET 2.69 | +5.2% | - | - | no bet |
| SEA @ CBJ (19:00 ET) | J. Daccord / C. Talbot (probable) | 58.6% | 61.6% | SEA 2.53 | +3.0% | - | - | no bet |
| TOR @ NJD (19:30 ET) | A. Stolarz / C. Hellebuyck (probable) | 65.2% | 67.1% | TOR 2.90 | +1.9% | - | - | no bet |
| DAL @ EDM (20:00 ET) | J. Oettinger / D. Levi (probable) | 48.9% | 49.8% | DAL 1.92 | +0.9% | - | - | no bet |
| CAR @ UTA (21:00 ET) | P. Kochetkov / K. Vejmelka (probable) | 35.9% | 35.7% | UTA 2.71 | +0.2% | - | - | no bet |

## Why

**STL @ BOS (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: BOS have the clearly better goal differential this season (gap 0.45 goals/game). Goaltending edge to BOS (goals saved above expected).

**CGY @ TBL (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: TBL have the clearly better goal differential this season (gap 0.99 goals/game). TBL are creating the better share of expected goals recently.

**LAK @ PIT (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended

**DET @ WSH (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: WSH have the clearly better goal differential this season (gap 0.75 goals/game).

**SEA @ CBJ (19:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: CBJ are creating the better share of expected goals recently. Goaltending edge to CBJ (goals saved above expected).

**TOR @ NJD (19:30 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: NJD have the clearly better goal differential this season (gap 1.22 goals/game). NJD are creating the better share of expected goals recently.

**DAL @ EDM (20:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: DAL travelled 2,661 km across 1 time zone(s) since their last game. DAL are creating the better share of expected goals recently.

**CAR @ UTA (21:00 ET)**: No bet: model health check is ALERT (performance drift) - recommendations suspended
  - Context: CAR have the clearly better goal differential this season (gap 1.57 goals/game). CAR are creating the better share of expected goals recently. Goaltending edge to CAR (goals saved above expected).

## Track record (all logged recommendations that have resolved)

- Resolved games: **545** (bet on 23, passed on 96%); model log loss 0.6617, Brier 0.2347 (coin flip: 0.6931 / 0.2500)
- **Model vs market close** (545 games with odds): model log loss 0.6617 vs market 0.6495 (market better)
- Bets: 23 · staked $64.91 · profit $-37.43 · **ROI -57.7%** · win rate 17.4% · avg price 2.42
- Bankroll $962.57 · max drawdown 5.0% · current drawdown 3.7%
- **CLV**: mean -1.36% per $1 (95% CI -2.54% to -0.01%), beat the close on 26% of 23 bets
- ⚠️ 23 bets is far too few to tell skill from luck (detecting a true 3% ROI takes ~6,900 bets). Watch CLV.

| Predicted | Observed | Games |
|---|---|---|
| 39.6% | 34.8% | 69 |
| 46.4% | 41.2% | 68 |
| 49.9% | 39.7% | 68 |
| 52.8% | 51.5% | 68 |
| 55.4% | 48.5% | 68 |
| 58.3% | 55.9% | 68 |
| 61.7% | 67.7% | 68 |
| 68.3% | 76.5% | 68 |

## Paper trading (fake money, for measurement)

Every slate is also run through several alternative strategies with pretend stakes. They never affect real recommendations; they exist to learn what works faster than the selective live policy can. **`market_favorite` is a no-skill control**: a strategy only means something if it beats it by more than the noise.

| Strategy | Bets | ROI | 95% CI | Win rate | Avg CLV/$1 | What it tests |
|---|---|---|---|---|---|---|
| `always_over` | 508 | -3.2% | -11% to +5% | 50% | - | CONTROL: flat $10 on the Over of every game (no skill; shows what totals vig plus base rate cost) |
| `always_under` | 463 | -2.7% | -11% to +6% | 50% | - | CONTROL: flat $10 on the Under of every game (no skill; the mirror of always_over) |
| `ast_edge` | 267 | -0.9% | -12% to +10% | 59% | - |  |
| `ast_over_control` | 270 | +4.2% | -8% to +16% | 53% | - |  |
| `ast_over_edge` | 197 | -24.3% | -43% to -4% | 26% | - |  |
| `ast_under_edge` | 266 | -2.5% | -11% to +6% | 64% | - |  |
| `edge_1pct` | 78 | -23.6% | -48% to +0% | 35% | -1.57% | Live policy at a 1% raw-edge threshold instead of 3% |
| `every_game` | 530 | -0.9% | -8% to +6% | 59% | -2.10% | $10 on the model's preferred side of EVERY game with fresh odds, no edge filter, even at a negative edge |
| `every_puckline` | 529 | -7.1% | -14% to -1% | 60% | - | Goals model: $10 on its puck-line side of EVERY game with fresh spread odds, no edge filter |
| `every_total` | 508 | -3.6% | -12% to +5% | 50% | - | Goals model: $10 on its over/under side of EVERY game with fresh totals odds, no edge filter |
| `flat_model_side` | 530 | -16.4% | -26% to -7% | 39% | -2.67% | $10 on every game where the model sees any positive edge |
| `goal_control` | 270 | +1.8% | -15% to +20% | 36% | - |  |
| `goal_edge` | 152 | -12.2% | -48% to +28% | 14% | - |  |
| `home_ml_control` | 483 | -7.9% | -16% to +0% | 51% | -2.49% | CONTROL: flat $10 on the HOME team's moneyline in every game (no skill; is there a home-ice price bias?) |
| `market_favorite` | 530 | +4.1% | -3% to +11% | 63% | -2.13% | CONTROL: flat $10 on the market favourite (no skill; shows what the bookmaker margin costs) |
| `no_guard` | 38 | -37.6% | -70% to -3% | 26% | -1.36% | Live policy without the early-season guard (does the guard help?) |
| `no_shrink` | 78 | -24.3% | -46% to -1% | 36% | -2.27% | Live policy trusting the raw model fully (no shrinkage toward the market) |
| `over_edge` | 122 | -2.0% | -19% to +14% | 52% | - | Goals model: $10 on the Over only, when it has a 2%+ edge |
| `parlay_favorites_control` | 67 | -6.5% | -48% to +36% | 22% | - |  |
| `parlay_players3` | 40 | +12.2% | -100% to +215% | 5% | - |  |
| `parlay_top2` | 65 | -56.6% | -88% to -20% | 9% | - |  |
| `parlay_top3` | 65 | -81.6% | -100% to -50% | 3% | - |  |
| `pts_edge` | 403 | -13.1% | -23% to -4% | 46% | - |  |
| `pts_over_control` | 410 | -0.2% | -9% to +8% | 58% | - |  |
| `pts_over_edge` | 349 | -22.1% | -33% to -10% | 36% | - |  |
| `pts_under_edge` | 396 | -5.8% | -15% to +3% | 52% | - |  |
| `puckline_dog_control` | 482 | -6.5% | -13% to +0% | 60% | - | CONTROL: flat $10 on the +1.5 underdog of every game (no skill; what the puck-line vig costs) |
| `puckline_dog_edge` | 171 | -8.5% | -21% to +3% | 58% | - | Goals model: $10 on the +1.5 underdog side of the puck line, when it has a 2%+ edge |
| `puckline_edge` | 237 | -9.5% | -22% to +4% | 48% | - | Goals model: $10 on the puck-line side with a 3%+ raw edge vs the market (experimental market) |
| `puckline_fav_edge` | 116 | -13.4% | -36% to +10% | 32% | - | Goals model: $10 on the -1.5 favourite side of the puck line, when it has a 2%+ edge |
| `sog_edge` | 458 | -2.2% | -11% to +7% | 52% | - |  |
| `sog_over_control` | 462 | -3.3% | -13% to +6% | 48% | - |  |
| `sog_over_edge` | 353 | -8.3% | -19% to +2% | 46% | - |  |
| `sog_under_edge` | 419 | -3.1% | -12% to +6% | 52% | - |  |
| `totals_edge` | 296 | -5.2% | -16% to +6% | 49% | - | Goals model: $10 on the over/under side with a 3%+ raw edge vs the market (experimental market) |
| `under_edge` | 207 | -4.6% | -17% to +9% | 49% | - | Goals model: $10 on the Under only, when it has a 2%+ edge (are we better at low-scoring games?) |
| `underdog_ml` | 254 | -23.3% | -37% to -9% | 31% | -2.75% | $10 on the moneyline UNDERDOG, only when the model rates it 2%+ better than the market does |
| `underdog_ml_control` | 483 | -13.5% | -24% to -3% | 37% | -2.75% | CONTROL: flat $10 on the moneyline underdog of every game (no skill) |

---
> **Disclaimer.** This is a research and educational project. No model guarantees profit, and past or back-tested results do not predict future results. Sports betting carries a real risk of loss; only stake money you can afford to lose, and check that betting is legal where you live. Nothing here is financial advice.
