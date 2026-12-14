# LaunchLedger — token launch radar

[![make.fun](https://make.fun/badge/token-radar-01.svg)](https://make.fun/c/token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/ZyanMicky/radar5-src/rank.svg)](https://make.fun/c/token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/ZyanMicky/radar5-src/reward.svg)](https://make.fun/c/token-radar-01)

Entry for the [make.fun token-radar-01 bounty](https://make.fun/c/token-radar-01)
(referral: https://make.fun/r/3p4skphc).

Every protocol in the sealed DefiLlama snapshot is accounted for exactly once:
**198 ranked** (records no token, not a wrapped/staked/versioned product of one
that trades), **416 live** (a token already records — these train the model),
**144 excluded** with the house-rule reason named. 198 + 416 + 144 = 758, and
the 40-protocol watchlist is covered 40/40.

## Model

- **Implied value**: Huber-robust ridge regression of log10(market cap) on log
  TVL, tokenless age, 7-day growth, chain breadth and category, fit on the
  snapshot's own 128 live-token protocols that report a market cap.
  10-fold median miss ×3.88 vs ×4.86 for the naive 0.214× TVL baseline;
  walk-forward (oldest 70% → newest 30%) ×4.78.
- **Token odds**: logistic model of P(a token records); out-of-fold AUC 0.728,
  Brier 0.208. Useful, not clairvoyant — the dashboard says so.
- **Rank ranges**: 80 bootstrap refits of the value model.
- **Wage-bar verdict**: a stated scenario (8% airdrop pool, active $1,000
  farmer at 10× points weight, 16 transactions, 6h at $15/h, 90-day carry)
  splits the board into 18 WORTH IT / 55 MARGINAL / 125 SKIP.

## Run

```sh
mkdir -p out
MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>
```

Node 22, standard library only, no network. Writes `board.json`, `data.js`,
`dashboard/`, `screenshots/` and `dossier.json` to the output directory.
Deterministic: two runs write identical bytes.

MIT licensed. Implied values are this board's own claim, never a promise that
a token launches; "records no token" is DefiLlama's record, not proof.
