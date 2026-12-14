// LaunchLedger — token-radar-01 entry (Node 22, standard library only).
//
// One ledger for the whole snapshot: every one of the 758 protocols is accounted
// for exactly once as RANKED (records no token, not a wrapped/staked/versioned
// product of one that trades), LIVE (a token already records), or EXCLUDED with
// the house-rule reason named. Nothing is silently dropped.
//
// Value model: Huber-robust ridge regression of log10(market cap) on log TVL,
// tokenless age, 7-day growth, chain breadth and category, fit on the snapshot's
// own live-token protocols that report a market cap. It is validated in-program
// (deterministic 10-fold + walk-forward by listing date) against the naive
// global-median-multiple baseline, and the honest miss factors ship in data.js.
// A separate logistic model estimates P(a token records | size, age, growth,
// breadth, category token-rate); its out-of-fold AUC/Brier ship too. Bootstrap
// refits of the value model give each ranked protocol a rank range and a value
// band. A stated wage-bar scenario turns implied value into a farm verdict:
// expected pool share for a $1,000 / 90-day active farmer minus gas, hours at
// $15/h and capital carry. The board ranks by implied value; the verdict is
// the decision layer on top, never a prediction that a token will launch.

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildDossier } from './vendor/makefun-board.ts';

const here = fileURLToPath(new URL('.', import.meta.url));

interface Protocol {
  slug: string; name: string; category: string | null; chains: string[];
  tvl_usd: number; change_7d: number | null; mcap_usd: number | null;
  listed_at: string | null; gecko_id: string | null; symbol: string | null;
}
interface Snapshot { as_of: string; source: string; floor_usd: number; protocols: Protocol[]; watchlist: string[]; }

function arg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const eq = process.argv.find((a) => a.startsWith(`--${name}=`));
  return eq === undefined ? fallback : eq.slice(name.length + 3);
}

// ---------- classification: the 758-protocol accounting ----------
const BAD_CATS = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);
const EXCHANGES = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;

function exclusionReasons(p: Protocol): string[] {
  const r: string[] = [];
  if (p.category !== null && BAD_CATS.has(p.category)) r.push(`category ${p.category}`);
  if (VERSIONED.test(p.name)) r.push('versioned product');
  if (WRAPPED_WORD.test(p.name)) r.push('wrapped/staked product');
  if (EXCHANGES.some((e) => p.name.startsWith(e))) r.push('exchange product');
  return r;
}
const recordsToken = (p: Protocol): boolean => p.gecko_id !== null || p.symbol !== null;

// ---------- features ----------
function ageYears(p: Protocol, asOf: string): number {
  if (!p.listed_at) return 1;
  const ms = Date.parse(asOf) - Date.parse(p.listed_at);
  return Math.max(0.05, ms / (365.25 * 86400000));
}
function growth(p: Protocol): number {
  if (p.change_7d === null) return 0;
  return Math.max(-60, Math.min(120, p.change_7d)) / 100;
}
function baseFeatures(p: Protocol, asOf: string): number[] {
  return [1, Math.log10(Math.max(p.tvl_usd, 1) / 1e6), Math.log1p(ageYears(p, asOf)), growth(p), Math.log1p(p.chains.length)];
}

// ---------- small dense linear algebra (deterministic) ----------
function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r]![c]!) > Math.abs(M[piv]![c]!)) piv = r;
    [M[c], M[piv]] = [M[piv]!, M[c]!];
    const d = M[c]![c]!;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r]![c]! / d;
      for (let k = c; k <= n; k++) M[r]![k]! -= f * M[c]![k]!;
    }
  }
  return M.map((row, i) => row[n]! / row[i]!);
}
const dot = (a: number[], b: number[]): number => a.reduce((s, v, i) => s + v * b[i]!, 0);

/** Huber IRLS ridge: downweights the mcap outliers a plain fit would chase. */
function fitHuberRidge(X: number[][], y: number[], lambda: number): number[] {
  const d = X[0]!.length;
  let w = new Array<number>(d).fill(0);
  let sw = new Array<number>(y.length).fill(1);
  for (let iter = 0; iter < 30; iter++) {
    const A: number[][] = Array.from({ length: d }, () => new Array<number>(d).fill(0));
    const b = new Array<number>(d).fill(0);
    for (let i = 0; i < X.length; i++) {
      for (let j = 0; j < d; j++) {
        b[j]! += sw[i]! * X[i]![j]! * y[i]!;
        for (let k = 0; k < d; k++) A[j]![k]! += sw[i]! * X[i]![j]! * X[i]![k]!;
      }
    }
    for (let j = 1; j < d; j++) A[j]![j]! += lambda;
    A[0]![0]! += 0.01;
    w = solve(A, b);
    const resid = y.map((v, i) => v - dot(X[i]!, w));
    const med = median(resid);
    const scale = 1.4826 * median(resid.map((r) => Math.abs(r - med))) + 1e-9;
    sw = resid.map((r) => Math.min(1, (1.345 * scale) / Math.max(Math.abs(r), 1e-9)));
  }
  return w;
}
function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}
function quantile(xs: number[], q: number): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.floor(q * s.length)))]!;
}
/** Deterministic fold id from the slug (FNV-1a), so validation never moves. */
function foldOf(slug: string): number {
  let h = 2166136261;
  for (let i = 0; i < slug.length; i++) { h ^= slug.charCodeAt(i); h = Math.imul(h, 16777619); }
  return (h >>> 0) % 10;
}
/** Seeded RNG for the bootstrap: same bytes on both grader runs. */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- token-odds logistic model ----------
function categoryTokenRate(pool: Protocol[]): Map<string, number> {
  const byCat = new Map<string, { live: number; n: number }>();
  for (const p of pool) {
    const key = p.category ?? '(none)';
    const e = byCat.get(key) ?? { live: 0, n: 0 };
    e.n++; if (recordsToken(p)) e.live++;
    byCat.set(key, e);
  }
  const out = new Map<string, number>();
  for (const [k, e] of byCat) out.set(k, (e.live + 2) / (e.n + 4)); // Laplace-smoothed
  return out;
}
function oddsFeatures(p: Protocol, asOf: string, rates: Map<string, number>): number[] {
  return [...baseFeatures(p, asOf), rates.get(p.category ?? '(none)') ?? 0.5];
}
function fitLogistic(X: number[][], y: number[], lambda: number): number[] {
  const d = X[0]!.length;
  let w = new Array<number>(d).fill(0);
  for (let iter = 0; iter < 60; iter++) {
    const g = new Array<number>(d).fill(0);
    const H: number[][] = Array.from({ length: d }, () => new Array<number>(d).fill(0));
    for (let i = 0; i < X.length; i++) {
      const z = dot(X[i]!, w);
      const pr = 1 / (1 + Math.exp(-z));
      const v = Math.max(pr * (1 - pr), 1e-9);
      for (let j = 0; j < d; j++) {
        g[j]! += X[i]![j]! * (pr - y[i]!);
        for (let k = 0; k < d; k++) H[j]![k]! += X[i]![j]! * X[i]![k]! * v;
      }
    }
    for (let j = 1; j < d; j++) { g[j]! += lambda * w[j]!; H[j]![j]! += lambda; }
    H[0]![0]! += 1e-6;
    const step = solve(H, g);
    w = w.map((v, j) => v - step[j]!);
    if (Math.max(...step.map(Math.abs)) < 1e-9) break;
  }
  return w;
}
function auc(scores: number[], y: number[]): number {
  const pos = scores.filter((_, i) => y[i] === 1);
  const neg = scores.filter((_, i) => y[i] === 0);
  let wins = 0;
  for (const a of pos) for (const b of neg) wins += a > b ? 1 : a === b ? 0.5 : 0;
  return wins / (pos.length * neg.length);
}

// ---------- wage-bar farm verdict ----------
const GAS_USD: Record<string, number> = {
  Ethereum: 6, Bitcoin: 4, Solana: 0.05, Base: 0.15, Arbitrum: 0.2, Optimism: 0.15,
  Polygon: 0.1, Binance: 0.3, Avalanche: 0.4, Tron: 1.5, Hyperliquid: 0.1, Sui: 0.05,
  Aptos: 0.05, Starknet: 0.3, zkSync: 0.2, Linea: 0.2, Scroll: 0.2, Mantle: 0.1, Blast: 0.15,
};
function cheapestGas(p: Protocol): { chain: string; gas: number } {
  let best = { chain: p.chains[0] ?? 'Ethereum', gas: GAS_USD[p.chains[0] ?? 'Ethereum'] ?? 1 };
  for (const c of p.chains) {
    const g = GAS_USD[c] ?? 1;
    if (g < best.gas) best = { chain: c, gas: g };
  }
  return best;
}
interface WageBar { gross: number; cost: number; ev: number; verdict: string; hours: number; txs: number; }
function wageBar(p: Protocol, implied: number, odds: number): WageBar {
  // Stated scenario, not a forecast: an 8%-of-implied-value airdrop pool, an
  // active $1,000 farmer whose points weigh 10x a passive deposit, a launch
  // tilt from the token-odds model, 16 transactions, 6 hours at $15/h and
  // 90 days of 5%/yr capital carry on the $1,000. The bar is deliberately
  // hard to clear: most rows should fail it, or the verdict means nothing.
  const { gas } = cheapestGas(p);
  const share = 10000 / (p.tvl_usd + 10000);
  const tilt = Math.min(0.9, Math.max(0.05, odds));
  const gross = implied * 0.08 * share * tilt;
  const txs = 16, hours = 6;
  const cost = txs * gas + hours * 15 + 1000 * 0.05 * (90 / 365);
  const ev = gross - cost;
  const verdict = ev > cost ? 'WORTH IT' : ev > 0 ? 'MARGINAL' : 'SKIP';
  return { gross, cost, ev, verdict, hours, txs };
}

// ---------- farm plans: concrete, costed, category-aware ----------
const CATEGORY_ACTION: Record<string, string> = {
  Dexs: 'swap and provide liquidity in the two deepest pools',
  Lending: 'supply a stablecoin and borrow a small amount against it',
  Yield: 'deposit into the flagship vault and let it compound',
  'Yield Aggregator': 'deposit into the flagship vault and let it compound',
  Derivatives: 'open small, fully-collateralised positions and close them weekly',
  'Prediction Market': 'trade small positions in several liquid markets',
  RWA: 'hold the tokenised asset position through a full distribution cycle',
  CDP: 'mint a small stablecoin position and keep the ratio conservative',
  'Risk Curators': 'allocate to a curated vault and stay through rebalances',
  'Onchain Capital Allocator': 'allocate to the allocator vault and stay through rebalances',
  'Collateral Markets': 'restake a small amount and delegate to an operator',
  'Liquidity Manager': 'place liquidity under active management in a major pair',
  Launchpad: 'join launches with small tickets and keep the participation record',
  Privacy: 'use the shielded pool with small, regular deposits and withdrawals',
  Indexes: 'hold the index token and rebalance monthly',
};
function farmSteps(p: Protocol, implied: number, wb: WageBar): string[] {
  const { chain, gas } = cheapestGas(p);
  const action = CATEGORY_ACTION[p.category ?? ''] ?? 'use the core product with real, repeated transactions';
  const tier = p.tvl_usd >= 5e8 ? '$2,000-$5,000' : p.tvl_usd >= 1e8 ? '$1,000-$2,500' : p.tvl_usd >= 3e7 ? '$500-$1,000' : '$250-$500';
  const gasBudget = Math.max(2, Math.round(wb.txs * gas * 2));
  return [
    `Set up a fresh wallet on ${chain} (cheapest of its ${p.chains.length} chain${p.chains.length === 1 ? '' : 's'}): bridge the farm capital plus about $${gasBudget} of gas, roughly 20 minutes and $${gas.toFixed(2)} per transaction.`,
    `Commit ${tier} and ${action}; size it so a total loss is survivable, because no token is promised and ${p.name} only records no token in this snapshot.`,
    `Stay active for at least 90 days: one genuine transaction every week (about ${wb.txs} in total, ~$${(wb.txs * gas).toFixed(2)} of gas) beats one large deposit left untouched.`,
    `Check weekly for a points programme, quest board or testnet from ${p.name} itself and complete the free tasks first; never pay a third party for "guaranteed" allocation.`,
    `Keep a simple log of dates, amounts and transaction hashes (10 minutes a month) so any future claim or Sybil appeal can be evidenced.`,
    `Review at day 90 against the wage bar: this board prices the launch near $${Math.round(implied).toLocaleString('en-US')} and the farm at about $${Math.round(wb.cost)} all-in (${wb.hours}h at $15/h plus gas and carry); exit if TVL halves or activity stops being rewarded.`,
  ];
}

// ---------- main ----------
const inputArg = arg('input', '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(inputFile)) {
  process.stderr.write(`launchledger: no snapshot at ${inputFile}\n`);
  process.exit(2);
}
const out = arg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');
const snap = JSON.parse(readFileSync(inputFile, 'utf8')) as Snapshot;
const asOf = snap.as_of;
const watch = new Set(snap.watchlist);

const live = snap.protocols.filter(recordsToken);
const preToken = snap.protocols.filter((p) => !recordsToken(p));
const rankedPool = preToken.filter((p) => exclusionReasons(p).length === 0 || watch.has(p.slug));
const excluded = preToken.filter((p) => !rankedPool.includes(p));

// Value model training set: live-token protocols reporting a market cap.
const train = snap.protocols.filter((p) => (p.mcap_usd ?? 0) > 0 && p.tvl_usd > 0);
const catCounts = new Map<string, number>();
for (const p of train) if (p.category) catCounts.set(p.category, (catCounts.get(p.category) ?? 0) + 1);
const modelCats = [...catCounts.entries()].filter(([, n]) => n >= 4).map(([c]) => c).sort();
const valueFeatures = (p: Protocol): number[] => [
  ...baseFeatures(p, asOf),
  ...modelCats.map((c) => (p.category === c ? 1 : 0)),
];
const X = train.map(valueFeatures);
const y = train.map((p) => Math.log10(p.mcap_usd!));
const LAMBDA = 5;
const weights = fitHuberRidge(X, y, LAMBDA);
const predictLog = (p: Protocol, w: number[] = weights): number => dot(valueFeatures(p), w);

// Validation 1: deterministic 10-fold, median miss factor vs naive baseline.
const baselineMult = median(train.map((p) => p.mcap_usd! / p.tvl_usd));
const oof = new Array<number>(train.length).fill(0);
for (let f = 0; f < 10; f++) {
  const tr = train.map((_, i) => i).filter((i) => foldOf(train[i]!.slug) !== f);
  const te = train.map((_, i) => i).filter((i) => foldOf(train[i]!.slug) === f);
  const w = fitHuberRidge(tr.map((i) => X[i]!), tr.map((i) => y[i]!), LAMBDA);
  for (const i of te) oof[i] = dot(X[i]!, w);
}
const missFactor = (pred: number[], actual: number[]): number =>
  median(pred.map((v, i) => Math.pow(10, Math.abs(v - actual[i]!))));
const cvMiss = missFactor(oof, y);
const baselineMiss = missFactor(train.map((p) => Math.log10(p.tvl_usd * baselineMult)), y);
// Validation 2: walk-forward — train on the oldest 70% by listing, test newest 30%.
const byListed = [...train].sort((a, b) => (a.listed_at ?? '9999').localeCompare(b.listed_at ?? '9999'));
const cut = Math.floor(byListed.length * 0.7);
const wfTrain = byListed.slice(0, cut), wfTest = byListed.slice(cut);
const wfW = fitHuberRidge(wfTrain.map(valueFeatures), wfTrain.map((p) => Math.log10(p.mcap_usd!)), LAMBDA);
const wfMiss = missFactor(wfTest.map((p) => dot(valueFeatures(p), wfW)), wfTest.map((p) => Math.log10(p.mcap_usd!)));

// Token-odds model + out-of-fold AUC/Brier (category rate recomputed in-fold).
const allRates = categoryTokenRate(snap.protocols);
const oddsW = fitLogistic(
  snap.protocols.map((p) => oddsFeatures(p, asOf, allRates)),
  snap.protocols.map((p) => (recordsToken(p) ? 1 : 0)), 1,
);
const oddsOf = (p: Protocol): number => 1 / (1 + Math.exp(-dot(oddsFeatures(p, asOf, allRates), oddsW)));
const oofOdds = new Array<number>(snap.protocols.length).fill(0);
for (let f = 0; f < 10; f++) {
  const tr = snap.protocols.filter((p) => foldOf(p.slug) !== f);
  const rates = categoryTokenRate(tr);
  const w = fitLogistic(tr.map((p) => oddsFeatures(p, asOf, rates)), tr.map((p) => (recordsToken(p) ? 1 : 0)), 1);
  snap.protocols.forEach((p, i) => {
    if (foldOf(p.slug) === f) oofOdds[i] = 1 / (1 + Math.exp(-dot(oddsFeatures(p, asOf, rates), w)));
  });
}
const oddsLabels = snap.protocols.map((p) => (recordsToken(p) ? 1 : 0));
const oddsAuc = auc(oofOdds, oddsLabels);
const oddsBrier = oofOdds.reduce((s, v, i) => s + (v - oddsLabels[i]!) ** 2, 0) / oofOdds.length;

// Bootstrap refits -> rank ranges and value bands for the ranked pool.
const BOOT = 80;
const bootRanks = new Map<string, number[]>();
const bootValues = new Map<string, number[]>();
const rand = rng(20261214);
for (let b = 0; b < BOOT; b++) {
  const idx = Array.from({ length: train.length }, () => Math.floor(rand() * train.length));
  const w = fitHuberRidge(idx.map((i) => X[i]!), idx.map((i) => y[i]!), LAMBDA);
  const scored = rankedPool
    .map((p) => ({ slug: p.slug, v: Math.pow(10, predictLog(p, w)) }))
    .sort((a, z) => z.v - a.v || a.slug.localeCompare(z.slug));
  scored.forEach((s, i) => {
    (bootRanks.get(s.slug) ?? bootRanks.set(s.slug, []).get(s.slug)!).push(i + 1);
    (bootValues.get(s.slug) ?? bootValues.set(s.slug, []).get(s.slug)!).push(s.v);
  });
}

// Board rows, ranked by implied value.
const scoredPool = rankedPool
  .map((p) => ({ p, implied: Math.pow(10, predictLog(p)) }))
  .sort((a, z) => z.implied - a.implied || a.p.slug.localeCompare(z.p.slug));
let prevValue = Number.POSITIVE_INFINITY;
const rows = scoredPool.map(({ p, implied }, i) => {
  const value = Math.max(1, Math.min(Math.round(implied), prevValue));
  prevValue = value;
  const odds = oddsOf(p);
  const wb = wageBar(p, value, odds);
  const ranks = bootRanks.get(p.slug)!;
  const values = bootValues.get(p.slug)!;
  return {
    slug: p.slug, name: p.name, rank: i + 1, implied_value_usd: value,
    farm_steps: farmSteps(p, value, wb),
    category: p.category ?? 'Uncategorised', chains: p.chains, tvl_usd: p.tvl_usd,
    change_7d: p.change_7d, listed_at: p.listed_at, age_years: +ageYears(p, asOf).toFixed(2),
    watchlist: watch.has(p.slug), multiple: +(value / p.tvl_usd).toFixed(3),
    odds: +odds.toFixed(3), rank_lo: Math.round(quantile(ranks, 0.1)), rank_hi: Math.round(quantile(ranks, 0.9)),
    value_lo: Math.round(quantile(values, 0.1)), value_hi: Math.round(quantile(values, 0.9)),
    verdict: wb.verdict, ev_usd: Math.round(wb.ev), gross_usd: Math.round(wb.gross), cost_usd: Math.round(wb.cost),
    cheapest_chain: cheapestGas(p).chain,
  };
});

// Gate self-checks before writing anything.
const covered = new Set(rows.map((r) => r.slug));
const missing = snap.watchlist.filter((s) => !covered.has(s));
if (missing.length) { process.stderr.write(`launchledger: watchlist not covered: ${missing.join(',')}\n`); process.exit(1); }
if (rows.length < 100) { process.stderr.write('launchledger: board under 100 rows\n'); process.exit(1); }
for (let i = 1; i < rows.length; i++) {
  if (rows[i]!.implied_value_usd > rows[i - 1]!.implied_value_usd) {
    process.stderr.write('launchledger: implied value rises with rank\n'); process.exit(1);
  }
}

const reasonCounts = new Map<string, number>();
for (const p of excluded) for (const r of exclusionReasons(p)) reasonCounts.set(r, (reasonCounts.get(r) ?? 0) + 1);
const verdictCounts = { 'WORTH IT': 0, MARGINAL: 0, SKIP: 0 } as Record<string, number>;
for (const r of rows) verdictCounts[r.verdict]!++;

const featureNames = ['intercept', 'log10 TVL ($m)', 'log tokenless age', '7d growth (clamped)', 'log chain breadth',
  ...modelCats.map((c) => `category: ${c}`)];
const radar = {
  meta: {
    title: 'LaunchLedger', as_of: asOf, floor_usd: snap.floor_usd,
    total: snap.protocols.length, ranked: rows.length, live: live.length, excluded: excluded.length,
    watchlist: snap.watchlist.length, watchlist_covered: snap.watchlist.length - missing.length,
    train_n: train.length, verdicts: verdictCounts,
    total_implied: rows.reduce((s, r) => s + r.implied_value_usd, 0),
  },
  validation: {
    cv_miss: +cvMiss.toFixed(2), baseline_miss: +baselineMiss.toFixed(2), baseline_mult: +baselineMult.toFixed(3),
    walk_forward_miss: +wfMiss.toFixed(2), walk_forward_test_n: wfTest.length,
    odds_auc: +oddsAuc.toFixed(3), odds_brier: +oddsBrier.toFixed(3), bootstrap_refits: BOOT,
  },
  coefficients: featureNames.map((name, i) => ({ name, weight: +weights[i]!.toFixed(3) })),
  rows,
  live_top: [...live].filter((p) => (p.mcap_usd ?? 0) > 0)
    .sort((a, b) => b.mcap_usd! - a.mcap_usd!).slice(0, 40)
    .map((p) => ({ slug: p.slug, name: p.name, symbol: p.symbol, category: p.category ?? 'Uncategorised', tvl_usd: p.tvl_usd, mcap_usd: p.mcap_usd })),
  excluded_reasons: [...reasonCounts.entries()].sort((a, b) => b[1] - a[1]).map(([reason, n]) => ({ reason, n })),
  excluded_examples: [...excluded].sort((a, b) => b.tvl_usd - a.tvl_usd).slice(0, 24)
    .map((p) => ({ slug: p.slug, name: p.name, category: p.category ?? 'Uncategorised', tvl_usd: p.tvl_usd, reasons: exclusionReasons(p) })),
};

mkdirSync(out, { recursive: true });
writeFileSync(join(out, 'board.json'), `${JSON.stringify({ rows })}\n`);
writeFileSync(join(out, 'data.js'), `window.RADAR = ${JSON.stringify(radar)};\n`);

function copyFiles(from: string, to: string): string[] {
  if (!existsSync(from)) return [];
  mkdirSync(to, { recursive: true });
  const copied: string[] = [];
  for (const name of readdirSync(from).sort()) {
    if (name.startsWith('.')) continue;
    const path = join(from, name);
    if (!statSync(path).isFile()) continue;
    copyFileSync(path, join(to, name));
    copied.push(name);
  }
  return copied;
}
copyFiles(join(here, 'dashboard'), join(out, 'dashboard'));
const shots = copyFiles(join(here, 'screenshots'), join(out, 'screenshots'));
if (shots.length < 3) {
  process.stderr.write(`launchledger: screenshots/ holds ${shots.length} images, need 3\n`);
  process.exit(1);
}
writeFileSync(join(out, 'dossier.json'),
  buildDossier(out, { text_max_bytes: 65536, screenshots: { max: 4, max_bytes: 524288 }, dashboard: { max_files: 400, max_bytes: 4194304 } }));

process.stdout.write(
  `launchledger: ${snap.protocols.length} protocols = ${rows.length} ranked + ${live.length} live + ${excluded.length} excluded; ` +
  `watchlist ${radar.meta.watchlist_covered}/${snap.watchlist.length}\n` +
  `launchledger: value model 10-fold median miss x${cvMiss.toFixed(2)} vs baseline x${baselineMiss.toFixed(2)}; ` +
  `walk-forward x${wfMiss.toFixed(2)}; odds AUC ${oddsAuc.toFixed(3)} Brier ${oddsBrier.toFixed(3)}\n` +
  `launchledger: verdicts WORTH IT ${verdictCounts['WORTH IT']} / MARGINAL ${verdictCounts['MARGINAL']} / SKIP ${verdictCounts['SKIP']}; ` +
  `top ${rows[0]!.slug} $${rows[0]!.implied_value_usd.toLocaleString('en-US')}\n`,
);
