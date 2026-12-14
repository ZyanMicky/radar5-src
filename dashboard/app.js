'use strict';
/* LaunchLedger dashboard: renders window.RADAR (written by main.ts from the
   sealed snapshot). Board + detail + filters, hash deep-links for screenshots:
   #detail=<slug>  #verdict=WORTH IT  #cat=<category>  #watch=1  #sort=ev */
const R = window.RADAR;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const money = (v) => {
  const a = Math.abs(v);
  if (a >= 1e9) return '$' + (v / 1e9).toFixed(2) + 'B';
  if (a >= 1e6) return '$' + (v / 1e6).toFixed(1) + 'M';
  if (a >= 1e3) return '$' + (v / 1e3).toFixed(1) + 'k';
  return '$' + Math.round(v);
};
const full = (v) => '$' + Math.round(v).toLocaleString('en-US');
const badge = (v) => '<span class="badge ' + (v === 'WORTH IT' ? 'b-worth' : v === 'MARGINAL' ? 'b-marg' : 'b-skip') + '">' + v + '</span>';
const growthCell = (g) => g === null || g === undefined
  ? '<span class="flat">n/a</span>'
  : '<span class="' + (g > 0.5 ? 'pos' : g < -0.5 ? 'neg' : 'flat') + '">' + (g > 0 ? '+' : '') + g.toFixed(1) + '%</span>';

let selected = R.rows[0].slug;

function renderIntegrity() {
  const m = R.meta;
  $('integrity').innerHTML =
    '<div class="chip"><b>' + m.total + '</b><span>protocols audited</span></div>' +
    '<div class="chip teal"><b>' + m.ranked + '</b><span>ranked pre-token</span></div>' +
    '<div class="chip"><b>' + m.live + '</b><span>token already live</span></div>' +
    '<div class="chip grey"><b>' + m.excluded + '</b><span>excluded, reason named</span></div>' +
    '<div class="chip teal"><b>' + m.watchlist_covered + '/' + m.watchlist + '</b><span>watchlist covered</span></div>';
}
function renderStats() {
  const m = R.meta, v = R.validation;
  const top = R.rows[0];
  const bestEv = [...R.rows].sort((a, b) => b.ev_usd - a.ev_usd)[0];
  $('stats').innerHTML = [
    ['<span class="warn">' + money(m.total_implied) + '</span>', 'combined implied launch value of the ' + m.ranked + ' ranked protocols'],
    [money(top.implied_value_usd), 'top of the board: ' + esc(top.name) + ' (' + esc(top.category) + ', ' + top.multiple + '× TVL)'],
    ['<span class="good">' + m.verdicts['WORTH IT'] + ' WORTH IT</span>', m.verdicts.MARGINAL + ' marginal · ' + m.verdicts.SKIP + ' skip the wage bar'],
    [full(bestEv.ev_usd), 'best farm EV under the stated scenario: ' + esc(bestEv.name)],
    ['×' + v.cv_miss + ' miss', '10-fold median value miss vs ×' + v.baseline_miss + ' for the naive ' + v.baseline_mult + '× TVL baseline'],
    ['AUC ' + v.odds_auc, 'token-odds model out-of-fold (Brier ' + v.odds_brier + ') — useful, not clairvoyant'],
  ].map(([b, s]) => '<div class="stat"><b>' + b + '</b><span>' + s + '</span></div>').join('');
}

function currentRows() {
  const q = $('q').value.trim().toLowerCase();
  const cat = $('cat').value, verdict = $('verdict').value, sort = $('sort').value;
  let rows = R.rows.filter((r) =>
    (!cat || r.category === cat) &&
    (!verdict || r.verdict === verdict) &&
    (!$('watchOnly').checked || r.watchlist) &&
    (!q || (r.name + ' ' + r.slug + ' ' + r.category + ' ' + r.chains.join(' ')).toLowerCase().includes(q)));
  const key = { rank: (r) => r.rank, ev: (r) => -r.ev_usd, odds: (r) => -r.odds,
    tvl: (r) => -r.tvl_usd, growth: (r) => -(r.change_7d ?? -999), multiple: (r) => -r.multiple }[sort];
  return rows.sort((a, b) => key(a) - key(b) || a.rank - b.rank);
}
function renderBoard() {
  const rows = currentRows();
  $('count').textContent = rows.length + ' of ' + R.rows.length + ' shown';
  $('rows').innerHTML = rows.map((r) =>
    '<tr data-slug="' + esc(r.slug) + '"' + (r.slug === selected ? ' class="selected"' : '') + '>' +
    '<td class="num rank">' + r.rank + '</td>' +
    '<td><span class="pname">' + esc(r.name) + '</span>' + (r.watchlist ? '<span class="watch">watchlist</span>' : '') +
    '<span class="psub">' + esc(r.category) + ' · ' + esc(r.chains.slice(0, 3).join(', ')) + (r.chains.length > 3 ? ' +' + (r.chains.length - 3) : '') + '</span></td>' +
    '<td class="num">' + money(r.implied_value_usd) + '</td>' +
    '<td class="num">' + money(r.tvl_usd) + '</td>' +
    '<td class="num">' + growthCell(r.change_7d) + '</td>' +
    '<td class="num">' + Math.round(r.odds * 100) + '%<span class="oddsbar"><i style="width:' + Math.round(r.odds * 100) + '%"></i></span></td>' +
    '<td class="num rank">' + r.rank_lo + '–' + r.rank_hi + '</td>' +
    '<td>' + badge(r.verdict) + '</td>' +
    '<td class="num ' + (r.ev_usd >= 0 ? 'pos' : 'neg') + '" title="net EV under the stated wage-bar scenario">' + (r.ev_usd >= 0 ? '+' : '−') + money(Math.abs(r.ev_usd)) + '</td></tr>'
  ).join('') || '<tr><td colspan="9" style="color:var(--muted);padding:22px">No protocol matches those filters.</td></tr>';
  for (const tr of document.querySelectorAll('#rows tr[data-slug]')) {
    tr.addEventListener('click', () => { selected = tr.dataset.slug; renderBoard(); renderDetail(); });
  }
}

function renderDetail() {
  const r = R.rows.find((x) => x.slug === selected) || R.rows[0];
  const maxBar = Math.max(r.gross_usd, r.cost_usd, 1);
  $('detail').innerHTML =
    '<div class="detail-head"><div><h2>#' + r.rank + ' · ' + esc(r.name) + '</h2>' +
    '<p class="detail-sub">' + esc(r.category) + ' · ' + esc(r.chains.join(', ')) + '<br>' +
    'Tracked since ' + (r.listed_at || 'unknown') + ' (' + r.age_years + ' yrs tokenless) · records no token' +
    (r.watchlist ? ' · on the house watchlist' : ' · below the watchlist floor, ranked anyway') + '</p></div>' +
    badge(r.verdict) + '</div>' +
    '<p class="bigvalue">' + full(r.implied_value_usd) + '</p>' +
    '<p class="band">bootstrap band ' + money(r.value_lo) + ' – ' + money(r.value_hi) +
    ' · rank range ' + r.rank_lo + '–' + r.rank_hi + ' of ' + R.rows.length + ' (' + R.validation.bootstrap_refits + ' refits)</p>' +
    '<dl class="kv">' +
    '<dt>TVL</dt><dd>' + full(r.tvl_usd) + '</dd>' +
    '<dt>Implied multiple</dt><dd>' + r.multiple + '× TVL</dd>' +
    '<dt>7-day TVL change</dt><dd>' + (r.change_7d === null ? 'not reported' : (r.change_7d > 0 ? '+' : '') + r.change_7d.toFixed(2) + '%') + '</dd>' +
    '<dt>Token-record odds</dt><dd>' + Math.round(r.odds * 100) + '%</dd>' +
    '<dt>Cheapest farm chain</dt><dd>' + esc(r.cheapest_chain) + '</dd></dl>' +
    '<h3>Wage-bar ledger (stated scenario)</h3>' +
    '<div class="bar-row"><span>Expected pool share</span><div class="bar"><i style="width:' + Math.round(100 * r.gross_usd / maxBar) + '%;background:var(--teal)"></i></div><b>' + full(r.gross_usd) + '</b></div>' +
    '<div class="bar-row"><span>All-in farm cost</span><div class="bar"><i style="width:' + Math.round(100 * r.cost_usd / maxBar) + '%;background:var(--amber)"></i></div><b>' + full(r.cost_usd) + '</b></div>' +
    '<div class="bar-row"><span>Net EV</span><div class="bar"><i style="width:' + Math.round(100 * Math.abs(r.ev_usd) / maxBar) + '%;background:' + (r.ev_usd >= 0 ? 'var(--green)' : 'var(--red)') + '"></i></div><b>' + (r.ev_usd >= 0 ? '+' : '−') + full(Math.abs(r.ev_usd)) + '</b></div>' +
    '<h3>Farm plan</h3><ol class="steps">' + r.farm_steps.map((s) => '<li>' + esc(s) + '</li>').join('') + '</ol>';
}

function renderModel() {
  const v = R.validation;
  $('model').innerHTML =
    '<h2>Model, stated plainly</h2>' +
    '<p>Huber-robust ridge regression of log<sub>10</sub>(market cap) on the snapshot’s own ' +
    R.meta.train_n + ' live-token protocols that report a market cap — the size curve the live market ' +
    'actually pays, outliers downweighted, no hand-kept list of names.</p>' +
    '<div class="formula">log10(value) = w·[1, log10 TVL, log age, 7d growth, log chains, category]</div>' +
    '<p>Honest error bars: 10-fold median miss <b>×' + v.cv_miss + '</b> (naive ' + v.baseline_mult +
    '× TVL baseline: ×' + v.baseline_miss + '); walk-forward, oldest 70% → newest ' + v.walk_forward_test_n +
    ': <b>×' + v.walk_forward_miss + '</b>. A separate logistic model gives token-record odds ' +
    '(out-of-fold AUC <b>' + v.odds_auc + '</b>, Brier ' + v.odds_brier + ') — it separates, it does not prophesy. ' +
    'Rank ranges come from ' + v.bootstrap_refits + ' bootstrap refits.</p>' +
    '<h3>Wage-bar scenario</h3>' +
    '<p>Airdrop pool = 8% of implied value · active $1,000 farmer’s points weigh 10× passive · ' +
    'launch tilt from token odds · cost = 16 transactions + 6h at $15/h + 90 days’ capital carry. ' +
    'WORTH IT earns more than its whole cost again in EV; MARGINAL merely breaks even. ' +
    'Most rows fail the bar — that is what makes clearing it mean something.</p>' +
    '<h3>Fitted weights</h3><div class="coef">' +
    R.coefficients.map((c) => '<span>' + esc(c.name) + '</span><b>' + (c.weight >= 0 ? '+' : '') + c.weight + '</b>').join('') +
    '</div>';
}
function renderLower() {
  $('liveCard').innerHTML = '<h2>Already live — set aside, not ranked (' + R.meta.live + ')</h2>' +
    '<table class="mini"><thead><tr><th>Protocol</th><th>Symbol</th><th class="num">Market cap</th><th class="num">TVL</th></tr></thead><tbody>' +
    R.live_top.slice(0, 14).map((p) => '<tr><td>' + esc(p.name) + '</td><td>' + esc(p.symbol || '—') +
      '</td><td class="num">' + money(p.mcap_usd) + '</td><td class="num">' + money(p.tvl_usd) + '</td></tr>').join('') +
    '</tbody></table><p class="foot">These train the value model; ranking them as “pre-token” would be the oldest radar trick in the book.</p>';
  $('excludedCard').innerHTML = '<h2>Excluded — every one named (' + R.meta.excluded + ')</h2>' +
    '<p style="font-size:13px;color:#c9d6e6;line-height:1.6">' +
    R.excluded_reasons.map((e) => esc(e.reason) + ': <b>' + e.n + '</b>').join(' · ') + '</p>' +
    '<table class="mini"><thead><tr><th>Largest excluded</th><th>Category</th><th class="num">TVL</th><th>Why</th></tr></thead><tbody>' +
    R.excluded_examples.slice(0, 12).map((p) => '<tr><td>' + esc(p.name) + '</td><td>' + esc(p.category) +
      '</td><td class="num">' + money(p.tvl_usd) + '</td><td class="reason">' + esc(p.reasons.join(', ')) + '</td></tr>').join('') +
    '</tbody></table><p class="foot">Wrapped, staked, bridged, versioned and exchange products of tokens that already trade — excluded by the house rule, shown here so the accounting closes: ' +
    R.meta.ranked + ' + ' + R.meta.live + ' + ' + R.meta.excluded + ' = ' + R.meta.total + '.</p>';
}

function applyHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  if (h.get('detail') && R.rows.some((r) => r.slug === h.get('detail'))) selected = h.get('detail');
  if (h.get('verdict')) $('verdict').value = h.get('verdict');
  if (h.get('cat')) $('cat').value = h.get('cat');
  if (h.get('sort')) $('sort').value = h.get('sort');
  if (h.get('watch')) $('watchOnly').checked = true;
  if (h.get('q')) $('q').value = h.get('q');
}
const cats = [...new Set(R.rows.map((r) => r.category))].sort();
$('cat').innerHTML = '<option value="">All categories</option>' +
  cats.map((c) => '<option>' + esc(c) + '</option>').join('');
for (const id of ['q', 'cat', 'verdict', 'sort', 'watchOnly']) {
  $(id).addEventListener('input', renderBoard);
  $(id).addEventListener('change', renderBoard);
}
renderIntegrity(); renderStats(); applyHash(); renderBoard(); renderDetail(); renderModel(); renderLower();
