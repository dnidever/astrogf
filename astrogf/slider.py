"""Interactive "what if" page: move the gf / damping of any fitted line, or a star's abundance, and see all stars change.

The page uses the fit's own Jacobian (no new synthesis).

Usage
-----
::

    python -m astrogf.slider ITER [--out DIR] [--chunks I0:I1] [--inline] [--title T]

- ``ITER``: iteration whose synthesis (``runs/iterNN``) and Jacobian (this iteration's, or the cached one it
  reuses) are used.
- ``--inline``: embed every chunk's data in ``index.html`` (single file, no server needed).
- ``--out``: report directory (default ``diag/slider_iterNN``). Without ``--inline`` the page fetches
  ``data/cNNNN.json``, so serve the directory (e.g. ``python -m http.server``).

Notes
-----
Model of each star's pixels (the solver's own pieces, :func:`astrogf.solve.star_block`):

- linear: M = cont (m + sum_p d_p J_p);
- curve of growth: M = cont exp(-A), A = -ln m + sum_p g_p (-J_p / m), with g = (10**d - 1) / ln 10 for gf and
  abundances (opacity scales with gf) and g = d for damping.

J_p is the response per dex from the +``DGF`` finite difference; both forms agree for small d. Check large
changes with :mod:`astrogf.try` (exact synspec), using the JSON of the page's "Copy changes" button.
"""
import os, sys, json, glob, base64, argparse
import numpy as np
from . import config as C

HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>astrogf line sliders — TITLE</title>
<meta name="claude:search" content="Interactive what-if tool for a stellar line-list calibration: sliders change one spectral line's log gf or damping (or a star's element abundance) and the model spectra of four stars redraw instantly against the observed atlases, with residuals and chi-square. Like a spectrum-synthesis playground or line-fitting sandbox.">
<style>
:root{color-scheme:light;--bg:#f7f7f8;--fg:#1d1d1f;--mut:#6b6b70;--line:#dedee3;--acc:#0b63ce;--chg:#e8590c}
*{box-sizing:border-box;min-width:0}body{margin:0;font:13px/1.4 -apple-system,system-ui,"Segoe UI",sans-serif;color:var(--fg);background:var(--bg)}
header{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:8px 14px;background:#fff;border-bottom:1px solid var(--line)}
header h1{font-size:15px;margin:0 8px 0 0}
button,select{font:inherit;padding:4px 10px;border:1px solid #bbb;background:#fff;border-radius:5px;cursor:pointer}
button:hover{background:#f0f0f0}button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
#wrap{display:grid;grid-template-columns:minmax(0,1fr) 400px;height:calc(100vh - 50px)}
#plots{overflow:auto;padding:8px 10px}#side{overflow:auto;border-left:1px solid var(--line);background:#fff}
canvas{display:block;width:100%;background:#fff;border:1px solid var(--line);margin-bottom:6px;cursor:crosshair}
.mut{color:var(--mut)}.small{font-size:12px}
.sec{padding:8px 10px;border-bottom:1px solid var(--line)}.sec h3{margin:0 0 6px;font-size:13px}
.tog{cursor:pointer;user-select:none}.tog:hover{color:var(--acc)}
.abst{margin:6px 0 2px;font-weight:600}
.prow{padding:5px 10px;border-bottom:1px solid #f0f0f2}.prow.sel{background:#eef5ff}.prow.chg .pv{color:var(--chg);font-weight:600}
.plab{display:flex;justify-content:space-between;gap:6px;cursor:pointer}.plab b{font-weight:600}
.pctl{display:grid;grid-template-columns:minmax(0,1fr) 62px 26px;gap:6px;align-items:center}
.pctl input[type=range]{width:100%}.pctl button{padding:0 4px}
.tag{display:inline-block;font-size:10px;padding:0 5px;border-radius:7px;background:#eee;margin-left:4px}
.tag.gf{background:#dbeafe}.tag.dmp{background:#fde2e2}.tag.res{background:#fae1fa}.tag.bnd{background:#ffe8cc}
details{margin-top:3px}summary{cursor:pointer;color:var(--mut);font-size:11px}
table{border-collapse:collapse}td,th{padding:1px 6px;text-align:right;font-size:11px}th{color:var(--mut);font-weight:500}
#stat{font-size:12px}#msg{color:var(--chg);font-size:12px}
textarea{width:100%;height:120px;font:11px ui-monospace,monospace}
</style></head><body>
<header><h1>Line sliders — TITLE</h1>
<button id="prev">◀</button><select id="csel"></select><button id="next">▶</button>
<span class="mut small">model:</span><button id="mlin">linear</button><button id="mcog" class="on">curve of growth</button>
<button id="reset">Reset chunk</button><button id="resetall">Reset all</button><button id="copy">Copy changes</button>
<span id="msg"></span></header>
<div id="wrap"><div id="plots"><div id="stat" class="small"></div><div id="canv"></div>
<p class="small mut">Black: atlas (grey: pixels the fit ignores). Grey line: model at iteration ITER. Coloured line: model with your changes.
Drag across a plot to zoom, double-click to reset. Ticks: blue gf, red damping, orange = changed; faint = the fit computed no derivative of that line for this star (it was judged too weak or not covered there), so moving it shows nothing in that panel. Approximation from the fit's
Jacobian (response per dex from a +0.2 dex step): trust it to a few tenths of a dex; check bigger moves with <code>astrogf.try</code>.</p>
<textarea id="out" style="display:none" readonly></textarea></div>
<div id="side"><div class="sec"><h3 id="abh" class="tog">▸ Abundances <span id="abn" class="mut small"></span></h3><div id="abbox" style="display:none"><label class="small mut"><input type="checkbox" id="abonly" checked> only elements with lines in this chunk</label><div class="small mut">offset from the start, dex</div><div id="abund" class="small"></div></div></div>
<div class="sec"><h3>Lines of this chunk</h3><div class="small mut">value = Δ log gf (or Δ log γ6) from the starting list; the fit's value is the start of the slider</div></div>
<div id="params"></div></div></div>
<!--INLINE-->
<script>
(() => {
const META = METAJSON;
const SC = {sun:'#2ca02c', arcturus:'#1f77b4', aldebaran:'#ff7f0e', epseri:'#d62728'};
const SL = {sun:'Sun (disk centre)', arcturus:'Arcturus', aldebaran:'Aldebaran', epseri:'ε Eri'};
const chg = {};      // pid -> new value (absolute offset from starting list)
const achg = {};     // "star:z" -> new abundance offset
let D = null, mode = 'cog', sel = -1, xr = null, cache = {};
const b64 = (s, T) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fs = (x, n = 2) => (x >= 0 ? '+' : '') + x.toFixed(n);

function prep(d) {
  for (const s in d.stars) { const S = d.stars[s];
    for (const k of ['w', 'f', 'm', 'cont', 'wt']) S[k] = b64(S[k], Float32Array);
    for (const c of S.cols) c.v = b64(c.d, Int16Array);
    S.lnm = S.m.map(x => -Math.log(Math.max(x, 1e-4)));
  }
  return d;
}
function delta(c) {            // change of this column's parameter from the fit's value
  if (c.k >= 0) { const p = D.params[c.k]; return (chg[p.pid] !== undefined ? chg[p.pid] : p.val) - p.val; }
  const a = META.abund[-c.k - 1]; const key = a.star + ':' + a.z; return (achg[key] !== undefined ? achg[key] : a.val) - a.val;
}
function model(S) {
  const n = S.w.length;
  if (mode === 'lin') { const M = Float64Array.from(S.m);
    for (const c of S.cols) { const dd = delta(c); if (!dd) continue; for (let i = 0; i < c.v.length; i++) M[c.i0 + i] += dd * c.v[i] * c.sc; }
    for (let i = 0; i < n; i++) M[i] *= S.cont[i]; return M; }
  const A = Float64Array.from(S.lnm);
  for (const c of S.cols) { const dd = delta(c); if (!dd) continue;
    const g = (c.k < 0 || D.params[c.k].typ === 'gf') ? (Math.pow(10, dd) - 1) / Math.LN10 : dd;
    for (let i = 0; i < c.v.length; i++) { const j = c.i0 + i; A[j] -= g * c.v[i] * c.sc / Math.max(S.m[j], 1e-4); } }
  const M = new Float64Array(n); for (let i = 0; i < n; i++) M[i] = S.cont[i] * Math.exp(-A[i]); return M;
}
function stats(S, M) { let x = 0, r = 0, k = 0; for (let i = 0; i < S.w.length; i++) if (S.wt[i] > 0) { const e = S.f[i] - M[i]; x += S.wt[i] * e * e; r += e * e; k++; } return [x / Math.max(k, 1), Math.sqrt(r / Math.max(k, 1))]; }

function draw() {
  if (!D) return;
  const host = document.getElementById('canv'); const names = Object.keys(D.stars);
  while (host.children.length > names.length) host.lastChild.remove();
  while (host.children.length < names.length) { const cv = document.createElement('canvas'); host.appendChild(cv); hook(cv); }
  const x0 = xr ? xr[0] : D.f0, x1 = xr ? xr[1] : D.f1; let st = [];
  names.forEach((s, k) => {
    const S = D.stars[s], cv = host.children[k], W = cv.clientWidth, H = 300, dpr = window.devicePixelRatio || 1;
    cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + 'px';
    const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const L = 44, R = 8, T = 18, H1 = 196, G = 8, H2 = H - T - H1 - G - 18;
    const M = model(S), M0 = S.cont.map((c, i) => c * S.m[i]);
    const [x2a, rma] = stats(S, M0), [x2b, rmb] = stats(S, M); st.push([s, x2a, x2b, rma, rmb]);
    let lo = 1; for (let i = 0; i < S.w.length; i++) if (S.w[i] >= x0 && S.w[i] <= x1) lo = Math.min(lo, S.f[i], M[i], M0[i]);
    lo = Math.max(-0.05, Math.min(0.9, lo - 0.03)); const hi = 1.07;
    const X = x => L + (x - x0) / (x1 - x0) * (W - L - R), Y = y => T + (hi - y) / (hi - lo) * H1, Yr = y => T + H1 + G + (0.08 - y) / 0.16 * H2;
    g.font = '11px system-ui'; g.fillStyle = '#333'; g.fillText(SL[s] || s, L + 4, 12);
    g.fillStyle = '#666'; g.fillText(`rms ${(100 * rma).toFixed(2)}% → ${(100 * rmb).toFixed(2)}%   χ²/px ${x2a.toFixed(2)} → ${x2b.toFixed(2)}   v ${S.v.toFixed(2)} km/s`, L + 130, 12);
    const blind = D.params.filter(p => chg[p.pid] !== undefined && Math.abs(chg[p.pid] - p.val) > 1e-6 && !p.seen.includes(s)).length;
    if (blind) { g.fillStyle = '#c92a2a'; g.fillText(`⚠ ${blind} changed line${blind > 1 ? 's' : ''} not in this star's Jacobian: effect not shown (check with astrogf.try)`, L + 520, 12); }
    if (sel >= 0) { const p = D.params[sel]; g.fillStyle = 'rgba(255,214,0,0.18)'; g.fillRect(X(p.lo - 0.1), T, X(p.hi + 0.1) - X(p.lo - 0.1), H1 + G + H2); }
    g.strokeStyle = '#ccc'; g.lineWidth = 1; g.strokeRect(L, T, W - L - R, H1); g.strokeRect(L, T + H1 + G, W - L - R, H2);
    g.fillStyle = '#888'; g.textAlign = 'right';
    for (let y = Math.ceil(lo * 10) / 10; y <= 1.0001; y += (hi - lo > 0.6 ? 0.2 : 0.1)) { g.fillText(y.toFixed(1), L - 4, Y(y) + 4); }
    g.fillText('+.05', L - 4, Yr(0.05) + 4); g.fillText('−.05', L - 4, Yr(-0.05) + 4); g.textAlign = 'left';
    g.save(); g.beginPath(); g.rect(L, T, W - L - R, H1 + G + H2); g.clip();
    g.strokeStyle = '#999'; g.beginPath(); g.moveTo(L, Yr(0)); g.lineTo(W - R, Yr(0)); g.stroke();
    for (let i = 0; i < S.w.length; i++) { const x = S.w[i]; if (x < x0 || x > x1) continue;
      g.fillStyle = S.wt[i] > 0 ? '#111' : '#bbb'; g.fillRect(X(x) - 1, Y(S.f[i]) - 1, 2, 2);
      g.fillStyle = '#c8c8c8'; g.fillRect(X(x) - 1, Yr(S.f[i] - M0[i]) - 1, 2, 2);
      g.fillStyle = SC[s] || '#555'; g.fillRect(X(x) - 1, Yr(S.f[i] - M[i]) - 1, 2, 2); }
    const line = (A, col, lw) => { g.strokeStyle = col; g.lineWidth = lw; g.beginPath(); let on = false;
      for (let i = 0; i < S.w.length; i++) { const x = S.w[i]; if (x < x0 - 1 || x > x1 + 1) continue;
        if (i > 0 && S.w[i] - S.w[i - 1] > 0.15) on = false; on ? g.lineTo(X(x), Y(A[i])) : g.moveTo(X(x), Y(A[i])); on = true; } g.stroke(); };
    line(M0, '#9a9a9a', 1); line(M, SC[s] || '#555', 1.4);
    D.params.forEach((p, j) => { const c = 0.5 * (p.lo + p.hi), ch = chg[p.pid] !== undefined && Math.abs(chg[p.pid] - p.val) > 1e-6;
      g.strokeStyle = ch ? '#e8590c' : (p.typ === 'gf' ? '#1f77b4' : '#d62728'); g.lineWidth = ch || j === sel ? 2.2 : 1;
      g.globalAlpha = p.seen.includes(s) ? 0.9 : 0.25; const y = p.typ === 'gf' ? T + 1 : T + 9;
      g.beginPath(); g.moveTo(X(c), y); g.lineTo(X(c), y + 7); g.stroke(); g.globalAlpha = 1; });
    g.restore();
    g.fillStyle = '#888'; g.textAlign = 'center';
    const step = (x1 - x0) > 10 ? 2 : (x1 - x0) > 4 ? 1 : (x1 - x0) > 1.5 ? 0.25 : 0.1;
    for (let x = Math.ceil(x0 / step) * step; x <= x1; x += step) g.fillText(step < 1 ? x.toFixed(2) : x.toFixed(0), X(x), H - 4);
    g.textAlign = 'left';
  });
  document.getElementById('stat').innerHTML = `<b>chunk ${D.c}</b> ${D.w0.toFixed(2)}–${D.w1.toFixed(2)} Å · iteration ${META.iter} · ` +
    st.map(r => `<span style="color:${SC[r[0]]}">${esc(r[0])}</span> χ² ${r[1].toFixed(2)}→<b>${r[2].toFixed(2)}</b>`).join(' · ');
}
function hook(cv) {
  let a = null;
  cv.onmousedown = e => { a = e.offsetX; };
  cv.onmouseup = e => { if (a === null) return; const b = e.offsetX, W = cv.clientWidth, L = 44, R = 8;
    if (Math.abs(b - a) > 6) { const x0 = xr ? xr[0] : D.f0, x1 = xr ? xr[1] : D.f1, f = v => x0 + (v - L) / (W - L - R) * (x1 - x0);
      xr = [f(Math.min(a, b)), f(Math.max(a, b))]; draw(); } a = null; };
  cv.ondblclick = () => { xr = null; draw(); };
}
function plist() {
  const el = document.getElementById('params');
  el.innerHTML = D.params.map((p, j) => {
    const v = chg[p.pid] !== undefined ? chg[p.pid] : p.val, ch = Math.abs(v - p.val) > 1e-6, L0 = p.lines[0];
    const abs = p.typ === 'gf' ? (L0 ? `log gf ${(L0.gf0 + v).toFixed(3)}` : '') : (L0 && L0.gw0 !== null ? `log γ6 ${(L0.gw0 + v).toFixed(3)}` : '');
    const tags = `<span class="tag ${p.typ}">${p.typ}</span>` + (p.rescued ? '<span class="tag res">rescued</span>' : '') + (p.bound ? '<span class="tag bnd">at bound</span>' : '');
    return `<div class="prow${j === sel ? ' sel' : ''}${ch ? ' chg' : ''}" data-j="${j}">
      <div class="plab"><span><b>${esc(p.sp)}</b> ${(0.5 * (p.lo + p.hi)).toFixed(3)}${tags}</span><span class="mut">${esc(abs)}</span></div>
      <div class="pctl"><input type="range" min="${p.plo}" max="${p.phi}" step="0.01" value="${v}"><span class="pv">${fs(v)}</span><button title="back to the fit's value">↺</button></div>
      <div class="small mut">fit ${fs(p.val)} · σ data ${p.sig === null ? '–' : p.sig.toFixed(3)} · seen by ${esc(p.seen.join(', '))}</div>
      <details><summary>${p.lines.length} line${p.lines.length > 1 ? 's' : ''} in this family</summary><table><tr><th>λ (Å)</th><th>species</th><th>E low</th><th>log gf₀</th><th>log γ6₀</th></tr>` +
      p.lines.map(l => `<tr><td>${l.wave.toFixed(3)}</td><td>${esc(l.sp)}</td><td>${l.elow.toFixed(2)}</td><td>${l.gf0.toFixed(3)}</td><td>${l.gw0 === null ? 'def.' : l.gw0.toFixed(2)}</td></tr>`).join('') + `</table></details></div>`;
  }).join('');
  el.querySelectorAll('.prow').forEach(r => { const j = +r.dataset.j, p = D.params[j], inp = r.querySelector('input'), pv = r.querySelector('.pv');
    inp.oninput = () => { chg[p.pid] = +inp.value; pv.textContent = fs(+inp.value); r.classList.toggle('chg', Math.abs(+inp.value - p.val) > 1e-6); sel = j; mark(); draw(); };
    r.querySelector('button').onclick = () => { delete chg[p.pid]; inp.value = p.val; pv.textContent = fs(p.val); r.classList.remove('chg'); draw(); };
    r.querySelector('.plab').onclick = () => { sel = j; xr = [p.lo - 1.5, p.hi + 1.5]; mark(); draw(); };
  });
}
function mark() { document.querySelectorAll('.prow').forEach(r => r.classList.toggle('sel', +r.dataset.j === sel)); }
let abOpen = false;
function abCount() { const n = META.abund.filter(a => { const k = a.star + ':' + a.z; return achg[k] !== undefined && Math.abs(achg[k] - a.val) > 1e-6; }).length;
  document.getElementById('abn').textContent = `(${META.abund.length} sliders${n ? ', ' + n + ' changed' : ''})`; }
function alist() {
  const el = document.getElementById('abund'); abCount();
  if (!META.abund.length) { el.innerHTML = '<span class="mut">none</span>'; return; }
  if (!abOpen) { el.innerHTML = ''; return; }
  const only = document.getElementById('abonly').checked;
  const here = new Set(D ? D.params.filter(p => p.typ === 'gf').map(p => p.sp.split(' ')[0]) : []);
  let last = null, html = '';
  META.abund.forEach((a, i) => { const key = a.star + ':' + a.z, v = achg[key] !== undefined ? achg[key] : a.val;
    if (only && !here.has(a.sym) && !(achg[key] !== undefined && Math.abs(achg[key] - a.val) > 1e-6)) return;
    if (a.star !== last) { html += `<div class="abst" style="color:${SC[a.star]}">${esc(SL[a.star] || a.star)}</div>`; last = a.star; }
    html += `<div class="pctl" data-i="${i}" title="${esc(a.star)} ${esc(a.sym)}"><span>${esc(a.sym)}
      <input type="range" min="${(a.val - 0.5).toFixed(2)}" max="${(a.val + 0.5).toFixed(2)}" step="0.01" value="${v}"></span><span class="pv">${fs(v, 2)}</span><button>↺</button></div>`; });
  el.innerHTML = html || '<span class="mut">no fitted abundance has lines in this chunk</span>';
  el.querySelectorAll('.pctl').forEach(r => { const a = META.abund[+r.dataset.i], key = a.star + ':' + a.z, inp = r.querySelector('input'), pv = r.querySelector('.pv');
    inp.oninput = () => { achg[key] = +inp.value; pv.textContent = fs(+inp.value); abCount(); draw(); };
    r.querySelector('button').onclick = () => { delete achg[key]; inp.value = a.val; pv.textContent = fs(a.val); abCount(); draw(); }; });
}
async function load(c) {
  const msg = document.getElementById('msg'); msg.textContent = 'loading…';
  try {
    if (!cache[c] && window.AGF_INLINE && AGF_INLINE[c]) cache[c] = prep(AGF_INLINE[c]);
    if (!cache[c]) { const r = await fetch(`data/c${String(c).padStart(4, '0')}.json`); if (!r.ok) throw new Error(r.status); cache[c] = prep(await r.json()); }
    D = cache[c]; sel = -1; xr = null; msg.textContent = ''; location.hash = 'c' + c;
    document.getElementById('csel').value = c; plist(); alist(); draw();
  } catch (e) { msg.textContent = 'could not load chunk ' + c + ' (' + e.message + ')'; }
}
const cs = document.getElementById('csel');
cs.innerHTML = META.chunks.map(c => `<option value="${c.c}">chunk ${c.c}: ${c.w0.toFixed(1)}–${c.w1.toFixed(1)} Å (${c.npar} par)</option>`).join('');
cs.onchange = () => load(+cs.value);
const stepc = d => { const i = META.chunks.findIndex(c => c.c === D.c) + d; if (i >= 0 && i < META.chunks.length) load(META.chunks[i].c); };
document.getElementById('prev').onclick = () => stepc(-1); document.getElementById('next').onclick = () => stepc(1);
document.addEventListener('keydown', e => { if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return; if (e.key === 'ArrowRight') stepc(1); if (e.key === 'ArrowLeft') stepc(-1); });
const setm = m => { mode = m; document.getElementById('mlin').classList.toggle('on', m === 'lin'); document.getElementById('mcog').classList.toggle('on', m === 'cog'); draw(); };
document.getElementById('mlin').onclick = () => setm('lin'); document.getElementById('mcog').onclick = () => setm('cog');
document.getElementById('reset').onclick = () => { D.params.forEach(p => delete chg[p.pid]); plist(); draw(); };
document.getElementById('resetall').onclick = () => { for (const k in chg) delete chg[k]; for (const k in achg) delete achg[k]; plist(); alist(); draw(); };
document.getElementById('copy').onclick = async () => {
  const out = {iteration: META.iter, root: META.root, changes: [], abund: []};
  for (const c of Object.values(cache)) for (const p of c.params) if (chg[p.pid] !== undefined && Math.abs(chg[p.pid] - p.val) > 1e-6)
    out.changes.push({pid: p.pid, chunk: c.c, species: p.sp, centre: +(0.5 * (p.lo + p.hi)).toFixed(3), type: p.typ, fit: p.val, new: chg[p.pid]});
  for (const a of META.abund) { const k = a.star + ':' + a.z; if (achg[k] !== undefined && Math.abs(achg[k] - a.val) > 1e-6) out.abund.push({star: a.star, z: a.z, fit: a.val, new: achg[k]}); }
  const txt = JSON.stringify(out, null, 1), ta = document.getElementById('out'); ta.value = txt; ta.style.display = 'block';
  try { await navigator.clipboard.writeText(txt); document.getElementById('msg').textContent = 'copied ' + out.changes.length + ' line and ' + out.abund.length + ' abundance changes'; }
  catch (e) { document.getElementById('msg').textContent = 'copy the JSON below (clipboard refused)'; }
};
document.getElementById('abh').onclick = () => { abOpen = !abOpen; document.getElementById('abbox').style.display = abOpen ? '' : 'none';
  document.getElementById('abh').firstChild.textContent = (abOpen ? '▾' : '▸') + ' Abundances '; alist(); };
document.getElementById('abonly').onchange = alist;
new ResizeObserver(() => draw()).observe(document.getElementById('plots'));
alist();
const h = location.hash.match(/^#c(\d+)$/);
load(h && META.chunks.some(c => c.c === +h[1]) ? +h[1] : META.chunks[0].c);
})();
</script></body></html>
"""


def b64(a, dt):
    """Base64 of an array cast to dtype `dt` (embedded in the page's JSON)."""
    return base64.b64encode(np.ascontiguousarray(a, dtype=dt).tobytes()).decode()


def main():
    """Command-line entry point (``python -m astrogf.slider``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("iter", type=int)
    ap.add_argument("--out", default=None)
    ap.add_argument("--chunks", default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--inline", action="store_true", help="embed all chunk data in index.html (one file; ~60 kB per chunk)")
    arg = ap.parse_args()
    it = arg.iter
    from . import solve as SV
    from . import qa as Q
    SV.DRY = True                               # never cache or write anything into the fit's directories
    out = (arg.out or C.ROOT + "diag/slider_iter{:02d}".format(it)).rstrip("/") + "/"
    os.makedirs(out + "data", exist_ok=True)
    st = SV.load_state(it)
    gl = SV.glob_list(st)
    fam = SV.DATA.fam
    nc = len(SV.DATA.ch["c0"])
    c0, c1 = (0, nc) if arg.chunks is None else map(int, arg.chunks.split(":"))
    chunks = list(range(c0, c1))
    lines, _ = Q.line_tables(it, chunks, st, fam, {})
    nz = len(st["abu_z"])
    abund = []                                  # free abundances of every fit_abund star: (index in gl, entry)
    for k, s in enumerate(C.ABU_STARS):
        for i, z in enumerate(st["abu_z"]):
            if st["abu_free_" + s][i]:
                abund.append((k * nz + i, dict(star=s, z=int(z), sym=Q.SYM.get(int(z), str(z)), val=round(float(st["abu_val_" + s][i]), 3))))
    meta_chunks, inline = [], {}
    for c in chunks:
        pids = np.where(st["p_active"] & (fam["chunk"][st["p_fam"]] == c))[0]
        if len(pids) == 0:
            continue
        stars, seen = {}, {int(p): [] for p in pids}
        for s in C.STARS:
            B = SV.star_block(it, st, c, s, pids, gl)
            if B is None:
                continue
            cont, m = B["cont"], B["m"]
            cols = []
            for j in range(len(pids)):
                col = B["J"][:, j] / cont
                if not B["have"][j]:
                    continue
                seen[int(pids[j])].append(s)
                nzp = np.where(np.abs(col) > 1e-5)[0]
                if len(nzp) == 0:
                    continue
                i0, i1 = int(nzp[0]), int(nzp[-1]) + 1
                v = col[i0:i1]
                sc = float(np.abs(v).max()) / 32000.0
                cols.append(dict(k=j, i0=i0, sc=sc, d=b64(np.round(v / sc), "<i2")))
            for a_i, (gi, a) in enumerate(abund):
                if a["star"] != s:
                    continue
                col = B["Jg"][:, gi] / cont
                nzp = np.where(np.abs(col) > 1e-5)[0]
                if len(nzp) == 0:
                    continue
                i0, i1 = int(nzp[0]), int(nzp[-1]) + 1
                v = col[i0:i1]
                sc = float(np.abs(v).max()) / 32000.0
                cols.append(dict(k=-(a_i + 1), i0=i0, sc=sc, d=b64(np.round(v / sc), "<i2")))
            stars[s] = dict(w=b64(B["w"], "<f4"), f=b64(B["f"], "<f4"), m=b64(m, "<f4"), cont=b64(cont, "<f4"),
                            wt=b64(B["wt"], "<f4"), v=round(float(B["v"]), 3), cols=cols)
        if not stars:
            continue
        lf = {}
        for r in lines.get(c, []):
            lf.setdefault(r["fam"], []).append(dict(wave=r["wave"], sp=r["sp"], elow=r["elow"], gf0=r["gf0"], gw0=r["gw0"]))
        params = []
        for j, p in enumerate(pids):
            f = int(st["p_fam"][p])
            L = sorted(lf.get(f, []), key=lambda q: -q["gf0"])
            val = float(st["p_val"][p])
            params.append(dict(pid=int(p), fam=f, sp=Q.species(fam["code"][f]), typ="gf" if st["p_type"][p] == 0 else "dmp",
                               lo=round(float(fam["lo"][f]), 3), hi=round(float(fam["hi"][f]), 3), val=round(val, 3),
                               plo=round(float(st["p_lo"][p]), 2), phi=round(float(st["p_hi"][p]), 2),
                               sig=None, rescued=bool(SV.DATA.rescued[f]),
                               bound=bool(val >= st["p_hi"][p] - 1e-3 or val <= st["p_lo"][p] + 1e-3),
                               seen=seen[int(p)], lines=L))
        f0, f1 = float(SV.DATA.ch["f0"][c]), float(SV.DATA.ch["f1"][c])
        d = dict(c=c, w0=float(SV.DATA.ch["c0"][c]), w1=float(SV.DATA.ch["c1"][c]), f0=f0, f1=f1, params=params, stars=stars)
        json.dump(d, open(out + "data/c{:04d}.json".format(c), "w"), separators=(",", ":"))
        if arg.inline:
            inline[c] = d
        meta_chunks.append(dict(c=c, w0=d["w0"], w1=d["w1"], npar=len(params)))
        print("chunk", c, len(params), "params", flush=True)
    meta = dict(iter=it, root=C.ROOT, chunks=meta_chunks, abund=[a for _, a in abund])
    title = arg.title or "{} iteration {}".format(os.path.basename(C.ROOT.rstrip("/")), it)
    html = (HTML.replace("TITLE", title).replace("ITER", str(it))
            .replace("METAJSON", json.dumps(meta, separators=(",", ":")).replace("</", "<\\/")))
    if arg.inline:
        html = html.replace("<!--INLINE-->", "<script>window.AGF_INLINE = " +
                            json.dumps(inline, separators=(",", ":")).replace("</", "<\\/") + ";</script>")
    open(out + "index.html", "w").write(html)
    print("wrote", out + "index.html", len(meta_chunks), "chunks")


if __name__ == "__main__":
    main()
