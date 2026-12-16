"""QA report of one iteration: one plot per chunk and an HTML viewer.

Every star is shown (atlas, model, residual, masked pixels, parameters), with a chunk table, prev/next
navigation, per-chunk parameter and line tables, and a CSV of every fitted line.

Usage
-----
::

    python -m astrogf.qa ITER [--out DIR] [--ncpu N] [--chunks I0:I1] [--ref ITER0] [--no-dump] [--title T]

- ``ITER``: iteration whose synthesis (``runs/iterNN``) is shown: the model is the state at ITER (before its
  step); the dashed line is the linearized model after the step.
- ``--ref``: also overlay the model of iteration ITER0 (e.g. 0: the starting list), grey.
- ``--out``: report directory (default ``diag/qa_iterNN``); open ``DIR/index.html``.
- ``--no-dump``: reuse existing ``diag/iterNN_dump_c*.npz`` (otherwise ``astrogf.solve ITER --dry --dump``
  makes them).

Run where the fit lives (needs ``runs/``, ``state/``, ``setup/``, ``obs/`` and the starting list). The report is
self-contained (``index.html`` + ``png/`` + ``lines.csv``).
"""
import os, sys, json, glob, argparse, subprocess, time
import numpy as np
from multiprocessing import Pool
from . import config as C
from . import lines as L

SYM = {1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne", 11: "Na", 12: "Mg",
       13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar", 19: "K", 20: "Ca", 21: "Sc", 22: "Ti", 23: "V",
       24: "Cr", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 31: "Ga", 32: "Ge", 37: "Rb", 38: "Sr",
       39: "Y", 40: "Zr", 41: "Nb", 42: "Mo", 56: "Ba", 57: "La", 58: "Ce", 59: "Pr", 60: "Nd", 62: "Sm", 63: "Eu",
       64: "Gd", 66: "Dy"}
ROMAN = ["I", "II", "III", "IV"]
SCOL = {"sun": "C2", "arcturus": "C0", "aldebaran": "C1", "epseri": "C3"}
SLAB = {"sun": "Sun (disk centre)", "arcturus": "Arcturus", "aldebaran": "Aldebaran", "epseri": "ε Eri"}


def species(code):
    """Species name (e.g. ``"Fe II"``) of a code."""
    z = int(np.floor(code + 1e-6)); ion = int(round((code - z) * 100))
    return "{} {}".format(SYM.get(z, str(z)), ROMAN[ion] if ion < len(ROMAN) else str(ion + 1))


def dumpfile(it, c):
    """Path of the solve dump of iteration `it`, chunk `c` (``diag/iterNN_dump_cCCCC.npz``)."""
    return C.ROOT + "diag/iter{:02d}_dump_c{:04d}.npz".format(it, c)


def plot_chunk(job):
    """Plot one chunk (all stars) to PNG (pool worker).

    Parameters
    ----------
    job : tuple
        ``(iter, chunk, ref_iter_or_None, out_dir)``.

    Returns
    -------
    dict
        Summary of the chunk for the HTML table: range, parameter counts and per-star rms before and after the
        step, chi2 per pixel, masked pixels and velocity.
    """
    it, c, ref, out = job
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(dumpfile(it, c))
    zr = np.load(dumpfile(ref, c)) if ref is not None and os.path.exists(dumpfile(ref, c)) else None
    stars = [str(s) for s in z["stars"]]
    n = len(stars)
    H = 1.75 + 3.1 * n                                     # inches: 1.4 for the rotated labels, 0.35 for the axis
    fig = plt.figure(figsize=(15, H))
    gs = fig.add_gridspec(2 * n, 1, height_ratios=[2.3, 0.8] * n, hspace=0.08, top=1 - 1.4 / H,
                          bottom=0.35 / H, left=0.05, right=0.99)
    ax = [fig.add_subplot(gs[i]) for i in range(2 * n)]
    for a in ax[1:]:
        a.sharex(ax[0])
    x0, x1 = float(z["c0"]) - C.FITPAD, float(z["c1"]) + C.FITPAD
    for k, s in enumerate(stars):
        a, r = ax[2 * k], ax[2 * k + 1]
        w, f, m, p, wt = z[s + "_w"], z[s + "_f"], z[s + "_m"], z[s + "_p"], z[s + "_wt"]
        u = wt > 0
        a.plot(w[~u], f[~u], ".", color="0.75", ms=1.5, zorder=1)
        a.plot(w[u], f[u], "k.", ms=1.5, zorder=2, label="atlas (grey: not fit)")
        if zr is not None and s + "_w" in zr.files:
            a.plot(zr[s + "_w"], zr[s + "_m"], "-", color="0.6", lw=0.8, zorder=3, label="iter {}".format(ref))
        a.plot(w, m, "-", color=SCOL.get(s, "C4"), lw=1.0, zorder=4, label="iter {} model".format(it))
        a.plot(w, p, "--", color="C3" if s != "epseri" else "C5", lw=0.7, zorder=5, label="after step (linear)")
        res = f - m
        r.plot(w[~u], res[~u], ".", color="0.75", ms=1.2)
        r.plot(w[u], res[u], ".", color=SCOL.get(s, "C4"), ms=1.2)
        r.axhline(0, color="k", lw=0.5)
        rms = np.sqrt(np.mean(res[u] ** 2)) if u.any() else np.nan
        a.text(0.005, 0.04, "{}   rms {:.4f}   v {:+.2f} km/s   {} px ({} masked)".format(
            SLAB.get(s, s), rms, float(z[s + "_v"]), len(w), int((~u).sum())), transform=a.transAxes, fontsize=9,
            bbox=dict(fc="w", ec="none", alpha=0.8))
        lo = min(0.95, np.nanmin(np.concatenate([f, m])) - 0.03) if len(f) else 0.3
        a.set_ylim(max(lo, -0.02), 1.08)
        r.set_ylim(-0.08, 0.08)
        r.set_ylabel("obs−mod", fontsize=8)
        a.tick_params(labelbottom=False, labelsize=8)
        r.tick_params(labelbottom=(k == n - 1), labelsize=8)
        hv = z[s + "_have"]
        for j, (cen, t) in enumerate(zip(z["cen"], z["typ"])):
            col = "magenta" if z["rescued"][j] and t == 0 else ("C0" if t == 0 else "C3")
            if z["at_bound"][j]:
                col = "orange"
            ls = "-" if z["keep"][j] else ":"
            al = 0.8 if hv[j] else 0.25
            a.plot([cen, cen], [1.03 + 0.025 * t, 1.07 + 0.025 * t], color=col, lw=1.1, ls=ls, alpha=al)
            r.axvline(cen, color=col, lw=0.5, ls=ls, alpha=0.3 * al)
        if k == 0:
            a.legend(fontsize=7, loc="lower right", ncol=4, framealpha=0.8)
    # labels of the gf parameters above the first panel
    a0 = ax[0]
    tr = a0.get_xaxis_transform()
    for j, (cen, t) in enumerate(zip(z["cen"], z["typ"])):
        if t != 0:
            continue
        col = "magenta" if z["rescued"][j] else ("orange" if z["at_bound"][j] else ("C0" if z["keep"][j] else "0.5"))
        a0.text(cen, 1.09, "{} {:.2f}  {:+.2f}".format(species(z["code"][j]), cen, z["val"][j] + z["step"][j]),
                rotation=90, fontsize=6, color=col, transform=tr, ha="center", va="bottom")
    ax[-1].set_xlim(x0, x1)
    ax[-1].set_xlabel("air wavelength, star rest frame (Å)", fontsize=9)
    fig.savefig(out + "png/c{:04d}.png".format(c), dpi=72)
    plt.close(fig)
    # summary numbers
    rec = dict(c=int(c), w0=round(float(z["c0"]), 2), w1=round(float(z["c1"]), 2), npar=int(len(z["pid"])),
               nfit=int(z["keep"].sum()), stars={})
    for s in stars:
        u = z[s + "_wt"] > 0
        res = (z[s + "_f"] - z[s + "_m"])[u]
        rp = (z[s + "_f"] - z[s + "_p"])[u]
        rec["stars"][s] = dict(rms=round(float(np.sqrt(np.mean(res ** 2))), 5) if u.any() else None,
                               rms_after=round(float(np.sqrt(np.mean(rp ** 2))), 5) if u.any() else None,
                               chi2=round(float(np.sum(z[s + "_wt"][u] * res ** 2) / max(u.sum(), 1)), 3),
                               npix=int(len(u)), nmask=int((~u).sum()), v=round(float(z[s + "_v"]), 3))
    return rec


def line_tables(it, chunks, st, fam, steps):
    """Per chunk: every line of the chunk's candidate families, with starting and current gf / damping.

    Parameters
    ----------
    it : int
    chunks : list of int
    st : dict
        State.
    fam : dict
        Families.
    steps : dict
        ``{pid: step}``.

    Returns
    -------
    out : dict
        Table rows per chunk (for the HTML page).
    rows_csv : list
        Rows of ``lines.csv``.
    """
    a = L.read(C.ATOMLIST)
    gfv, dmv, gfp, dmp = {}, {}, {}, {}
    for p, (f, t, v, act) in enumerate(zip(st["p_fam"], st["p_type"], st["p_val"], st["p_active"])):
        (gfv if t == 0 else dmv)[int(f)] = (float(v), float(steps.get(p, 0.0)), bool(act))
        (gfp if t == 0 else dmp)[int(f)] = p
    out, rows_csv = {}, []
    stars = list(C.STARS)
    for c in chunks:
        rows = []
        for f in np.where(fam["chunk"] == c)[0]:
            mem = fam["flat"][fam["off"][f]:fam["off"][f + 1]]
            gmax = a["v"][mem, L.GF].max()
            g = gfv.get(int(f), (0.0, 0.0, False))
            d = dmv.get(int(f))
            vis = [s for s in stars if "p_" + s in fam and fam["c_" + s][f] >= 0.3 and fam["p_" + s][f] > C.PROXY_MIN[s]]
            status = "fitted" if g[2] else "pruned"
            if "rescued" in fam and fam["rescued"][f]:
                status += ",rescued"
            for i in mem:
                v = a["v"][i]
                gw0 = float(v[L.GW])
                row = dict(fam=int(f), wave=round(float(v[0]) * 10, 3), sp=species(v[1]), code=round(float(v[1]), 2),
                           elow=round(min(abs(v[3]), abs(v[5])) / 8065.54, 3), gf0=round(float(v[2]), 3),
                           dgf=round(g[0], 3), dgf_step=round(g[1], 3), gw0=round(gw0, 3) if gw0 != 0 else None,
                           dgw=round(d[0], 3) if (d and gw0 != 0) else None,
                           dgw_step=round(d[1], 3) if (d and gw0 != 0) else None,
                           dmp_fit=bool(d and d[2]), status=status, weak=bool(v[2] < gmax - 2.0), stars=",".join(vis))
                rows.append(row)
                rows_csv.append((c, row))
        rows.sort(key=lambda r: r["wave"])
        out[int(c)] = rows
    return out, rows_csv


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>astrogf QA — TITLE</title>
<meta name="claude:search" content="Quality-check viewer for an astrophysical line-list calibration: one plot per wavelength chunk of stellar spectra (observed atlas, model, residuals) with a sortable chunk table, previous/next navigation and tables of every spectral line's starting and fitted log gf and damping. Like a paged plot browser or QA dashboard.">
<style>
:root{color-scheme:light;--bg:#fafafa;--fg:#1d1d1f;--mut:#666;--line:#ddd;--acc:#0b63ce;--bad:#c0392b;--hl:#fff4c2}
*{box-sizing:border-box}body{margin:0;font:13px/1.4 -apple-system,system-ui,"Segoe UI",sans-serif;color:var(--fg);background:var(--bg)}
header{padding:10px 16px;border-bottom:1px solid var(--line);background:#fff;display:flex;gap:24px;align-items:baseline;flex-wrap:wrap}
header h1{font-size:16px;margin:0}header .meta{color:var(--mut)}
#wrap{display:grid;grid-template-columns:430px 1fr;height:calc(100vh - 48px)}
#side{border-right:1px solid var(--line);overflow:auto;background:#fff}
#main{overflow:auto;padding:10px 16px}
table{border-collapse:collapse;width:100%}th,td{padding:3px 6px;border-bottom:1px solid #eee;text-align:right;white-space:nowrap}
th{position:sticky;top:0;background:#f3f3f3;cursor:pointer;font-weight:600;user-select:none}
td:first-child,th:first-child{text-align:left}
#ctab tr{cursor:pointer}#ctab tr:hover{background:#f0f6ff}#ctab tr.sel{background:#dbe9ff}
.bad{color:var(--bad);font-weight:600}.mut{color:var(--mut)}
.bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
button{font:inherit;padding:4px 10px;border:1px solid #bbb;background:#fff;border-radius:4px;cursor:pointer}
button:hover{background:#f0f0f0}input[type=text],select{font:inherit;padding:3px 6px;border:1px solid #bbb;border-radius:4px}
#img{max-width:100%;border:1px solid var(--line);background:#fff}
.tabs{display:flex;gap:4px;margin:10px 0 6px}.tabs button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.pill{display:inline-block;padding:0 6px;border-radius:8px;font-size:11px;background:#eee;margin-left:4px}
.ch{background:var(--hl)}.legend span{margin-right:14px}
#summ td,#summ th{text-align:right}#summ td:first-child{text-align:left}
.small{font-size:12px}
</style></head><body>
<header><h1>astrogf QA — TITLE</h1><span class="meta">META</span>
<span class="meta"><a href="lines.csv">lines.csv</a> (every line of every candidate family)</span></header>
<div id="wrap">
<div id="side">
 <div style="padding:8px" class="bar">
  <input type="text" id="flt" placeholder="filter: 15500-15800 or chunk no." style="width:190px">
  <select id="sortsel"></select>
 </div>
 <table id="ctab"><thead></thead><tbody></tbody></table>
</div>
<div id="main">
 <div class="bar"><button id="prev">◀ prev</button><button id="next">next ▶</button>
  <span id="title" style="font-weight:600;font-size:14px"></span><span class="mut small">← / → keys</span></div>
 <div id="sinfo" class="small"></div>
 <div class="legend small mut">ticks: <span style="color:#1f77b4">■ gf</span><span style="color:#d62728">■ damping</span>
  <span style="color:magenta">■ rescued</span><span style="color:orange">■ at bound</span><span>dotted = pruned/frozen</span>
  <span>faint = this star does not constrain it</span>; labels: species, centre, Δlog gf after step</div>
 <img id="img" alt="chunk plot">
 <div class="tabs"><button id="tlin" class="on">Lines</button><button id="tpar">Parameters</button><button id="tsum">Run summary</button></div>
 <div id="tabbody"></div>
</div></div>
<script>
const D = DATA;
const stars = D.stars;
let order = D.chunks.map((_, i) => i), cur = 0, tab = 'lin', onlyChanged = false, hideWeak = true;
const f3 = x => (x === null || x === undefined) ? '' : (+x).toFixed(3);
const fs = x => (x === null || x === undefined) ? '' : ((x >= 0 ? '+' : '') + (+x).toFixed(3));
const worst = c => Math.max(...stars.map(s => c.stars[s] && c.stars[s].rms !== null ? c.stars[s].rms / D.rmsmed[s] : 0));
const sorts = [['wavelength', c => c.w0], ['worst star (rms / median)', c => -worst(c)]]
  .concat(stars.map(s => ['rms ' + s, c => -(c.stars[s] && c.stars[s].rms !== null ? c.stars[s].rms : -1)]))
  .concat([['parameters', c => -c.npar]]);
const ss = document.getElementById('sortsel');
sorts.forEach((s, i) => { const o = document.createElement('option'); o.value = i; o.textContent = 'sort: ' + s[0]; ss.appendChild(o); });
function rebuild() {
  const q = document.getElementById('flt').value.trim();
  let idx = D.chunks.map((_, i) => i);
  if (q) {
    const m = q.match(/^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)$/);
    if (m) idx = idx.filter(i => D.chunks[i].w1 >= +m[1] && D.chunks[i].w0 <= +m[2]);
    else if (/^\d+$/.test(q)) idx = idx.filter(i => D.chunks[i].c == +q || (D.chunks[i].w0 <= +q && D.chunks[i].w1 >= +q));
  }
  const key = sorts[+ss.value][1];
  idx.sort((a, b) => key(D.chunks[a]) - key(D.chunks[b]));
  order = idx;
  const th = document.querySelector('#ctab thead');
  th.innerHTML = '<tr><th>chunk</th><th>Å</th><th>par</th>' + stars.map(s => `<th title="rms (obs−model), unmasked pixels">${s.slice(0, 4)}</th>`).join('') + '</tr>';
  const tb = document.querySelector('#ctab tbody');
  tb.innerHTML = order.map(i => {
    const c = D.chunks[i];
    return `<tr data-i="${i}"><td>${c.c}</td><td>${c.w0.toFixed(1)}–${c.w1.toFixed(1)}</td><td>${c.nfit}/${c.npar}</td>` +
      stars.map(s => { const r = c.stars[s]; if (!r || r.rms === null) return '<td class="mut">–</td>';
        const bad = r.rms > 2 * D.rmsmed[s]; return `<td class="${bad ? 'bad' : ''}">${(100 * r.rms).toFixed(2)}</td>`; }).join('') + '</tr>';
  }).join('');
  tb.querySelectorAll('tr').forEach(tr => tr.onclick = () => show(+tr.dataset.i));
  if (!order.includes(cur) && order.length) show(order[0]); else mark();
}
function mark() {
  document.querySelectorAll('#ctab tbody tr').forEach(tr => tr.classList.toggle('sel', +tr.dataset.i === cur));
  const s = document.querySelector('#ctab tr.sel'); if (s) s.scrollIntoView({block: 'nearest'});
}
function show(i) {
  cur = i; const c = D.chunks[i];
  location.hash = 'c' + c.c;
  document.getElementById('title').textContent = `chunk ${c.c}: ${c.w0.toFixed(2)}–${c.w1.toFixed(2)} Å   (${c.nfit} of ${c.npar} parameters fit)`;
  document.getElementById('img').src = `png/c${String(c.c).padStart(4, '0')}.png`;
  document.getElementById('sinfo').innerHTML = stars.filter(s => c.stars[s]).map(s => { const r = c.stars[s];
    return `<b>${s}</b> rms ${(100 * r.rms).toFixed(2)}% → ${(100 * r.rms_after).toFixed(2)}% after step, χ²/px ${r.chi2}, v ${r.v} km/s, ${r.nmask}/${r.npix} px not fit`; }).join(' &nbsp;|&nbsp; ');
  mark(); body();
}
function body() {
  const c = D.chunks[cur], el = document.getElementById('tabbody');
  if (tab === 'lin') {
    let rows = D.lines[c.c] || [];
    const nall = rows.length;
    if (hideWeak) rows = rows.filter(r => !r.weak);
    if (onlyChanged) rows = rows.filter(r => Math.abs(r.dgf + r.dgf_step) > 0.01 || (r.dgw !== null && Math.abs(r.dgw + r.dgw_step) > 0.01));
    el.innerHTML = `<div class="bar small"><label><input type="checkbox" id="oc" ${onlyChanged ? 'checked' : ''}> changed only (|Δ| > 0.01)</label>
      <label><input type="checkbox" id="hw" ${hideWeak ? 'checked' : ''}> hide weak family members (log gf &gt; 2 dex below the family's strongest)</label>
      <span class="mut">${rows.length} of ${nall} lines; starting list: ${D.atomlist}</span></div>
      <table class="small"><thead><tr><th>λ air (Å)</th><th>species</th><th>E_low (eV)</th><th>log gf start</th><th>Δ now</th><th>step</th><th>log gf after</th>
      <th>log γ6 start</th><th>Δ now</th><th>step</th><th>log γ6 after</th><th>family</th><th>status</th><th>seen by</th></tr></thead><tbody>` +
      rows.map(r => { const g1 = r.gf0 + r.dgf + r.dgf_step, ch = Math.abs(r.dgf + r.dgf_step) > 0.01;
        const w1 = r.gw0 === null ? null : r.gw0 + (r.dgw || 0) + (r.dgw_step || 0), chw = r.dgw !== null && Math.abs(r.dgw + r.dgw_step) > 0.01;
        return `<tr><td>${r.wave.toFixed(3)}</td><td>${r.sp}</td><td>${r.elow.toFixed(2)}</td><td>${f3(r.gf0)}</td><td>${fs(r.dgf)}</td><td>${fs(r.dgf_step)}</td>
        <td class="${ch ? 'ch' : ''}">${f3(g1)}</td><td>${r.gw0 === null ? '<span class=mut>default</span>' : f3(r.gw0)}</td><td>${r.dgw === null ? '' : fs(r.dgw)}</td>
        <td>${r.dgw_step === null ? '' : fs(r.dgw_step)}</td><td class="${chw ? 'ch' : ''}">${f3(w1)}${r.dmp_fit ? '' : (r.gw0 !== null ? ' <span class=mut>(fixed)</span>' : '')}</td>
        <td>${r.fam}</td><td>${r.status}</td><td class="mut">${r.stars}</td></tr>`; }).join('') + '</tbody></table>';
    document.getElementById('oc').onchange = e => { onlyChanged = e.target.checked; body(); };
    document.getElementById('hw').onchange = e => { hideWeak = e.target.checked; body(); };
  } else if (tab === 'par') {
    const P = D.params[c.c] || [];
    el.innerHTML = `<table class="small"><thead><tr><th>pid</th><th>species</th><th>centre (Å)</th><th>type</th><th>value</th><th>step</th><th>after</th>
      <th>σ data</th><th>σ prior</th><th>flags</th><th>constrained by</th></tr></thead><tbody>` +
      P.map(p => `<tr><td>${p.pid}</td><td>${p.sp}</td><td>${p.cen.toFixed(3)}</td><td>${p.typ}</td><td>${fs(p.val)}</td><td>${fs(p.step)}</td>
      <td>${fs(p.val + p.step)}</td><td>${f3(p.sig)}</td><td>${f3(p.psig)}</td><td>${p.flags}</td><td class="mut">${p.stars}</td></tr>`).join('') + '</tbody></table>';
  } else {
    el.innerHTML = D.summary;
  }
}
['lin', 'par', 'sum'].forEach(t => document.getElementById('t' + t).onclick = () => {
  tab = t; document.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('on', b.id === 't' + t)); body(); });
function step(d) { const k = order.indexOf(cur); const n = order[Math.min(order.length - 1, Math.max(0, k + d))]; if (n !== undefined) show(n); }
document.getElementById('prev').onclick = () => step(-1);
document.getElementById('next').onclick = () => step(1);
document.addEventListener('keydown', e => { if (e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight' || e.key === 'j') step(1); if (e.key === 'ArrowLeft' || e.key === 'k') step(-1); });
document.getElementById('flt').oninput = rebuild; ss.onchange = rebuild;
rebuild();
const h = location.hash.match(/^#c(\d+)$/);
const start = h ? D.chunks.findIndex(c => c.c === +h[1]) : -1;
show(start >= 0 ? start : order[0]);
</script></body></html>
"""


def main():
    """Command-line entry point (``python -m astrogf.qa``); see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("iter", type=int)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ncpu", type=int, default=8)
    ap.add_argument("--chunks", default=None)
    ap.add_argument("--ref", type=int, default=None)
    ap.add_argument("--no-dump", action="store_true")
    ap.add_argument("--title", default=None)
    arg = ap.parse_args()
    it = arg.iter
    out = (arg.out or C.ROOT + "diag/qa_iter{:02d}".format(it)).rstrip("/") + "/"
    os.makedirs(out + "png", exist_ok=True)
    if not arg.no_dump:
        for i in [it] + ([arg.ref] if arg.ref is not None else []):
            cmd = [sys.executable, "-m", "astrogf.solve", str(i), "--dry", "--dump"]
            if arg.chunks:
                cmd += ["--chunks", arg.chunks]
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    chunks = sorted(int(os.path.basename(f)[-8:-4]) for f in glob.glob(C.ROOT + "diag/iter{:02d}_dump_c*.npz".format(it)))
    if arg.chunks:
        c0, c1 = map(int, arg.chunks.split(":"))
        chunks = [c for c in chunks if c0 <= c < c1]
    print(len(chunks), "chunks to plot", flush=True)
    t0 = time.time()
    with Pool(arg.ncpu) as pool:
        recs = pool.map(plot_chunk, [(it, c, arg.ref, out) for c in chunks], chunksize=4)
    print("plots done, {:.0f} s".format(time.time() - t0), flush=True)
    from . import solve as SV
    st = SV.load_state(it)
    fam = C.load_families()
    if os.path.exists(C.SETUPDIR + "rescued.npz"):
        fam["rescued"] = np.zeros(len(fam["lo"]), bool)
        fam["rescued"][np.load(C.SETUPDIR + "rescued.npz")["fam"]] = True
    # parameter tables and steps from the dumps
    params, steps = {}, {}
    for c in chunks:
        z = np.load(dumpfile(it, c))
        stars = [str(s) for s in z["stars"]]
        P = []
        for j, p in enumerate(z["pid"]):
            steps[int(p)] = float(z["step"][j])
            fl = []
            if not z["keep"][j]:
                fl.append("frozen")
            if z["rescued"][j]:
                fl.append("rescued")
            if z["at_bound"][j]:
                fl.append("at bound")
            P.append(dict(pid=int(p), sp=species(z["code"][j]), cen=float(z["cen"][j]), typ="gf" if z["typ"][j] == 0 else "dmp",
                          val=round(float(z["val"][j]), 3), step=round(float(z["step"][j]), 3),
                          sig=round(float(z["sig_data"][j]), 3) if np.isfinite(z["sig_data"][j]) else None,
                          psig=round(float(z["prior_sig"][j]), 3), flags=", ".join(fl),
                          stars=",".join(s for s in stars if z[s + "_have"][j])))
        params[c] = sorted(P, key=lambda q: (q["cen"], q["typ"]))
    lines, rows_csv = line_tables(it, chunks, st, fam, steps)
    with open(out + "lines.csv", "w") as fh:
        fh.write("chunk,family,wave_air_A,species,code,Elow_eV,loggf_start,dloggf_now,dloggf_step,loggf_after,"
                 "loggamma6_start,dloggamma6_now,dloggamma6_step,loggamma6_after,damping_fitted,status,weak_member,seen_by\n")
        for c, r in rows_csv:
            g1 = r["gf0"] + r["dgf"] + r["dgf_step"]
            w1 = "" if r["gw0"] is None else "{:.3f}".format(r["gw0"] + (r["dgw"] or 0) + (r["dgw_step"] or 0))
            fh.write("{},{},{:.3f},{},{:.2f},{:.3f},{:.3f},{:+.3f},{:+.3f},{:.3f},{},{},{},{},{},{},{},{}\n".format(
                c, r["fam"], r["wave"], r["sp"], r["code"], r["elow"], r["gf0"], r["dgf"], r["dgf_step"], g1,
                "" if r["gw0"] is None else "{:.3f}".format(r["gw0"]), "" if r["dgw"] is None else "{:+.3f}".format(r["dgw"]),
                "" if r["dgw_step"] is None else "{:+.3f}".format(r["dgw_step"]), w1, int(r["dmp_fit"]),
                r["status"].replace(",", "+"), int(r["weak"]), r["stars"].replace(",", " ")))
    # run summary: per-star totals and abundances
    stars = list(C.STARS)
    rmsmed = {}
    srow = []
    for s in stars:
        v = [r["stars"][s]["rms"] for r in recs if s in r["stars"] and r["stars"][s]["rms"] is not None]
        rmsmed[s] = float(np.median(v)) if v else 1.0
        n = sum(r["stars"][s]["npix"] - r["stars"][s]["nmask"] for r in recs if s in r["stars"])
        tot = np.sqrt(sum(r["stars"][s]["rms"] ** 2 * (r["stars"][s]["npix"] - r["stars"][s]["nmask"])
                          for r in recs if s in r["stars"] and r["stars"][s]["rms"] is not None) / max(n, 1))
        srow.append("<tr><td>{}</td><td>{}</td><td>{:.2f}%</td><td>{:.2f}%</td><td>{}</td></tr>".format(
            s, len(v), 100 * tot, 100 * rmsmed[s], n))
    summ = ("<h3>Per star (chunks shown)</h3><table id=summ class=small style='width:auto'><tr><th>star</th><th>chunks</th>"
            "<th>rms (all fit pixels)</th><th>median chunk rms</th><th>fit pixels</th></tr>" + "".join(srow) + "</table>")
    zs = [int(z) for z in st["abu_z"]]
    ab = [s for s in C.ABU_STARS if "abu_val_" + s in st]
    if ab:
        summ += ("<h3>Fitted abundance offsets from the starting values (dex; blank = not free)</h3>"
                 "<table class=small style='width:auto'><tr><th>Z</th>" + "".join("<th>{}</th>".format(s) for s in ab) + "</tr>")
        for i, zz in enumerate(zs):
            cells = ["{:+.3f}".format(st["abu_val_" + s][i]) if st["abu_free_" + s][i] else "" for s in ab]
            if any(cells):
                summ += "<tr><td>{} ({})</td>".format(SYM.get(zz, zz), zz) + "".join("<td>{}</td>".format(x) for x in cells) + "</tr>"
        summ += "</table>"
    m = st["p_active"]
    summ += ("<h3>Parameters (whole state, iteration {})</h3><p class=small>active {} of {} (gf {}, damping {}); "
             "median |Δ log gf| of active gf {:.3f}; median |Δ log γ6| of active damping {:.3f}</p>").format(
        it, int(m.sum()), len(m), int((m & (st["p_type"] == 0)).sum()), int((m & (st["p_type"] == 1)).sum()),
        float(np.median(np.abs(st["p_val"][m & (st["p_type"] == 0)]))) if (m & (st["p_type"] == 0)).any() else 0,
        float(np.median(np.abs(st["p_val"][m & (st["p_type"] == 1)]))) if (m & (st["p_type"] == 1)).any() else 0)
    title = arg.title or "{} iteration {}".format(os.path.basename(C.ROOT.rstrip("/")), it)
    meta = "stars: {} · {} chunks · {}{}".format(", ".join(stars), len(recs), time.strftime("%Y-%m-%d %H:%M"),
                                                 " · grey model: iteration {}".format(arg.ref) if arg.ref is not None else "")
    data = dict(stars=stars, chunks=sorted(recs, key=lambda r: r["c"]), params=params, lines=lines, rmsmed=rmsmed,
                summary=summ, atomlist=os.path.basename(C.ATOMLIST))
    html = (HTML.replace("TITLE", title).replace("META", meta)
            .replace("const D = DATA;", "const D = " + json.dumps(data, separators=(",", ":")).replace("</", "<\\/") + ";"))
    open(out + "index.html", "w").write(html)
    print("wrote", out + "index.html", "({:.1f} MB data)".format(len(html) / 1e6))


if __name__ == "__main__":
    main()
