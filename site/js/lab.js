// The workshop: draw training images, run a score machine live, ask any tile where it came from.
import { gaussian, beta } from './els-core.js';
import { paint, hit, corr, el, L, SERIES } from './tiles.js';
import { loadSample } from './data.js';
const S = 32, N = S * S, NAMES = 'ABCD';
const toByte = f => Uint8Array.from(f, v => Math.max(0, Math.min(255, Math.round((v + 1) * 127.5))));
const make = fn => Float32Array.from({ length: N }, (_, i) => Math.max(-1, Math.min(1, fn((i % S) - 15.5, (i / S | 0) - 15.5) * 2 - 1)));
const soft = d => Math.max(0, Math.min(1, .5 - d));
const PRESETS = {
  shapes: async () => [make((x, y) => soft(Math.abs(Math.hypot(x, y) - 9.5) - 2.6)), make((x, y) => soft(Math.min(Math.max(Math.abs(x) - 2.6, Math.abs(y) - 11.5), Math.max(Math.abs(y) - 2.6, Math.abs(x) - 11.5)))), make((x, y) => soft(Math.abs(((x + y + 64) % 11) - 5.5) - 2.2)), make((x, y) => soft(Math.max(Math.abs(x) * .87 + y * .5, -y) - 6))],
  bw: async () => [make(() => 0), make(() => 1)],
  real: async () => (await Promise.all([42, 49, 6, 24].map(i => loadSample('fashion_resnet_' + i)))).map(s => Float32Array.from(s.nearest, v => v / 127.5 - 1)),
};
export function initLab(root) {
  const $ = q => root.querySelector(q), out = $('#lab-out'), slots = $('#slots'), info = $('#lab-info'), votes = $('#votes'), ask = $('#ask');
  let train = [], frames = [], run = 0, mode = 'ELS', seed = 11, sel = -1, shown = 0, bySource = false, noise = gaussian(N, seed), worker = null;
  const scales = () => { const m = +$('#patch').value; return Array.from({ length: 20 }, (_, i) => { const p = 3 + (m - 3) * (i / 19) ** .8; return Math.max(3, 2 * Math.round((p - 1) / 2) + 1); }); };

  function drawSlots() {
    slots.querySelectorAll('canvas').forEach((cv, n) => {
      const f = frames[shown], src = sel >= 0 && f ? f.prov[sel] : -1, mine = src >= 0 && (src / N | 0) === n, p = src % N;
      paint(cv, toByte(train[n]), S, 1, { gap: true, ...(mine && mode !== 'IS' ? { box: { r: p / S | 0, c: p % S, k: f.P }, mark: { r: p / S | 0, c: p % S } } : mine ? { mark: { r: p / S | 0, c: p % S } } : {}) });
    });
  }
  function buildSlots() {
    slots.replaceChildren(...train.map((_, n) => {
      const cv = el('canvas', { width: 320, height: 320 }), key = el('i', { className: 'key' }); key.style.setProperty('--c', SERIES[n]);
      cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', L(`训练图 ${NAMES[n]}，可以在上面画`, `Training image ${NAMES[n]}, draw on it`));
      let ink = 0;
      const dab = e => { const i = hit(cv, e); if (i < 0) return; for (let d = 0; d < N; d++) { const q = Math.hypot(d % S - i % S, (d / S | 0) - (i / S | 0)); if (q < 2.1) train[n][d] = ink; } drawSlots(); };
      cv.onpointerdown = e => { cv.setPointerCapture(e.pointerId); const i = hit(cv, e); ink = i >= 0 && train[n][i] > 0 ? -1 : 1; sel = -1; dab(e); };
      cv.onpointermove = e => e.buttons && dab(e); cv.onpointerup = () => go();
      const clear = el('button', { textContent: L('清空', 'Clear'), onclick: () => { train[n].fill(-1); sel = -1; go(); } });
      return el('div', { className: 'slot' }, cv, el('span', {}, el('i', {}, key, L('训练图 ', 'Image ') + NAMES[n]), clear));
    })); drawSlots();
  }
  function drawOut() {
    const f = frames[shown]; if (!f) return paint(out, toByte(noise), S, 1, { gap: true });
    const img = toByte(f.x), P = f.P;
    paint(out, img, S, 1, { gap: true, tint: bySource ? i => SERIES[f.prov[i] / N | 0] : null, dim: bySource ? i => .35 + .65 * img[i] / 255 : null, ...(sel >= 0 ? { box: mode === 'IS' ? null : { r: sel / S | 0, c: sel % S, k: P, wrap: mode === 'ELS' }, mark: { r: sel / S | 0, c: sel % S } } : {}) });
  }
  function describe() {
    const f = frames[shown]; if (!f) return; const c = train.map(() => 0); f.prov.forEach(v => c[v / N | 0]++);
    const best = train.map((t, n) => [corr(f.x, t), n]).sort((a, b) => b[0] - a[0])[0], done = shown === 19, parts = c.map((v, n) => v ? `${NAMES[n]} ${v}` : null).filter(Boolean).join(L('，', ', '));
    info.innerHTML = L(`<b>第 ${shown + 1} / 20 步</b>，窗口 ${mode === 'IS' ? '整张图' : f.P + '×' + f.P}。1024 块砖的首选出处：${parts}。`, `<b>Step ${shown + 1} of 20</b>, window ${mode === 'IS' ? 'whole image' : f.P + '×' + f.P}. Preferred sources of the 1,024 tiles: ${parts}.`) +
      (done && Number.isFinite(best[0]) && best[0] ? L(`成品和训练图 ${NAMES[best[1]]} 最像，相关系数 ${best[0].toFixed(2)}${best[0] > .995 ? '，也就是原样照抄。' : '。'}`, ` The result is closest to image ${NAMES[best[1]]}, correlation ${best[0].toFixed(2)}${best[0] > .995 ? ': a verbatim copy.' : '.'}`) : '');
  }
  /** Posterior over patches for the selected tile, identical patches merged. */
  function tally() {
    const f = frames[shown]; votes.replaceChildren(); ask.hidden = sel >= 0; if (sel < 0 || !f) return;
    const x = shown ? frames[shown - 1].x : noise, b2 = beta(f.t), a = Math.sqrt(1 - b2), d = mode === 'IS' ? 0 : f.P >> 1, r0 = sel / S | 0, c0 = sel % S, m = new Map(); let best = -Infinity;
    const add = (lw, id, patch) => { best = Math.max(best, lw); const k = patch.join(), o = m.get(k) ?? { lw: [], id, patch, n: 0 }; o.lw.push(lw); o.n++; m.set(k, o); };
    train.forEach((t, n) => {
      if (mode === 'IS') { let s = 0; for (let i = 0; i < N; i++) s += (x[i] - a * t[i]) ** 2; add(-s / 2 / b2, n * N + sel, [...toByte(t)]); return; }
      const [lo, hi] = mode === 'LS' ? [0, 1] : [d, S - d];
      for (let r = lo; r < hi; r++) for (let c = lo; c < hi; c++) {
        const R = mode === 'LS' ? r0 : r, C = mode === 'LS' ? c0 : c, patch = []; let s = 0;
        for (let u = -d; u <= d; u++) for (let v = -d; v <= d; v++) { const y = R + u, z = C + v, ok = y >= 0 && z >= 0 && y < S && z < S; if (!ok) { patch.push(0); continue; } const q = t[y * S + z], p = x[((r0 + u + S) % S) * S + (c0 + v + S) % S]; s += (p - a * q) ** 2; patch.push(Math.round((q + 1) * 127.5)); }
        add(-s / 2 / b2, n * N + R * S + C, patch);
      }
    });
    const list = [...m.values()].map(o => ({ ...o, w: o.lw.reduce((s, v) => s + Math.exp(v - best), 0) })), W = list.reduce((s, o) => s + o.w, 0); list.sort((p, q) => q.w - p.w);
    votes.append(...list.slice(0, 5).map(o => { const k = Math.round(Math.sqrt(o.patch.length)), cv = el('canvas', { width: 48, height: 48 }), bar = el('b'), pc = o.w / W * 100, id = NAMES[o.id / N | 0]; bar.style.width = pc + '%'; requestAnimationFrame(() => paint(cv, Uint8Array.from(o.patch), k, 1, {})); return el('li', {}, cv, el('div', {}, L(`图 ${id}${o.n > 1 ? `，${o.n} 处一样的小块` : ''}：${pc < .1 ? '<0.1' : pc.toFixed(1)}%`, `Image ${id}${o.n > 1 ? `, ${o.n} identical patches` : ''}: ${pc < .1 ? '<0.1' : pc.toFixed(1)}%`), bar)); }));
  }
  const refresh = () => { drawOut(); drawSlots(); describe(); tally(); };
  function go() {
    frames = []; shown = 0; run++; noise = gaussian(N, seed); drawOut(); drawSlots();
    worker ??= new Worker(new URL('./els-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data: f }) => { if (f.run !== run) return; frames.push(f); shown = frames.length - 1; $('#lab-step').value = shown; drawOut(); if (sel >= 0) drawSlots(); describe(); if (shown === 19) refresh(); };
    worker.postMessage({ run, train, S, scales: scales(), mode, seed });
  }
  async function preset(k) { train = (await PRESETS[k]()).map(f => Float32Array.from(f)); sel = -1; root.querySelectorAll('[data-preset]').forEach(b => b.setAttribute('aria-pressed', b.dataset.preset === k)); buildSlots(); go(); }
  root.querySelectorAll('[data-preset]').forEach(b => b.onclick = () => preset(b.dataset.preset));
  root.querySelectorAll('[data-mode]').forEach(b => b.onclick = () => { mode = b.dataset.mode; root.querySelectorAll('[data-mode]').forEach(q => q.setAttribute('aria-pressed', q === b)); root.querySelectorAll('[data-say]').forEach(q => q.hidden = q.dataset.say !== mode); $('#patch').disabled = mode === 'IS'; go(); });
  const pl = () => $('#patch-v').textContent = $('#patch').value + '×' + $('#patch').value;
  $('#patch').oninput = pl; $('#patch').onchange = go; pl();
  $('#again').onclick = () => { seed = Math.random() * 1e9 | 0; go(); };
  $('#by-source').onclick = e => { bySource = !bySource; e.currentTarget.setAttribute('aria-pressed', bySource); drawOut(); };
  $('#lab-step').oninput = e => { if (frames.length === 20) { shown = +e.target.value; refresh(); } };
  out.onpointermove = out.onpointerdown = e => { const i = hit(out, e); if (i >= 0 && i !== sel && frames.length === 20) { sel = i; refresh(); } };
  new ResizeObserver(() => { drawOut(); drawSlots(); }).observe(out);
  document.addEventListener('langchange', () => { buildSlots(); refresh(); });
  preset('shapes');
}
