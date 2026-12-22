// Results that are not in the paper. Every number is read from data/web/stats.json.
import { el, L, SERIES, paint } from './tiles.js';
import { line, legend, table, showTip, hideTip, fit } from './charts.js';
const CFG = [['cifar_resnet', 'CIFAR-10 ResNet'], ['fashion_resnet', 'Fashion ResNet'], ['mnist_resnet', 'MNIST ResNet'], ['fashion_unet', 'Fashion UNet'], ['cifar_unet', 'CIFAR-10 UNet'], ['mnist_unet', 'MNIST UNet'], ['cifar_resnet_circ', () => L('CIFAR-10 ResNet 环形', 'CIFAR-10 ResNet circular')], ['mnist_resnet_circ', () => L('MNIST ResNet 环形', 'MNIST ResNet circular')]];
const nm = v => typeof v === 'function' ? v() : v;
const q = (a, p) => { const s = [...a].sort((x, y) => x - y), i = (s.length - 1) * p, k = Math.floor(i); return s[k] + (s[Math.min(k + 1, s.length - 1)] - s[k]) * (i - k); };
export const med = a => q(a, .5);

export function reproTable(stats) {
  const rows = CFG.filter(([k]) => stats.main[k]).map(([k, n]) => { const d = stats.main[k]; return [nm(n), d.paper[0][0].toFixed(2), d.els_net150.r.toFixed(2), d.paper[0][2].toFixed(2), d.is_net150.r.toFixed(2)]; });
  const th = (t, o = {}) => el('th', { textContent: t, ...o }), sub = () => [th(L('论文', 'Paper')), th(L('复现', 'Mine'))];
  return el('table', { className: 'repro' }, el('thead', {}, el('tr', {}, th(L('模型', 'Model'), { rowSpan: 2 }), th(L('公式', 'Formula'), { colSpan: 2 }), th(L('背诵机', 'Memoriser'), { colSpan: 2 })), el('tr', {}, ...sub(), ...sub())), el('tbody', {}, ...rows.map(r => el('tr', {}, ...r.map((v, i) => el('td', { textContent: v, className: 'num' + (i === 2 ? ' hit' : '') }))))));
}

/** Dot rows. rows: [name, v0, v1, ...]; marks: [{name, color, bar?}] in the same order. */
function dumbbell(box, { rows, marks, lo, ticks, digits = 3 }) {
  const NS = 'http://www.w3.org/2000/svg', s = (t, a, ...k) => { const e = document.createElementNS(NS, t); for (const i in a) e.setAttribute(i, a[i]); e.append(...k); return e; };
  const W = fit(box, 640), lx = W < 480 ? 138 : 200, rh = 34, H = rows.length * rh + 44, X = v => lx + (W - lx - 16) * (v - lo) / (1 - lo), g = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': marks.map(m => m.name).join(', ') });
  for (const t of ticks) g.append(s('line', { x1: X(t), x2: X(t), y1: 6, y2: H - 34, class: 'grid' }), s('text', { x: X(t), y: H - 12, 'text-anchor': 'middle' }, String(t)));
  rows.forEach(([n, ...v], i) => { const y = i * rh + 24;
    g.append(s('text', { x: 0, y: y + 5, class: 'lab-t' }, n), s('line', { x1: X(Math.min(...v)), x2: X(Math.max(...v)), y1: y, y2: y, stroke: '#33458c', 'stroke-width': 2 }));
    marks.forEach((m, j) => g.append(m.bar ? s('path', { d: `M${X(v[j])},${y - 11}V${y + 11}`, stroke: m.color, 'stroke-width': 3 }) : s('circle', { cx: X(v[j]), cy: y, r: 6, fill: m.color, stroke: '#0a1238', 'stroke-width': 1.5 })));
    const r = s('rect', { x: 0, y: y - rh / 2, width: W, height: rh, fill: 'transparent' }); r.onpointermove = e => showTip(e, `${n}<br>` + marks.map((m, j) => `${m.name}: <b>${v[j].toFixed(m.bar ? 2 : digits)}</b>`).join('<br>')); r.onpointerleave = hideTip; g.append(r); });
  box.replaceChildren(legend(marks), g, table([L('模型', 'Model'), ...marks.map(m => m.name)], rows.map(([n, ...v]) => [n, ...v.map((x, j) => x.toFixed(marks[j].bar ? 2 : digits))])));
}
const models = stats => CFG.filter(([k]) => stats.main[k]).map(([k, n]) => [nm(n), stats.main[k]]);
/** A strip of outputs under a chart: one row per seed. */
function strip(box, src, cols, rows, caps) {
  const im = new Image(), wrap = el('div', { className: 'strip' }); im.onload = () => { const c = el('canvas', { width: cols * 34 - 2, height: rows * 34 - 2 }), t = el('canvas', { width: im.width, height: im.height }), x = t.getContext('2d', { willReadFrequently: true }); x.drawImage(im, 0, 0); const d = x.getImageData(0, 0, im.width, im.height), grey = src.includes('fashion') || src.includes('circ'), g = c.getContext('2d'), one = el('canvas', { width: 32, height: 32 });
    for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) { const a = new Uint8Array(grey ? 1024 : 3072); for (let i = 0; i < 1024; i++) { const o = ((r * 32 + (i >> 5)) * im.width + k * 32 + i % 32) * 4; if (grey) a[i] = d.data[o]; else for (let v = 0; v < 3; v++) a[i * 3 + v] = d.data[o + v]; } paint(one, a, 32, grey ? 1 : 3); g.imageSmoothingEnabled = false; g.drawImage(one, 0, 0, one.width, one.height, k * 34, r * 34, 32, 32); }
    c.style.imageRendering = 'pixelated'; wrap.prepend(c); }; im.src = src; wrap.append(el('div', { className: 'cap' }, ...caps.map(v => el('span', { textContent: v })))); box.append(wrap);
}
export const parts = { line, dumbbell, models, strip, q, med, L, el, SERIES };
export async function initFindings(stats) {
  const { build } = await import('./findings-text.js'); const root = document.getElementById('findings'); const draw = () => build(root, stats, parts); draw(); document.addEventListener('langchange', draw);
  let w = innerWidth; addEventListener('resize', () => { if (Math.abs(innerWidth - w) > 40) { w = innerWidth; draw(); } });
}
