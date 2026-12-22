// Theory against network: one dot per noise seed.
import { paint, L, SERIES } from './tiles.js';
import { scatter } from './charts.js';
import { reproTable } from './findings.js';
const SETS = { fashion_resnet: 1, cifar_resnet: 3, mnist_resnet: 1 };
export function initDuel(root, stats) {
  const $ = q => root.querySelector(q); let name = 'fashion_resnet', px, cur = {}; const cache = {};
  const sheet = n => cache[n] ??= new Promise(ok => { const im = new Image(); im.onload = () => { const c = Object.assign(document.createElement('canvas'), { width: im.width, height: im.height }), g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(im, 0, 0); ok(g.getImageData(0, 0, im.width, im.height)); }; im.src = `data/web/${n}.png`; });
  const cell = (row, i, c) => { const o = new Uint8Array(1024 * c); for (let r = 0; r < 32; r++) for (let q = 0; q < 32; q++) for (let k = 0; k < c; k++) o[(r * 32 + q) * c + k] = px.data[((row * 32 + r) * px.width + i * 32 + q) * 4 + k]; return o; };
  function show(i) { cur[name] = i; const c = SETS[name], d = stats.main[name]; [['#du-a', 0], ['#du-b', 2], ['#du-c', 3]].forEach(([q, r]) => paint($(q), cell(r, i, c), 32, c, { gap: true })); $('#du-ra').textContent = d.els_net150.all[i].toFixed(3); $('#du-rc').textContent = d.is_net150.all[i].toFixed(3); $('#du-i').textContent = i + 1; }
  async function load() {
    const n = name; const p = await sheet(n); if (n !== name) return; px = p; const d = stats.main[n], ys = d.els_net150.all, xs = d.is_net150.all;
    const sel = scatter($('#du-plot'), { xs, ys, color: SERIES[0], domain: [0, 1], ticks: [0, .2, .4, .6, .8, 1], xTitle: L('背诵机与网络的相关系数 r', 'Correlation r, memorising machine vs network'), yTitle: L('理论与网络的相关系数 r', 'Correlation r, theory vs network'), label: i => L(`第 ${i + 1} 份噪声<br>理论 r = <b>${ys[i].toFixed(3)}</b><br>背诵机 r = ${xs[i].toFixed(3)}`, `Noise seed ${i + 1}<br>Theory r = <b>${ys[i].toFixed(3)}</b><br>Memoriser r = ${xs[i].toFixed(3)}`), pick: show });
    sel(cur[n] ?? { fashion_resnet: 60, cifar_resnet: 0, mnist_resnet: 0 }[n]);
  }
  root.querySelectorAll('[data-set]').forEach(b => { if (!stats.main[b.dataset.set]) return b.remove(); b.onclick = () => { name = b.dataset.set; root.querySelectorAll('[data-set]').forEach(q => q.setAttribute('aria-pressed', q === b)); load(); }; });
  const tab = () => $('#du-table').replaceChildren(reproTable(stats)); tab(); document.addEventListener('langchange', () => { load(); tab(); }); new ResizeObserver(() => px && show(cur[name] ?? 0)).observe($('#du-a')); load();
}
