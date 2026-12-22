// Replay of real traces: theory and network side by side, with the source of every tile.
import { paint, hit, el, L } from './tiles.js';
import { loadSample, loadAtlas } from './data.js';
export function initTrace(root, ids) {
  const $ = q => root.querySelector(q), A = $('#tr-a'), B = $('#tr-b'), C = $('#tr-c'), step = $('#tr-step'); let s, atlas, sel = 14 * 32 + 20, cur = ids[0], token = 0;
  const source = (j, c) => { const t = source.t ??= Object.assign(document.createElement('canvas'), { width: 32, height: 32 }), g = t.getContext('2d', { willReadFrequently: true }); g.drawImage(atlas, j % 64 * 32, (j >> 6) * 32, 32, 32, 0, 0, 32, 32); const d = g.getImageData(0, 0, 32, 32).data, o = new Uint8Array(1024 * c); for (let i = 0; i < 1024; i++) for (let k = 0; k < c; k++) o[i * c + k] = d[i * 4 + k]; return o; };
  function draw() {
    if (!s) return; const f = s.steps[+step.value], c = s.channels, r = sel / 32 | 0, q = sel % 32, o = { gap: true, box: { r, c: q, k: f.k }, mark: { r, c: q } };
    paint(A, f.x0, 32, c, o); paint(B, f.net, 32, c, o);
    $('#tr-t').innerHTML = L(`第 ${+step.value + 1} / 20 步`, `Step ${+step.value + 1} of 20`);
    $('#tr-k').innerHTML = L(`窗口 ${f.k}×${f.k}，这一步共动用 ${s.sources_per_step[+step.value]} 张训练图`, `Window ${f.k}×${f.k}, ${s.sources_per_step[+step.value]} training images in use`) + (+step.value === 0 ? L('。第 1 步几乎没有信号，网络的微小误差在换算成预测图时被放大约 80 倍，所以看上去是噪点。', '. There is almost no signal at step 1, so the network’s small errors are magnified about 80 times in this view and look like noise.') : '');
    if (!atlas) return; const p = f.pos[sel]; paint(C, source(f.src[sel], c), 32, c, { gap: true, box: { r: p >> 5, c: p % 32, k: f.k }, mark: { r: p >> 5, c: p % 32 } });
    $('#tr-src').innerHTML = L(`训练集第 ${s.dataset_index[f.src[sel]].toLocaleString('en')} 张，第 ${(p >> 5) + 1} 行第 ${p % 32 + 1} 列。你指的是成品的第 ${r + 1} 行第 ${q + 1} 列。`, `Training image no. ${s.dataset_index[f.src[sel]].toLocaleString('en')}, row ${(p >> 5) + 1}, column ${p % 32 + 1}. You are pointing at row ${r + 1}, column ${q + 1} of the result.`);
  }
  async function pick(id) { const k = ++token; cur = id; picks.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.id === id)); const [a, b] = await Promise.all([loadSample(id), loadAtlas(id)]); if (k !== token) return; s = a; atlas = b; draw(); }
  const picks = $('#tr-picks');
  const build = async () => { const all = await Promise.all(ids.map(loadSample)); picks.replaceChildren(...all.map((m, i) => { const cv = el('canvas', { width: 64, height: 64 }), b = el('button', { onclick: () => pick(m.id) }, cv); b.dataset.id = m.id; b.setAttribute('aria-pressed', m.id === cur); b.setAttribute('aria-label', L(`样本 ${i + 1}`, `Sample ${i + 1}`)); requestAnimationFrame(() => paint(cv, m.final, 32, m.channels)); return b; })); };
  for (const cv of [A, B]) cv.onpointermove = cv.onpointerdown = e => { const i = hit(cv, e); if (i >= 0 && i !== sel) { sel = i; draw(); } };
  step.oninput = draw; new ResizeObserver(draw).observe(A); document.addEventListener('langchange', draw);
  let timer; $('#tr-play').onclick = () => { clearInterval(timer); step.value = 0; draw(); timer = setInterval(() => { if (+step.value >= 19) return clearInterval(timer); step.value = +step.value + 1; draw(); }, 260); };
  build(); pick(cur);
}
