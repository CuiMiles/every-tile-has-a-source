// Small SVG charts: hairline grid, 2px lines, hover read-out, table view.
import { el, L } from './tiles.js';
const NS = 'http://www.w3.org/2000/svg';
const s = (t, a, ...k) => { const e = document.createElementNS(NS, t); for (const i in a) e.setAttribute(i, a[i]); e.append(...k); return e; };
// draw at the container's real width so labels keep their size on phones
export const fit = (box, max) => Math.max(300, Math.min(max, Math.round(box.clientWidth || max)));
const tip = () => document.getElementById('tip');
export function showTip(e, html) { const t = tip(); t.innerHTML = html; t.classList.add('on'); const w = t.offsetWidth, h = t.offsetHeight; t.style.left = Math.min(innerWidth - w - 8, Math.max(8, e.clientX + 16)) + 'px'; t.style.top = (e.clientY + h + 24 > innerHeight ? e.clientY - h - 14 : e.clientY + 16) + 'px'; }
export const hideTip = () => tip().classList.remove('on');
const fmt = v => typeof v === 'number' ? (Math.abs(v) < 10 && v % 1 ? v.toFixed(2) : v.toLocaleString('en')) : v;

/** series: [{name, color, y:[...], lo?, hi?}], x: labels. Categorical, evenly spaced x. */
export function line(box, { x, series, yDomain, yTicks, xTitle, yTitle, xEvery = 1, h = 320, digits = 2 }) {
  const W = fit(box, 640), m = { l: 48, r: 18, t: 28, b: 50 }, [y0, y1] = yDomain, X = i => m.l + (W - m.l - m.r) * (x.length === 1 ? .5 : i / (x.length - 1)), Y = v => m.t + (h - m.t - m.b) * (1 - (v - y0) / (y1 - y0));
  const g = s('svg', { viewBox: `0 0 ${W} ${h}`, role: 'img', 'aria-label': `${yTitle} / ${xTitle}` });
  for (const t of yTicks) g.append(s('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: 'grid' }), s('text', { x: m.l - 9, y: Y(t) + 5, 'text-anchor': 'end' }, String(t)));
  x.forEach((v, i) => { if (i % (W < 480 ? Math.max(2, xEvery) : xEvery) === 0 || i === x.length - 1 && W >= 480) g.append(s('text', { x: X(i), y: h - m.b + 22, 'text-anchor': 'middle' }, String(v))); });
  g.append(s('text', { x: m.l + (W - m.l - m.r) / 2, y: h - 6, 'text-anchor': 'middle' }, xTitle), s('text', { x: 0, y: 13 }, yTitle));
  for (const q of series) {
    if (q.lo) g.append(s('path', { d: 'M' + q.hi.map((v, i) => `${X(i)},${Y(v)}`).join('L') + 'L' + q.lo.map((v, i) => `${X(i)},${Y(v)}`).reverse().join('L') + 'Z', fill: q.color, opacity: .16 }));
    g.append(s('path', { d: 'M' + q.y.map((v, i) => `${X(i)},${Y(v)}`).join('L'), fill: 'none', stroke: q.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    q.y.forEach((v, i) => g.append(s('circle', { cx: X(i), cy: Y(v), r: 4.5, fill: q.color, stroke: '#0a1238', 'stroke-width': 2 })));
  }
  const cross = s('line', { y1: m.t, y2: h - m.b, stroke: '#b9c4e6', 'stroke-width': 1, opacity: 0 }); g.append(cross);
  g.addEventListener('pointermove', e => { const b = g.getBoundingClientRect(), i = Math.max(0, Math.min(x.length - 1, Math.round(((e.clientX - b.left) / b.width * W - m.l) / (W - m.l - m.r) * (x.length - 1)))); cross.setAttribute('x1', X(i)); cross.setAttribute('x2', X(i)); cross.setAttribute('opacity', .7); showTip(e, `${xTitle}: ${x[i]}<br>` + series.map(q => `<i style="display:inline-block;width:.7em;height:.7em;background:${q.color}"></i> ${q.name}: <b class=num>${q.y[i].toFixed(digits)}</b>`).join('<br>')); });
  g.addEventListener('pointerleave', () => { cross.setAttribute('opacity', 0); hideTip(); });
  box.replaceChildren(...(series.length > 1 ? [legend(series)] : []), g, table([xTitle, ...series.map(q => q.name)], x.map((v, i) => [v, ...series.map(q => q.y[i].toFixed(digits))])));
}
export const legend = ss => el('div', { className: 'legend' }, ...ss.map(q => { const i = el('i'); i.style.setProperty('--c', q.color); return el('span', {}, i, q.name); }));
export const table = (head, rows) => el('details', {}, el('summary', { textContent: L('查看数据表', 'View as table') }), el('div', { className: 'scroll' }, el('table', {}, el('thead', {}, el('tr', {}, ...head.map(t => el('th', { textContent: t })))), el('tbody', {}, ...rows.map(r => el('tr', {}, ...r.map(v => el('td', { className: 'num', textContent: fmt(v) }))))))));

/** Dots; calls pick(i) on click/keyboard and on hover. */
export function scatter(box, { xs, ys, color, xTitle, yTitle, domain, ticks, label, pick }) {
  const W = fit(box, 560), m = 52, X = v => m + (W - m - 12) * (v - domain[0]) / (domain[1] - domain[0]), Y = v => 34 + (W - m - 12) * (1 - (v - domain[0]) / (domain[1] - domain[0]));
  const g = s('svg', { viewBox: `0 0 ${W} ${W + 28}`, role: 'group', 'aria-label': `${yTitle} / ${xTitle}` });
  for (const t of ticks) g.append(s('line', { x1: X(domain[0]), x2: X(domain[1]), y1: Y(t), y2: Y(t), class: 'grid' }), s('line', { y1: Y(domain[0]), y2: Y(domain[1]), x1: X(t), x2: X(t), class: 'grid' }), s('text', { x: X(t), y: W - m + 46, 'text-anchor': 'middle' }, String(t)), s('text', { x: m - 9, y: Y(t) + 5, 'text-anchor': 'end' }, String(t)));
  g.append(s('line', { x1: X(domain[0]), y1: Y(domain[0]), x2: X(domain[1]), y2: Y(domain[1]), stroke: '#b9c4e6', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }));
  g.append(s('text', { x: (W + m) / 2, y: W + 22, 'text-anchor': 'middle' }, xTitle), s('text', { x: 0, y: 14 }, yTitle));
  const dots = xs.map((v, i) => { const c = s('circle', { cx: X(Math.max(domain[0], v)), cy: Y(Math.max(domain[0], ys[i])), r: 5.5, fill: color, stroke: '#0a1238', 'stroke-width': 2, style: 'cursor:pointer' }); g.append(c); return c; });
  const near = e => { const b = g.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * W, y = (e.clientY - b.top) / b.width * W; let k = 0, d = 1e9; dots.forEach((c, i) => { const q = Math.hypot(+c.getAttribute('cx') - x, +c.getAttribute('cy') - y); if (q < d) { d = q; k = i; } }); return d < 40 ? k : -1; };
  const sel = i => { dots.forEach((c, j) => { c.setAttribute('r', j === i ? 9 : 5.5); c.setAttribute('fill', j === i ? '#ffedbd' : color); }); g.append(dots[i]); pick(i); };
  g.addEventListener('pointermove', e => { const i = near(e); if (i >= 0) { sel(i); showTip(e, label(i)); } else hideTip(); }); g.addEventListener('pointerleave', hideTip);
  g.setAttribute('tabindex', 0); let cur = 0; const order = ys.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]).map(v => v[1]);
  g.addEventListener('keydown', e => { if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); cur = (cur + (e.key === 'ArrowRight' ? 1 : -1) + order.length) % order.length; sel(order[cur]); } });
  box.replaceChildren(g); return sel;
}
