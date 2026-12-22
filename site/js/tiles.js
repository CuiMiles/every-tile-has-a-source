// 2D drawing of small images as set tiles.
import { LUT } from './palette.js';
export const lang = () => document.documentElement.lang === 'en' ? 1 : 0;
export const L = (zh, en) => lang() ? en : zh;
export const SERIES = ['#c98a1e', '#2f9db8', '#cf5277', '#8f7be0'];

/** Draw bytes (S*S*c) into a canvas. opts: gap (tile joints), box {r,c,k}, mark {r,c}, tint(i) -> css colour or null, dim(i) -> 0..1 */
export function paint(cv, img, S = 32, c = 1, o = {}) {
  const css = cv.clientWidth || cv.width, dpr = Math.min(2, window.devicePixelRatio || 1), px = Math.max(1, Math.round(css * dpr / S)), W = px * S;
  if (cv.width !== W) cv.width = cv.height = W;
  const g = cv.getContext('2d'), gap = o.gap && px >= 5 ? Math.max(1, Math.round(px * .08)) : 0;
  if (!gap && !o.tint && !o.dim) {
    const t = paint.t ??= document.createElement('canvas'); t.width = t.height = S; const x = t.getContext('2d'), d = x.createImageData(S, S);
    for (let i = 0; i < S * S; i++) { for (let k = 0; k < 3; k++) d.data[i * 4 + k] = c === 1 ? LUT[img[i] * 3 + k] : img[i * c + k]; d.data[i * 4 + 3] = 255; }
    x.putImageData(d, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(t, 0, 0, W, W);
  } else {
    g.fillStyle = '#060b26'; g.fillRect(0, 0, W, W);
    for (let i = 0; i < S * S; i++) {
      const r = i / S | 0, q = i % S, v = c === 1 ? img[i] * 3 : 0, col = o.tint?.(i);
      g.globalAlpha = o.dim ? o.dim(i) : 1;
      g.fillStyle = col ?? (c === 1 ? `rgb(${LUT[v]},${LUT[v + 1]},${LUT[v + 2]})` : `rgb(${img[i * c]},${img[i * c + 1]},${img[i * c + 2]})`);
      g.fillRect(q * px + gap, r * px + gap, px - gap, px - gap);
      if (gap && px > 9) { g.globalAlpha *= .16; g.fillStyle = '#fff'; g.fillRect(q * px + gap, r * px + gap, px - gap, Math.max(1, px * .1)); }
    }
    g.globalAlpha = 1;
  }
  const frame = (r, q, k, w, col) => { g.lineWidth = w + 2 * dpr; g.strokeStyle = '#060b26'; g.strokeRect(q * px, r * px, k * px, k * px); g.lineWidth = w; g.strokeStyle = col; g.strokeRect(q * px, r * px, k * px, k * px); };
  if (o.box) { const d = o.box.k >> 1, wrap = o.box.wrap; for (const a of wrap ? [-S, 0, S] : [0]) for (const b of wrap ? [-S, 0, S] : [0]) frame(o.box.r - d + a, o.box.c - d + b, o.box.k, 1.5 * dpr, '#fff'); }
  if (o.mark) frame(o.mark.r, o.mark.c, 1, 2 * dpr, '#ffedbd');
}
/** Pointer position -> tile index, or -1. */
export const hit = (cv, e, S = 32) => { const b = cv.getBoundingClientRect(), c = Math.floor((e.clientX - b.left) / b.width * S), r = Math.floor((e.clientY - b.top) / b.height * S); return r < 0 || c < 0 || r >= S || c >= S ? -1 : r * S + c; };
export const corr = (a, b) => { const n = a.length; let p = 0, q = 0; for (let i = 0; i < n; i++) { p += a[i]; q += b[i]; } p /= n; q /= n; let x = 0, y = 0, z = 0; for (let i = 0; i < n; i++) { const u = a[i] - p, v = b[i] - q; x += u * v; y += u * u; z += v * v; } return y && z ? x / Math.sqrt(y * z) : 0; };
export const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
