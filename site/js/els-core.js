// The analytic score machines of Kamb & Ganguli (ICML 2025), running in the browser.
//
// Comparing every pixel with every training patch directly costs O(T * S^4 * P^2). Instead, fix the
// displacement between a pixel and a patch centre: the squared differences then form one S x S image,
// and a running sum gives every P x P window distance at once, so the cost no longer depends on P.

export const beta = t => 1 - Math.cos((t / 1.008) * Math.PI / 2) ** 2;

/** Seeded standard normal noise (mulberry32 + Box-Muller). */
export function gaussian(n, seed) {
  let s = seed >>> 0;
  const u = () => { s = (s + 0x6D2B79F5) >>> 0; let z = Math.imul(s ^ (s >>> 15), 1 | s); z = (z + Math.imul(z ^ (z >>> 7), 61 | z)) ^ z; return ((z ^ (z >>> 14)) >>> 0) / 4294967296; };
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
  return out;
}

/**
 * Posterior mean of the clean image, one pixel at a time.
 * x: Float32Array(S*S); train: array of Float32Array(S*S) in [-1,1]; mode 'IS' | 'LS' | 'ELS'.
 * Returns { x0, prov, conf }: prov = image * S*S + patch centre, conf = weight of that single patch.
 */
export function posteriorMean(x, train, S, t, P, mode) {
  const N = S * S, b2 = beta(t), a = Math.sqrt(1 - b2), g = 1 / (2 * b2), d = P >> 1;
  const m = new Float64Array(N).fill(-Infinity), den = new Float64Array(N), num = new Float64Array(N);
  const prov = new Int32Array(N);
  const put = (p, lw, v, id) => {
    if (lw > m[p]) { const r = Math.exp(m[p] - lw); den[p] = den[p] * r + 1; num[p] = num[p] * r + v; m[p] = lw; prov[p] = id; }
    else if (lw > m[p] - 30) { const w = Math.exp(lw - m[p]); den[p] += w; num[p] += w * v; }
  };
  if (mode === 'IS') {
    let best = -Infinity, id = 0; const lw = train.map(f => { let s = 0; for (let i = 0; i < N; i++) { const e = x[i] - a * f[i]; s += e * e; } return -s * g; });
    lw.forEach((v, n) => { if (v > best) { best = v; id = n; } });
    const w = lw.map(v => Math.exp(v - best)), W = w.reduce((p, q) => p + q, 0), x0 = new Float32Array(N);
    train.forEach((f, n) => { for (let i = 0; i < N; i++) x0[i] += f[i] * w[n] / W; });
    for (let i = 0; i < N; i++) prov[i] = id * N + i;
    return { x0, prov, conf: new Float32Array(N).fill(1 / W) };
  }
  const D = new Float64Array(N), H = new Float64Array(N);
  const shifts = mode === 'LS' ? 1 : S;               // LS compares equal positions only
  // LS truncates windows at the border (zero padding); ELS uses whole patches and wraps x around
  const lo = mode === 'LS' ? 0 : d, hi = mode === 'LS' ? S : S - d;
  for (let n = 0; n < train.length; n++) {
    const f = train[n];
    for (let dy = 0; dy < shifts; dy++) for (let dx = 0; dx < shifts; dx++) {
      for (let r = 0; r < S; r++) {
        const xr = ((r + dy) % S) * S, fr = r * S;
        for (let c = 0; c < S; c++) { let q = c + dx; if (q >= S) q -= S; const e = x[xr + q] - a * f[fr + c]; D[fr + c] = e * e; }
        let run = 0;                                   // horizontal running sum
        for (let c = 0; c < Math.min(d, S); c++) run += D[fr + c];
        for (let c = 0; c < S; c++) { if (c + d < S) run += D[fr + c + d]; if (c - d - 1 >= 0) run -= D[fr + c - d - 1]; H[fr + c] = run; }
      }
      for (let c = lo; c < hi; c++) {
        let run = 0; for (let r = 0; r < Math.min(d, S); r++) run += H[r * S + c];
        let q = c + dx; if (q >= S) q -= S;
        for (let r = 0; r < hi; r++) {
          if (r + d < S) run += H[(r + d) * S + c]; if (r - d - 1 >= 0) run -= H[(r - d - 1) * S + c];
          if (r < lo) continue;
          let y = r + dy; if (y >= S) y -= S;
          put(y * S + q, -run * g, f[r * S + c], n * N + r * S + c);
        }
      }
    }
  }
  const x0 = new Float32Array(N), conf = new Float32Array(N);
  for (let i = 0; i < N; i++) { x0[i] = num[i] / den[i]; conf[i] = 1 / den[i]; }
  return { x0, prov, conf };
}

/** Deterministic DDIM reverse process. Yields after every step so callers can draw it. */
export function* reverse(x, train, S, scales, mode) {
  const n = scales.length; x = Float32Array.from(x);
  for (let i = n; i > 0; i--) {
    const t = i / n, P = scales[i - 1], s = posteriorMean(x, train, S, t, P, mode);
    const bt = beta(t), bs = beta((i - 1) / n), r = Math.sqrt((1 - bs) / (1 - bt)), k = Math.sqrt(bs) - r * Math.sqrt(bt), a = Math.sqrt(1 - bt), q = Math.sqrt(bt);
    for (let j = 0; j < x.length; j++) x[j] = x[j] * r + k * (x[j] - a * s.x0[j]) / q;
    yield { i, t, P, x: Float32Array.from(x), ...s };
  }
}
