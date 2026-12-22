// Writes a small problem and the browser engine's answer; check_browser_engine.py compares it with engine.py
import { posteriorMean, gaussian, reverse, beta } from '../site/js/els-core.js';
import { writeFileSync } from 'fs';
const S = 32, train = [0, 1, 2, 3].map(n => { const z = gaussian(S * S, 100 + n), f = new Float32Array(S * S); for (let i = 0; i < S * S; i++) { const r = i / S | 0, c = i % S; f[i] = Math.tanh(3 * Math.sin((r * (n + 1) + c * (3 - n)) / 5) + .3 * z[i]); } return f; });
const cases = []; const noise = gaussian(S * S, 1);
for (const [t, P] of [[.95, 15], [.5, 7], [.1, 3]]) for (const mode of ['IS', 'LS', 'ELS']) {
  const a = Math.sqrt(1 - beta(t)), b = Math.sqrt(beta(t)), x = noise.map((v, i) => b * v + a * train[2][i]);
  const t0 = performance.now(), o = posteriorMean(x, train, S, t, P, mode); cases.push({ t, P, mode, ms: performance.now() - t0, x: [...x], x0: [...o.x0], prov: [...o.prov] });
}
const t0 = performance.now(); const sc = [3,3,5,5,7,7,9,9,9,11,11,11,13,13,13,15,15,15,17,17]; let last; for (last of reverse(noise, train, S, sc, 'ELS'));
console.log(cases.map(c => `${c.mode} P=${c.P} ${c.ms.toFixed(0)}ms`).join(' | '), `| full 20-step ELS run ${(performance.now() - t0).toFixed(0)}ms`);
writeFileSync(process.argv[2], JSON.stringify({ train: train.map(f => [...f]), cases, sc, noise: [...noise], final: [...last.x] }));
