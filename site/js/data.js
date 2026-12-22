// Loads the exported sampling traces (see experiments/export_samples.py for the layout).
const cache = new Map();
export function loadSample(id) {
  if (!cache.has(id)) cache.set(id, (async () => {
    const [meta, buf] = await Promise.all([fetch(`data/samples/${id}.json`).then(r => r.json()), fetch(`data/samples/${id}.bin`).then(r => r.arrayBuffer())]);
    const n = 1024, c = meta.channels, size = 3 * n * c + 4 * n, steps = [];
    for (let s = 0; s < meta.t.length; s++) {
      const o = s * size, idx = buf.slice(o + 3 * n * c, o + size);
      steps.push({ t: meta.t[s], k: meta.k[s], x: new Uint8Array(buf, o, n * c), x0: new Uint8Array(buf, o + n * c, n * c), net: new Uint8Array(buf, o + 2 * n * c, n * c), src: new Uint16Array(idx, 0, n), pos: new Uint16Array(idx, 2 * n, n) });
    }
    return { ...meta, steps, final: Uint8Array.from(meta.final), net: Uint8Array.from(meta.net), ideal: Uint8Array.from(meta.ideal), nearest: Uint8Array.from(meta.nearest) };
  })());
  return cache.get(id);
}
export function loadAtlas(id) {
  const key = id + '#a';
  if (!cache.has(key)) cache.set(key, new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(im); im.onerror = no; im.src = `data/samples/${id}.webp`; }));
  return cache.get(key);
}
