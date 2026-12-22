// Lapis to gold leaf: grey values become smalti, the coloured glass of Byzantine mosaics.
export const STOPS = [[0, 0x1f449c], [.16, 0x2a5cb4], [.36, 0x3f82c8], [.52, 0x62a5b2], [.66, 0xbfac68], [.8, 0xe9b046], [1, 0xfff1c9]];
const rgb = h => [h >> 16 & 255, h >> 8 & 255, h & 255];
export const LUT = (() => {
  const l = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const v = i / 255; let k = 0; while (k < STOPS.length - 2 && v > STOPS[k + 1][0]) k++;
    const [a, ca] = STOPS[k], [b, cb] = STOPS[k + 1], f = (v - a) / (b - a), A = rgb(ca), B = rgb(cb);
    for (let c = 0; c < 3; c++) l[i * 3 + c] = Math.round(Math.sqrt((1 - f) * A[c] ** 2 + f * B[c] ** 2));
  }
  return l;
})();
export const css = v => { const i = Math.max(0, Math.min(255, v | 0)) * 3; return `rgb(${LUT[i]},${LUT[i + 1]},${LUT[i + 2]})`; };
