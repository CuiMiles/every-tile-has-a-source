// Lapis to gold leaf: grey values become smalti, the coloured glass of Byzantine mosaics.
export const STOPS = [[0, 0x0a1238], [.16, 0x142a66], [.36, 0x23539a], [.52, 0x4b8792], [.66, 0xa9954f], [.8, 0xdda23a], [1, 0xffedbd]];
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
