// Opening scene. 1024 glass tiles replay a real reverse-diffusion trace, then fly back to the training images they came from.
import { LUT } from './palette.js';
import { gaussian } from './els-core.js';
const N = 32, NT = N * N;
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v)), mix = (a, b, t) => a + (b - a) * t, ease = t => t < .5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;

const LIGHT = `
uniform vec3 uEye, uLight; uniform float uTime;
float h1(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
// a bright room: warm windows high on one side, a pale sky behind the viewer
vec3 env(vec3 r){
  float w = smoothstep(.55, .98, sin(r.x * 5. + 1.2) * .5 + .5) * smoothstep(-.1, .5, r.y) * smoothstep(1., .2, r.y);
  return vec3(1.35, 1.02, .62) * w * 1.5 + vec3(.24, .33, .56) * (.35 + .65 * r.y * r.y) + vec3(.16, .13, .09) * pow(max(r.z, 0.), 24.);
}
vec3 smalti(vec3 base, float v, vec3 n, vec3 p, float gloss){
  vec3 V = normalize(uEye - p), L = uLight - p; float d2 = dot(L, L); L /= sqrt(d2);
  vec3 H = normalize(L + V); float nl = max(dot(n, L), 0.), nh = max(dot(n, H), 0.), fr = pow(1. - max(dot(n, V), 0.), 5.);
  float gold = smoothstep(.5, .85, v), att = 1900. / (1300. + d2);
  vec3 tint = mix(vec3(.55, .7, 1.), base * 1.5, gold);
  vec3 c = base * mix(vec3(1), vec3(1., .86, .62), gold) * (.48 + .72 * nl * att) * mix(1., .74, gold);
  c += tint * (pow(nh, 220.) * 2.6 + pow(nh, 36.) * .13) * att * gloss * mix(.35, 1.25, gold);
  c += env(reflect(-V, n)) * mix(vec3(.07 + .4 * fr), base * 1.15, gold) * gloss;
  return c;
}`;
const TILE_VS = `#version 300 es
layout(location=0) in vec3 aP; layout(location=1) in vec3 aN;
layout(location=2) in vec4 iPos; layout(location=3) in vec4 iRot; layout(location=4) in vec4 iMix;
uniform mat4 uVP; out vec3 vP, vN, vL, vF; out vec2 vV; flat out vec2 vS;
vec3 rot(vec3 v, vec3 k, float a){ return v * cos(a) + cross(k, v) * sin(a) + k * dot(k, v) * (1. - cos(a)); }
void main(){
  vec3 k = normalize(iRot.xyz); vec3 q = rot(aP * vec3(.47, .47, .15), k, iRot.w);
  vP = q * iPos.w + iPos.xyz; vN = rot(aN, k, iRot.w); vF = rot(vec3(1, 0, 0), k, iRot.w); vL = aP; vV = iMix.xy; vS = iMix.zw;
  gl_Position = uVP * vec4(vP, 1.);
}`;
const TILE_FS = `#version 300 es
precision highp float; in vec3 vP, vN, vL, vF; in vec2 vV; flat in vec2 vS; out vec4 o; uniform sampler2D uLut;
${LIGHT}
void main(){
  vec3 n = normalize(vN); float seed = vS.x; vec2 e = vL.xy; float v = vV.x;
  if (abs(vL.z) > .99) {                                  // front or back: hand-cut outline and a soft bevel
    float side = sign(vL.z); vec3 T = normalize(vF), B = cross(n, T) * side;
    vec2 q = abs(e) - vec2(.80 + .06 * sin(seed * 40.), .80 + .06 * cos(seed * 57.));
    float d = length(max(q, 0.)) - .17; if (d > .03) discard;
    vec2 g = max(q, 0.) / .2 * sign(e);
    vec2 w = vec2(sin(e.y * 3. + seed * 50.), cos(e.x * 2.6 + seed * 31.)) * .05;
    n = normalize(n + (T * (g.x * .55 + w.x) + B * (g.y * .55 + w.y)));
  }
  vec3 base = texture(uLut, vec2(clamp(v, .002, .998), .5)).rgb; base *= base;
  base *= .88 + .24 * fract(seed * 91.7);
  vec3 c = smalti(base, v, n, vP, abs(vL.z) > .99 ? 1. : .35);
  o = vec4(c * (1. + vS.y * 1.8) + (base * 1.6 + vec3(.9, .8, .5)) * vS.y, 1.);
}`;
const WALL_VS = `#version 300 es
layout(location=0) in vec2 aP; layout(location=1) in vec4 iA; layout(location=2) in vec4 iB;
uniform mat4 uVP; uniform float uShow; out vec2 vU; out vec3 vP, vT, vB, vNn; flat out vec4 vI;
void main(){
  float a = iA.x; vec3 n = vec3(-sin(a), 0., cos(a)); vT = vec3(cos(a), 0., sin(a)); vB = vec3(0, 1, 0); vNn = n;
  float s = iA.w; vP = iB.xyz + vT * aP.x * s + vB * aP.y * s; vU = aP * vec2(1, -1) * .5 + .5; vI = vec4(iA.yz, iB.w, a);
  gl_Position = uVP * vec4(vP, 1.);
}`;
const WALL_FS = `#version 300 es
precision highp float; in vec2 vU; in vec3 vP, vT, vB, vNn; flat in vec4 vI; out vec4 o;
uniform sampler2D uAtlas, uLut; uniform vec2 uAtlasSize; uniform float uShow;
${LIGHT}
void main(){
  vec2 c = vU * 32., f = fract(c), id = floor(c); float px = fwidth(c.x);
  float v = texelFetch(uAtlas, ivec2(vI.xy * 32. + id), 0).r;
  vec2 g = smoothstep(vec2(.02), vec2(.02 + px + .06), f) * smoothstep(vec2(.02), vec2(.02 + px + .06), 1. - f);
  float near = clamp(1.3 - px * 2.6, 0., 1.), grout = mix(1., g.x * g.y, near);   // no joints where they would alias
  vec2 r = vec2(h1(id + vI.xy * 37.), h1(id.yx + vI.yx * 71.)) - .5;
  vec3 n = normalize(vNn + (vT * r.x + vB * r.y) * .22 * (.25 + .75 * near));
  vec3 base = texture(uLut, vec2(clamp(v, .002, .998), .5)).rgb; base *= base;
  float on = smoothstep(0., .35, uShow * 1.35 - vI.z * .35 - .0);
  o = vec4(mix(vec3(.05, .10, .30), smalti(base, v, n, vP, .55) * 1.05, grout), 1.) * on;
}`;
const QUAD_VS = `#version 300 es
out vec2 u; void main(){ vec2 p = vec2(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1.); u = p * .5 + .5; gl_Position = vec4(p, 0, 1); }`;
const BLUR_FS = `#version 300 es
precision highp float; in vec2 u; out vec4 o; uniform sampler2D uT; uniform vec2 uD; uniform float uCut;
void main(){ vec4 s = vec4(0); float w = 0.; for (int i = -6; i <= 6; i++) { float g = exp(-float(i * i) / 14.); vec4 c = texture(uT, u + uD * float(i)); s += vec4(max(c.rgb - uCut, 0.), c.a) * g; w += g; } o = min(s / w, 12.); }`;
const POST_FS = `#version 300 es
precision highp float; in vec2 u; out vec4 o; uniform sampler2D uT, uB; uniform vec3 uBg; uniform vec2 uOff;
vec3 aces(vec3 x){ return clamp(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0., 1.); }
void main(){ vec4 t = texture(uT, u); float a = clamp(t.a, 0., 1.); vec3 c = t.rgb / max(a, .001) + texture(uB, u).rgb * .45; c = pow(aces(c), vec3(1. / 2.2));
  float sh = clamp(texture(uB, u + uOff).a, 0., 1.); c = mix(uBg * mix(vec3(1), vec3(.66, .72, .86), sh), c, a);   // tiles over plaster, with their shadow
  c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - .5) / 255.; o = vec4(c, 1.); }`;

const persp = (fov, asp, n, f, sx, sy) => { const t = 1 / Math.tan(fov / 2); return [t / asp, 0, 0, 0, 0, t, 0, 0, -sx, -sy, (f + n) / (n - f), -1, 0, 0, 2 * f * n / (n - f), 0]; };
const mul = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; };
const norm = v => { const l = Math.hypot(...v); return v.map(q => q / l); }, cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const look = (e, c) => { const z = norm(e.map((v, i) => v - c[i])), x = norm(cross([0, 1, 0], z)), y = cross(z, x); return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1]; };

export class Hero {
  /** sample: loadSample() result; atlas: its image. */
  constructor(canvas, sample, atlas) {
    const gl = this.gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance', preserveDrawingBuffer: !!window.__capture });
    if (!gl) throw new Error('WebGL2 unavailable');
    this.canvas = canvas; this.sample = sample; this.explode = 0; this.step = 0; this.pointer = [0, 0]; this.lp = [0, 0]; this.shift = [0, 0]; this.fill = .72;
    this.hdr = !!gl.getExtension('EXT_color_buffer_float') || !!gl.getExtension('EXT_color_buffer_half_float'); gl.getExtension('OES_texture_float_linear');
    const prog = (v, f) => { const p = gl.createProgram(); for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h); if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(h)); gl.attachShader(p, h); } gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n] = gl.getUniformLocation(p, n); } return { p, u }; };
    this.pt = prog(TILE_VS, TILE_FS); this.pw = prog(WALL_VS, WALL_FS); this.pb = prog(QUAD_VS, BLUR_FS); this.pp = prog(QUAD_VS, POST_FS);
    const tex = (f) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, f], [gl.TEXTURE_MAG_FILTER, f], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v); return t; }; this.tex = tex;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.lut = tex(gl.LINEAR); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, 256, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, LUT);
    this.atlas = tex(gl.NEAREST); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, atlas);
    this.#geometry(); this.#layout(); this.resize();
  }
  #geometry() {
    const gl = this.gl, P = [], q = (n, a, b) => { for (const [s, t] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) P.push(...n.map((v, i) => v + a[i] * s + b[i] * t), ...n); };
    q([0, 0, 1], [1, 0, 0], [0, 1, 0]); q([0, 0, -1], [-1, 0, 0], [0, 1, 0]);
    const s = .93, side = (n, a, b) => { for (const [u, t] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) P.push(...n.map((v, i) => v * s + a[i] * u * s + b[i] * t * .98), ...n); };
    side([1, 0, 0], [0, 1, 0], [0, 0, 1]); side([-1, 0, 0], [0, -1, 0], [0, 0, 1]); side([0, 1, 0], [-1, 0, 0], [0, 0, 1]); side([0, -1, 0], [1, 0, 0], [0, 0, 1]);
    const buf = d => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, d, gl.DYNAMIC_DRAW); return b; }, at = (i, n, st, o, div) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, st, o); gl.vertexAttribDivisor(i, div); };
    this.vt = gl.createVertexArray(); gl.bindVertexArray(this.vt); buf(new Float32Array(P)); at(0, 3, 24, 0, 0); at(1, 3, 24, 12, 0);
    this.inst = new Float32Array(NT * 12); this.ib = buf(this.inst); at(2, 4, 48, 0, 1); at(3, 4, 48, 16, 1); at(4, 4, 48, 32, 1); this.nv = P.length / 6;
    this.vw = gl.createVertexArray(); gl.bindVertexArray(this.vw); buf(new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1])); at(0, 2, 8, 0, 0);
    this.wb = buf(new Float32Array(8)); at(1, 4, 32, 0, 1); at(2, 4, 32, 16, 1); gl.bindVertexArray(null);
  }
  /** The vault: every training image used in the last step, on the inside of a cylinder. */
  #layout() {
    const last = this.sample.steps.at(-1), uniq = [...new Set(last.src)], n = uniq.length, R = 118, pitch = 5.9, rows = 21, cols = Math.ceil(n / rows);
    const z = gaussian(NT * 8, 5), spot = new Map(), order = [];
    for (let c = 0; c < cols; c++) for (let r = 0; r < rows; r++) order.push([c - (cols - 1) / 2, r - (rows - 1) / 2]);
    order.sort((a, b) => Math.hypot(a[0], a[1]) - Math.hypot(b[0], b[1])); const w = new Float32Array(n * 8);
    uniq.forEach((s, i) => { const [c, r] = order[i], a = c * pitch / R, x = Math.sin(a) * R, Z = 62 - Math.cos(a) * R, y = r * pitch; w.set([a, s % 64, s >> 6, pitch * .475, x, y, Z, clamp(Math.hypot(c / cols * 2, r / rows * 2) / 1.4)], i * 8); spot.set(s, [x, y, Z, a]); });
    this.nw = n; const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.wb); gl.bufferData(gl.ARRAY_BUFFER, w, gl.STATIC_DRAW);
    this.tiles = Array.from({ length: NT }, (_, i) => {
      const [sx, sy, sz, a] = spot.get(last.src[i]), p = last.pos[i], u = ((p % 32) + .5) / 16 - 1, v = 1 - ((p >> 5) + .5) / 16, s = pitch * .475, g = k => z[i * 8 + k];
      return { x: i % 32 - 15.5, y: 15.5 - (i >> 5), to: [sx + Math.cos(a) * u * s - Math.sin(a) * .25, sy + v * s, sz + Math.sin(a) * u * s + Math.cos(a) * .35], a, ax: norm([g(0), g(1), g(2) * .3 + .001]), tilt: .05 + Math.abs(g(3)) * .05, ph: (i * 0.618034) % 1, sp: 1 + Math.abs(g(4)), bow: [g(5) * 10, g(6) * 10, 14 + Math.abs(g(7)) * 16], seed: (i * 0.754877) % 1 };
    });
  }
  resize() {
    const gl = this.gl, d = Math.min(window.devicePixelRatio || 1, this.maxDpr ?? 2), w = Math.max(2, Math.round(this.canvas.clientWidth * d)), h = Math.max(2, Math.round(this.canvas.clientHeight * d));
    if (w === this.w && h === this.h) return; this.w = this.canvas.width = w; this.h = this.canvas.height = h;
    const I = this.hdr ? gl.RGBA16F : gl.RGBA8, T = this.hdr ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
    const target = (w, h) => { const t = this.tex(gl.LINEAR); gl.texImage2D(gl.TEXTURE_2D, 0, I, w, h, 0, gl.RGBA, T, null); const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, f, w, h }; };
    for (const r of this.rt ?? []) { gl.deleteTexture(r.t); gl.deleteFramebuffer(r.f); } if (this.ms) { gl.deleteFramebuffer(this.ms); this.rb.forEach(r => gl.deleteRenderbuffer(r)); }
    const W = Math.ceil(w / 4), H = Math.ceil(h / 4); this.rt = [target(w, h), target(W, H), target(W, H)];
    this.ms = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.ms); const n = Math.min(4, gl.getParameter(gl.MAX_SAMPLES));
    this.rb = [[I, gl.COLOR_ATTACHMENT0], [gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT]].map(([f, a]) => { const r = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, r); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, n, f, w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, a, gl.RENDERBUFFER, r); return r; });
  }
  /** step: 0 (pure noise) ... 20 (finished image), fractional while tiles are turning. */
  #tiles(time) {
    const S = this.sample.steps, s = clamp(this.step, 0, 20), k = Math.min(19, Math.floor(s)), f = s - k, E = this.explode, I = this.inst;
    const val = (j, i) => j >= 20 ? this.sample.final[i] / 255 : clamp((S[j].x[i] / 127.5 - 1) * 1.5 + .5);
    for (let i = 0; i < NT; i++) {
      const T = this.tiles[i], a = val(k, i), b = val(Math.min(20, k + 1), i), turn = Math.abs(a - b) > .045, q = ease(clamp((f - T.ph * .45) / .55));
      const e = ease(clamp(E * 1.7 - T.ph * .7)), arc = Math.sin(e * Math.PI), o = i * 12;
      I[o] = mix(T.x, T.to[0], e) + T.bow[0] * arc; I[o + 1] = mix(T.y, T.to[1], e) + T.bow[1] * arc; I[o + 2] = mix(0, T.to[2], e) + T.bow[2] * arc + (turn ? Math.sin(q * Math.PI) * 1.1 : 0); I[o + 3] = mix(1, .62, e);
      const ax = e > .001 && e < .999 ? T.ax : T.ax; I[o + 4] = ax[0]; I[o + 5] = ax[1]; I[o + 6] = ax[2]; I[o + 7] = T.tilt * (T.seed > .5 ? 1 : -1) * (1 - .5 * e) + (turn ? q * Math.PI * 2 : 0) + arc * T.sp * 5 + Math.sin(time * .5 + T.seed * 40) * .012;
      I[o + 8] = turn ? (q < .5 ? a : b) : mix(a, b, q); I[o + 9] = 0; I[o + 10] = T.seed; I[o + 11] = e * (.35 + .25 * Math.sin(time * 1.7 + T.seed * 60)) * (I[o + 8] > .3 ? 1 : .35);
    }
  }
  draw(time) {
    const gl = this.gl, E = ease(clamp(this.explode)), asp = this.w / this.h; this.#tiles(time);
    for (const i of [0, 1]) this.lp[i] += (this.pointer[i] - this.lp[i]) * .06;
    const fov = mix(28, 52, E) * Math.PI / 180, dist = 32 / this.fill / 2 / Math.tan(14 * Math.PI / 180), par = mix(1, .6, E);
    const eye = [this.lp[0] * 7 * par, this.lp[1] * 5 * par, mix(dist, 60, E)], vp = mul(persp(fov, asp, 1, 900, this.shift[0] * (1 - E), this.shift[1] * (1 - E)), look(eye, [0, 0, 0].map((v, i) => i < 2 ? eye[i] * .25 : v - E * 20)));
    const light = [this.lp[0] * 26 + 9 * Math.sin(time * .35) - 6, this.lp[1] * 20 + 12, mix(36, 6, E)];
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.ms); gl.viewport(0, 0, this.w, this.h); gl.clearColor(0, 0, 0, 0); gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const common = ({ p, u }) => { gl.useProgram(p); gl.uniformMatrix4fv(u.uVP, false, vp); gl.uniform3fv(u.uEye, eye); gl.uniform3fv(u.uLight, light); if (u.uTime) gl.uniform1f(u.uTime, time); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.lut); gl.uniform1i(u.uLut, 0); };
    if (E > .001) { common(this.pw); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.atlas); gl.uniform1i(this.pw.u.uAtlas, 1); gl.uniform1f(this.pw.u.uShow, E); gl.bindVertexArray(this.vw); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, this.nw); }
    common(this.pt); gl.bindVertexArray(this.vt); gl.bindBuffer(gl.ARRAY_BUFFER, this.ib); gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.inst); gl.drawArraysInstanced(gl.TRIANGLES, 0, this.nv, NT);
    const [m, b1, b2] = this.rt; gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.ms); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, m.f); gl.blitFramebuffer(0, 0, this.w, this.h, 0, 0, this.w, this.h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(null); gl.useProgram(this.pb.p); gl.activeTexture(gl.TEXTURE0); gl.uniform1i(this.pb.u.uT, 0);
    for (const [src, dst, dx, dy, cut] of [[m, b1, 1 / b1.w, 0, .9], [b1, b2, 0, 1 / b1.h, 0]]) { gl.bindFramebuffer(gl.FRAMEBUFFER, dst.f); gl.viewport(0, 0, dst.w, dst.h); gl.bindTexture(gl.TEXTURE_2D, src.t); gl.uniform2f(this.pb.u.uD, dx, dy); gl.uniform1f(this.pb.u.uCut, cut); gl.drawArrays(gl.TRIANGLES, 0, 3); }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, this.w, this.h); gl.useProgram(this.pp.p); gl.bindTexture(gl.TEXTURE_2D, m.t); gl.uniform1i(this.pp.u.uT, 0); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, b2.t); gl.uniform1i(this.pp.u.uB, 1); gl.uniform3f(this.pp.u.uBg, 247 / 255, 248 / 255, 252 / 255); gl.uniform2f(this.pp.u.uOff, -.35 * 16 / this.w * (this.w / 1440), 14 / this.h * (this.h / 820)); gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
