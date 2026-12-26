/* Herrin's forge. Plain WebGL2, no libraries. */
(() => {
'use strict';
const $ = (id) => document.getElementById(id);
const V = `#version 300 es
precision highp float; precision highp sampler2D;`;
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

const SHADERS = {
  room: [`${V}
layout(location=0) in vec4 p; layout(location=1) in vec2 t; layout(location=2) in vec4 c;
uniform mat4 vp; uniform vec3 lo, sz; out vec2 uv; out vec4 col; out vec3 w; flat out float id;
void main(){ w = lo + p.xyz * sz; uv = t; col = c; id = floor(p.w * 65535. + .5); gl_Position = vp * vec4(w, 1.); }`,
  `${V}
in vec2 uv; in vec4 col; in vec3 w; flat in float id; uniform sampler2D tex; uniform float plain;
layout(location=0) out vec4 o; layout(location=1) out vec4 n;
void main(){ vec3 g = normalize(cross(dFdx(w), dFdy(w))); o = vec4(plain > .5 ? col.rgb : texture(tex, uv).rgb, 1.); n = vec4(g * .5 + .5, id / 255.); }`],
  quad: [`${V}
out vec2 q; void main(){ q = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(q * 2. - 1., 0., 1.); }`,
  `${V}
in vec2 q; out vec4 o; uniform sampler2D ct, nt; uniform highp sampler2D dt; uniform vec2 px; uniform mat4 ivp; uniform vec4 who[3]; uniform vec3 eye; uniform float t, ink;
float inv(vec2 u){ return 1. - texture(dt, u).r * .9995; }
void main(){
  float d0 = texture(dt, q).r; vec3 c = texture(ct, q).rgb;
  vec4 h = ivp * vec4(vec3(q, d0) * 2. - 1., 1.); vec3 w = h.xyz / h.w; float far = distance(w, eye);
  float e = 0., f = 0., m = 1. - d0 * .9995; vec2 s = px * ink;
  for (int k = 0; k < 2; k++){
    vec2 v = k == 0 ? vec2(s.x, 0.) : vec2(0., s.y); vec4 a = texture(nt, q + v), b = texture(nt, q - v); float r = inv(q + v), l = inv(q - v);
    e = max(e, step(.5 / 255., abs(a.a - b.a))); e = max(e, smoothstep(.05, .10, abs(r + l - 2. * m) / max(m, 1e-6)));
    f = max(f, smoothstep(.25, .60, 1. - dot(normalize(a.xyz * 2. - 1.), normalize(b.xyz * 2. - 1.))));
  }
  if (d0 > .99999) {   /* sky shows only through the doorway; anywhere else a gap between stones is just dark */
    vec3 r = normalize(w - eye); float k = (.0 - eye.y) / r.y; vec3 a = eye + r * k; bool out_ = eye.y < .0 ? r.y < .2 || w.z > 5. : (k > 0. && a.x > 1.6 && a.x < 3.8 && a.z < 2.45); c = !out_ ? vec3(.05, .036, .032) : mix(vec3(.62, .66, .70), vec3(.40, .46, .54), clamp(r.z * 2.2, 0., 1.)); }
  if (w.z < .06 && w.z > -.12) for (int i = 0; i < 3; i++){ float r = length((w.xy - who[i].xy) / who[i].zw); c *= mix(.42, 1., smoothstep(.55, 1.1, r)); }
  float fd = distance(w, vec3(.95, 4.84, 1.05)); float warm = exp(-fd * .42); float fl = .5 + .5 * sin(t * 9.1) * sin(t * 5.3 + 1.) + .3 * sin(t * 17.);
  c *= 1. + warm * vec3(.34, .20, .06) * (fl - .25);
  float fade = 1. - smoothstep(5., 14., far); float k = max(e * (.55 + .35 * fade), f * .62 * fade); if (d0 > .99999) k = 0.;
  c = mix(c, vec3(.045, .032, .030), k);
  vec2 g = q - .5; c *= 1. - dot(g, g) * .55; o = vec4(c, 1.);
}`],
  /* one drawing on an upright card. It slides toward its neighbour as you move round, so the turn is as smooth as the room */
  card: [`${V}
uniform mat4 vp; uniform vec3 at, right; uniform vec4 rect; uniform vec2 full; uniform float breathe; out vec2 cv; out float side;
void main(){ vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1); cv = rect.xy + vec2(q.x, 1. - q.y) * rect.zw; side = cv.x / full.x * 2. - 1.;
  vec3 w = at + right * (cv.x - full.x * .5) / 661. + vec3(0, 0, (full.y - cv.y) / 661. * breathe); gl_Position = vp * vec4(w, 1.); }`,
  `${V}
in vec2 cv; in float side; out vec4 o; uniform sampler2D tex, sl; uniform highp sampler2D dt; uniform vec2 px; uniform vec3 amb, fire; uniform float fside, t, slide; uniform vec4 cell, box, src; uniform vec3 grid;
void main(){ if (gl_FragCoord.z > texture(dt, gl_FragCoord.xy * px).r + 2e-5) discard;
  vec2 f = (texture(sl, (cell.xy + clamp(cv / grid.z, vec2(0.), grid.xy - 1.) + .5) / cell.zw).rg * 255. - 128.) / 127. * 40.; vec2 u = (cv + f * slide - box.xy) / box.zw; vec2 g = clamp(u, 0., 1.); vec4 c = texture(tex, src.xy + g * src.zw); if (g != u || c.a < .01) discard;
  float l = smoothstep(-.9, .9, side * 1.5 * fside + .12) ; float fl = .94 + .06 * sin(t * 9.1) * sin(t * 5.3 + 1.); vec3 k = amb + fire * l * fl; o = vec4(min(c.rgb * k, 1.) * c.a, c.a); }`],
  fire: [`${V}
uniform mat4 vp; uniform vec3 at, right; uniform vec2 size; out vec2 q;
void main(){ vec2 u = vec2(gl_VertexID & 1, gl_VertexID >> 1); q = vec2(u.x * 2.8 - 1.4, u.y * 1.56 - .06); vec3 w = at + right * q.x * size.x + vec3(0, 0, q.y * size.y); gl_Position = vp * vec4(w, 1.); }`,
  `${V}
in vec2 q; out vec4 o; uniform highp sampler2D dt; uniform vec2 px; uniform float t;
float h(vec3 p){ p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yzx + 33.33); return fract((p.x + p.y) * p.z) * 2. - 1.; }
float n(vec3 p){ vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(mix(h(i), h(i + vec3(1,0,0)), f.x), mix(h(i + vec3(0,1,0)), h(i + vec3(1,1,0)), f.x), f.y), mix(mix(h(i + vec3(0,0,1)), h(i + vec3(1,0,1)), f.x), mix(h(i + vec3(0,1,1)), h(i + vec3(1,1,1)), f.x), f.y), f.z); }
void main(){ if (gl_FragCoord.z > texture(dt, gl_FragCoord.xy * px).r + 2e-5) discard;
  float a = q.x, b = q.y, B = clamp(b, 0., 2.);
  a += n(vec3(a * 1.6 + 4., b * 1.5 - t * 3.2, t * .7)) * .42 * B + n(vec3(a * 4. + 9., b * 3.4 - t * 7., t * 1.1)) * .14 * B;
  float v = (n(vec3(a * 5.4 + 10., b * 1.1 - t * 3., t * .5)) * .5 + .5) * .72 + (n(vec3(a * 10., b * 2.6 - t * 8., t)) * .5 + .5) * .28;
  float tall = .95 + .32 * n(vec3(a * 1.1 + 7., t * 1.3, 3.)); float body = clamp(1. - pow(abs(a), 2.6), 0., 1.);
  v = (v * (1.05 + .35 * B) + .42 - .15 * B) * body - B * 1.05 / clamp(tall, .4, 2.);
  vec3 c; if (v < .02) discard; if (v < .10) c = vec3(.62, .16, .05); else if (v < .30) c = vec3(.90, .36, .08); else if (v < .56) c = vec3(.98, .62, .16); else c = vec3(1., .90, .55);
  o = vec4(c, 1.); }`],
};

/* ---- small maths ---- */
const mul = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; };
const persp = (f, a, n, z) => { const t = 1 / Math.tan(f / 2); return new Float32Array([t / a, 0, 0, 0, 0, t, 0, 0, 0, 0, (z + n) / (n - z), -1, 0, 0, 2 * z * n / (n - z), 0]); };
const view = (e, yaw, pitch) => { const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), f = [sy * cp, cy * cp, sp], r = [cy, -sy, 0], u = [-sy * sp, -cy * sp, cp], d = (a) => -(a[0] * e[0] + a[1] * e[1] + a[2] * e[2]); return new Float32Array([r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, d(r), d(u), -d(f), 1]); };
const invert = (m) => { const o = new Float32Array(16), i = new Float64Array(16), a = m; const s = []; for (let r = 0; r < 4; r++) s.push([a[r], a[r + 4], a[r + 8], a[r + 12], r === 0 ? 1 : 0, r === 1 ? 1 : 0, r === 2 ? 1 : 0, r === 3 ? 1 : 0]); for (let c = 0; c < 4; c++) { let p = c; for (let r = c + 1; r < 4; r++) if (Math.abs(s[r][c]) > Math.abs(s[p][c])) p = r; [s[c], s[p]] = [s[p], s[c]]; const d = s[c][c]; for (let k = 0; k < 8; k++) s[c][k] /= d; for (let r = 0; r < 4; r++) if (r !== c) { const q = s[r][c]; for (let k = 0; k < 8; k++) s[r][k] -= q * s[c][k]; } } for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[c * 4 + r] = s[r][4 + c]; return o; };
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const near = (a, b) => { let d = (b - a) % (2 * Math.PI); if (d > Math.PI) d -= 2 * Math.PI; if (d < -Math.PI) d += 2 * Math.PI; return d; };

/* ---- the three of them: where they stand, which way they face, and how the firelight falls on them ---- */
const PPM = 661, FIRE = [0.95, 4.84];
const PEOPLE = [
  { id: 'herrin', at: [3.62, 4.68], face: [-1, 0.0], step: 6, amb: [.94, .86, .80], fire: [.62, .40, .16], foot: [.42, .42] },
  { id: 'thomas', at: [3.72, 2.25], face: [-.80, -.60], step: 6, amb: [.98, .92, .88], fire: [.72, .40, .14], foot: [.44, .44] },
  { id: 'corra', at: [2.25, 6.36], face: [.12, -.99], step: 6, amb: [.96, .88, .83], fire: [.58, .37, .14], foot: [.40, .40] },
];

let gl, prog = {}, geo, meta, bits = [], tex = {}, fbo = null, W = 0, H = 0, running = false;
const cam = { x: 2.62, y: .3, yaw: -.04, pitch: -.04, vx: 0, vy: 0, bob: 0 }, key = new Set(), stick = { id: null, x: 0, y: 0, ox: 0, oy: 0 }, look = { id: null, x: 0, y: 0 };
let tour = null;
const phone = matchMedia('(pointer: coarse)').matches;

function program(name) {
  const [v, f] = SHADERS[name], p = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(name + ': ' + gl.getShaderInfoLog(o)); gl.attachShader(p, o); }
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(name + ': ' + gl.getProgramInfoLog(p));
  const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n.replace('[0]', '')] = gl.getUniformLocation(p, n); }
  return { p, u };
}
function texture(img, mips) {
  const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  if (mips) { gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); const a = gl.getExtension('EXT_texture_filter_anisotropic'); if (a && mips > 1) gl.texParameterf(gl.TEXTURE_2D, a.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(phone ? 2 : 4, gl.getParameter(a.MAX_TEXTURE_MAX_ANISOTROPY_EXT))); } else gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  return t;
}
function targets(w, h) {
  if (fbo) { gl.deleteFramebuffer(fbo.f); [fbo.c, fbo.n, fbo.d].forEach((t) => gl.deleteTexture(t)); }
  const mk = (inf, fmt, ty, fil) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, inf, w, h, 0, fmt, ty, null); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, fil); for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE); return t; };
  fbo = { f: gl.createFramebuffer(), c: mk(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR), n: mk(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.NEAREST), d: mk(gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST), w, h };
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fbo.c, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, fbo.n, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, fbo.d, 0); gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('frame buffer');
}

/* ---- loading ---- */
let got = 0, total = 1;
async function grab(url) {
  for (let k = 0; ; k++) {
    const before = got;
    try {
      const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status); if (!r.body || !r.body.getReader || !meta) { const b = await r.arrayBuffer(); got += b.byteLength; return b; }
      const rd = r.body.getReader(), parts = []; let n = 0; for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; got += value.length; $('bar').style.transform = `scaleX(${Math.min(1, got / total)})`; }
      const o = new Uint8Array(n); let at = 0; for (const p of parts) { o.set(p, at); at += p.length; } return o.buffer;
    } catch (e) { got = before; if (k > 1) throw e; await new Promise((s) => setTimeout(s, 600 * (k + 1))); }
  }
}
async function load() {
  const small = gl.getParameter(gl.MAX_TEXTURE_SIZE) < 4096 || (navigator.deviceMemory && navigator.deviceMemory < 4) || phone;
  const m = JSON.parse(new TextDecoder().decode(await grab('forge.json'))); meta = m; const wall = small ? 'shell-half.webp' : 'shell.webp', need = ['forge.bin', wall, 'things.webp', ...PEOPLE.flatMap((p) => [m.cards[p.id].small, m.cards[p.id].slide.f])]; got = 0; total = need.reduce((n, f) => n + m.size[f], 0);
  const files = {}, queue = [...need]; await Promise.all(Array.from({ length: 6 }, async () => { while (queue.length) { const f = queue.shift(); files[f] = await grab(f); } }));
  const bin = files['forge.bin'], a = files[wall], b = files['things.webp'], pic = (x) => new Blob([x], { type: 'image/webp' });
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao); const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(bin, 0, m.verts * 16), gl.STATIC_DRAW); const eb = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eb); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, chunk(bin, m), gl.STATIC_DRAW);
  [[0, 4, gl.UNSIGNED_SHORT, 0], [1, 2, gl.UNSIGNED_SHORT, 8], [2, 4, gl.UNSIGNED_BYTE, 12]].forEach(([i, n, t, o]) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, t, true, 16, o); }); gl.bindVertexArray(null); geo = { vao, empty: gl.createVertexArray() };
  const g = m.grid; g.free = (i, j) => { if (i < 0 || j < 0 || i >= g.w || j >= g.h) return false; const k = j * g.w + i; return (parseInt(g.bits[k >> 2], 16) >> (3 - (k & 3))) & 1; };
  tex.shell = texture(await createImageBitmap(pic(a)), 2); tex.things = texture(await createImageBitmap(pic(b)), 2);
  const raw = { premultiplyAlpha: 'none', colorSpaceConversion: 'none' };
  for (const p of PEOPLE) { const c = p.c = m.cards[p.id]; p.small = texture(await createImageBitmap(pic(files[c.small]), raw), 1); p.slide = texture(await createImageBitmap(pic(files[c.slide.f]), raw)); p.art = c.files.map((f, i) => ({ f, box: c.box[i], cell: c.cell[i], used: 0 })); }
  for (const p of PEOPLE) { const k = pick(p); await fetchArt(p.art[k.n]); await unpack(p.art[k.n]); } while (waiting.length) hang();
}
/* the room in blocks, so only the blocks in view are drawn, nearest first */
function chunk(bin, m) {
  const v = new Uint16Array(bin, 0, m.verts * 8), src = new Uint32Array(bin, m.verts * 16, m.idx), out = new Uint32Array(m.idx); let at = 0;
  m.groups.forEach((g, gi) => {
    const S = gi < 2 ? 1.4 : 9, sz = [0, 1, 2].map((k) => (g.hi[k] - g.lo[k]) / 65535), map = new Map(), P = (i, k) => g.lo[k] + v[i * 8 + k] * sz[k];
    for (let i = g.start; i < g.start + g.count; i += 3) { const a = src[i], b = src[i + 1], c = src[i + 2], key = Math.floor((P(a, 0) + P(b, 0) + P(c, 0)) / 3 / S) * 4096 + Math.floor((P(a, 1) + P(b, 1) + P(c, 1)) / 3 / S); let q = map.get(key); if (!q) map.set(key, q = { gi, t: [], lo: [1e9, 1e9, 1e9], hi: [-1e9, -1e9, -1e9] }); q.t.push(a, b, c); for (const e of [a, b, c]) for (let k = 0; k < 3; k++) { const x = P(e, k); if (x < q.lo[k]) q.lo[k] = x; if (x > q.hi[k]) q.hi[k] = x; } }
    for (const q of map.values()) { out.set(q.t, at); q.start = at; q.count = q.t.length; at += q.count; q.t = null; bits.push(q); }
  });
  return out;
}
const seen = (q, m) => { for (let i = 0; i < 6; i++) { const k = i >> 1, s = i & 1 ? -1 : 1, a = m[3] + s * m[k], b = m[7] + s * m[4 + k], c = m[11] + s * m[8 + k], d = m[15] + s * m[12 + k]; if (a * (a > 0 ? q.hi[0] : q.lo[0]) + b * (b > 0 ? q.hi[1] : q.lo[1]) + c * (c > 0 ? q.hi[2] : q.lo[2]) + d < 0) return false; } return true; };

/* ---- which drawing to show, and having the next ones ready ---- */
function pick(p) {
  const vx = cam.x - p.at[0], vy = cam.y - p.at[1], n = Math.hypot(...p.face), fx = p.face[0] / n, fy = p.face[1] / n; let a = Math.atan2(vx * -fy + vy * fx, vx * fx + vy * fy) * 180 / Math.PI; a = (a + 360) % 360;
  const N = 360 / p.step, i = Math.floor(a / p.step) % N, t = a / p.step - Math.floor(a / p.step), near = t < .5 ? i : (i + 1) % N; return { i, t, n: near, a, d: near * p.step };
}
const KEEP = phone ? 44 : 90; let live = [], waiting = [], opening = 0, fetching = 0;
async function fetchArt(c) { if (c.blob || c.coming) return c.coming; c.coming = (async () => { fetching++; try { const r = await fetch(c.f); if (!r.ok) throw new Error(c.f); c.blob = new Blob([await r.arrayBuffer()], { type: 'image/webp' }); } catch (e) { await new Promise((s) => setTimeout(s, 1500)); } finally { fetching--; c.coming = null; } })(); return c.coming; }
async function unpack(c) { if (!c.blob || c.tex || c.busy) return; c.busy = true; opening++; try { c.bmp = await createImageBitmap(c.blob, { premultiplyAlpha: 'none' }); waiting.push(c); } catch (e) { c.busy = false; } finally { opening--; } }
function hang() {          // at most one drawing a frame goes to the graphics chip
  const c = waiting.shift(); if (!c) return; c.tex = texture(c.bmp, 1); c.bmp.close && c.bmp.close(); c.bmp = null; c.busy = false; c.used = c.used || clock; live.push(c);
  if (live.length > KEEP) { let k = 0; live.forEach((x, i) => { if (x.used < live[k].used) k = i; }); const x = live.splice(k, 1)[0]; gl.deleteTexture(x.tex); x.tex = null; }
}
let clock = 0, sweep = 0;
function prepare(near) {          // near: people by distance, the one you're circling first
  hang(); let room = 2 - opening - waiting.length;
  near.forEach(({ p, d }, rank) => {
    if (d > 4.6) return; const N = p.art.length, k = pick(p), turn = p.was === undefined ? 0 : ((k.a - p.was + 540) % 360) - 180; p.was = k.a; if (Math.abs(turn) > .02) p.way = Math.sign(turn); const w = p.way || 1, deep = rank ? 2 : (tour ? 12 : 7);
    for (let j = 0; j <= deep; j++) for (const i of j ? (j <= deep / 2 ? [j * w, -j * w] : [j * w]) : [0]) { const c = p.art[(k.n + i + N) % N]; c.used = clock - j; if (c.tex || c.busy) continue; if (!c.blob) { if (fetching < 6) fetchArt(c); } else if (room > 0) { room--; unpack(c); } }
  });
  if (fetching < 2 && $('intro').hidden) { const all = PEOPLE.length * PEOPLE[0].art.length; for (let g = 0; g < all; g++, sweep++) { const c = PEOPLE[sweep % PEOPLE.length].art[Math.floor(sweep / PEOPLE.length) % PEOPLE[0].art.length]; if (!c.blob && !c.coming) { fetchArt(c); break; } } }          // the rest arrive quietly in the background
}

/* ---- moving about ---- */
const open = (x, y) => { const g = meta.grid; if (y < -.45 && (x < 1.75 || x > 3.8 || y < -1.2)) return false; if (!g.free(Math.floor((x - g.x) / g.s), Math.floor((y - g.y) / g.s))) return false; return PEOPLE.every((p) => Math.hypot(x - p.at[0], y - p.at[1]) > .52); };
function walk(dt) {
  let f = 0, s = 0, turn = 0; const K = (...a) => a.some((k) => key.has(k));
  if (K('w', 'arrowup')) f++; if (K('s', 'arrowdown')) f--; if (K('d')) s++; if (K('a')) s--; if (K('arrowright', 'e')) turn++; if (K('arrowleft', 'q')) turn--;
  if (stick.id !== null) { f += clamp(-stick.y / 48, -1, 1); s += clamp(stick.x / 48, -1, 1); }
  const n = Math.hypot(f, s); if (n > 1) { f /= n; s /= n; } if ((n > .05 || turn) && tour) tour = null;
  cam.yaw += turn * 1.9 * dt; const sp = K('shift') ? 2.6 : 1.55, tx = (Math.sin(cam.yaw) * f + Math.cos(cam.yaw) * s) * sp, ty = (Math.cos(cam.yaw) * f - Math.sin(cam.yaw) * s) * sp, k = 1 - Math.exp(-dt * 10); cam.vx += (tx - cam.vx) * k; cam.vy += (ty - cam.vy) * k;
  if (tour) return circle(dt);
  let dx = cam.vx * dt, dy = cam.vy * dt; if (open(cam.x + dx, cam.y + dy)) { cam.x += dx; cam.y += dy; } else if (open(cam.x + dx, cam.y)) cam.x += dx; else if (open(cam.x, cam.y + dy)) cam.y += dy;
  else for (const a of [.7, -.7, 1.2, -1.2]) { const c = Math.cos(a) * .6, q = Math.sin(a) * .6, ex = dx * c - dy * q, ey = dx * q + dy * c; if (open(cam.x + ex, cam.y + ey)) { cam.x += ex; cam.y += ey; break; } }
  if (!calm) cam.bob += Math.hypot(cam.vx, cam.vy) * dt * 5.2;
}
/* a slow lap round one of them */
function startTour(p) { const a = Math.atan2(cam.y - p.at[1], cam.x - p.at[0]); tour = { p, a, t: 0, x: cam.x, y: cam.y, r: p.id === 'corra' ? .90 : .92 }; }
function circle(dt) {
  const T = tour, P = T.p.at; T.t += dt; const inn = clamp(T.t / 1.8, 0, 1), e = inn * inn * (3 - 2 * inn), turn = 13; const go = Math.max(0, T.t - 1.4); const a = T.a + clamp(go / turn, 0, 1) * 2 * Math.PI;
  const cx = P[0] + Math.cos(a) * T.r, cy = P[1] + Math.sin(a) * T.r; cam.x = T.x + (cx - T.x) * e; cam.y = T.y + (cy - T.y) * e; const yaw = Math.atan2(P[0] - cam.x, P[1] - cam.y); cam.yaw += near(cam.yaw, yaw) * (1 - Math.exp(-dt * 7)); cam.pitch += (-.16 - cam.pitch) * (1 - Math.exp(-dt * 3)); cam.vx = cam.vy = 0;
  if (go > turn) { tour = null; for (let r = T.r; r < 2.4 && !open(cam.x, cam.y); r += .04) { for (let k = 0; k < 40; k++) { const b = a + (k % 2 ? 1 : -1) * k * .08, x = P[0] + Math.cos(b) * r, y = P[1] + Math.sin(b) * r; if (open(x, y)) { cam.x = x; cam.y = y; return; } } } }
}

/* ---- drawing a frame ---- */
function draw(now) {
  const t = now / 1000, asp = W / H, fov = asp < 1 ? 1.22 : .98, eye = [cam.x, cam.y, 1.62 + (calm ? 0 : Math.sin(cam.bob) * .012)], N = .06, F = 160, vp = mul(persp(fov, asp, N, F), view(eye, cam.yaw, cam.pitch)), ivp = invert(vp);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.f); gl.viewport(0, 0, W, H); gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.clearColor(0, 0, 0, 0); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  let P = prog.room; gl.useProgram(P.p); gl.uniformMatrix4fv(P.u.vp, false, vp); gl.uniform1i(P.u.tex, 0); gl.activeTexture(gl.TEXTURE0); gl.bindVertexArray(geo.vao);
  const show = bits.filter((q) => seen(q, vp)); show.forEach((q) => { const dx = Math.max(q.lo[0] - eye[0], 0, eye[0] - q.hi[0]), dy = Math.max(q.lo[1] - eye[1], 0, eye[1] - q.hi[1]); q.far = dx * dx + dy * dy; }); show.sort((a, b) => a.far - b.far);
  [1, 0, 2].forEach((i) => { const g = meta.groups[i], mine = show.filter((q) => q.gi === i); if (!mine.length) return; gl.bindTexture(gl.TEXTURE_2D, i === 0 ? tex.shell : tex.things); gl.uniform1f(P.u.plain, i === 2 ? 1 : 0); gl.uniform3fv(P.u.lo, g.lo); gl.uniform3f(P.u.sz, g.hi[0] - g.lo[0], g.hi[1] - g.lo[1], g.hi[2] - g.lo[2]); for (const q of mine) gl.drawElements(gl.TRIANGLES, q.count, gl.UNSIGNED_INT, q.start * 4); });
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H); gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(geo.empty);
  P = prog.quad; gl.useProgram(P.p); [[fbo.c, 'ct'], [fbo.n, 'nt'], [fbo.d, 'dt']].forEach(([x, n], i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, x); gl.uniform1i(P.u[n], i); });
  gl.uniform2f(P.u.px, 1 / W, 1 / H); gl.uniform1f(P.u.ink, Math.max(.75, H / 1500)); gl.uniform1f(P.u.t, calm ? 0 : t); gl.uniform3fv(P.u.eye, eye); gl.uniformMatrix4fv(P.u.ivp, false, ivp); gl.uniform4fv(P.u.who, PEOPLE.flatMap((p) => [...p.at, ...p.foot])); gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, fbo.d);
  const R = (x, y) => { const dx = cam.x - x, dy = cam.y - y, n = Math.hypot(dx, dy) || 1; return [-dy / n, dx / n, 0]; };
  let blur = false; clock++; const list = [...PEOPLE.map((p) => ({ p, d: Math.hypot(cam.x - p.at[0], cam.y - p.at[1]) })), { d: Math.hypot(cam.x - FIRE[0], cam.y - FIRE[1]) }].sort((a, b) => b.d - a.d);
  for (const { p, d } of list) {
    if (!p) { P = prog.fire; gl.useProgram(P.p); gl.uniformMatrix4fv(P.u.vp, false, vp); gl.uniform3f(P.u.at, FIRE[0], FIRE[1], .93); gl.uniform3fv(P.u.right, R(...FIRE)); gl.uniform2f(P.u.size, .40, .52); gl.uniform1i(P.u.dt, 1); gl.uniform2f(P.u.px, 1 / W, 1 / H); gl.uniform1f(P.u.t, calm ? 1 : Math.floor(t * 12) / 12); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); continue; }
    const k = pick(p); let c = p.art[k.n]; const C = p.c, sharp = !!c.tex && d < 4.6; c.used = Math.max(c.used, clock);
    P = prog.card; gl.useProgram(P.p); const r = R(...p.at), fx = FIRE[0] - p.at[0], fy = FIRE[1] - p.at[1], fn = Math.hypot(fx, fy), b = c.box, L = C.slide, first = k.t < .5; gl.uniformMatrix4fv(P.u.vp, false, vp); gl.uniform3f(P.u.at, p.at[0], p.at[1], 0); gl.uniform3fv(P.u.right, r);
    const x0 = Math.max(0, b[0] - 44), y0 = Math.max(0, b[1] - 30), x1 = Math.min(C.w, b[0] + b[2] + 44), y1 = Math.min(C.h, b[1] + b[3] + 30); gl.uniform4f(P.u.rect, x0, y0, x1 - x0, y1 - y0); gl.uniform2f(P.u.full, C.w, C.h); gl.uniform4fv(P.u.box, b);
    if (sharp) gl.uniform4f(P.u.src, 0, 0, 1, 1); else gl.uniform4f(P.u.src, c.cell[0] / C.sw, c.cell[1] / C.sh, c.cell[2] / C.sw, c.cell[3] / C.sh);
    gl.uniform4f(P.u.cell, (k.i % 10) * L.w, (Math.floor(k.i / 10) + (first ? 0 : 6)) * L.h, L.sw, L.sh); gl.uniform3f(P.u.grid, L.w, L.h, L.g); gl.uniform1f(P.u.slide, first ? 2 * k.t : 2 * (1 - k.t)); gl.uniform1f(P.u.breathe, calm ? 1 : 1 + .0035 * Math.sin(t * 1.5 + p.at[1]));
    gl.uniform1i(P.u.tex, 0); gl.uniform1i(P.u.dt, 1); gl.uniform1i(P.u.sl, 2); gl.uniform2f(P.u.px, 1 / W, 1 / H); gl.uniform3fv(P.u.amb, p.amb); gl.uniform3fv(P.u.fire, p.fire); gl.uniform1f(P.u.fside, (r[0] * fx + r[1] * fy) / fn); gl.uniform1f(P.u.t, calm ? 0 : t); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, p.slide); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, sharp ? c.tex : p.small); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); blur = blur || (!sharp && d < 3);
  }
  gl.bindVertexArray(null); if (blur) soft++;
  prepare(list.filter((x) => x.p).sort((a, b) => (tour && tour.p === b.p) - (tour && tour.p === a.p) || a.d - b.d));
}
let soft = 0;
function size() {
  const c = $('view'), cw = c.clientWidth, ch = c.clientHeight, r = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(budget * 1e6 / (cw * ch))), w = Math.max(2, Math.round(cw * r)), h = Math.max(2, Math.round(ch * r)); if (w === W && h === H) return; c.width = W = w; c.height = H = h; targets(w, h);
}
/* Keeps the pace even: when frames run late it draws fewer pixels, and it asks for more only after a calm spell. */
let budget = phone ? 1.15 : 3.2, bad = 9, last = 0, beat = 16.7, stride = 1, tick = 0, ease = 1 / 60, late = 0, count = 0, since = 0, calmFor = 0, hold = 0;
const TOP = phone ? 1.6 : 4.2, LOW = phone ? .38 : .6;
function pace(raw) {
  if (raw > 400) return; const goal = beat * stride; since += raw; if (hold > 0) { hold -= raw; return; } count++; if (raw > goal * 1.45) late++;
  if (count < 30) return; const share = late / count; late = count = 0;
  if (share > .14 && budget > LOW) { bad = budget; budget = Math.max(LOW, budget * (share > .5 ? .6 : .78)); calmFor = 0; hold = 350; } else if (share < .04) { if (++calmFor > 10 && budget * 1.2 < Math.min(TOP, bad * .97)) { budget *= 1.2; calmFor = 0; hold = 350; } } else calmFor = 0;
}
const gaps = [];
function frame(now) {
  if (!running) return; requestAnimationFrame(frame);
  if (gaps.length < 24) { if (last) gaps.push(now - last); last = now; if (gaps.length === 24) { gaps.sort((a, b) => a - b); beat = clamp(gaps[8], 6, 34); stride = beat < 9.5 ? 2 : 1; } return; }          // how fast this screen refreshes; the very fast ones get a steady half
  if (stride > 1 && ++tick % stride) return; const raw = now - last; last = now; ease += (clamp(raw / 1000, 0, .05) - ease) * .25; pace(raw); size(); walk(ease); draw(now); meter(raw);
}
let on = false, sum = 0, n = 0, worst = 0;
function meter(raw) { sum += raw; n++; worst = Math.max(worst, raw); if (sum < 700) return; if (on) $('rate').textContent = `${Math.round(1000 * n / sum)} fps, slowest ${Math.round(worst)} ms, ${W} × ${H}${soft ? `, ${soft} late` : ''}`; sum = n = worst = soft = 0; }

/* ---- thumbs, mouse and keys ---- */
function controls() {
  const c = $('view'), nub = $('nub'), ring = $('ring');
  c.addEventListener('pointerdown', (e) => { try { c.setPointerCapture(e.pointerId); } catch (_) {} const left = e.pointerType !== 'mouse' && e.clientX < innerWidth * .5; if (left && stick.id === null) { Object.assign(stick, { id: e.pointerId, ox: e.clientX, oy: e.clientY, x: 0, y: 0 }); ring.style.left = e.clientX + 'px'; ring.style.top = e.clientY + 'px'; ring.classList.add('on'); nub.style.transform = ''; } else if (look.id === null) Object.assign(look, { id: e.pointerId, x: e.clientX, y: e.clientY }); });
  c.addEventListener('pointermove', (e) => {
    if (e.pointerId === stick.id) { stick.x = e.clientX - stick.ox; stick.y = e.clientY - stick.oy; const n = Math.max(1, Math.hypot(stick.x, stick.y) / 48); nub.style.transform = `translate(${stick.x / n}px, ${stick.y / n}px)`; }
    else if (e.pointerId === look.id) { const k = e.pointerType === 'mouse' ? .0042 : .0060; cam.yaw += (e.clientX - look.x) * -k; cam.pitch = clamp(cam.pitch + (e.clientY - look.y) * k, -1.1, .95); look.x = e.clientX; look.y = e.clientY; tour = null; }
  });
  const up = (e) => { if (e.pointerId === stick.id) { stick.id = null; stick.x = stick.y = 0; ring.classList.remove('on'); } if (e.pointerId === look.id) look.id = null; };
  ['pointerup', 'pointercancel', 'lostpointercapture'].forEach((n) => c.addEventListener(n, up));
  const used = ['w', 'a', 's', 'd', 'q', 'e', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'];
  addEventListener('keydown', (e) => { const k = e.key.toLowerCase(); if (e.ctrlKey || e.metaKey || e.altKey) return; key.add(k); if (used.includes(k)) e.preventDefault(); }); addEventListener('keyup', (e) => key.delete(e.key.toLowerCase())); addEventListener('blur', () => key.clear());
  $('rate').addEventListener('click', () => { on = !on; $('rate').classList.toggle('on', on); $('rate').setAttribute('aria-pressed', on); $('rate').textContent = on ? 'measuring' : 'fps'; });
  c.addEventListener('contextmenu', (e) => e.preventDefault()); document.querySelectorAll('[data-lap]').forEach((b) => b.addEventListener('click', () => { startTour(PEOPLE.find((p) => p.id === b.dataset.lap)); c.focus(); }));
}
function fail(msg) { $('msg').textContent = msg; $('msg').hidden = false; $('go').hidden = true; $('load').hidden = true; }
async function main() {
  const c = $('view'); gl = c.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
  if (!gl) return fail('This browser can’t draw 3D (it has no WebGL 2). Try the newest Safari, Chrome or Edge.');
  c.addEventListener('webglcontextlost', (e) => { e.preventDefault(); running = false; $('intro').hidden = false; fail('The picture stopped, most likely for lack of memory. Reload the page to go back in.'); });
  try { for (const n of Object.keys(SHADERS)) prog[n] = program(n); await load(); } catch (e) { console.error(e); return fail('The forge didn’t finish loading. Reload the page to try again.'); }
  controls(); running = true; size(); draw(performance.now()); requestAnimationFrame(frame); $('load').hidden = true; $('go').hidden = false; $('go').focus({ preventScroll: true });
  $('go').addEventListener('click', () => { $('intro').hidden = true; $('hud').hidden = false; c.focus({ preventScroll: true }); setTimeout(() => $('tip').classList.add('gone'), 9000); });
}
window.forge = { cam, PEOPLE, startTour, pick, walkOnly: walk, touring: () => !!tour, step(dt, now) { size(); walk(dt); draw(now); }, open, pace, get budget() { return budget; }, get soft() { return soft; }, get live() { return live.length; }, get blocks() { return bits.length; } };
main();
})();
