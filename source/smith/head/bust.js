/* ---- Herrin's sculpted head, on trial. wear.py puts this into a copy of the page. window.bust.on switches heads, .w holds the weight of each move, .turn turns his head, .look his eyes; .held keeps the page from moving his face itself ---- */
SHADERS.bust = [`${V}
layout(location=0) in vec3 p; layout(location=1) in vec2 t; layout(location=2) in vec4 n; layout(location=3) in float m; layout(location=4) in vec2 t2; layout(location=5) in vec4 t3;
uniform mat4 vp; uniform vec4 J[JOINTS]; uniform vec3 at; uniform vec2 dir; uniform vec3 eye; uniform float ppm, floor_; uniform int bone, chest; out vec2 uv, uw; out vec3 nn, rest, ww; out float soft; out vec3 us; flat out float made;
void main(){ float hold = fract(m) / .9; int j = bone * 3, k = chest * 3; vec4 v = vec4(p, 1.), a = mix(J[j], J[k], hold), b = mix(J[j + 1], J[k + 1], hold), c = mix(J[j + 2], J[k + 2], hold); vec3 q = vec3(dot(a, v), dot(b, v), dot(c, v)), e = vec3(dot(a.xyz, n.xyz), dot(b.xyz, n.xyz), dot(c.xyz, n.xyz));
  vec2 l = vec2(-dir.y, dir.x); ww = at + vec3(l * q.x + dir * q.z, floor_ - q.y) / ppm; nn = vec3(l * e.x + dir * e.z, -e.y); rest = p; uv = t; uw = t2; soft = n.w; made = floor(m + .001); gl_Position = vp * vec4(ww, 1.);
  /* how far round to his side we look at him, whichever way his head is turned */
  vec3 g = eye - ww, y = vec3(dot(g.xy, l), -g.z, dot(g.xy, dir)); vec2 h = vec2(dot(y, vec3(a.x, b.x, c.x)), dot(y, vec3(a.z, b.z, c.z))); float r = degrees(atan(h.x, h.y)) * (t3.x < .5 ? 1. : -1.); us = vec3(t3.xy, t3.z * smoothstep(68., 80., r - (t3.x < .5 ? 0. : 12.))); }`,
`${V}
in vec2 uv, uw; in vec3 us, nn, rest, ww; in float soft; flat in float made; uniform vec3 eye, amb, fire, fdir; uniform sampler2D tex; uniform float t, dusk, open; ${LIT}
layout(location=0) out vec4 o; layout(location=1) out vec4 n;
void main(){ vec4 c4 = texture(tex, uv); if (c4.a < .5) discard; vec3 k = normalize(nn); if (made > 3.5) { vec2 g = normalize((eye - ww).xy); float q = dot(normalize(k.xy), g); if (abs(q) < .962) discard; k = vec3(g, 0.); }          /* loose curls: only the set cut for about this direction */
  vec3 c = c4.rgb; if (us.z > .003) c = mix(c, texture(tex, us.xy).rgb, us.z); if (open * soft > .003) c = mix(c, texture(tex, uw).rgb, open * soft);          /* wide open, the paint round his mouth is the open drawing's */
  if (made > 2.5 && dot(k, eye - ww) < -.1 * length(eye - ww)) c *= .35;          /* the inside of his hanging hair */
  float fl = .94 + .06 * sin(t * 9.1) * sin(t * 5.3 + 1.); bool ball = made < .5 && rest.y < 125.; if (ball) k = normalize(eye - ww); n = vec4(.5, .5, 1., 230. / 255.);
  if (dusk < .5) { float l = smoothstep(-.9, .9, dot(k, fdir) * 1.5 + .12); o = vec4(min(c * (amb + fire * l * fl), 1.), 1.); return; }
  /* the shadow's edge is read from a ring of points, or it shows the shadow picture's squares */
  vec3 a = normalize(cross(k, vec3(.3, .2, .9))), b = cross(k, a), q = ww + k * .012; float u = 0.; for (int i = 0; i < RING; i++) { float g = float(i) * 6.2832 / float(RING), r = i % 2 == 0 ? .006 : .011; u += shade(q + (a * cos(g) + b * sin(g)) * r, k); } sh = smoothstep(.32, .68, u / float(RING));
  vec3 lit_ = person(c, ww, k, eye, rest, made, fl, t);
  /* light falls in flat steps with a hard edge between them, as it is inked. The paint under it stays */
  float v = dot(person(vec3(.45), ww, k, eye, rest, made, fl, t), vec3(.30, .59, .11)) / .45, l = log2(max(v, .02)) * 1.15, g = floor(l), e = max(fwidth(l), .03); if (made > 1.5 && made < 2.5) lit_ *= min(exp2((g + smoothstep(.5 - e, .5 + e, l - g)) / 1.15), 1.34) / max(v, .02);
  if (made > 2.5) { vec3 w3 = vec3(.30, .59, .11), low = c * (scene < .5 ? vec3(1.06, .95, .82) : vec3(1., 1.02, 1.08)) * (.30 + .55 * smoothstep(.09, .3, max(c.r, max(c.g, c.b)))); float have = dot(lit_, w3), want = dot(low, w3); if (have < want) lit_ = mix(low, lit_ * want / max(have, .001), .5); }          /* the drawn strands stay readable where the fire doesn't reach */
  o = vec4(min(lit_, 1.), 1.); }`.replace(/RING/g, matchMedia('(pointer: coarse)').matches ? '4' : '8')];
SHADERS.bustShadow = [SHADERS.bust[0], `${V}
in vec2 uv; uniform sampler2D tex; void main(){ if (texture(tex, uv).a < .5) discard; }`];
const bust = window.bust = { on: true, held: false, w: {}, look: [0, 0], turn: 0, drop: 0 };
async function sit(p) {
  const [m, raw, pic] = await Promise.all([fetch('bust.json').then((r) => r.json()), fetch('bust.bin').then((r) => r.arrayBuffer()), fetch(phone ? 'bust-half.webp' : 'bust.webp').then((r) => r.blob()).then((b) => createImageBitmap(b, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }))]);
  const n = m.verts, S = bust, a = new Int16Array(raw, 0, n * 10), u = new Uint16Array(raw, 0, n * 10), c = new Int8Array(raw, 0, n * 20), I = new Uint16Array(raw, n * 20, m.idx), X = new Float32Array(n * 12), D = {};
  for (let j = 0; j < n; j++) X.set([a[j * 10] / 100, a[j * 10 + 1] / 100, a[j * 10 + 2] / 100, u[j * 10 + 4] / 65535, u[j * 10 + 5] / 65535, c[j * 20 + 12] / 127, c[j * 20 + 13] / 127, c[j * 20 + 14] / 127, c[j * 20 + 15] / 127, a[j * 10 + 3] / 100, u[j * 10 + 8] / 65535, u[j * 10 + 9] / 65535], j * 12);
  let at = n * 20 + m.idx * 2; at += at % 4; const near = new Uint8Array(n), hard = new Uint8Array(n).fill(1); for (const [s, e] of m.soft) hard.fill(0, s, e);
  m.shapes.forEach((k, i) => { D[k] = new Int16Array(raw, at, m.moves[i] * 4); at += m.moves[i] * 8; const ix = new Uint16Array(D[k].buffer, D[k].byteOffset, D[k].length); for (let q = 0; q < ix.length; q += 4) near[ix[q]] = 1; });
  /* only triangles with a moving corner are worked out again. Points split between two pictures share one direction */
  const live = [], twin = new Uint16Array(n), known = new Map(); for (let j = 0; j < n; j++) { const k = `${a[j * 10]},${a[j * 10 + 1]},${a[j * 10 + 2]},${a[j * 10 + 3]}`; if (!known.has(k)) known.set(k, j); twin[j] = known.get(k); }
  const mine = new Uint8Array(n); for (let f = 0; f < I.length; f += 3) if (near[I[f]] || near[I[f + 1]] || near[I[f + 2]]) for (let i = 0; i < 3; i++) mine[twin[I[f + i]]] = 1; for (let j = 0; j < n; j++) mine[j] = mine[twin[j]] & hard[j]; for (let f = 0; f < I.length; f += 3) if (mine[I[f]] || mine[I[f + 1]] || mine[I[f + 2]]) live.push(I[f], I[f + 1], I[f + 2]);
  let top = 0; for (let j = 0; j < n; j++) if (near[j] || mine[j]) top = j + 1;
  Object.assign(S, { p, m, n: top, V: X, X: X.slice(), D, I, mine, twin, live: new Uint16Array(live), N: new Float32Array(n * 3), key: '' });
  S.tex = texture(pic, 2); S.vao = gl.createVertexArray(); gl.bindVertexArray(S.vao); S.vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, S.vb); gl.bufferData(gl.ARRAY_BUFFER, X, gl.DYNAMIC_DRAW); [[0, 3, 0], [1, 2, 12], [2, 4, 20], [3, 1, 36], [4, 2, 40]].forEach(([l, s, o]) => { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, s, gl.FLOAT, false, 48, o); }); const Q = new Uint16Array(n * 4); Q.set(new Uint16Array(raw, at, m.side * 4)); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, Q, gl.STATIC_DRAW); gl.enableVertexAttribArray(5); gl.vertexAttribPointer(5, 4, gl.UNSIGNED_SHORT, true, 0, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, I, gl.STATIC_DRAW); gl.bindVertexArray(null);
}
/* his face as the page has him feel (0 at the anvil, 1 at Corra's desk, 2 when he stops), and a blink. How strong each is, and where he glances, are guesses */
const MIEN = [{ browDown: .55, snarl: .12, blink: .2 }, { smile: .85, browUp: .3 }, { browDown: .4, frown: .35 }];
function mien(p, t) {
  if (bust.held) return; const G = p.g, [k, v] = G.mood || [0, 0], x = calm ? -1 : -G.blink, b = x < 0 ? 0 : x < .06 ? x / .06 : x < .12 ? 1 : Math.max(0, 1 - (x - .12) / .09), w = {}; for (const [s, g] of Object.entries(MIEN[k] || {})) w[s] = Math.round(g * v * 50) / 50; w.blink = Math.max(w.blink || 0, b); bust.w = w;
  const i = Math.floor(t / 2.3), r = Math.abs(Math.sin(i * 12.9898) * 43758.5453) % 1; bust.look = calm ? [0, 0] : G.do === 'work' ? [0, .8] : r < .5 ? [0, 0] : [r < .75 ? -.7 : .7, .2];
}
function reshape() {               // add up the moves, turn the eyes, work out which way every point now faces
  const S = bust, key = JSON.stringify([S.w, S.look]); if (key === S.key) return; S.key = key; const { X, V, N, live: I, twin, mine, n } = S; X.set(V.subarray(0, n * 12)); N.fill(0);
  for (const [k, w] of Object.entries(S.w)) if (w) { const d = S.D[k], ix = new Uint16Array(d.buffer, d.byteOffset, d.length), g = w / 200; for (let q = 0; q < d.length; q += 4) { const o = ix[q] * 12; X[o] += d[q + 1] * g; X[o + 1] += d[q + 2] * g; X[o + 2] += d[q + 3] * g; } }
  for (const [s, c] of S.m.eyes) for (let o = s * 12; o < (s + c) * 12; o += 12) { X[o + 3] -= S.look[0] * S.m.glance[0]; X[o + 4] -= S.look[1] * S.m.glance[1]; }          // look: 1 is as far to his left, or down, as his eyes go
  for (let f = 0; f < I.length; f += 3) { const A = I[f] * 12, B = I[f + 1] * 12, C = I[f + 2] * 12, ux = X[B] - X[A], uy = X[B + 1] - X[A + 1], uz = X[B + 2] - X[A + 2], vx = X[C] - X[A], vy = X[C + 1] - X[A + 1], vz = X[C + 2] - X[A + 2], nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; for (let i = 0; i < 3; i++) { const o = twin[I[f + i]] * 3; N[o] += nx; N[o + 1] += ny; N[o + 2] += nz; } }
  for (let j = 0; j < n; j++) if (mine[j]) { const o = twin[j] * 3; X[j * 12 + 5] = N[o]; X[j * 12 + 6] = N[o + 1]; X[j * 12 + 7] = N[o + 2]; }
  gl.bindBuffer(gl.ARRAY_BUFFER, S.vb); gl.bufferSubData(gl.ARRAY_BUFFER, 0, X, 0, n * 12);
}
/* turning his head about his neck. The skin of his neck shares it out between head and chest */
function facing(p) { const J = Float32Array.from(p.g.J), o = p.g.m.head * 12, a = bust.turn, c = Math.cos(a), s = Math.sin(a), at = [-3, 200, -18], P = [0, 1, 2].map((r) => J[o + r * 4] * at[0] + J[o + r * 4 + 1] * at[1] + J[o + r * 4 + 2] * at[2] + J[o + r * 4 + 3]); for (let q = 0; q < 4; q++) { const x = J[o + q] - (q === 3 ? P[0] : 0), z = J[o + 8 + q] - (q === 3 ? P[2] : 0); J[o + q] = c * x + s * z + (q === 3 ? P[0] : 0); J[o + 8 + q] = -s * x + c * z + (q === 3 ? P[2] : 0); } return J; }
function drawBust(vp, eye, t, P = prog.bust) {
  const p = bust.p; mien(p, t); reshape(); const m = clamp(((bust.w.jaw || 0) - .4) / .45, 0, 1); dress(P, p, vp, eye, t); gl.uniform1i(P.u.bone, p.g.m.head); gl.uniform1i(P.u.chest, 2); if (P.u.open) gl.uniform1f(P.u.open, m * m * (3 - 2 * m));
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, bust.tex); gl.bindVertexArray(bust.vao); gl.drawElements(gl.TRIANGLES, bust.I.length, gl.UNSIGNED_SHORT, 0); gl.bindVertexArray(null);
}
bust.reshape = reshape;
const worn_ = (p) => bust.on && p === bust.p;
/* the drawn head is left out while the sculpted one is worn. The neck is the body's, and follows both */
const without = (p, r) => worn_(p) ? { ...r, head: null } : r;

