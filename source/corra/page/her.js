/* ---- Corra's sculpted head, on trial. try_on.py puts this into a copy of the page. window.her.on switches heads; .w holds the weight of each move, .held keeps the page from moving her face, .lead is how far her head runs ahead of a turn ---- */
SHADERS.her = [`${V}
layout(location=0) in vec3 p; layout(location=1) in vec4 r; layout(location=2) in vec2 t; layout(location=3) in vec4 n;
uniform mat4 vp; uniform vec4 J[JOINTS]; uniform vec3 at; uniform vec2 dir; uniform vec3 eye; uniform float ppm, floor_, near_, lift; uniform int bone, chest; out vec2 uv; out vec3 nn, rest, rn, ww; flat out float kind;
void main(){ int j = bone * 3, k = chest * 3; float hold = r.w; vec4 v = vec4(p * .259 + vec3(0., 23.7 - lift * (1. - hold), -5.4), 1.), a = mix(J[j], J[k], hold), b = mix(J[j + 1], J[k + 1], hold), c = mix(J[j + 2], J[k + 2], hold); vec3 q = vec3(dot(a, v), dot(b, v), dot(c, v)), e = vec3(dot(a.xyz, n.xyz), dot(b.xyz, n.xyz), dot(c.xyz, n.xyz));
  vec2 l = vec2(-dir.y, dir.x); ww = at + vec3(l * q.x + dir * q.z, floor_ - q.y) / ppm; nn = vec3(l * e.x + dir * e.z, -e.y); rest = r.xyz; rn = n.xyz; uv = t; kind = floor(n.w * 127. + .5); vec3 w = ww + normalize(eye - ww) * near_; gl_Position = vp * vec4(w, 1.); }`,
`${V}
in vec2 uv; in vec3 nn, rest, rn, ww; flat in float kind; uniform vec3 eye, amb, fire, fdir, mid; uniform sampler2D tex, side; uniform float t, dusk, soft; uniform vec2 map, lens; uniform vec4 camA, camB, boxA, boxB, toA, toB; uniform vec2 much; uniform vec2 zoom, across; ${LIT}
layout(location=0) out vec4 o; layout(location=1) out vec4 n;
/* skin and hair are colored by the direction they lie in. Behind her head the map comes round to its other end */
vec3 round_(vec3 q, float row){ vec3 d = q - mid; float a = atan(d.x, d.z) / 6.2831853, b = fract(a + .5), c = fract(a) - .5; float u = b; vec2 g = vec2(dFdx(c), dFdx(b)), h = vec2(dFdy(c), dFdy(b)); float gx = abs(g.x) < abs(g.y) ? g.x : g.y, hx = abs(h.x) < abs(h.y) ? h.x : h.y, v = asin(clamp(d.y / length(d), -1., 1.)) / 3.14159265 + .5; v = clamp(v, .002, .998); return textureGrad(tex, vec2(u, v + row) * map, vec2(gx, dFdx(v)) * map, vec2(hx, dFdy(v)) * map).rgb; }
/* a drawing thrown onto her from where it was drawn. cam: turn, nod, across, down */
vec4 slide(vec4 cam, float zoom_, vec4 box, vec4 to){ float ct = cos(cam.x), st_ = sin(cam.x), cn = cos(cam.y), sn = sin(cam.y); float x = rest.x * ct - rest.z * st_, z = rest.x * st_ + rest.z * ct, y = rest.y - lens.y, y2 = y * cn - z * sn; z = y * sn + z * cn; float k = zoom_ * (1. + z / lens.x); vec2 q = (vec2(cam.z + x * k, lens.y + cam.w + y2 * k) - box.xy) / box.zw;
  float faces = smoothstep(.12, .36, dot(normalize(rn), vec3(cn * st_, sn, cn * ct))); if (any(lessThan(q, vec2(0.))) || any(greaterThan(q, vec2(1.)))) return vec4(0.); vec4 c = textureLod(side, (to.xy + clamp(q, .002, .998) * to.zw) / across, 0.); return vec4(c.rgb, c.a * (kind < .5 ? 1. : faces)); }
void main(){ vec3 k = normalize(nn), v = eye - ww; if (dot(k, v) < 0.) k = -k; vec4 c4 = vec4(1.); vec3 c;
  if (kind == 2.) c = round_(rest, 0.); else if (kind == 6. || kind == 7.) c = round_(rest, 1.); else { c4 = texture(tex, uv); c = c4.rgb; }
  if (kind < 4.5 || kind == 7.) { if (much.x > .003) { vec4 s = slide(camA, zoom.x, boxA, toA); c = mix(c, s.rgb, s.a * much.x); } if (much.y > .003) { vec4 s = slide(camB, zoom.y, boxB, toB); c = mix(c, s.rgb, s.a * much.y); } }
  float a = kind > 7.5 ? c4.a : 1., made = kind < .5 ? 0. : kind < 4.5 || kind == 8. ? 2. : kind == 5. ? 0. : 3.; if (kind > 8.5) { if (soft < .5 ? a < .5 : a < .03 || a >= .5) discard; k = normalize(v); } else if (a < .03) discard;
  if (kind < .5) k = normalize(v); n = vec4(.5, .5, 1., kind == 5. ? 200. / 255. : 230. / 255.); float fl = .94 + .06 * sin(t * 9.1) * sin(t * 5.3 + 1.);
  if (dusk < .5) { float l = smoothstep(-.9, .9, dot(k, fdir) * 1.5 + .12); o = vec4(min(c * (amb + fire * l * fl), 1.), a); return; }
  vec3 e1 = normalize(cross(k, vec3(.3, .2, .9))), e2 = cross(k, e1), q = ww + k * .012; float u = 0.; for (int i = 0; i < RING; i++) { float g = float(i) * 6.2832 / float(RING), r = i % 2 == 0 ? .006 : .011; u += shade(q + (e1 * cos(g) + e2 * sin(g)) * r, k); } sh = smoothstep(.32, .68, u / float(RING));
  vec3 lit_ = person(c, ww, k, eye, rest * .259, made, fl, t);
  /* light falls in flat steps with a hard edge between them, as it is inked */
  if (made == 2.) { float v_ = dot(person(vec3(.45), ww, k, eye, rest * .259, made, fl, t), vec3(.30, .59, .11)) / .45, l = log2(max(v_, .02)) * 1.15, g = floor(l), e = max(fwidth(l), .03); lit_ *= min(exp2((g + smoothstep(.5 - e, .5 + e, l - g)) / 1.15), 1.34) / max(v_, .02); }
  if (made == 3.) { vec3 w3 = vec3(.30, .59, .11), low = c * (scene < .5 ? vec3(1.06, .95, .82) : vec3(1., 1.02, 1.08)) * (.30 + .55 * smoothstep(.09, .3, max(c.r, max(c.g, c.b)))); float have = dot(lit_, w3), want = dot(low, w3); if (have < want) lit_ = mix(low, lit_ * want / max(have, .001), .5); }
  o = vec4(min(lit_, 1.), a); }`.replace(/RING/g, matchMedia('(pointer: coarse)').matches ? '4' : '8')];
SHADERS.herShadow = [SHADERS.her[0], `${V}
in vec2 uv; flat in float kind; uniform sampler2D tex; void main(){ if (kind > 7.5 && texture(tex, uv).a < .5) discard; }`];
const her = window.her = { on: true, held: false, w: {}, lead: 0, turn: 0, tip: 2.4 };          // tip: her head is drawn bowed a little, seen from in front. In degrees; half of what the drawing has, a guess
async function crown(p) {
  const pic = (f) => fetch(f).then((r) => r.blob()).then((b) => createImageBitmap(b, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' })), half = phone ? '-half' : '';
  const [m, raw, a, b, c] = await Promise.all([fetch('her.json').then((r) => r.json()), fetch('her.bin').then((r) => r.arrayBuffer()), pic(`her${half}.webp`), pic(`her-loose${half}.webp`), pic('her-side.webp')]);
  let at = 0; const even = (n) => n + (-n & 3), mesh = (n, count, loose) => { const q = new Int16Array(raw, at, n * (loose ? 6 : 8)), b8 = new Int8Array(raw, at, n * (loose ? 12 : 16)), S = loose ? 6 : 8, w = loose ? 12 : 16; at += n * w; const ix = new Uint16Array(raw, at, count); at += even(count * 2); const X = new Float32Array(n * 3), A = new Float32Array(n * 10), u16 = new Uint16Array(q.buffer, q.byteOffset, q.length);
    for (let i = 0; i < n; i++) { const o = i * 10; for (let e = 0; e < 3; e++) X[i * 3 + e] = A[o + e] = q[i * S + e] / 25; A[o + 3] = loose ? 0 : q[i * S + 3] / 1000; A[o + 4] = u16[i * S + 4] / 65535; A[o + 5] = u16[i * S + 5] / 65535; if (loose) { A[o + 8] = 1; A[o + 9] = 9 / 127; } else for (let e = 0; e < 4; e++) A[o + 6 + e] = b8[i * w + 12 + e] / 127; }
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao); const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, X, loose ? gl.STATIC_DRAW : gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, A, gl.STATIC_DRAW); [[1, 4, 0], [2, 2, 16], [3, 4, 24]].forEach(([l, s, o]) => { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, s, gl.FLOAT, false, 40, o); });
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ix.slice(), gl.STATIC_DRAW); gl.bindVertexArray(null); return { vao, vb, X, V: X.slice() }; };
  her.head = mesh(m.verts, m.idx, false); her.D = {}; let top = 0; m.shapes.forEach((k, i) => { const d = her.D[k] = new Int16Array(raw, at, m.moves[i] * 4); at += m.moves[i] * 8; for (let q = 0; q < d.length; q += 4) top = Math.max(top, (d[q] & 65535) + 1); }); her.top = top; her.loose = mesh(m.loose, m.looseIdx, true);
  Object.assign(her, { p, m, key: '{}', tex: texture(a, 2), hair: texture(b, 1), side: texture(c, 0) });
}
/* her face as the page has her feel (0 when someone comes over, 1 and 2 in passing), and a blink. Kept small: she is tired and guarded. How strong each is, is a guess */
const HERS = [{ smile: .55, browUp: .15 }, { worry: .7 }, { browDown: .5 }];
function reface(p) {
  const G = p.g; if (!her.held) { const [k, v] = G.mood || [0, 0], x = calm ? -1 : -G.blink, b = x < 0 ? 0 : x < .06 ? x / .06 : x < .12 ? 1 : Math.max(0, 1 - (x - .12) / .09), w = {}; for (const [s, g] of Object.entries(HERS[k] || {})) w[s] = Math.round(g * v * 50) / 50; if (b) w.blink = b; her.w = w; }
  const key = JSON.stringify(her.w); if (key === her.key) return; her.key = key; const { X, V, vb } = her.head; X.set(V.subarray(0, her.top * 3));
  for (const [k, w] of Object.entries(her.w)) if (w) { const d = her.D[k], g = w / 200; for (let q = 0; q < d.length; q += 4) { const o = (d[q] & 65535) * 3; X[o] += d[q + 1] * g; X[o + 1] += d[q + 2] * g; X[o + 2] += d[q + 3] * g; } }
  gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferSubData(gl.ARRAY_BUFFER, 0, X, 0, her.top * 3);
}
/* her head: bowed a little, and turned about its joint by `turn` and by the lead of a turn */
function bowed(p) { const J = Float32Array.from(p.g.J), m = p.g.m, o = m.head * 12, at = [0, 205, -26], q = her.tip * Math.PI / 180, a = her.turn + her.lead, ca = Math.cos(a), sa = Math.sin(a), cq = Math.cos(q), sq = Math.sin(q), R = [ca, -sa * sq, sa * cq, 0, cq, sq, -sa, -ca * sq, ca * cq], M = Array.from(J.subarray(o, o + 12)), P = [0, 1, 2].map((r) => M[r * 4] * at[0] + M[r * 4 + 1] * at[1] + M[r * 4 + 2] * at[2] + M[r * 4 + 3]);
  for (let r = 0; r < 3; r++) { let t = 0; for (let c = 0; c < 3; c++) { const v = M[r * 4] * R[c] + M[r * 4 + 1] * R[3 + c] + M[r * 4 + 2] * R[6 + c]; J[o + r * 4 + c] = v; t += v * at[c]; } J[o + r * 4 + 3] = P[r] - t; } return J; }
/* the two nearest of a round of drawings, and how far it has gone over from one to the other */
const nearest = (list, a) => { const off = (q) => Math.abs(((a - (q.look === undefined ? q[0] : q.look) + 540) % 360) - 180); let x = null, y = null; for (const q of list) { if (!x || off(q) < off(x)) { y = x; x = q; } else if (!y || off(q) < off(y)) y = q; } return [x, y, clamp(.5 + (off(y) - off(x)) / 2, 0, 1)]; };
const PLAIN = [0, 14, 142, 218, 325, 350].map((look) => ({ look }));          // head on, and from behind, she wears her own paint
function drawHer(vp, eye, t, P = prog.her) {
  const p = her.p, m = her.m, J = bowed(p), o = p.g.m.head * 12; reface(p); dress(P, p, vp, eye, t); gl.uniform4fv(P.u.J, J); gl.uniform1i(P.u.bone, p.g.m.head); gl.uniform1i(P.u.chest, 2); gl.uniform1f(P.u.near_, 0); gl.uniform1f(P.u.lift, m.lift || 0);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, her.tex); gl.bindVertexArray(her.head.vao); if (P === prog.herShadow) { gl.drawElements(gl.TRIANGLES, m.solid, gl.UNSIGNED_SHORT, 0); gl.bindVertexArray(null); return; }
  /* which way round her head we stand */
  const n = Math.hypot(...p.face), dx = p.face[0] / n, dy = p.face[1] / n, vx = eye[0] - p.at[0], vy = eye[1] - p.at[1], X = vx * -dy + vy * dx, Z = vx * dx + vy * dy, look = (Math.atan2(J[o] * X + J[o + 8] * Z, J[o + 2] * X + J[o + 10] * Z) * 180 / Math.PI + 360) % 360;
  const [a, b, s] = nearest([...m.coats, ...PLAIN], look), put = (q, k) => { if (!q.cam) return; gl.uniform4f(P.u['cam' + k], ...q.cam.slice(0, 4)); gl.uniform4f(P.u['box' + k], ...q.lo, ...q.size); gl.uniform4f(P.u['to' + k], ...q.at, ...q.to); }; put(a, 'A'); put(b, 'B');
  gl.uniform2f(P.u.zoom, a.cam ? a.cam[4] : 1, b.cam ? b.cam[4] : 1); gl.uniform2f(P.u.much, a.cam ? (b.cam ? 1 : s) : 0, b.cam ? 1 - s : 0); gl.uniform2f(P.u.across, ...m.side); gl.uniform2f(P.u.lens, m.dc, m.yc); gl.uniform2f(P.u.map, ...m.map); gl.uniform3f(P.u.mid, ...m.mid); gl.uniform1i(P.u.side, 2); gl.uniform1f(P.u.soft, 0); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, her.side); gl.activeTexture(gl.TEXTURE0);
  gl.drawElements(gl.TRIANGLES, m.solid, gl.UNSIGNED_SHORT, 0);
  /* over it, only as color: her shut lids, and the soft edges of the hanging hair */
  const over = (f) => { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.NONE]); f(); gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]); gl.depthMask(true); gl.disable(gl.BLEND); };
  if ((her.w.blink || 0) > .6) { gl.uniform1f(P.u.near_, .002); over(() => gl.drawElements(gl.TRIANGLES, m.idx - m.solid, gl.UNSIGNED_SHORT, m.solid * 2)); gl.uniform1f(P.u.near_, 0); }
  gl.bindTexture(gl.TEXTURE_2D, her.hair); gl.bindVertexArray(her.loose.vao); const [c] = nearest(m.looks, look), strands = () => gl.drawElements(gl.TRIANGLES, c[2], gl.UNSIGNED_SHORT, c[1] * 2); gl.uniform2f(P.u.much, 0, 0);
  strands(); gl.uniform1f(P.u.soft, 1); over(strands); gl.bindVertexArray(null);
}
const wears = (p) => her.on && p === her.p;
