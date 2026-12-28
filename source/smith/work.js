/* ---- Herrin at the anvil, on top of the shared layer in ../sculpt/motion.js ------------------------------------------------
   "slow and even, and he found he could breathe to it, four and four" [ch01]: four blows, then as long again looking at the iron.
   The old loop only says where his hands go. When they go there, what his weight, back, knees and head do about it, and his face, are worked out here.
   Lengths in the body's units, y down, z ahead, x to his left. Every number is a guess to the eye */
const WORK_ = { blow: 1.12, top: .46, fall: .62, hit: .78, look: 2.7, stance: [[104, 26], [-104, -128]], side: 20, ahead: 30, knee: 15, twist: .20, bow: .085, pace: .88, lay: 4.0, take: 3.5 };
const lively_ = (G) => G.m.joints && window.lively !== false;
/* which picture of the old loop's 22 his arms are at, u through a blow. 0 is steel on iron; it springs back, slows to the top, and comes down faster and faster */
const swing_ = (u) => { const { top, fall, hit } = WORK_; if (u < top) return 13.2 * (1 - (1 - u / top) ** 1.35); if (u < fall) return 13.2 + 1.8 * soft01((u - top) / (fall - top)); if (u < hit) return 15 + 7 * ((u - fall) / (hit - fall)) ** 1.8; return 22 + .9 * Math.sin(Math.PI * (u - hit) / (1 - hit)) * Math.exp(-3 * (u - hit) / (1 - hit)); };
const raised_ = (f) => soft01((f % 22) / 11) * (1 - soft01((f % 22 - 16) / 6));          // 0 on the iron, 1 at the top
function work(p, dt, S, J, L) {               // before anything else: where he is in the four and four
  const G = p.g, W = S.work || (S.work = { t: 0, n: 0, u: 0, up: [0, 0], low: [0, 0], jolt: [0, 0], peer: [0, 0], hit: 9, f: 0, count: 0 }); let on = 0, first = true; for (const q of G.mix) { const w = first ? 1 : q.w * q.w * (3 - 2 * q.w), k = q.k === 'strike' ? 1 : 0; on += (k - on) * w; first = false; } W.on = on; if (G.do === 'work') W.was = ''; W.busy = G.do === 'lay' || G.do === 'take' ? G.do : W.was === 'lay' && on > 0 ? 'lay' : ''; G.stance = on > .5 ? WORK_.stance : null;
  if (on <= 0) { W.t = 4 * WORK_.blow; W.up[0] = W.low[0] = W.peer[0] = 0; W.looking = false; W.hit = 9; return W; }
  if (W.busy) return put_(G, W, dt, S);
  W.s = 0; W.from = null; const four = 4 * WORK_.blow, all = four + WORK_.look, was = W.t; W.t = (W.t + dt) % all; W.hit += dt; W.looking = W.t >= four; let ahead;
  if (!W.looking) { const u = W.t / WORK_.blow % 1, u0 = was < four ? was / WORK_.blow % 1 : 0; W.n = Math.floor(W.t / WORK_.blow); W.f = swing_(u); if (W.t > was && u0 < WORK_.hit && u >= WORK_.hit) { W.hit = 0; W.count++; strike_(W); W.jolt[1] += 1.5; } const a = u + .10 / WORK_.blow; ahead = raised_(swing_(a % 1)); if (a > 1) ahead = W.n < 3 ? raised_(swing_(a - 1)) * .5 : 0; }
  else { const u = (W.t - four) / WORK_.look, up = soft01(u / .22) * (1 - soft01((u - .80) / .2)); W.f = 4.4 * up + .25 * Math.sin(u * 9) * up; ahead = 0; }          // the hammer hangs over the iron while he looks
  for (const q of G.mix) if (q.k === 'strike') q.t = (W.f % 22) / 22;
  const peer = W.looking ? soft01((W.t - four) / .5) * (1 - soft01((W.t - all + .55) / .5)) : 0; W.see = peer; spring(W.up, ahead * on, 2.3, .75, dt); spring(W.low, W.hit < .16 ? on : 0, 3.2, .6, dt); spring(W.peer, peer * on, 1.1, .9, dt); spring(W.jolt, 0, 4.2, .28, dt);
  const r = W.up[0], d = W.low[0], e = W.peer[0], K = WORK_; W.side = (-r * K.side + d * 5 + 6 * e) + 0; W.ahead = (-r * .8 + .35 + d * .5 + e * .45) * K.ahead * on; W.sink = (d * 1. + .35 - r * .3 + e * .25) * K.knee * on; W.twist = -r * K.twist + d * .05 + e * .06; W.bow = r * K.bow * .8 - d * K.bow - e * .10;          // up: weight on the back foot, right shoulder back. Down: onto the front foot, and the knees give
  W.hands = ['L', 'R'].map(() => 0); return W;
}
const keep_ = (J, W, L, G) => { if (W.busy) return; const iron = G.clip.strike.b; W.hands = ['L', 'R'].map((s) => L.hand[s].map((b) => (s === 'L' ? iron : J).slice(b * 12, b * 12 + 12))); };          // the tongs keep the iron where it lies
/* his hands stay where the work is, whatever his back does: the elbows make up the difference. Turning the iron over, the tongs roll a little in his left */
function hold_(J, W, L, G) {
  G.tools = G.tools || { L: 1, R: 1 };
  const { n, at, spot, turn } = L, idle = 1 - W.on;
  /* not at work, his tools hang: they are heavier at the far end, so his wrists give (how far is a guess) */
  if (idle > 0) for (const s of ['L', 'R']) turn(J, L.hand[s], R3.mul(R3.y((s === 'L' ? .34 : -.30) * soft01(idle) * G.tools[s]), R3.x((s === 'L' ? -.62 : -.75) * soft01(idle) * G.tools[s])), spot(J, n[s + 'fore'], at[s + 'hand'])); if (!W.on) return;
  ['L', 'R'].forEach((s, i) => { const to = W.hands[i], H = L.hand[s], h = H[0], now = J.slice(h * 12, h * 12 + 12), w0 = spot(to[0], 0, at[s + 'hand']), wn = spot(J, h, at[s + 'hand']), roll = s === 'L' ? W.peer[0] * .42 : W.jolt[0] * .25;
    const goal = V3.mix(wn, w0, W.on); if (s === 'L' && !W.busy) goal[1] -= Math.abs(W.jolt[0]) * 5 + W.peer[0] * 26;
    const S0 = spot(J, n[s + 'arm'], at[s + 'arm']), E = spot(J, n[s + 'fore'], at[s + 'fore']), Wr = spot(J, n[s + 'fore'], at[s + 'hand']), l1 = V3.len(V3.sub(E, S0)), l2 = V3.len(V3.sub(Wr, E)), d = V3.sub(goal, S0), D = clamp(V3.len(d), Math.abs(l1 - l2) * 1.02, (l1 + l2) * .999), q = V3.unit(d), along_ = (l1 * l1 - l2 * l2 + D * D) / (2 * D), e = V3.sub(E, S0), out = V3.unit(V3.add(e, q, -V3.dot(e, q))), pole = V3.unit(V3.add(out, q, -V3.dot(out, q))), E2 = V3.add(V3.add(S0, q, along_), pole, Math.sqrt(Math.max(l1 * l1 - along_ * along_, 0))), W2 = V3.add(S0, q, D), one = between3(V3.unit(e), V3.unit(V3.sub(E2, S0)));
    turn(J, [n[s + 'arm'], n[s + 'elbow'], n[s + 'fore']], one, S0); const f1 = V3.unit(R3.on(one, V3.sub(Wr, E))), f2 = V3.unit(V3.sub(W2, E2)); turn(J, [n[s + 'elbow']], between3(f1, f2, .5), E2); turn(J, [n[s + 'fore']], between3(f1, f2), E2);
    /* the hand itself: turned as the work has it, as far as he is at work */
    const A = [0, 1, 2, 4, 5, 6, 8, 9, 10], a = A.map((k) => now[k]), b = A.map((k) => to[0][k]), rel = R3.mul(b, flip3(a)), c = clamp((rel[0] + rel[4] + rel[8] - 1) / 2, -1, 1), ang = Math.acos(c), ax = [rel[7] - rel[5], rel[2] - rel[6], rel[3] - rel[1]], part = ang < 1e-4 || V3.len(ax) < 1e-6 ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : R3.about(V3.unit(ax), ang * W.on), way = V3.unit(R3.on(b, [0, .15, 1])), R = R3.mul(s === 'L' ? R3.about(way, roll * W.on) : R3.x(roll * W.on), part);
    for (const k of H) { const o = k * 12; for (let r = 0; r < 1; r++) { const v = [J[o + 3] - wn[0], J[o + 7] - wn[1], J[o + 11] - wn[2]], M = R3.mul(R, A.map((x) => J[o + x])), t = R3.on(R, v); A.forEach((x, y) => { J[o + x] = M[y]; }); J[o + 3] = t[0] + W2[0]; J[o + 7] = t[1] + W2[1]; J[o + 11] = t[2] + W2[2]; } } });
}
/* his face joins in: brow down and teeth together as it falls, eyes narrowed against the scale, a grunt on the last of the four; then he peers along the iron */
function effort(G, w) {
  const S = G.life, W = S && S.work; if (!W || !W.on || calm) return; const q = (x) => Math.round(clamp(x, 0, 1) * 25) / 25, near_ = Math.exp(-Math.max(0, W.hit - .05) * 9) * (W.hit < 2 ? 1 : 0), down = !W.looking && W.f > 15.5 && W.f < 22 ? soft01((W.f - 15.5) / 5) : 0, k = Math.max(near_, down) * W.on, last = W.n === 3 ? 1 : 0;
  w.browDown = q((w.browDown || 0) + .4 * k - .15 * W.peer[0]); w.snarl = q((w.snarl || 0) + (.30 + .25 * last) * k); w.blink = q(Math.max(w.blink || 0, .2 + .5 * near_, .32 * W.peer[0])); if (last) w.jaw = q(.16 * near_); w.frown = q(.35 * W.peer[0]);
  if (W.busy) { bust.look = W.eyes || [0, .7]; return; }
  bust.look = W.see > .3 ? [Math.round(Math.sin(W.t * 2.1) * 3) / 10, .75] : [-.1, .8];
}
/* walking, his eyes go to where he will turn before his head does, and his head before his feet */
function glance(p) { const S = p.g.life; if (!S || !lively_(p.g) || p.g.do === 'work' || !(S.on || Math.abs(S.eyes || 0) > .05)) return; bust.look = [Math.round(clamp((S.eyes || 0) * 1.6, -.8, .8) * 20) / 20, .12]; }

/* ---- putting his tools down and taking them up again. Every pose here is where the hand goes; the tools go with it while he holds them, and lie where he left them when he doesn't */
const turnTo = (A, B, t, up = 0) => {          // from one hold to another, the hand's middle swinging over in an arc
  const i = [0, 1, 2, 4, 5, 6, 8, 9, 10], a = i.map((k) => A[k]), b = i.map((k) => B[k]), rel = R3.mul(b, flip3(a)), ang = Math.acos(clamp((rel[0] + rel[4] + rel[8] - 1) / 2, -1, 1)), ax = [rel[7] - rel[5], rel[2] - rel[6], rel[3] - rel[1]], R = ang < 1e-4 || V3.len(ax) < 1e-6 ? a : R3.mul(R3.about(V3.unit(ax), ang * t), a), mid = turnTo.mid, on = (M) => [0, 4, 8].map((r) => M[r] * mid[0] + M[r + 1] * mid[1] + M[r + 2] * mid[2] + M[r + 3]), p = V3.mix(on(A), on(B), t); p[1] -= up * Math.sin(Math.PI * t); const d = V3.sub(p, R3.on(R, mid)); return [R[0], R[1], R[2], d[0], R[3], R[4], R[5], d[1], R[6], R[7], R[8], d[2]]; };
turnTo.mid = [0, 600, 0];
const along3 = (keys, t) => { let i = 0; while (i < keys.length - 2 && t > keys[i + 1][0]) i++; const [a, A] = keys[i], [b, B, up] = keys[i + 1]; return turnTo(A, B, soft01((t - a) / (b - a)), up || 0); };
function put_(G, W, dt, S) {
  const L = G.limbs, T = G.m.tools, n = L.n, one = (k, f, b) => Array.from(G.clip[k].b.subarray((f * G.m.bones + b) * 12, (f * G.m.bones + b) * 12 + 12)), row = (M) => M.flat(), K = WORK_; if (W.was !== W.busy) { W.was = W.busy; W.s = 0; W.from = null; } W.s += dt; W.looking = false; W.see = 0; W.hit = 9; const t = W.s, last = (b) => Array.from(G.J.slice(b * 12, b * 12 + 12));
  if (!W.from) W.from = { L: last(n.Lhand), R: last(n.Rhand) }; const iron = one('strike', 0, n.Lhand), hot = one('strike', 0, n.Rhand), over = one('strike', 3, n.Rhand), rL = one('rest', 0, n.Lhand), rR = one('rest', 0, n.Rhand), tL = row(T.lay.L), tR = row(T.lay.R); let l, r, reach_; G.tools = G.tools || { L: 1, R: 1 };
  if (W.busy === 'lay') { l = [[0, W.from.L], [.35, iron], [1.35, tL, 70], [1.6, tL], [2.7, rL, -15]]; r = [[0, W.from.R], [.5, over], [1.35, over], [2.3, tR, 25], [2.6, tR], [3.85, rR, -25]]; if (t > .4) W.bar = 0; if (t > 1.5) G.tools.L = 0; if (t > 2.5) G.tools.R = 0; reach_ = [soft01((t - .5) / .8) * (1 - soft01((t - 1.55) / .5)), soft01((t - 1.4) / .8) * (1 - soft01((t - 2.5) / .6))]; W.eyes = t < 1.6 ? [.7, .8] : t < 2.7 ? [.3, .8] : [0, .3]; }
  else { r = [[0, rR], [1.0, tR, -10], [1.2, tR], [2.0, over, 20], [3.0, over], [3.5, hot]]; l = [[0, rL], [.9, rL], [1.9, tL, 30], [2.15, tL], [3.1, iron, 70]]; if (t > 1.1) G.tools.R = 1; if (t > 2.05) G.tools.L = 1; W.bar = t > 3.1 ? 1 : 0; reach_ = [soft01((t - 1.1) / .8) * (1 - soft01((t - 2.2) / .6)), soft01((t - .1) / .8) * (1 - soft01((t - 1.25) / .6))]; W.eyes = t < 1.2 ? [.3, .8] : t < 2.2 ? [.7, .8] : [0, .8]; }
  const M = { L: along3(l, t), R: along3(r, t) }; W.hands = ['L', 'R'].map((s) => [M[s]]); for (const q of G.mix) if (q.k === 'strike') q.t = 0;
  const a = spring(W.up, 0, 2.3, .75, dt), q = spring(W.low, 0, 3.2, .6, dt), e = spring(W.peer, 0, 1.1, .9, dt); spring(W.jolt, 0, 4.2, .28, dt); W.stoop = W.stoop || [0, 0]; W.lean_ = W.lean_ || [0, 0]; const x = spring(W.stoop, reach_[0], 1.6, .9, dt), y = spring(W.lean_, reach_[1], 1.6, .9, dt);
  W.side = -a * K.side + x * 16 + y * 10; W.ahead = (.35 * K.ahead + (x + y) * 52) * W.on; W.sink = (.35 + 3.6 * x + 1.6 * y) * K.knee * W.on; W.twist = -a * K.twist - x * .16 + y * .30; W.bow = a * K.bow * .8 - q * K.bow - .10 * e - .34 * x - .26 * y; return W;
}
/* the tools themselves, the bar in the tongs, and hands that open when they are empty */
function carry_(p, J, L, W, dt, toBody) {
  burn(dt); const G = p.g, m = G.m, T = m.tools, n = L.n; G.tools = G.tools || { L: 1, R: 1 }; G.fist = G.fist || { L: 1, R: 1 };
  for (const s of ['L', 'R']) { const held = scene || G.tools[s], h = n[s + 'hand'], o = T.bones[s] * 12; if (held) J.copyWithin(o, h * 12, h * 12 + 12);
    else { const M = T.lay[s], f = Math.atan2(G.homeFace[1], G.homeFace[0]), c = Math.cos(f), q = Math.sin(f), X = G.home[0] * m.ppm, Z = G.home[1] * m.ppm, put = (a) => { const [x, z] = toBody(X - q * a[0] + c * a[2], Z + c * a[0] + q * a[2]); return [x, a[1], z]; }, O = put([0, 0, 0]); for (let k = 0; k < 4; k++) { const v = put([M[0][k], M[1][k], M[2][k]]), z = k < 3 ? O : [0, 0, 0]; for (let r = 0; r < 3; r++) J[o + r * 4 + k] = v[r] - z[r]; } }
    G.fist[s] += clamp((held ? 1 : 0) - G.fist[s], -dt * 4, dt * 5); const open_ = 1 - G.fist[s]; if (open_ > .01) { const was = {}; for (const b of [s + 'hand', s + 'fingers', s + 'mids', s + 'tips', s + 'thumb', s + 'thumbtip']) was[n[b]] = J.slice(n[b] * 12, n[b] * 12 + 12);
      for (const b of ['fingers', 'mids', 'tips', 'thumb', 'thumbtip']) { const [a, ...c] = T.knuckles[s + b], i = [0, 1, 2, 4, 5, 6, 8, 9, 10], A = i.map((k) => was[a][k]), B = i.map((k) => was[n[s + b]][k]), rel = R3.mul(flip3(A), B), ang = Math.acos(clamp((rel[0] + rel[4] + rel[8] - 1) / 2, -1, 1)), ax = [rel[7] - rel[5], rel[2] - rel[6], rel[3] - rel[1]]; if (ang < 1e-3 || V3.len(ax) < 1e-6) continue; const less = R3.about(V3.unit(ax), ang * (1 - .62 * open_)), N = i.map((k) => J[a * 12 + k]), R = R3.mul(N, less), at = spot_3(L, J, Object.keys(n).find((k) => n[k] === a), c), d = V3.sub(at, R3.on(R, c)), o2 = n[s + b] * 12; i.forEach((k, j) => { J[o2 + k] = R[j]; }); J[o2 + 3] = d[0]; J[o2 + 7] = d[1]; J[o2 + 11] = d[2]; } } }
  /* the bar goes with the tongs while they grip it at the anvil */
  const grip = !scene && G.tools.L && W && W.on > .98 && (W.busy ? W.bar : 1); if (grip) { const o = T.bones.L * 12, F = G.clip.strike.b, a = L.n.Lhand * 12, i = [0, 1, 2, 4, 5, 6, 8, 9, 10], A = i.map((k) => F[a + k]), B = i.map((k) => J[o + k]), R = R3.mul(B, flip3(A)), d = V3.sub([J[o + 3], J[o + 7], J[o + 11]], R3.on(R, [F[a + 3], F[a + 7], F[a + 11]])); G.bar = [R, d]; } else if (G.bar) G.bar = null;
}
function hotBar(P, vp) {
  const p = PEOPLE[0], G = p.g, T = G.m.tools; if (!T) return; if (!geo.bar) { geo.bar = gl.createVertexArray(); gl.bindVertexArray(geo.bar); gl.bindBuffer(gl.ARRAY_BUFFER, geo.vb); [[0, 4, gl.UNSIGNED_SHORT, 0], [1, 2, gl.UNSIGNED_SHORT, 8], [2, 4, gl.UNSIGNED_BYTE, 12]].forEach(([i, n, t, o]) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, t, true, 16, o); }); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(T.bar), gl.STATIC_DRAW); gl.bindVertexArray(null); }
  let V = vp; if (G.bar) { const [R, d] = G.bar, m = G.m, s = m.ppm, hx = G.home[0], hy = G.home[1], f = m.floor, go = (w) => { const b = [(hy - w[1]) * s, f - w[2] * s, (hx - w[0]) * s], q = V3.add(R3.on(R, b), d); return [hx - q[2] / s, hy - q[0] / s, (f - q[1]) / s]; }, O = go([0, 0, 0]), c = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((e) => V3.sub(go(e), O)); V = mul(vp, new Float32Array([...c[0], 0, ...c[1], 0, ...c[2], 0, ...O, 1])); }
  const g = meta.groups[1]; gl.uniformMatrix4fv(P.u.vp, false, V); gl.bindTexture(gl.TEXTURE_2D, tex.things); gl.uniform1f(P.u.plain, 0); gl.uniform3fv(P.u.lo, g.lo); gl.uniform3f(P.u.sz, g.hi[0] - g.lo[0], g.hi[1] - g.lo[1], g.hi[2] - g.lo[2]); gl.bindVertexArray(geo.bar); gl.drawElements(gl.TRIANGLES, T.bar.length, gl.UNSIGNED_INT, 0); gl.uniformMatrix4fv(P.u.vp, false, vp);
}
/* ---- sparks: a few on each blow, gone in a third of a second. Each is a flat, sharp-ended sliver in an ink outline, two colors, no glow. They move on twelves, like the fire */
SHADERS.spark = [`${V}
uniform mat4 vp; uniform vec3 a, b; uniform vec2 px; uniform float wide; void main(){ vec4 p = vp * vec4(a, 1.), q = vp * vec4(b, 1.); vec2 d = (p.xy / p.w - q.xy / q.w) / px; d /= max(length(d), 1e-3); vec2 s = vec2(-d.y, d.x); int i = gl_VertexID; vec4 at = i == 0 ? q : p; vec2 o = i == 0 ? -d * wide * .8 : i == 3 ? d * wide * 1.1 : s * (i == 1 ? wide : -wide); if (i == 1 || i == 2) at = mix(p, q, .25); gl_Position = at; gl_Position.xy += o * px * at.w; }`,
`${V}
uniform sampler2D dt; uniform vec2 px; uniform vec3 color; out vec4 o; void main(){ if (gl_FragCoord.z > texture(dt, gl_FragCoord.xy * px * .5).r) discard; o = vec4(color, 1.); }`];
const fly = [];
function strike_(W) { if (calm) return; let k = W.count * 7919 + 13; const r = () => (k = (k * 16807) % 2147483647) / 2147483647, n = W.n === 3 ? 11 : 8; for (let i = 0; i < n; i++) { const a = r() * TAU, v = 1.1 + 1.7 * r(); fly.push({ p: [2.86, 4.80 + .05 * (r() - .5), .838], v: [Math.cos(a) * v, Math.sin(a) * v, .5 + 1.7 * r()], t: 0, end: .16 + .20 * r(), wide: 2 + 1.5 * r() }); } }
function sparks(vp) {
  if (!fly.length) return; const P = prog.spark; gl.useProgram(P.p); gl.bindVertexArray(geo.empty); gl.uniformMatrix4fv(P.u.vp, false, vp); gl.uniform1i(P.u.dt, 1); gl.uniform2f(P.u.px, 2 / W, 2 / H);
  for (const s of fly) { const t = Math.ceil(s.t * 24) / 24, at = (t) => [s.p[0] + s.v[0] * t, s.p[1] + s.v[1] * t, s.p[2] + s.v[2] * t - 4.2 * t * t], a = at(t), b = at(Math.max(0, t - .028)), k = 1 - .6 * s.t / s.end, u = Math.max(1, H / 700) * s.wide * k; gl.uniform3fv(P.u.a, a); gl.uniform3fv(P.u.b, b);
    for (const [w, c] of [[u + Math.max(1, H / 900), [.05, .03, .03]], [u, s.t < s.end * .55 ? [1, .86, .42] : [.98, .50, .14]]]) { gl.uniform1f(P.u.wide, w); gl.uniform3fv(P.u.color, c); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); } }
}
function burn(dt) { for (const s of fly) s.t += dt; for (let i = fly.length - 1; i >= 0; i--) if (fly[i].t > fly[i].end) fly.splice(i, 1); }
