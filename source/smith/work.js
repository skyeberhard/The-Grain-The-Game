/* ---- Herrin at the anvil, on top of the shared layer in ../sculpt/motion.js ------------------------------------------------
   "slow and even, and he found he could breathe to it, four and four" [ch01]: four blows, then as long again looking at the iron.
   The old loop only says where his hands go. When they go there, what his weight, back, knees and head do about it, and his face, are worked out here.
   Lengths in the body's units, y down, z ahead, x to his left. Every number is a guess to the eye */
const WORK_ = { blow: 1.12, top: .46, fall: .62, hit: .78, look: 2.7, stance: [[104, 26], [-104, -128]], side: 20, ahead: 30, knee: 15, twist: .20, bow: .085, pace: .88 };
const lively_ = (G) => G.m.joints && window.lively !== false;
/* which picture of the old loop's 22 his arms are at, u through a blow. 0 is steel on iron; it springs back, slows to the top, and comes down faster and faster */
const swing_ = (u) => { const { top, fall, hit } = WORK_; if (u < top) return 13.2 * (1 - (1 - u / top) ** 1.35); if (u < fall) return 13.2 + 1.8 * soft01((u - top) / (fall - top)); if (u < hit) return 15 + 7 * ((u - fall) / (hit - fall)) ** 1.8; return 22 + .9 * Math.sin(Math.PI * (u - hit) / (1 - hit)) * Math.exp(-3 * (u - hit) / (1 - hit)); };
const raised_ = (f) => soft01((f % 22) / 11) * (1 - soft01((f % 22 - 16) / 6));          // 0 on the iron, 1 at the top
function work(p, dt, S, J, L) {               // before anything else: where he is in the four and four
  const G = p.g, W = S.work || (S.work = { t: 0, n: 0, u: 0, up: [0, 0], low: [0, 0], jolt: [0, 0], peer: [0, 0], hit: 9, f: 0, count: 0 }); let on = 0, first = true; for (const q of G.mix) { const w = first ? 1 : q.w * q.w * (3 - 2 * q.w), k = q.k === 'strike' ? 1 : 0; on += (k - on) * w; first = false; } W.on = on; G.stance = on > .5 ? WORK_.stance : null;
  if (on <= 0) { W.t = 4 * WORK_.blow; W.up[0] = W.low[0] = W.peer[0] = 0; W.looking = false; W.hit = 9; return W; }
  const four = 4 * WORK_.blow, all = four + WORK_.look, was = W.t; W.t = (W.t + dt) % all; W.hit += dt; W.looking = W.t >= four; let ahead;
  if (!W.looking) { const u = W.t / WORK_.blow % 1, u0 = was < four ? was / WORK_.blow % 1 : 0; W.n = Math.floor(W.t / WORK_.blow); W.f = swing_(u); if (W.t > was && u0 < WORK_.hit && u >= WORK_.hit) { W.hit = 0; W.count++; W.jolt[1] += 1.5; } const a = u + .10 / WORK_.blow; ahead = raised_(swing_(a % 1)); if (a > 1) ahead = W.n < 3 ? raised_(swing_(a - 1)) * .5 : 0; }
  else { const u = (W.t - four) / WORK_.look, up = soft01(u / .22) * (1 - soft01((u - .80) / .2)); W.f = 3.1 * up + .25 * Math.sin(u * 9) * up; ahead = 0; }          // the hammer hangs over the iron while he looks
  for (const q of G.mix) if (q.k === 'strike') q.t = (W.f % 22) / 22;
  const peer = W.looking ? soft01((W.t - four) / .5) * (1 - soft01((W.t - all + .55) / .5)) : 0; W.see = peer; spring(W.up, ahead * on, 2.3, .75, dt); spring(W.low, W.hit < .16 ? on : 0, 3.2, .6, dt); spring(W.peer, peer * on, 1.1, .9, dt); spring(W.jolt, 0, 4.2, .28, dt);
  const r = W.up[0], d = W.low[0], e = W.peer[0], K = WORK_; W.side = (-r * K.side + d * 5 + 6 * e) + 0; W.ahead = (-r * .8 + .35 + d * .5 + e * .45) * K.ahead * on; W.sink = (d * 1. + .35 - r * .3 + e * .25) * K.knee * on; W.twist = -r * K.twist + d * .05 + e * .06; W.bow = r * K.bow * .8 - d * K.bow - e * .10;          // up: weight on the back foot, right shoulder back. Down: onto the front foot, and the knees give
  W.hands = ['L', 'R'].map(() => 0); return W;
}
const keep_ = (J, W, L, G) => { const iron = G.clip.strike.b; W.hands = ['L', 'R'].map((s) => L.hand[s].map((b) => (s === 'L' ? iron : J).slice(b * 12, b * 12 + 12))); };          // the tongs keep the iron where it lies
/* his hands stay where the work is, whatever his back does: the elbows make up the difference. Turning the iron over, the tongs roll a little in his left */
function hold_(J, W, L) {
  const { n, at, spot, turn } = L, idle = 1 - W.on;
  /* not at work, his tools hang: they are heavier at the far end, so his wrists give (how far is a guess) */
  if (idle > 0) for (const s of ['L', 'R']) turn(J, L.hand[s], R3.mul(R3.y((s === 'L' ? .34 : -.30) * soft01(idle)), R3.x((s === 'L' ? -.62 : -.75) * soft01(idle))), spot(J, n[s + 'fore'], at[s + 'hand'])); if (!W.on) return;
  ['L', 'R'].forEach((s, i) => { const to = W.hands[i], H = L.hand[s], h = H[0], now = J.slice(h * 12, h * 12 + 12), w0 = spot(to[0], 0, at[s + 'hand']), wn = spot(J, h, at[s + 'hand']), roll = s === 'L' ? Math.sin(W.peer[0] * Math.PI) * .22 + W.peer[0] * .30 : W.jolt[0] * .25;
    const goal = V3.mix(wn, w0, W.on); if (s === 'L') goal[1] += W.jolt[0] * 5;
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
  bust.look = W.see > .3 ? [Math.round(Math.sin(W.t * 2.1) * 3) / 10, .75] : [-.1, .8];
}
/* walking, his eyes go to where he will turn before his head does, and his head before his feet */
function glance(p) { const S = p.g.life; if (!S || !lively_(p.g) || p.g.do === 'work' || !(S.on || Math.abs(S.eyes || 0) > .05)) return; bust.look = [Math.round(clamp((S.eyes || 0) * 1.6, -.8, .8) * 20) / 20, .12]; }

