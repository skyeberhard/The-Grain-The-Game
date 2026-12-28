/* ---- how a body moves -------------------------------------------------------------------------------------------------
   One layer for every action. It watches where a person is and which way they face, and works out the rest every frame:
   feet that step and stay where they were put, hips that carry the weight from one leg to the other, a back and shoulders that
   answer the hips, arms and head that trail and settle, and a coat that hangs from the hips and is knocked about by the legs.
   The clips only say what the hands and back are doing; nothing here is recorded, so whatever moves the person, it all follows.
   Lengths are in the body's own units (m.ppm to a meter), y runs down, z ahead, x to their left. Feel is in FEEL_ below. */
const FEEL_ = { top: .91, start: 1.15, stop: 1.4, spin: 1.7, wide: 38, yaw: 6.5, list: 3.4, sway: 15, bob: 8, sink: 9, chest: 7, arm: 15, load: 5, lean: .6, coat: [21, 1.8, 1.35], shear: [.95, .8] };
const R3 = {
  x: (a) => { const c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, c, -s, 0, s, c]; }, y: (a) => { const c = Math.cos(a), s = Math.sin(a); return [c, 0, s, 0, 1, 0, -s, 0, c]; }, z: (a) => { const c = Math.cos(a), s = Math.sin(a); return [c, -s, 0, s, c, 0, 0, 0, 1]; },
  mul: (a, b) => { const o = new Array(9); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j]; return o; },
  on: (m, v) => [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]],
  about: (k, a) => { const c = Math.cos(a), s = Math.sin(a), t = 1 - c, [x, y, z] = k; return [t * x * x + c, t * x * y - s * z, t * x * z + s * y, t * x * y + s * z, t * y * y + c, t * y * z - s * x, t * x * z - s * y, t * y * z + s * x, t * z * z + c]; },
};
const V3 = { sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add: (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k], dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], len: (a) => Math.hypot(a[0], a[1], a[2]), unit: (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }, mix: (a, b, t) => a.map((q, i) => q + (b[i] - q) * t) };
const between3 = (a, b, k = 1) => { const x = V3.cross(a, b), s = V3.len(x); return s < 1e-9 ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : R3.about([x[0] / s, x[1] / s, x[2] / s], Math.atan2(s, V3.dot(a, b)) * k); };
const frame3 = (d, pole) => { const c = V3.unit(V3.add(pole, d, -V3.dot(pole, d))), b = V3.cross(c, d); return [d[0], b[0], c[0], d[1], b[1], c[1], d[2], b[2], c[2]]; }, flip3 = (m) => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
const soft01 = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); }, RAD = Math.PI / 180, TAU = Math.PI * 2;
/* a weight on a spring: f swings a second, z how soon it settles (1 = no overshoot) */
const spring = (s, to, f, z, dt) => { const w = TAU * f, n = Math.max(1, Math.ceil(dt * 120)), h = dt / n; for (let i = 0; i < n; i++) { s[1] += ((to - s[0]) * w * w - 2 * z * w * s[1]) * h; s[0] += s[1] * h; } return s[0]; };
/* the foot through one step: toe up as the heel lands, flat, heel rising, off the toe, through. Degrees, by share of the step */
const ROLL = [[0, -15], [.09, 0], [.36, 0], [.50, 13], [.62, 40], [.74, 33], [.90, -8], [1, -15]], rolled = (t) => { let i = 0; while (i < ROLL.length - 2 && t > ROLL[i + 1][0]) i++; const [a, u] = ROLL[i], [b, v] = ROLL[i + 1]; return (u + (v - u) * soft01((t - a) / (b - a))) * RAD; };
const DOWN = .62;                     // the share of a step a foot spends on the ground

const spot_ = (L, J, b, p) => L.spot(J, b, p)[1];
function limbs(G) {
  const m = G.m, j = m.joints, n = {}; j.names.forEach((k, i) => { n[k] = i; }); const arm = (s) => ['arm', 'elbow', 'fore', 'hand', 'fingers', 'mids', 'tips', 'thumb', 'thumbtip', 'blade'].map((k) => n[s + k]), rest = G.clip.rest.b, M = (b) => rest.subarray(b * 12, b * 12 + 12);
  const L = { n, at: j.at, arms: [...arm('L'), ...arm('R')], hand: { L: arm('L').slice(3, 9), R: arm('R').slice(3, 9) }, prop: j.prop, rest };
  L.up = [n.chest, n.neck, n.head, ...L.arms]; L.back = [n.spine, ...L.up]; L.all = [n.pelvis, ...L.back];
  L.spot = (J, b, p) => { const o = b * 12; return [J[o] * p[0] + J[o + 1] * p[1] + J[o + 2] * p[2] + J[o + 3], J[o + 4] * p[0] + J[o + 5] * p[1] + J[o + 6] * p[2] + J[o + 7], J[o + 8] * p[0] + J[o + 9] * p[1] + J[o + 10] * p[2] + J[o + 11]]; };
  L.turn = (J, list, R, p) => { for (const b of list) { const o = b * 12; for (let c = 0; c < 4; c++) { const e = c === 3 ? 1 : 0, x = J[o + c] - e * p[0], y = J[o + 4 + c] - e * p[1], z = J[o + 8 + c] - e * p[2]; J[o + c] = R[0] * x + R[1] * y + R[2] * z + e * p[0]; J[o + 4 + c] = R[3] * x + R[4] * y + R[5] * z + e * p[1]; J[o + 8 + c] = R[6] * x + R[7] * y + R[8] * z + e * p[2]; } } };
  L.set = (J, b, R, from, to) => { const o = b * 12, t = V3.sub(to, R3.on(R, from)); for (let r = 0; r < 3; r++) { J[o + r * 4] = R[r * 3]; J[o + r * 4 + 1] = R[r * 3 + 1]; J[o + r * 4 + 2] = R[r * 3 + 2]; J[o + r * 4 + 3] = t[r]; } };
  L.legs = ['L', 'R'].map((s) => { const hip = j.at[s + 'thigh'], knee = j.at[s + 'shin'], ankle = j.at[s + 'foot'], f = M(n[s + 'foot']), F0 = [f[0], f[1], f[2], f[4], f[5], f[6], f[8], f[9], f[10]], home = L.spot(rest, n[s + 'foot'], ankle); return { s, hip, knee, ankle, F0, home, up: flip3(frame3(V3.unit(V3.sub(knee, hip)), [0, 0, 1])), ground: 0, low: flip3(frame3(V3.unit(V3.sub(ankle, knee)), [0, 0, 1])), a: V3.len(V3.sub(knee, hip)), b: V3.len(V3.sub(ankle, knee)), ball: [home[0], m.floor, home[2] + 59], heel: [home[0], m.floor, home[2] - 32] }; });
  for (const l of L.legs) { const x = l.ankle[0]; l.ground = m.floor - 1.5 - Math.max(...[25, -68].map((z) => spot_(L, rest, n[l.s + 'foot'], [x, m.floor, z]))); }
  coatOf(G, L); return L;
}

/* walks a person along a list of points, for anyone with nothing better to do. Speed comes up and dies away; a sharp corner is turned on the spot */
function stroll(p, dt) {
  const G = p.g, w = G.route; if (!w || !w.length) { G.pace = Math.max(0, (G.pace || 0) - FEEL_.stop * dt); G.veer = (G.veer || 0) * Math.exp(-dt * 9); return; }
  let left = 0, a = p.at; for (const q of w) { left += Math.hypot(q[0] - a[0], q[1] - a[1]); a = q; } const dx = w[0][0] - p.at[0], dy = w[0][1] - p.at[1], d = Math.hypot(dx, dy), h = Math.atan2(p.face[1], p.face[0]), off = near(h, Math.atan2(dy, dx)), reach_ = w.length > 1 ? .45 : .012;
  if (d < reach_) { w.shift(); return; }
  const want = Math.min(FEEL_.top * Math.max(0, Math.cos(clamp(off, -1.5, 1.5))) ** 2 * (Math.abs(off) > 1.1 ? 0 : 1), Math.sqrt(2 * FEEL_.stop * .55 * left)); G.pace = (G.pace || 0) + clamp(want - (G.pace || 0), -FEEL_.stop * dt, FEEL_.start * dt); G.veer = (G.veer || 0) + (clamp(off * 3.2, -FEEL_.spin, FEEL_.spin) - (G.veer || 0)) * (1 - Math.exp(-dt * 8));
  const g = h + (d > .05 ? G.veer * dt : 0); p.face = [Math.cos(g), Math.sin(g)]; const go = Math.min(G.pace * dt, d), k = Math.abs(off) < .5 ? 1 : 0, ux = k * dx / d + (1 - k) * Math.cos(g), uy = k * dy / d + (1 - k) * Math.sin(g); p.at[0] += ux * go; p.at[1] += uy * go;
}

function motion(p, dt) {
  const G = p.g, m = G.m, J = G.J, ppm = m.ppm, L = G.limbs || (G.limbs = limbs(G)), { n, at, spot, turn, legs } = L, F = FEEL_; stroll(p, dt);
  const h = Math.atan2(p.face[1], p.face[0]), X = p.at[0] * ppm, Z = p.at[1] * ppm, ch = Math.cos(h), sh = Math.sin(h), toWorld = (x, z) => [X - sh * x + ch * z, Z + ch * x + sh * z], toBody = (x, z) => [-(x - X) * sh + (z - Z) * ch, (x - X) * ch + (z - Z) * sh];
  let S = G.life; const fresh = !S || Math.hypot(X - S.X, Z - S.Z) > 260 || dt > .3;
  if (fresh) { S = G.life = { X, Z, h, vx: 0, vz: 0, w: 0, ax: 0, az: 0, phase: 0, on: false, go: 0, carry: 0, quiet: 9, feet: legs.map((l) => { const q = toWorld(l.home[0], l.home[2]); return { x: q[0], z: q[1], h, up: 0, air: false }; }), lean: [0, 0], roll: [0, 0], nod: [0, 0], lead: [0, 0], armL: [0, 0], armR: [0, 0], out: [0, 0], elbow: [0, 0], hips: [0, 0], shift: [0, 0], drop: [0, 0], idle: 0, idleAt: 2.5, seed: PEOPLE.indexOf(p) * 7.3 + 1 }; dt = 0; }
  if (dt > 0) { const e = 1 - Math.exp(-dt * 16), vx = (X - S.X) / dt, vz = (Z - S.Z) / dt, w = near(S.h, h) / dt, ox = S.vx, oz = S.vz; S.vx += (vx - S.vx) * e; S.vz += (vz - S.vz) * e; S.w += (w - S.w) * e; const e2 = 1 - Math.exp(-dt * 12); S.ax += ((S.vx - ox) / dt - S.ax) * e2; S.az += ((S.vz - oz) / dt - S.az) * e2; }
  S.anew = fresh; S.X = X; S.Z = Z; S.h = h; const speed = Math.hypot(S.vx, S.vz), pushZ = S.ax * ch + S.az * sh, pushX = -S.ax * sh + S.az * ch + S.w * speed * .6, full = F.top * ppm;

  /* what the hands and back are doing: the clips, eased into each other as before */
  let first = true; const nb = m.bones * 12; for (const q of G.mix) { const k = G.clip[q.k], f = (q.t % 1) * k.n, i = Math.floor(f) % k.n, j = (i + 1) % k.n, t = f - Math.floor(f), w = first ? 1 : q.w * q.w * (3 - 2 * q.w), a = k.b; for (let x = 0; x < nb; x++) { const v = a[i * nb + x] * (1 - t) + a[j * nb + x] * t; J[x] = first ? v : J[x] + (v - J[x]) * w; } first = false; }

  /* ---- the feet. One clock for both legs; a foot is either on the spot where it landed or on its way to where the body will need it */
  const home = (i, x, z, a, g) => { const l = legs[i], side = Math.sign(l.home[0]), lx = side * (Math.abs(l.home[0]) * (1 - g) + F.wide * g), lz = l.home[2] * (1 - g) - 26 * g; return [x - Math.sin(a) * lx + Math.cos(a) * lz, z + Math.cos(a) * lx + Math.sin(a) * lz]; }, moving = speed > 24 || Math.abs(S.w) > .3;
  const miss = S.feet.map((f, i) => { const q = home(i, X, Z, h, 0); return Math.hypot(q[0] - f.x, q[1] - f.z) + Math.abs(near(f.h, h)) * 70; }), T = moving && speed > 24 ? clamp((250 + 333 * clamp(speed / full, 0, 1.2)) / speed, .9, 1.45) : 1.2;
  if (!S.on && dt > 0 && (moving || Math.max(...miss) > 24)) { S.on = true; let k; if (speed > 24) { const b = S.feet.map((f) => (f.x - X) * S.vx + (f.z - Z) * S.vz); k = b[0] < b[1] ? 0 : 1; } else if (Math.abs(S.w) > .3) k = S.w > 0 ? 0 : 1; else k = miss[0] > miss[1] ? 0 : 1; S.phase = DOWN - .04 + (k ? .5 : 0); }
  S.go += (clamp(speed / full, 0, 1.15) - S.go) * (1 - Math.exp(-dt * 7)); const go = S.go;
  if (S.on) { S.phase = (S.phase + dt / T) % 1; let air = 0; S.feet.forEach((f, i) => { const t = (S.phase + i * .5) % 1; f.t = t;
    if (t >= DOWN) { if (!f.air) { f.air = true; f.from = [f.x, f.z, f.h]; } air++; const u = (t - DOWN) / (1 - DOWN), left = (1 - u) * (1 - DOWN) * T, a = h + clamp(S.w * (left + .1), -.7, .7), hold = T * DOWN / 2, q = home(i, X + S.vx * (left + hold), Z + S.vz * (left + hold), a, clamp(go * 1.3, 0, 1)), e = soft01(u) * .85 + u * .15; f.x = f.from[0] + (q[0] - f.from[0]) * e; f.z = f.from[1] + (q[1] - f.from[1]) * e; f.h = f.from[2] + near(f.from[2], a) * e; f.up = Math.sin(Math.PI * u) ** 1.2 * (11 + 13 * go); }
    else { f.air = false; f.up = 0; } }); if (!air && !moving && Math.max(...miss) <= 24) S.on = false; }
  else S.feet.forEach((f) => { f.up = 0; });
  S.quiet = S.on ? 0 : S.quiet + dt; const ph = S.phase * TAU, beat = S.on ? 1 : 0; S.beat = (S.beat || 0) + (beat - (S.beat || 0)) * (1 - Math.exp(-dt * 8)); const amp = Math.max(go, .22 * S.beat) * (S.on ? 1 : S.beat);

  /* whatever is in the right hand comes up off the ground before the first step, and goes down after the last */
  if (G.clip.carry) { S.carry = clamp(S.carry + (S.on || S.quiet < .2 ? dt / .38 : -dt / .6), 0, 1); const c = soft01(S.carry), a = G.clip.carry.b; if (c > 0) for (let x = 0; x < nb; x++) J[x] += (a[x] - J[x]) * c; }
  const c = G.clip.carry ? soft01(S.carry) : 1, fist = n.Rhand * 12, held = J.slice(fist, fist + 12), prop = L.prop !== undefined ? J.slice(L.prop * 12, L.prop * 12 + 12) : null;

  /* ---- the hips: over the standing foot, dropping on the side that swings, turning with the leg that reaches. Standing, the weight goes from one leg to the other now and then */
  S.idle += dt; if (S.idle > S.idleAt) { S.idle = 0; S.seed = (S.seed * 16807 + 11) % 2147483647; S.idleAt = 4 + (S.seed % 1000) / 180; S.stand = ((S.seed >> 4) % 200) / 100 - 1; } const still = 1 - clamp(amp * 2, 0, 1), rests = spring(S.shift, (S.stand || 0) * 13 * still, .32, 1, dt);
  const mid = S.feet.map((f) => toBody(f.x, f.z)), over = (mid[0][0] + mid[1][0]) / 2 * still, yaw = F.yaw * RAD * Math.cos(ph) * -amp + clamp((near(h, S.feet[0].h) + near(h, S.feet[1].h)) / 2, -.6, .6) * .45, list = (F.list * RAD * -Math.cos(ph - TAU * .2)) * amp - rests * .0022, side = F.sway * Math.cos(ph - TAU * .33) * amp + rests + over * .6, rise = F.bob * Math.cos(2 * (ph - TAU * .33)) * amp - F.sink * amp;
  const lean = spring(S.lean, -clamp(pushZ / 5146 * F.lean, -.22, .22) - .028 * go, .95, .5, dt), roll = spring(S.roll, clamp(pushX / 5146 * F.lean, -.15, .15), 1., .55, dt);
  const seat = spot(J, n.pelvis, [0, 540, -14]); turn(J, L.all, R3.mul(R3.y(-yaw), R3.mul(R3.z(list), R3.x(lean * .35))), seat); const slide = [side, -rise, 0];
  const lift = (d) => { for (const b of L.all) { J[b * 12 + 3] += d[0]; J[b * 12 + 7] += d[1]; J[b * 12 + 11] += d[2]; } }; lift(slide);

  /* the feet as they are this instant, and how far the hips must sink so both can reach */
  const soles = S.feet.map((f, i) => { const l = legs[i], q = S.on || S.beat > .02 ? rolled(f.t || 0) * clamp(go * 1.15, 0, 1) * (f.t === undefined ? 0 : 1) + (f.air ? .10 * (1 - go) * Math.sin(Math.PI * (f.t - DOWN) / (1 - DOWN)) : 0) : 0, k = q > 0 ? l.ball : l.heel, Q = R3.mul(R3.y(near(h, f.h)), R3.x(-q)), R = R3.mul(Q, l.F0), b = toBody(f.x, f.z), g = V3.sub(l.home, k), y = R3.y(near(h, f.h)), base = R3.on(y, V3.sub(k, [l.home[0], 0, l.home[2]])), a = R3.on(Q, g), ank = [b[0] + base[0] + a[0], base[1] + a[1] - f.up + l.ground, b[1] + base[2] + a[2]]; return { R, ank, l, i }; });
  let sink = 0; for (const s of soles) { const H = spot(J, n[s.l.s + 'thigh'] === undefined ? 0 : n.pelvis, s.l.hip), far = (s.l.a + s.l.b) * .995, flat = Math.hypot(s.ank[0] - H[0], s.ank[2] - H[2]), v = Math.sqrt(Math.max(far * far - flat * flat, 1)); sink = Math.max(sink, s.ank[1] - v - H[1]); } const deep = Math.max(sink, dt > 0 ? spring(S.drop, sink, 3.2, 1, dt) : (S.drop = [sink, 0])[0]); lift([0, deep, 0]);
  L.now = soles.map((s) => { const l = s.l, H = spot(J, n.pelvis, l.hip), d = V3.sub(s.ank, H), D = Math.min(V3.len(d), (l.a + l.b) * .9995), u = V3.unit(d), along = (l.a * l.a - l.b * l.b + D * D) / (2 * D), out = Math.sqrt(Math.max(l.a * l.a - along * along, 0)), a = near(h, S.feet[s.i].h) * .6 - yaw * .4 + Math.sign(l.hip[0]) * .05, pole = [Math.sin(a), 0, Math.cos(a)], w = V3.unit(V3.add(pole, u, -V3.dot(pole, u))), K = V3.add(V3.add(H, u, along), w, out), A = V3.add(H, u, D);
    const R1 = R3.mul(frame3(V3.unit(V3.sub(K, H)), pole), l.up), R2 = R3.mul(frame3(V3.unit(V3.sub(A, K)), pole), l.low), t1 = R3.on(R1, [0, 1, 0]), t2 = R3.on(R2, [0, 1, 0]), half = R3.mul(between3(V3.unit(t1), V3.unit(t2), .5), R1); L.set(J, n[l.s + 'thigh'], R1, l.hip, H); L.set(J, n[l.s + 'shin'], R2, l.knee, K); L.set(J, n[l.s + 'kneecap'], half, l.knee, K); L.set(J, n[l.s + 'foot'], s.R, l.ankle, A); return [H, K, A]; });

  /* ---- back, shoulders and head: the shoulders turn against the hips a moment later, and the head stays level and looks where he is going */
  const wind = F.chest * RAD * Math.cos(ph - TAU * .06) * amp, half = [n.spine, n.chest]; [[L.back, 'spine', .45], [L.up, 'chest', .55]].forEach(([b, k, w], i) => turn(J, b, R3.mul(R3.y((yaw + wind) * w), R3.mul(R3.z((-list * 1.15 + roll) * w), R3.x(lean * .65 * w))), spot(J, i ? n.spine : n.pelvis, at[k])));
  const lead = spring(S.lead, clamp(S.w * .42 + (G.route && G.route[0] ? near(h, Math.atan2(G.route[0][1] - p.at[1], G.route[0][0] - p.at[0])) * .35 : 0), -.55, .55), 1.5, .85, dt), nod = spring(S.nod, -lean * .8 + rise * .0016, 1.7, .6, dt);
  [[[n.neck, n.head], n.chest, 'neck', .45], [[n.head], n.neck, 'head', .55]].forEach(([b, par, k, w]) => turn(J, b, R3.mul(R3.y(-wind * w * .9), R3.mul(R3.z((list * .15 - roll) * .8 * w), R3.x(nod * w))), spot(J, par, at[k]))); if (typeof sculpt !== 'undefined' && sculpt.p === p) sculpt.lead = lead;

  /* ---- the arms swing from the shoulder like weights on a string, driven by the shoulders and by every start and stop; the forearm comes after, the hand last */
  const arm = (s, big, st, el, k) => { const A = n[s + 'arm'], S0 = spot(J, A, at[s + 'arm']), a = spring(st, big * Math.cos(ph - TAU * (s === 'L' ? .56 : .06)) * amp - clamp(pushZ / 5146 * .8, -.3, .3), 1.15, .42, dt), list_ = [n[s + 'arm'], n[s + 'elbow'], n[s + 'fore'], ...L.hand[s]]; turn(J, list_, R3.mul(R3.z(-roll * .6 + (s === 'L' ? -1 : 1) * .012 * amp), R3.x(a)), S0); if (el) { const b = spring(el, (.09 + .10 * Math.max(0, Math.cos(ph - TAU * .62))) * amp + a * .18, 1.5, .5, dt), E = spot(J, A, at[s + 'fore']); turn(J, [n[s + 'elbow']], R3.x(b / 2), E); turn(J, [n[s + 'fore'], ...L.hand[s]], R3.x(b), E); turn(J, L.hand[s], R3.x(clamp(-el[1] * .035, -.3, .3)), spot(J, n[s + 'fore'], at[s + 'hand'])); } return a; };
  arm('L', F.arm * RAD, S.armL, S.elbow);
  if (prop) {          // the hand with the load: it swings less, and the load hangs. Set down, it stays where it stands and the arm gives instead
    const was = J.slice(fist, fist + 12), a = arm('R', F.load * RAD, S.armR); const W = spot(J, n.Rfore, at.Rhand); turn(J, L.hand.R, R3.x(-a * .7), W); const goal = Array.from(J.slice(fist, fist + 12), (v, i) => held[i] + (v - held[i]) * c), old = L.hand.R.map((b) => J.slice(b * 12, b * 12 + 12)), now = J.slice(fist, fist + 12);
    const S0 = spot(J, n.Rarm, at.Rarm), E = spot(J, n.Rfore, at.Rfore), Wr = spot(J, n.Rfore, at.Rhand), w = [0, 1, 2].map((r) => goal[r * 4] * at.Rhand[0] + goal[r * 4 + 1] * at.Rhand[1] + goal[r * 4 + 2] * at.Rhand[2] + goal[r * 4 + 3]), l1 = V3.len(V3.sub(E, S0)), l2 = V3.len(V3.sub(Wr, E)), d = V3.sub(w, S0), D = Math.min(V3.len(d), (l1 + l2) * .999), u = V3.unit(d), along = (l1 * l1 - l2 * l2 + D * D) / (2 * D), e = V3.sub(E, S0), pole = V3.unit(V3.add(e, u, -V3.dot(e, u))), E2 = V3.add(V3.add(S0, u, along), pole, Math.sqrt(Math.max(l1 * l1 - along * along, 0))), one = between3(V3.unit(e), V3.unit(V3.sub(E2, S0)));
    turn(J, [n.Rarm, n.Relbow, n.Rfore], one, S0); const f1 = V3.unit(R3.on(one, V3.sub(Wr, E))), f2 = V3.unit(V3.sub(w, E2)); turn(J, [n.Relbow], between3(f1, f2, .5), E2); turn(J, [n.Rfore], between3(f1, f2), E2);
    /* fingers, fist and load are one piece: carry them all by whatever moved the fist */
    const inv = (M) => { const R = [M[0], M[4], M[8], M[1], M[5], M[9], M[2], M[6], M[10]], t = R3.on(R, [M[3], M[7], M[11]]); return [R, t.map((q) => -q)]; }, by = (M, to, from) => { const [R, t] = inv(from), A = R3.mul([to[0], to[1], to[2], to[4], to[5], to[6], to[8], to[9], to[10]], R), g = R3.on([to[0], to[1], to[2], to[4], to[5], to[6], to[8], to[9], to[10]], t), o = new Array(12); for (let r = 0; r < 3; r++) for (let q = 0; q < 4; q++) o[r * 4 + q] = A[r * 3] * M[q] + A[r * 3 + 1] * M[4 + q] + A[r * 3 + 2] * M[8 + q] + (q === 3 ? g[r] + to[r * 4 + 3] : 0); return o; };
    L.hand.R.forEach((b, i) => J.set(by(old[i], goal, now), b * 12)); J.set(by(prop, goal, held), L.prop * 12);
  } else arm('R', F.arm * RAD, S.armR);
  /* loose cloth: the ends of the sleeves and the standing collar come a moment after what they hang on */
  const more = m.joints.more; if (more) { const trail = (k, b, piv, want, f, z, most) => { const s = S[k] || (S[k] = [want, 0]), a = clamp(spring(s, want, f, z, dt) - want, -most, most); J.copyWithin(more[k] * 12, b * 12, b * 12 + 12); turn(J, [more[k]], R3.x(a), piv); };
    for (const s of ['L', 'R']) { const E = spot(J, n[s + 'fore'], at[s + 'fore']), W = spot(J, n[s + 'fore'], at[s + 'hand']); trail(s + 'cuff', n[s + 'fore'], E, Math.atan2(W[2] - E[2], W[1] - E[1]), 2.1, .32, .10); }
    trail('ruff', n.chest, spot(J, n.chest, [-4.5, 235, -20]), lean + (rise - deep) * .006, 2.4, .3, .07); }
  coatHang(G, L, dt, X, Z, ch, sh); G.awake = true; G.fresh = true;
}

/* ---- the coat's skirt: a coarse net hung from the waist, out in the world, so any step, turn or stop swings it. The legs push it, it can't stretch, and it wants to hang the way it was drawn.
   How heavy it swings was matched to a cloth simulation in Blender (heavy wool; 1.5 s a swing). The drawn folds ride on the net */
function coatOf(G, L) {
  const m = G.m, [r, c] = m.grid, A = G.clip.rest.a, dr = 2, dc = 3, R = (r - 1) / dr + 1, C = (c - 1) / dc + 1, F0 = new Float32Array(r * c * 3); for (let i = 0; i < F0.length; i++) F0[i] = A[i] / 8; const share = new Float32Array(r * c); for (let i = 0; i < r * c; i++) share[i] = clamp(1 - soft01((F0[i * 3 + 1] - 432) / 62), 0, 1);
  const N = R * C, pick = new Int32Array(N); for (let y = 0; y < R; y++) for (let x = 0; x < C; x++) pick[y * C + x] = y * dr * c + x * dc; const links = [], link = (a, b, k, s) => { const p = pick[a] * 3, q = pick[b] * 3; links.push([a, b, Math.hypot(F0[p] - F0[q], F0[p + 1] - F0[q + 1], F0[p + 2] - F0[q + 2]), k, s]); };
  for (let y = 0; y < R; y++) for (let x = 0; x < C; x++) { const i = y * C + x; if (y < R - 1) link(i, i + C, .9, .5); if (x < C - 1) link(i, i + 1, .8, .25); if (y < R - 1 && x < C - 1) { link(i, i + C + 1, ...FEEL_.shear); link(i + 1, i + C, ...FEEL_.shear); } if (y < R - 2) link(i, i + 2 * C, .12, .22); if (x < C - 2) link(i, i + 2, .06, .10); }
  /* each fine point reads its push off the net with a smooth curve through four neighbors each way */
  const cm = (t) => [(-t + 2 * t * t - t * t * t) / 2, (2 - 5 * t * t + 3 * t * t * t) / 2, (t + 4 * t * t - 3 * t * t * t) / 2, (-t * t + t * t * t) / 2], side = (n_, d, M) => Array.from({ length: n_ }, (_, i) => { const f = i / d, k = Math.min(Math.floor(f), M - 2), w = cm(f - k); return [0, 1, 2, 3].map((q) => [clamp(k + q - 1, 0, M - 1), w[q]]); });
  L.coat = { r, c, R, C, N, F0, share, pick, links, rows: side(r, dr, R), cols: side(c, dc, C), T: new Float32Array(r * c * 3), P: new Float64Array(N * 3), V: new Float64Array(N * 3), W: new Float64Array(N * 3), W0: null, O: new Float32Array(N * 3), half: new Float32Array(R * c * 3), out: Array.from({ length: N }, (_, i) => { const x = F0[pick[i] * 3], z = F0[pick[i] * 3 + 2] + 14, l = Math.hypot(x, z) || 1; return [x / l, z / l]; }) };
}
function coatHang(G, L, dt, X, Z, ch, sh) {
  const K = L.coat, J = G.J, C8 = G.cloth, { r, c, R, C, N, F0, T, P, V, W, O } = K, rest = L.rest, D = [L.n.pelvis, L.n.spine].map((b) => { const o = b * 12, a = rest.subarray(o, o + 12), b_ = J.subarray(o, o + 12), M = new Array(12); for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) M[i * 4 + j] = b_[i * 4] * a[j * 4] + b_[i * 4 + 1] * a[j * 4 + 1] + b_[i * 4 + 2] * a[j * 4 + 2]; M[i * 4 + 3] = b_[i * 4 + 3] - (M[i * 4] * a[3] + M[i * 4 + 1] * a[7] + M[i * 4 + 2] * a[11]); } return M; });
  for (let i = 0; i < r * c; i++) { const x = F0[i * 3], y = F0[i * 3 + 1], z = F0[i * 3 + 2], s = K.share[i]; for (let e = 0; e < 3; e++) { const a = D[0], b = D[1], o = e * 4; T[i * 3 + e] = (a[o] * x + a[o + 1] * y + a[o + 2] * z + a[o + 3]) * (1 - s) + (b[o] * x + b[o + 1] * y + b[o + 2] * z + b[o + 3]) * s; } }
  for (let i = 0; i < N; i++) { const q = K.pick[i] * 3, x = T[q], z = T[q + 2]; W[i * 3] = X - sh * x + ch * z; W[i * 3 + 1] = T[q + 1]; W[i * 3 + 2] = Z + ch * x + sh * z; }
  const legs = L.now.map((l) => l.map((q) => [X - sh * q[0] + ch * q[2], q[1], Z + ch * q[0] + sh * q[2]]));
  if (!K.W0 || G.life.anew) { P.set(W); V.fill(0); K.W0 = Float64Array.from(W); K.legs = legs; }
  if (dt > 0) {
    const steps = clamp(Math.round(dt * 120), 1, 6), g = dt / steps, [k, inner, air] = FEEL_.coat, vt = new Float64Array(N * 3); for (let i = 0; i < N * 3; i++) vt[i] = (W[i] - K.W0[i]) / dt; const old = new Float64Array(N * 3);
    for (let s = 1; s <= steps; s++) { const f = s / steps, leg = legs.map((l, i) => l.map((q, j) => V3.mix(K.legs[i][j], q, f))); old.set(P);
      for (let i = 0; i < N; i++) { const y = Math.floor(i / C); for (let e = 0; e < 3; e++) { const o = i * 3 + e, t = K.W0[o] + (W[o] - K.W0[o]) * f; if (y === 0) { P[o] = t; continue; } const kk = y === 1 ? 700 : e === 1 ? 60 : k + (y === 2 ? 90 : y === 3 ? 25 : 0), cc = y === 1 ? 40 : inner + (y === 2 ? 5 : 0); V[o] += ((t - P[o]) * kk - (V[o] - vt[o]) * cc - V[o] * (e === 1 ? 0 : air)) * g; P[o] += V[o] * g; } }
      for (let it = 0; it < 4; it++) { for (const [a, b, len, pull, press] of K.links) { const A = a * 3, B = b * 3, dx = P[B] - P[A], dy = P[B + 1] - P[A + 1], dz = P[B + 2] - P[A + 2], l = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1, wa = a < C ? 0 : 1, wb = b < C ? 0 : 1; if (!(wa + wb)) continue; const q = (l - len) / l * (l > len ? pull : press) / (wa + wb); P[A] += dx * q * wa; P[A + 1] += dy * q * wa; P[A + 2] += dz * q * wa; P[B] -= dx * q * wb; P[B + 1] -= dy * q * wb; P[B + 2] -= dz * q * wb; }
        for (let i = C; i < N; i++) { const o = i * 3, wx = -sh * K.out[i][0] + ch * K.out[i][1], wz = ch * K.out[i][0] + sh * K.out[i][1];
          for (const l of leg) for (let j = 0; j < 2; j++) { const a = l[j], b = l[j + 1], ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], t = clamp(((P[o] - a[0]) * ux + (P[o + 1] - a[1]) * uy + (P[o + 2] - a[2]) * uz) / (ux * ux + uy * uy + uz * uz), 0, 1), rad = (j ? 50 - 6 * t : 56 - 4 * t); let x = P[o] - a[0] - ux * t, y = P[o + 1] - a[1] - uy * t, z = P[o + 2] - a[2] - uz * t; const d2 = x * x + y * y + z * z; if (d2 >= rad * rad) continue; const lean = Math.sqrt(d2) || 1, h_ = x * wx + z * wz; if (h_ < 0) { x -= wx * h_ * 2; z -= wz * h_ * 2; } const q = Math.hypot(x, z) || 1, push = Math.sqrt(Math.max(rad * rad - y * y, 0)); P[o] = a[0] + ux * t + x / q * push; P[o + 2] = a[2] + uz * t + z / q * push; }
          const y = Math.floor(i / C); if (y < 6) { const t0 = K.W0[o] + (W[o] - K.W0[o]) * f, t2 = K.W0[o + 2] + (W[o + 2] - K.W0[o + 2]) * f, inn = (P[o] - t0) * wx + (P[o + 2] - t2) * wz, most = -(1 + y * 3); if (inn < most) { P[o] += wx * (most - inn); P[o + 2] += wz * (most - inn); } } } }
      for (let i = 0; i < N * 3; i++) V[i] = clamp((P[i] - old[i]) / g, -4000, 4000); }
    K.W0.set(W); K.legs = legs; }
  for (let i = 0; i < N; i++) { const o = i * 3, x = P[o] - W[o], z = P[o + 2] - W[o + 2]; O[o] = -x * sh + z * ch; O[o + 1] = P[o + 1] - W[o + 1]; O[o + 2] = x * ch + z * sh; }
  const H = K.half; for (let y = 0; y < R; y++) for (let x = 0; x < c; x++) for (let e = 0; e < 3; e++) { let s = 0; for (const [q, w] of K.cols[x]) s += O[(y * C + q) * 3 + e] * w; H[(y * c + x) * 3 + e] = s; }
  for (let y = 0; y < r; y++) for (let x = 0; x < c; x++) for (let e = 0; e < 3; e++) { let s = 0; for (const [q, w] of K.rows[y]) s += H[(q * c + x) * 3 + e] * w; C8[(y * c + x) * 8 + e] = T[(y * c + x) * 3 + e] + (y ? s : 0); }
  const wrap = G.m.wrap; for (let y = 0; y < r; y++) for (let x = 0; x < c; x++) { const l = (y * c + Math.max(x - 1, 0)) * 8, g = (y * c + Math.min(x + 1, c - 1)) * 8, u = (Math.max(y - 1, 0) * c + x) * 8, d = (Math.min(y + 1, r - 1) * c + x) * 8, ax = C8[g] - C8[l], ay = C8[g + 1] - C8[l + 1], az = C8[g + 2] - C8[l + 2], bx = C8[d] - C8[u], by = C8[d + 1] - C8[u + 1], bz = C8[d + 2] - C8[u + 2], o = (y * c + x) * 8; let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx, s = 1 / (Math.hypot(nx, ny, nz) || 1); if (G.sign === undefined && x === c >> 1) G.sign = (nz < 0) === !wrap ? -1 : 1; s *= G.sign || 1; C8[o + 3] = 201; C8[o + 4] = nx * s; C8[o + 5] = ny * s; C8[o + 6] = nz * s; }
}
window.motion = { FEEL_, motion, V3, R3 };

