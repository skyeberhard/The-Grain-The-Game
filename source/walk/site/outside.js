/* Two simple places to stand Herrin in out of doors: Tanner's Row, and his own yard. Flat-coloured blocks; app.js inks them, paints their stone and wood, and lights them.
   From the book: cobbles, a gutter down the middle, houses that lean on each other, trees along the bottom of the town, a woodpile, a gate onto the lane.
   Guessed: timber and plaster fronts, shingle roofs, how tall and how wide everything is. */
window.outside = (() => {
  'use strict';
  /* what a face is made of. app.js reads this back out of the face's number: number = kind * 20 + a shade from 0 to 19 */
  const KIND = { plain: 0, cobble: 1, stone: 2, plaster: 3, wood: 4, shingle: 5, mud: 6, leaf: 7, glow: 8 };
  const TINT = { plain: [.30, .30, .32], cobble: [.51, .485, .45], stone: [.56, .54, .51], plaster: [.74, .69, .60], wood: [.35, .27, .21], shingle: [.38, .37, .39], mud: [.40, .36, .29], leaf: [.27, .29, .25], glow: [1, .72, .34] };
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, between = (a, b) => a + (b - a) * rnd();
  let out;
  function quad(a, b, c, d, kind, tint = 1, n = Math.floor(rnd() * 20)) {
    const k = TINT[kind].map((x) => Math.min(255, Math.round(x * tint * 255))), id = (KIND[kind] * 20 + n) / 65535;
    for (const p of [a, b, c, a, c, d]) { out.at.push(p[0], p[1], p[2], id); out.col.push(k[0], k[1], k[2], 255); }
  }
  /* a block from lo to hi, bent by `put` into the world. One number for all its faces, so only its outline and creases are inked */
  function block(lo, hi, kind, put = (p) => p, tint = 1) {
    const n = Math.floor(rnd() * 20), P = (i) => put([i & 1 ? hi[0] : lo[0], i & 2 ? hi[1] : lo[1], i & 4 ? hi[2] : lo[2]]);
    for (const f of [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]) quad(...f.map(P), kind, tint, n);
  }
  /* a stick between two points on a house front: u along it, z up it */
  const stick = (u0, z0, u1, z1, w, x0, x1, put, tint = 1) => { const l = Math.hypot(u1 - u0, z1 - z0), a = (u1 - u0) / l, b = (z1 - z0) / l; block([x0, -w / 2, 0], [x1, w / 2, l], 'wood', ([x, s, t]) => put([x, u0 + a * t + b * s, z0 + b * t - a * s]), tint); };
  const slope = (y) => y > 5 ? (y - 5) * .10 : y < -5 ? (y + 5) * .13 : 0;

  /* a house on one side of the Row. x runs back from its front, u along the street, z up */
  function house(side, y0, wide, tall, o = {}) {
    const base = slope(y0 + wide / 2) - .3, lean = between(-.030, .045), tip = o.tip ?? between(-.035, .035), front = 3.25 + between(-.1, .15), up = 2.45, jut = o.flat ? 0 : between(.22, .38);
    const put = ([x, u, z]) => [side * (front + x - lean * z), y0 + u + tip * z, base + z], tint = between(.86, 1.08), T = tall + .3;
    block([0, 0, 0], [4.5, wide, up + .3], o.stone ? 'stone' : 'plaster', put, tint); block([-.05, -.02, 0], [4.5, wide + .02, .55], 'stone', put, .92); if (T > up + .4) block([-jut, 0, up + .3], [4.5, wide, T], 'plaster', put, tint * 1.02);
    const bars = (z0, z1, x) => { const N = Math.max(2, Math.round(wide / 1.25)); for (let i = 0; i <= N; i++) { const u = .08 + (wide - .16) * i / N; stick(u, z0, u + between(-.03, .03), z1, .17, x - .05, x + .02, put, between(.8, 1.1)); } stick(0, z0 + .06, wide, z0 + .06, .2, x - .07, x + .02, put); stick(0, z1 - .06, wide, z1 - .06, .18, x - .06, x + .02, put); const s = (wide - .16) / N; stick(.1, z0 + .1, .06 + s, z1 - .15, .13, x - .035, x + .02, put); stick(wide - .1, z0 + .1, wide - .06 - s, z1 - .15, .13, x - .035, x + .02, put); };
    if (!o.stone) bars(.55, up + .3, 0); if (T > up + 1) { bars(up + .35, T, -jut); for (let u = .2; u < wide - .1; u += .55) block([-jut - .07, u, up + .12], [.1, u + .14, up + .3], 'wood', put, .8); }
    const door = o.door ?? wide * .5; block([-.06, door - .55, .1], [.05, door + .55, 2.32], 'wood', put, .72); for (let i = 0; i < 5; i++) block([-.09, door - .44 + i * .176, .18], [.05, door - .44 + i * .176 + .165, 2.18], 'wood', put, between(1.05, 1.35)); block([-.4, door - .6, 0], [0, door + .6, .4], 'stone', put, 1.05);
    /* no glass in poor windows: a shutter each side of a dark hole */
    const hole = (u, z, w, h, x, lit) => { block([x - .07, u - w / 2 - .08, z - .09], [x + .02, u + w / 2 + .08, z + h + .09], 'wood', put, .85); block([x - .075, u - w / 2, z], [x + .02, u + w / 2, z + h], lit ? 'glow' : 'plain', put, lit ? 1 : .32); block([x - .10, u - .025, z], [x, u + .025, z + h], 'wood', put, .8); for (const s of [-1, 1]) block([x - .12, u + s * (w * .76 + .07) - w * .24, z - .03], [x - .02, u + s * (w * .76 + .07) + w * .24, z + h + .03], 'wood', put, between(1, 1.25)); if (lit === 'near') out.lamp = put([x - .3, u, z + h / 2]); };
    const beside = door > wide / 2 ? door - 1.45 : door + 1.45; hole(beside, 1.12, .62, .7, 0, o.candle); if (T > up + 1) { hole(wide * .3, up + .85, .55, .72, -jut); if (wide > 3.2) hole(wide * .72, up + .85, .55, .72, -jut); }
    /* roof, its ridge along the street, in rows of split shingles */
    const eave = -jut - .42, ridge = 2.1, high = T + (ridge - eave) * between(.85, 1.05), rows = 9; for (let i = 0; i < rows; i++) { const a = i / rows, b = (i + 1) / rows, x0 = eave + (ridge - eave) * a, x1 = eave + (ridge - eave) * b, z0 = T - .15 + (high - T) * a, z1 = T - .15 + (high - T) * b, k = between(.88, 1.1); quad(...[[x0, -.2, z0 + .05], [x0, wide + .2, z0 + .05], [x1, wide + .2, z1 + .03], [x1, -.2, z1 + .03]].map(put), 'shingle', k, i % 2 * 9 + 3); quad(...[[x0, -.2, z0 - .03], [x0, wide + .2, z0 - .03], [x0, wide + .2, z0 + .05], [x0, -.2, z0 + .05]].map(put), 'shingle', .55, i % 2 * 9 + 6); }
    quad(...[[ridge, -.2, high - .12], [ridge, wide + .2, high - .12], [4.9, wide + .2, T - .3], [4.9, -.2, T - .3]].map(put), 'shingle'); for (const u of [0, wide]) quad(...[[-jut, u, T], [4.5, u, T], [ridge, u, high - .2], [ridge, u, high - .2]].map(put), 'plaster', tint * .9); block([1.7, wide * .7, high - .7], [2.4, wide * .7 + .6, high + .75], 'stone', put, .85);
  }
  /* trees far off: a ragged edge, cut out like scenery */
  const wood = (y, z, h, x0, x1, tint) => { let a = h; for (let x = x0; x < x1; x += .55) { const b = h * between(.62, 1.12); quad([x, y, z - 6], [x + .57, y, z - 6], [x + .57, y, z + b], [x, y, z + a], 'leaf', tint, 4); a = b; if (rnd() < .2) quad([x, y - .1, z], [x + .16, y - .1, z], [x + .1, y - .1, z + h * 1.35], [x + .07, y - .1, z + h * 1.35], 'leaf', tint * .9, 4); } };
  const ground = (x0, x1, y0, y1, kind, z = slope, tint = 1) => { for (let y = y0; y < y1; y++) quad([x0, y, z(y)], [x1, y, z(y)], [x1, y + 1, z(y + 1)], [x0, y + 1, z(y + 1)], kind, tint, 8); };

  function row() {
    ground(-3.6, -.22, -34, 26, 'cobble'); ground(.22, 3.6, -34, 26, 'cobble'); ground(-.22, .22, -34, 26, 'cobble', (y) => slope(y) - .07, .62);
    for (let y = -20; y < 20; y += .62) for (const s of [-1, 1]) block([s * .22 - .07, y, -.1], [s * .22 + .07, y + .58, .035], 'stone', ([a, b, c]) => [a, b, c + slope(b)], between(.85, 1.1));
    let y = -30; const L = [3.6, 4.4, 3.2, 4.8, 3.9, 4.2, 3.4, 4.6, 3.8, 4.1, 3.6, 4.4, 4, 4]; L.forEach((w, i) => { if (y > 24) return; house(1, y, w - .06, i % 3 === 1 ? 3.1 : between(4.5, 5.1), { stone: i % 4 === 2, candle: i === 7 ? 'near' : i === 4, door: i === 7 ? 3.05 : undefined }); y += w; });
    y = -31; [4.2, 3.7, 4.6, 3.3, 4.1, 3.8, 4.5, 3.5, 4.3, 3.6, 4.4, 4, 4, 4].forEach((w, i) => { if (y > 24) return; house(-1, y, w - .06, i % 3 === 0 ? 3.2 : between(4.5, 5.2), { stone: i % 5 === 3, candle: i === 4 || i === 8 }); y += w; });
    block([-3.1, 2.6, 0], [-2.55, 3.15, .72], 'wood', undefined, 1.2); block([-3.02, 2.68, .72], [-2.63, 3.07, .74], 'plain', undefined, .5);          /* a water butt */
    wood(-46, -6.5, 7, -34, 34, 1); wood(-58, -5.5, 9, -42, 42, 1.25); wood(46, 3.2, 4, -40, 40, 1.2);
  }
  function yard() {
    const z = (y) => y < -4 ? (y + 4) * .16 : 0; ground(-26, 26, -30, 8, 'mud', z);
    /* the forge, from outside: stone, a wide door with the fire behind it */
    const F = 3.3, D = [-1.55, .75]; block([-6, F, -.2], [D[0], F + .5, 3], 'stone'); block([D[1], F, -.2], [5, F + .5, 3], 'stone'); block([D[0], F, 2.35], [D[1], F + .5, 3], 'stone'); block([D[0] - .3, F - .09, 2.28], [D[1] + .3, F + .1, 2.6], 'wood', undefined, .9); block([D[0] - .14, F - .05, 0], [D[0] + .04, F + .1, 2.3], 'wood'); block([D[1] - .04, F - .05, 0], [D[1] + .14, F + .1, 2.3], 'wood'); block([D[0], F - .25, -.1], [D[1], F + .5, .09], 'stone', undefined, 1.15); quad([D[0], F + .45, 0], [D[1], F + .45, 0], [D[1], F + .45, 2.4], [D[0], F + .45, 2.4], 'glow', .62, 2); out.lamp = [-.4, F + .1, 1.2];
    const cut = (...p) => quad(...p.map(([x, h]) => [x, F + .38, h]), 'plain', .22, 5); cut([-.86, .09], [-.24, .09], [-.28, .56], [-.82, .56]); cut([-.74, .56], [-.36, .56], [-.44, .70], [-.66, .70]); cut([-.84, .70], [-.30, .70], [-.26, .86], [-.88, .86]); cut([-.30, .74], [.02, .85], [.02, .86], [-.30, .86]); for (const x of [-1.3, -1.12, .3, .47, .6]) block([x, F + .36, 1.5], [x + .035, F + .4, 2.2], 'plain', undefined, .25);
    for (let i = 0; i < 11; i++) { const a = i / 11, b = (i + 1) / 11, Y = (t) => F - .55 + t * 3.6, Z = (t) => 2.88 + t * 2.9, k = between(.88, 1.1); quad([-6.4, Y(a), Z(a) + .06], [5.4, Y(a), Z(a) + .06], [5.4, Y(b), Z(b) + .03], [-6.4, Y(b), Z(b) + .03], 'shingle', k, i % 2 * 9 + 3); quad([-6.4, Y(a), Z(a) - .04], [5.4, Y(a), Z(a) - .04], [5.4, Y(a), Z(a) + .06], [-6.4, Y(a), Z(a) + .06], 'shingle', .55, i % 2 * 9 + 6); } block([-2.6, F + 2, 4.2], [-1.6, F + 2.9, 7], 'stone', undefined, .85);
    /* the woodpile */
    for (let r = 0; r < 6; r++) for (let i = 0; i < 9 - (r > 3 ? r - 3 : 0); i++) { const cx = 1.75 + i * .27 + (r % 2) * .13, cz = .13 + r * .235, R = between(.115, .14), n = Math.floor(rnd() * 20), y0 = 2.45 + between(-.05, .05), k = between(1.1, 1.5), P = (j, y) => [cx + R * Math.cos(j * Math.PI / 3.5), y, cz + R * Math.sin(j * Math.PI / 3.5)]; for (let j = 0; j < 7; j++) { quad([cx, y0, cz], P(j, y0), P(j + 1, y0), [cx, y0, cz], 'wood', k * 1.35, n); quad(P(j, y0), P(j + 1, y0), P(j + 1, y0 + .7), P(j, y0 + .7), 'wood', k * .7, (n + 7) % 20); } }
    /* a low wall and the gate onto the lane */
    const wall = (x0, y0, x1, y1) => { const l = Math.hypot(x1 - x0, y1 - y0), a = (x1 - x0) / l, b = (y1 - y0) / l; for (let s = 0; s < l; s += .8) block([s, -.22, -.6], [Math.min(l, s + .8), .22, between(.82, .95)], 'stone', ([p, q, h]) => [x0 + a * p - b * q, y0 + b * p + a * q, h + z(y0 + b * p)], between(.9, 1.08)); };
    wall(-6, 3.3, -6, -4.6); wall(-6, -4.6, -.9, -4.6); wall(1.1, -4.6, 6, -4.6); wall(6, -4.6, 6, 3.3); for (const x of [-.8, 1]) block([x - .09, -4.7, -.4], [x + .09, -4.5, 1.25], 'wood'); for (const h of [.25, .55, .85]) block([-.75, -4.64, h], [.95, -4.58, h + .11], 'wood', undefined, 1.15);
    /* the town below */
    seed = 40; for (let i = 0; i < 34; i++) { const x = between(-22, 22), y = between(-46, -22), w = between(1.8, 3), d = between(1.6, 2.4), b = -9 + (y + 46) * .10, h = between(2, 3.4); if (Math.abs(x) < 1) continue; block([x - w, y - d, b - 3], [x + w, y + d, b + h], 'plaster', undefined, .85); quad([x - w - .2, y + d + .3, b + h - .1], [x + w + .2, y + d + .3, b + h - .1], [x + w + .2, y, b + h + 1.9], [x - w - .2, y, b + h + 1.9], 'shingle'); quad([x - w - .2, y - d - .3, b + h - .1], [x + w + .2, y - d - .3, b + h - .1], [x + w + .2, y, b + h + 1.9], [x - w - .2, y, b + h + 1.9], 'shingle', .8); block([x + w * .4, y - .3, b + h + 1], [x + w * .4 + .6, y + .3, b + h + 2.7], 'stone', undefined, .8); }
    wood(-54, -9, 6, -60, 60, 1); wood(-64, -8, 9, -70, 70, 1.25);
  }
  /* where he stands, which way he faces, and how far you may walk from the middle */
  const SPOT = { row: { at: [.62, .4], face: [-.22, 1], reach: (x, y) => Math.abs(x) < 2.6 && Math.abs(y) < 4.4 }, yard: { at: [-.2, .2], face: [.12, -1], reach: (x, y) => x > -4.6 && x < 4.6 && y < 2.1 && y > -3.9 } };
  return { SPOT, build(which) { seed = 7; out = { at: [], col: [], lamp: [0, 0, -99] }; (which === 'yard' ? yard : row)(); return { at: new Float32Array(out.at), col: new Uint8Array(out.col), n: out.at.length / 4, lamp: out.lamp }; } };
})();
