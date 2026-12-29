"""try_on.py OUTDIR: a copy of the page with the new Corra in it, for looking at only. The real page is not touched.

Her body and head are packed by body.py and head.py. She moves by the shared layer (../../sculpt/motion.js, taken as it is) with the changes Herrin's thread made to it for turning and limits: those are read out of ../../smith/move.py, so both stay in step."""
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
MARK = '/* ---- drawing a frame ---- */'


def main(out):
    out = Path(out)
    if not (out / 'her.bin').exists():
        shutil.copytree(SOURCE.parent / 'page', out, dirs_exist_ok=True)
        import body
        import head
        body.main(out)
        head.main(out)
    s = (SOURCE.parent / 'page/app.js').read_text()

    def swap(was, now):
        nonlocal s
        assert s.count(was) == 1, (s.count(was), was)
        s = s.replace(was, now)
    swap(MARK, (SOURCE / 'sculpt/motion.js').read_text() + MARK)
    swap('turn = near(was[2], Math.atan2(fy, fx)); pose(G, dt, [', "turn = near(was[2], Math.atan2(fy, fx)); if (G.m.joints && window.lively !== false) motion(p, dt); else pose(G, dt, [")
    swap(MARK, (SOURCE / 'smith/work.js').read_text() + MARK)
    # Herrin's changes, all but those to his own sculpted head
    his = (SOURCE / 'smith/move.py').read_text()
    his = his[his.index('    # the shared layer: room for his own numbers'):his.index("    (out / 'app.js').write_text(s)")]
    mine = {"if (p === bust.p) { bust.lead = lead;": "if (p === her.p) { her.lead = lead;"}
    for line in his.split('\n'):
        for was, now in mine.items():
            line = line.replace(was, now)
        if 'bust' in line or 'glance(p)' in line or not line.strip():
            continue
        exec(line.strip(), dict(swap=swap))
    # her own numbers where the shared layer has one for everybody
    swap('const G = p.g, m = G.m, J = G.J, ppm = m.ppm, L = G.limbs || (G.limbs = limbs(G)), { n, at, spot, turn, legs } = L, F = FEEL_;', 'const G = p.g, m = G.m, J = G.J, ppm = m.ppm, L = G.limbs || (G.limbs = limbs(G)), { n, at, spot, turn, legs } = L, F = feel_(m);')
    swap('function stroll(p, dt) {', 'const feel_ = (m) => m.joints.feel ? m.feel || (m.feel = { ...FEEL_, ...m.joints.feel }) : FEEL_;\nfunction stroll(p, dt) { const FEEL_ = feel_(p.g.m);')
    swap('T = moving && speed > 24 ? clamp((250 + 333 * clamp(speed / full, 0, 1.2)) / speed, .9, 1.45) : 1.2;', 'quick = m.joints.step || 1, T = (moving && speed > 24 ? clamp((250 + 333 * clamp(speed / full, 0, 1.2)) / speed, .9, 1.45) : 1.2) * quick;')
    swap('[k, inner, air] = FEEL_.coat', '[k, inner, air] = feel_(G.m).coat')
    # standing, she rests on one leg, and now and then changes to the other
    swap('(S.stand || 0) * 13 * still', '(m.joints.rest ? m.joints.rest * ((S.stand || 1) < 0 ? -1 : 1) * (.8 + .2 * Math.abs(S.stand || 1)) : (S.stand || 0) * 13) * still')
    # a dress is closed all the way round: the first and the last string of the net are one
    swap('      for (let i = 0; i < N * 3; i++) V[i] = clamp((P[i] - old[i]) / g, -4000, 4000); }', '      if (G.m.wrap === 2) for (let y = 1; y < R; y++) for (let e = 0; e < 3; e++) { const a = y * C * 3 + e, b = a + (C - 1) * 3; P[a] = P[b] = (P[a] + P[b]) / 2; }\n      for (let i = 0; i < N * 3; i++) V[i] = clamp((P[i] - old[i]) / g, -4000, 4000); }')
    swap("const l = (y * c + Math.max(x - 1, 0)) * 8, g = (y * c + Math.min(x + 1, c - 1)) * 8, u = (Math.max(y - 1, 0)", "const l = (y * c + (wrap === 2 ? (x + c - 2) % (c - 1) : Math.max(x - 1, 0))) * 8, g = (y * c + (wrap === 2 ? (x + 1) % (c - 1) : Math.min(x + 1, c - 1))) * 8, u = (Math.max(y - 1, 0)")
    # the folds of her dress may swing sideways and out, but each stays one clean curve from waist to hem, not an S
    swap('  const H = K.half, [ci, cw] = K.cols,', '  if (G.m.wrap === 2) straight_(K);\n  const H = K.half, [ci, cw] = K.cols,')
    swap('function coatHang(G, L, dt, X, Z, ch, sh) {', '''function straight_(K) {
  const { R, C, O, out } = K, n = C - 1, A = K.bendA || (K.bendA = new Float64Array(n)), B = K.bendB || (K.bendB = new Float64Array(n)), wrap = (x) => (x + n) % n; let ss = 0, sq = 0, qq = 0; for (let y = 1; y < R; y++) { const s = y / (R - 1); ss += s * s; sq += s ** 3; qq += s ** 4; } const det = ss * qq - sq * sq;
  for (let x = 0; x < n; x++) { let a = 0, b = 0; for (let y = 1; y < R; y++) { const i = y * C + x, s = y / (R - 1), t = O[i * 3 + 2] * out[i][0] - O[i * 3] * out[i][1]; a += t * s; b += t * s * s; } A[x] = (a * qq - b * sq) / det; B[x] = (b * ss - a * sq) / det; }
  const r = K.far || (K.far = new Float64Array(R)), hull = K.hull || (K.hull = new Int32Array(R));
  for (let x = 0; x < C; x++) { const q = wrap(x), a = A[q] * .4 + (A[wrap(q - 1)] + A[wrap(q + 1)]) * .3, b = B[q] * .4 + (B[wrap(q - 1)] + B[wrap(q + 1)]) * .3; let n_ = 0;
    /* how far out: pulled tight over whatever sticks out furthest, her knee or nothing, so it never dips in and comes out again */
    for (let y = 0; y < R; y++) { const i = (y * C + x) * 3; r[y] = O[i] * out[y * C + x][0] + O[i + 2] * out[y * C + x][1]; while (n_ > 1) { const u = hull[n_ - 2], v = hull[n_ - 1]; if ((r[v] - r[u]) * (y - u) > (r[y] - r[u]) * (v - u)) break; n_--; } hull[n_++] = y; }
    for (let k = 0; k < n_ - 1; k++) { const u = hull[k], v = hull[k + 1], ru = r[u], rv = r[v]; for (let y = u + 1; y < v; y++) r[y] = ru + (rv - ru) * (y - u) / (v - u); }
    for (let y = 1, was = r[0]; y < R; y++) { const now = r[y], far = y < R - 1 ? (was + 2 * now + r[y + 1]) / 4 : now, i = y * C + x, s = y / (R - 1), t = a * s + b * s * s, [ux, uz] = out[i]; was = now; O[i * 3] = ux * far - uz * t; O[i * 3 + 2] = uz * far + ux * t; } }
}
function coatHang(G, L, dt, X, Z, ch, sh) {''')
    # the head
    swap(MARK, (HERE / 'her.js').read_text() + MARK)
    swap('await load();', "await load(); await crown(PEOPLE.find((p) => p.id === 'corra'));")
    swap('function drawHead(p, vp, eye, t) {', 'function drawHead(p, vp, eye, t) {\n  if (wears(p)) return;')
    swap('const G = p.g, R = G.m.range, P = prog.body; feed(G);', 'const G = p.g, R = G.m.range, P = prog.body; feed(G); if (wears(p)) drawHer(vp, eye, t);')
    swap('take(dark, sun);', 'take(dark, sun); if (her.on && !scene) drawHer(sun, [0, 0, 0], t, prog.herShadow);')
    swap('float parts(float a, float b, float gap){ if (a == b) return 0.; float lo = min(a, b), hi = max(a, b);', 'float parts(float a, float b, float gap){ if (a == b) return 0.; float lo = min(a, b), hi = max(a, b); if (hi == 230.) return lo == 200. ? smoothstep(.02, .035, gap) : 1.;')
    (out / 'app.js').write_text(s)


if __name__ == '__main__':
    main(sys.argv[1])
