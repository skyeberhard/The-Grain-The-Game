"""move.py PAGE_COPY: gives the new Herrin the shared way of moving (../sculpt/motion.js, taken as it is) and his work at the anvil (work.js).

Run last, after head/wear.py. Thomas's files are not touched: what Herrin needs is changed in the page copy only, and every change falls back to Thomas's number for anyone else.
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'refine'), str(HERE.parent / 'sculpt')]
from body import BONE, BONES, VERTEX


def pivots(loops):
    """The one point each pair of bones shares in every frame: that is the joint."""
    up = dict(spine='pelvis', chest='spine', neck='chest', head='neck')
    for s in 'LR': up.update({s + 'arm': 'chest', s + 'fore': s + 'arm', s + 'hand': s + 'fore', s + 'thigh': 'pelvis', s + 'shin': s + 'thigh', s + 'foot': s + 'shin'})
    found = {}
    for b, a in up.items():
        A = np.concatenate([M[:, BONE[a], :, :3] - M[:, BONE[b], :, :3] for M in loops]).reshape(-1, 3)
        t = np.concatenate([M[:, BONE[b], :, 3] - M[:, BONE[a], :, 3] for M in loops]).ravel()
        found[b] = [round(float(q), 2) for q in np.linalg.lstsq(A, t, rcond=1e-2)[0]]
    return found


def grip(m, raw):
    """"They were thick, and they didn't all bend the whole way" [ch05]. Three don't: his right first finger, his left ring and little ones. Which three is a guess.
    They were already stiffer than the rest, but round a handle it couldn't be seen: now they stay out along the handle instead of closing on it."""
    v = np.frombuffer(raw, VERTEX, m['verts']).copy(); idx = np.frombuffer(raw, '<u4', m['idx'], m['verts'] * 24)
    for s, digit, lift, mid, end in STIFF:
        a, n = m['range'][s + ' hand']; q = np.unique(idx[a:a + n]); q = q[v['p'][q, 3] == (210 if s == 'L' else 215) + digit]; assert len(q)
        root, middle, tip, hand = (BONE[s + k] for k in ('fingers', 'mids', 'tips', 'hand')); w = np.zeros((len(q), m['bones']))
        for i in range(4): np.add.at(w, (np.arange(len(q)), v['b'][q, i]), v['w'][q, i] / 255.)
        for a_, b_, k in ((tip, middle, end), (middle, root, mid), (root, hand, lift)): w[:, b_] += w[:, a_] * k; w[:, a_] *= 1 - k
        top = np.argsort(-w, 1)[:, :4]; g = np.take_along_axis(w, top, 1); g = np.round(g / g.sum(1, keepdims=True) * 255).astype(int); g[:, 0] += 255 - g.sum(1); v['b'][q], v['w'][q] = top, g
    return v.tobytes() + raw[m['verts'] * 24:]


STIFF = [('R', 0, .30, .55, .8), ('L', 3, .34, .6, .8), ('L', 2, .16, .4, .6)]          # which hand, which finger (0 is the first), how much of the bend at its root, middle and end is gone


def main(out):
    out = Path(out); book = json.loads((out / 'forge.json').read_text()); m = book['bodies']['herrin']; raw = (out / 'herrin.bin').read_bytes()
    loops = [np.frombuffer(raw, '<f4', c['n'] * m['bones'] * 12, c['b']).reshape(c['n'], -1, 3, 4).astype(float) for c in m['clips'].values()]
    raw = grip(m, raw); (out / 'herrin.bin').write_bytes(raw)
    # net: his apron has 53 points across, so one string in four; thick: how far from the bone his thighs and shins hold it off; palm: the middle of his free hand; wide: half the width of his walk; boot: how far ahead of and behind the ankle his stiff soles rock, and how much
    m['joints'] = dict(names=list(BONES), at=pivots(loops), net=4, thick=[72, 58], palm=[196, 606, 28], wide=52, boot=[138, 52, .72], work=1)
    (out / 'forge.json').write_text(json.dumps(book, separators=(',', ':')))
    s = (out / 'app.js').read_text()

    def swap(was, now):
        nonlocal s
        assert s.count(was) == 1, (s.count(was), was)
        s = s.replace(was, now)
    if 'const FEEL_ = {' not in s:          # Thomas's trial copy has it already
        swap('/* ---- drawing a frame ---- */', (HERE.parent / 'sculpt' / 'motion.js').read_text() + '/* ---- drawing a frame ---- */')
        swap('turn = near(was[2], Math.atan2(fy, fx)); pose(G, dt, [', "turn = near(was[2], Math.atan2(fy, fx)); if (G.m.joints && window.lively !== false) motion(p, dt); else pose(G, dt, [")
    swap('/* ---- drawing a frame ---- */', (HERE / 'work.js').read_text() + '/* ---- drawing a frame ---- */')
    # the shared layer: room for his own numbers
    swap('dr = 2, dc = 3,', 'dr = 2, dc = m.joints.net || 3,')
    swap('q = [156 - M[o + 3], 592 - M[o + 7], 20 - M[o + 11]]', 'q0 = m.joints.palm || [156, 592, 20], q = [q0[0] - M[o + 3], q0[1] - M[o + 7], q0[2] - M[o + 11]]')
    swap('const rad = w % 14 ? 50 - 6 * t : 56 - 4 * t;', 'const rad = w % 14 ? fat[1] - 6 * t : fat[0] - 4 * t;')
    swap('const steps = clamp(Math.round(dt * 120), 1, 6),', 'const fat = G.m.joints.thick || [56, 50], steps = clamp(Math.round(dt * 120), 1, 6),')
    swap('lx = side * (Math.abs(l.home[0]) * (1 - g) + F.wide * g), lz = l.home[2] * (1 - g) - 26 * g;', 'st = G.stance ? G.stance[i] : [l.home[0], l.home[2]], lx = side * (Math.abs(st[0]) * (1 - g) + (m.joints.wide || F.wide) * g), lz = st[1] * (1 - g) - 26 * g;')
    swap('ball: [home[0], m.floor, home[2] + 59], heel: [home[0], m.floor, home[2] - 32]', 'ball: [home[0], m.floor, home[2] + (j.boot ? j.boot[0] : 59)], heel: [home[0], m.floor, home[2] - (j.boot ? j.boot[1] : 32)]')
    swap('q = S.on || S.beat > .02 ? rolled(f.t || 0) *', 'q = S.on || S.beat > .02 ? (m.joints.boot ? m.joints.boot[2] : 1) * rolled(f.t || 0) *')
    # ... and for what the work asks of his hips, back and hands
    swap("/* what the hands and back are doing: the clips, eased into each other as before */", "const W = m.joints.work ? work(p, dt, S, J, L) : null;")
    swap("/* ---- the feet. One clock for both legs;", "if (W && W.on) keep_(J, W, L, G);\n  /* ---- the feet. One clock for both legs;")
    swap('(S.stand || 0) * 13 * still', '(S.stand || 0) * 13 * still * (W ? 1 - W.on : 1)')
    swap('const slide = [side, -rise, 0];', 'const slide = W && W.on ? [side + W.side * W.on, -rise + W.sink, W.ahead] : [side, -rise, 0];')
    swap('R3.mul(R3.y((yaw + wind) * w), R3.mul(R3.z((-list * 1.15 + roll) * w), R3.x(lean * .65 * w)))', 'R3.mul(R3.y((yaw + wind + (W ? W.twist * W.on || 0 : 0)) * w), R3.mul(R3.z((-list * 1.15 + roll) * w), R3.x((lean * .65 + (W ? W.bow * W.on || 0 : 0)) * w)))')
    swap('R3.mul(R3.y(-wind * w * .9), R3.mul(R3.z((list * .15 - roll) * .8 * w), R3.x(nod * w)))', 'R3.mul(R3.y((-wind * .9 - (W ? W.twist * W.on || 0 : 0)) * w), R3.mul(R3.z(((list * .15 - roll) * .8 + (W && W.on ? W.peer[0] * .10 : 0)) * w), R3.x((nod - (W && W.on ? W.bow * .55 * W.on + W.jolt[0] * .55 + W.peer[0] * .10 : 0)) * w)))')
    swap("if (typeof sculpt !== 'undefined' && sculpt.p === p) sculpt.lead = lead;", "if (typeof sculpt !== 'undefined' && sculpt.p === p) sculpt.lead = lead; if (p === bust.p) { bust.lead = lead; S.eyes = (S.eyes || 0) + ((G.ahead || 0) - (S.eyes || 0)) * (1 - Math.exp(-dt * 9)); }")
    swap('const lead = spring(S.lead, clamp(S.w * .42 +', 'const lead = spring(S.lead, clamp(S.w * .42 + (G.ahead || 0) * .45 +')
    swap("/* loose cloth: the ends of the sleeves", "if (W) hold_(J, W, L);\n  /* loose cloth: the ends of the sleeves")
    # his round: the legs are worked out, so the loops only say what his arms do; he speeds up, slows down and swings round instead of starting and stopping dead
    swap("function play(G, k) {", "function play(G, k) { if (lively_(G) && (k === 'walk' || k === 'step')) k = 'rest';")
    swap('s = clamp(d, -rate * dt, rate * dt); p.face =', 'fast = lively_(p.g), s = fast ? (p.g.swing = (p.g.swing || 0) + (clamp(d * 3.6, -rate * .75, rate * .75) - (p.g.swing || 0)) * (1 - Math.exp(-dt * 7))) * dt : clamp(d, -rate * dt, rate * dt); p.face =')
    swap("return Math.abs(d) < .03; };", "return Math.abs(d) < (fast ? .05 : .03); };")
    swap("if (G.do === 'work') { play(G, 'strike'); if (G.left < 0 && !still && top.k === 'strike' && top.t % 1 > .5 && top.t % 1 < .7)", "G.ahead = 0; if (G.do === 'work') { if (lively_(G) && !scene) spin(...G.homeFace, 2.2); play(G, 'strike'); if (G.left < 0 && !still && top.k === 'strike' && (lively_(G) ? G.life && G.life.work && G.life.work.see > .9 : top.t % 1 > .5 && top.t % 1 < .7))")
    swap("const wk = G.mix.find((m) => m.k === 'walk'); if (wk && go)", "if (lively_(G)) { const left = w > 0 ? FAR - G.path : G.path, far = along(clamp(G.path + w * .55, 0, FAR)); G.ahead = left < .5 ? 0 : clamp(near(Math.atan2(p.face[1], p.face[0]), Math.atan2(far[1] - p.at[1], far[0] - p.at[0])), -.8, .8); const want = go ? Math.min(WORK_.pace * (1 - .35 * Math.min(1, off)), Math.sqrt(1.5 * left) + .05) : 0; G.going = (G.going || 0) + clamp(want - (G.going || 0), -1.6 * dt, 1.1 * dt); if (go || G.going > .02) { G.path = clamp(G.path + w * dt * G.going, 0, FAR); const z = along(G.path); p.at[0] = z[0]; p.at[1] = z[1]; } } const wk = G.mix.find((m) => m.k === 'walk'); if (wk && go)")
    swap('last.w = Math.min(1, last.w + dt / .32);', 'last.w = Math.min(1, last.w + dt / (lively_(G) ? .8 : .32));')
    swap("G.moving = false; G.do = w > 0 ? 'greet' : 'settle'; G.left = 4.5;", "G.moving = false; G.going = 0; G.do = w > 0 ? 'greet' : 'settle'; G.left = 4.5;")
    # the sculpted head: the lead of a turn, and his face
    swap('a = bust.turn, c = Math.cos(a)', 'a = bust.turn + (bust.lead || 0), c = Math.cos(a)')
    swap('worn_(p) && bust.turn ? facing(p)', 'worn_(p) && (bust.turn || bust.lead) ? facing(p)')
    swap("[r < .75 ? -.7 : .7, .2];\n", "[r < .75 ? -.7 : .7, .2]; effort(G, w); glance(p);\n")
    (out / 'app.js').write_text(s)


if __name__ == '__main__': main(sys.argv[1])
