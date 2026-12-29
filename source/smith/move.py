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


def rolled(axis, deg):
    k = np.array(axis, float); k /= np.linalg.norm(k); a = np.radians(deg); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


HAMMER = dict(at=[2.856, 4.562, .804], way=[.42, 0, 1.], set=34, roll=90)          # the middle of its head in the room, the way its handle points from him in the body's x, y, z, how far he turns it over as he sets it down (a wrist can't do more), and how far over it lies in the end: the rest it rolls by itself
TONGS = dict(at=[2.665, 4.455, .797], way=[0, 0, 1.])                       # the tip of the jaws


def tools(m, raw, book, room):
    """Hammer and tongs get a joint each, so he can put them down, and the hot bar comes off the room's anvil so it can move with the tongs. Returns the new file.

    Where they lie: the hammer flat on the anvil's face, head on it and handle toward him, "flat on the anvil's face" [ch02]. The tongs lie flat across the anvil's table, by the horn, straight ahead of his left hand, so he only leans and lets go (a guess)."""
    v = np.frombuffer(raw, VERTEX, m['verts']).copy(); idx = np.frombuffer(raw, '<u4', m['idx'], m['verts'] * 24); B = m['bones']; hand = dict(hammer=BONE['Rhand'], tongs=BONE['Lhand']); P = {}
    for i, (part, b) in enumerate(hand.items()):
        a, n = m['range'][part]; q = np.unique(idx[a:a + n]); assert (v['b'][q, 0] == b).all(); v['b'][q] = [B + i, 0, 0, 0]; v['w'][q] = [255, 0, 0, 0]; P[part] = v['p'][q, :3] / 16.
    # turning the palm over turns the lower forearm, not the wrist: two joints share the turn out along it
    for k, s in enumerate('LR'):
        F, E, W_ = BONE[s + 'fore'], np.array(m['joints']['at'][s + 'fore']), np.array(m['joints']['at'][s + 'hand']); u = (W_ - E) / ((W_ - E) @ (W_ - E)); a, n = m['range'][s + ' cuff']; cuff = np.zeros(len(v), bool); cuff[idx[a:a + n]] = True
        q = np.where(((v['b'] == F) & (v['w'] > 0)).any(1) & ~cuff)[0]; w = np.zeros((len(q), B + 6)); f = np.clip((v['p'][q, :3] / 16. - E) @ u, 0, 1)
        for i in range(4): np.add.at(w, (np.arange(len(q)), v['b'][q, i]), v['w'][q, i] / 255.)
        one, two = np.interp(f, [.30, .62, .95], [0, 1, 0]), np.interp(f, [.62, .95], [0, 1]); part = w[:, F].copy(); w[:, F] = part * (1 - one - two); w[:, B + 2 + 2 * k] += part * one; w[:, B + 3 + 2 * k] += part * two
        top = np.argsort(-w, 1)[:, :4]; g = np.take_along_axis(w, top, 1); g = np.round(g / g.sum(1, keepdims=True) * 255).astype(int); g[:, 0] += 255 - g.sum(1); v['b'][q], v['w'][q] = top, g
    blobs = [v.tobytes(), idx.tobytes()]; to = sum(map(len, blobs)); count = m['range']['apronv'][1]; loops = {}
    for k, c in m['clips'].items():
        J = np.frombuffer(raw, '<f4', c['n'] * B * 12, c['b']).reshape(c['n'], -1, 3, 4); J = np.concatenate([J, *(J[:, b][:, None] for b in (*hand.values(), *(BONE[s + 'fore'] for s in 'LLRR')))], 1).astype('<f4'); A = raw[c['a']:c['a'] + c['n'] * count * 6]; A += b'\0' * (-len(A) % 4); c['b'], c['a'] = to, to + J.nbytes; blobs += [J.tobytes(), A]; to += J.nbytes + len(A); loops[k] = J.astype(float)
    m['bones'] = B + 6
    # his place at the anvil: x to his left, y down, z ahead, to the room's meters
    HOME, ppm = np.array([3.48, 4.70]), m['ppm']; body = lambda w: np.array([(HOME[1] - w[1]) * ppm, m['floor'] - w[2] * ppm, (HOME[0] - w[0]) * ppm])
    work = loops['strike'][0]; lay = {}
    def level(M, p, way, to, roll=0):          # turned as little as it takes to lie flat along `to`
        way, to = np.array(way, float) / np.linalg.norm(way), np.array(to, float) / np.linalg.norm(to); ax = np.cross(way, to); return rolled(to, roll) @ (rolled(ax, np.degrees(np.arctan2(np.linalg.norm(ax), way @ to))) if np.linalg.norm(ax) > 1e-6 else np.eye(3))
    H = work[hand['hammer']]; p = P['hammer'] @ H[:, :3].T + H[:, 3]; far = p[p[:, 2] > p[:, 2].max() - 40]; near = p[p[:, 2] < p[:, 2].min() + 20]; way = far.mean(0) - near.mean(0); hold = {}
    for roll, put in ((HAMMER['set'], hold), (HAMMER['roll'], lay)):
        R = level(H, p, way, HAMMER['way'], roll); q = p @ R.T; head = q[q[:, 2] > q[:, 2].max() - 40]; t = body(HAMMER['at']) - np.array([(head[:, 0].min() + head[:, 0].max()) / 2, head[:, 1].max(), (head[:, 2].min() + head[:, 2].max()) / 2]); put['R'] = np.c_[R @ H[:, :3], R @ H[:, 3] + t]
    T = work[hand['tongs']]; p = P['tongs'] @ T[:, :3].T + T[:, 3]; o = np.argsort(p[:, 2]); R = level(T, p, p[o[-12:]].mean(0) - p[o[:12]].mean(0), TONGS['way']); q = p @ R.T
    t = body(TONGS['at']) - np.array([(q[:, 0].min() + q[:, 0].max()) / 2, q[:, 1].max(), q[:, 2].max()]); lay['L'] = np.c_[R @ T[:, :3], R @ T[:, 3] + t]
    # where each finger joint bends, so an empty hand can open
    rest, knuckles = loops['rest'][0], {}; full = lambda M: np.r_[M, [[0, 0, 0, 1]]]
    for s in 'LR':
        for b, a in ((s + 'fingers', s + 'hand'), (s + 'mids', s + 'fingers'), (s + 'tips', s + 'mids'), (s + 'thumb', s + 'hand'), (s + 'thumbtip', s + 'thumb')):
            M = np.linalg.inv(full(rest[BONE[a]])) @ full(rest[BONE[b]]); knuckles[b] = [BONE[a], *np.round(np.linalg.lstsq(np.eye(3) - M[:3, :3], M[:3, 3], rcond=1e-3)[0], 2).tolist()]
    # the bar: out of the room's own list of triangles, into one of its own
    g = book['groups'][1]; lo, hi = np.array(g['lo']), np.array(g['hi']); rv = np.frombuffer(room, '<u2', book['verts'] * 8).reshape(-1, 8); ri = np.frombuffer(room, '<u4', book['idx'], book['verts'] * 16).copy(); F = ri[g['start']:g['start'] + g['count']].reshape(-1, 3); W = lo + rv[:, :3] / 65535 * (hi - lo); X = W[F]
    k = ((X > [2.845, 4.663, .8155]) & (X < [2.875, 4.961, .8315])).all((1, 2)); assert 150 < k.sum() < 260, k.sum(); bar = F[k].copy(); keep = np.concatenate([F[~k], np.repeat(F[~k][:1, :1], k.sum() * 3).reshape(-1, 3)]); ri[g['start']:g['start'] + g['count']] = keep.ravel()
    m['tools'] = dict(bones=dict(R=B, L=B + 1), wrist=dict(L=[B + 2, B + 3], R=[B + 4, B + 5]), lay={s: np.round(M, 4).tolist() for s, M in lay.items()}, hold={s: np.round(M, 4).tolist() for s, M in hold.items()}, knuckles=knuckles, bar=bar.ravel().tolist())
    return b''.join(blobs), room[:book['verts'] * 16] + ri.tobytes() + room[book['verts'] * 16 + ri.nbytes:]


def wrists(m, raw):
    """The forearms ended like open sleeves, wider than the hands coming out of them, and it showed as a step at the wrist. Each now narrows to the hand's own shape and tucks in under it."""
    v = np.frombuffer(raw, VERTEX, m['verts']).copy(); idx = np.frombuffer(raw, '<u4', m['idx'], m['verts'] * 24); turns = np.linspace(-np.pi, np.pi, 25)
    for s in 'LR':
        E, W = (np.array(m['joints']['at'][s + k]) for k in ('fore', 'hand')); l = np.linalg.norm(W - E); u = (W - E) / l; a = np.cross(u, [0, 0, 1.]); a /= np.linalg.norm(a); b = np.cross(u, a)
        def seen(part):
            o, n = m['range'][s + part]; q = np.unique(idx[o:o + n]); p = v['p'][q, :3] / 16. - E; f = p @ u / l; return q, f, p @ a, p @ b
        q, f, x, y = seen(' hand'); k = (f > .885) & (f < .945); r, th = np.hypot(x, y)[k], np.arctan2(y, x)[k]; edge = np.array([r[np.abs((th - t + np.pi) % (2 * np.pi) - np.pi) < .22].max() for t in turns]); edge[-1] = edge[0]
        q, f, x, y = seen(' arm'); k = f > .5; q, f, x, y = q[k], f[k], x[k], y[k]; r = np.hypot(x, y); to = np.interp(np.arctan2(y, x), turns, edge) * np.interp(f, [.88, .93, 1.], [1.03, .99, .8]); g = np.clip((f - .5) / .38, 0, 1); g = g * g * (3 - 2 * g); less = np.minimum(0, to - r) * g / np.maximum(r, 1e-6)
        v['p'][q, :3] += np.round(((x * less)[:, None] * a + (y * less)[:, None] * b) * 16).astype('<i2')
    return v.tobytes() + raw[m['verts'] * 24:]


SEAT = [(420, 127), (440, 121), (460, 116), (480, 113), (500, 111), (540, 111), (580, 109), (620, 104), (640, 101), (660, 94), (688, 88)]          # how far back his trousers go at each height: from the side the drawing runs almost straight down from belt to thigh


def seat(m, raw):
    """His seat stuck out under the vest and stopped in a step at the thigh. Pulled in to the drawn line."""
    v = np.frombuffer(raw, VERTEX, m['verts']).copy(); idx = np.frombuffer(raw, '<u4', m['idx'], m['verts'] * 24); a, n = m['range']['trunk']; q = np.unique(idx[a:a + n]); p = v['p'][q, :3] / 16.; y = p[:, 1]
    rows = np.arange(430, 690, 10); deep = np.array([-p[np.abs(y - r) < 9, 2].min() for r in rows]); k = np.interp(y, rows, np.minimum(1, np.interp(rows, *zip(*SEAT)) / deep)); k = np.where((y > 420) & (p[:, 2] < 0), k, 1)
    v['p'][q, 2] = np.round(p[:, 2] * k * 16).astype('<i2')
    for s in 'LR':          # and his thighs stay inside it
        a, n = m['range'][s + ' leg']; q = np.unique(idx[a:a + n]); p = v['p'][q, :3] / 16.; y = p[:, 1]; rows = np.arange(540, 760, 10); deep = np.array([-p[np.abs(y - r) < 9, 2].min() for r in rows])
        k = np.interp(y, rows, np.minimum(1, np.interp(rows, [540, 580, 620, 660, 700, 740], [70, 88, 92, 90, 90, 100]) / deep)); v['p'][q, 2] = np.round(p[:, 2] * np.where(p[:, 2] < 0, k, 1) * 16).astype('<i2')
    return v.tobytes() + raw[m['verts'] * 24:]


STIFF = [('R', 0, .30, .55, .8), ('L', 3, .34, .6, .8), ('L', 2, .16, .4, .6)]          # which hand, which finger (0 is the first), how much of the bend at its root, middle and end is gone


def main(out):
    out = Path(out); book = json.loads((out / 'forge.json').read_text()); m = book['bodies']['herrin']; raw = (out / 'herrin.bin').read_bytes()
    loops = [np.frombuffer(raw, '<f4', c['n'] * m['bones'] * 12, c['b']).reshape(c['n'], -1, 3, 4).astype(float) for c in m['clips'].values()]
    # arm: how far his arms swing, in degrees. turn: how much of the slow turn on the spot he has. net: his apron has 53 points across, so one string in four; thick: how far from the bone his thighs and shins hold it off; palm: the middle of his free hand; wide: half the width of his walk; boot: how far ahead of and behind the ankle his stiff soles rock, and how much
    m['joints'] = dict(names=list(BONES), at=pivots(loops), net=4, thick=[72, 58], palm=[196, 606, 28], wide=52, boot=[138, 52, .72], turn=1, arm=11, work=1)
    raw = seat(m, wrists(m, grip(m, raw))); raw, room = tools(m, raw, book, (out / 'forge.bin').read_bytes()); (out / 'herrin.bin').write_bytes(raw); (out / 'forge.bin').write_bytes(room); book['size']['herrin.bin'] = len(raw)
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
    swap('const lead = spring(S.lead, clamp(S.w * .42 +', 'const lead = spring(S.lead, clamp(S.w * .42 + (S.look || 0) * .45 +')
    swap("/* loose cloth: the ends of the sleeves", "if (W) hold_(J, W, L, G);\n  /* loose cloth: the ends of the sleeves")
    swap('coatHang(G, L, dt, X, Z, ch, sh); G.awake = true;', 'if (m.tools) carry_(p, J, L, W, dt, toBody); coatHang(G, L, dt, X, Z, ch, sh); G.awake = true;')
    # the bar and the sparks
    swap('for (const p of cast) if (p.body) ', 'if (!scene) hotBar(P, vp); for (const p of cast) if (p.body) ')
    swap('if (scene === 3) { P = prog.rain;', 'if (!scene) sparks(vp);\n  if (scene === 3) { P = prog.rain;')
    swap('geo = { vao, empty: gl.createVertexArray() };', 'geo = { vao, vb, empty: gl.createVertexArray() };')
    # his round: the legs are worked out, so the loops only say what his arms do; he speeds up, slows down and swings round instead of starting and stopping dead
    swap("function play(G, k) {", "function play(G, k) { if (lively_(G) && (k === 'walk' || k === 'step')) k = 'rest';")
    swap('s = clamp(d, -rate * dt, rate * dt); p.face =', 'fast = lively_(p.g), s = fast ? swing2_(p.g, d, dt) : clamp(d, -rate * dt, rate * dt); p.face =')
    swap("return Math.abs(d) < .03; };", "return Math.abs(d) < (fast ? .05 : .03); };")
    swap("if (G.do === 'work') { play(G, 'strike'); if (G.left < 0 && !still && top.k === 'strike' && top.t % 1 > .5 && top.t % 1 < .7)", "G.ahead = 0; if (G.do === 'work') { if (lively_(G) && !scene) spin(...G.homeFace, 2.2); play(G, 'strike'); if (G.left < 0 && !still && top.k === 'strike' && (lively_(G) ? G.life && G.life.work && G.life.work.see > .9 : top.t % 1 > .5 && top.t % 1 < .7))")
    swap("{ G.do = 'pause'; G.left = 1.4; } }", "{ if (lively_(G) && !scene) { G.do = 'lay'; G.left = WORK_.lay; } else { G.do = 'pause'; G.left = 1.4; } } }\n  else if (G.do === 'lay') { play(G, 'strike'); if (G.left < 0) { G.do = 'pause'; G.left = .15; } }\n  else if (G.do === 'take') { spin(...G.homeFace, 2.2); play(G, 'strike'); if (G.left < 0) { G.do = 'work'; G.left = 9; if (G.life && G.life.work) G.life.work.t = 0; } }")
    swap("{ G.do = 'work'; G.left = 9; } else play(G, 'step');", "{ G.do = lively_(G) ? 'take' : 'work'; G.left = lively_(G) ? WORK_.take : 9; } else play(G, 'step');")
    swap('const FEEL = { work: 0,', 'const FEEL = { work: 0, lay: 2, take: 2,')
    swap("const wk = G.mix.find((m) => m.k === 'walk'); if (wk && go)", "if (lively_(G)) { const left = w > 0 ? FAR - G.path : G.path, far = along(clamp(G.path + w * .55, 0, FAR)); G.ahead = left < .5 ? 0 : clamp(near(Math.atan2(p.face[1], p.face[0]), Math.atan2(far[1] - p.at[1], far[0] - p.at[0])), -.8, .8); const want = go ? Math.min(WORK_.pace * (1 - .6 * Math.min(1, off * 1.3)), Math.sqrt(1.5 * left) + .05) : 0; G.going = (G.going || 0) + clamp(want - (G.going || 0), -1.6 * dt, .75 * dt); if (go || G.going > .02) { G.path = clamp(G.path + w * dt * G.going, 0, FAR); const z = along(G.path); p.at[0] = z[0]; p.at[1] = z[1]; } } const wk = G.mix.find((m) => m.k === 'walk'); if (wk && go)")
    swap('last.w = Math.min(1, last.w + dt / .32);', 'last.w = Math.min(1, last.w + dt / (lively_(G) ? .8 : .32));')
    swap("G.moving = false; G.do = w > 0 ? 'greet' : 'settle'; G.left = 4.5;", "G.moving = false; G.going = 0; G.do = w > 0 ? 'greet' : 'settle'; G.left = 4.5;")
    swap("if (spin(c[0] - p.at[0], c[1] - p.at[1], 2)) play", "if (lively_(G)) heed_(p, c[0] - p.at[0], c[1] - p.at[1]); if (spin(c[0] - p.at[0], c[1] - p.at[1], 2)) play")
    swap("if (spin(...G.homeFace, 2.2)) { G.do = lively_", "if (lively_(G)) heed_(p, ...G.homeFace); if (spin(...G.homeFace, 2.2)) { G.do = lively_")
    swap("arm('L', F.arm * RAD", "arm('L', (m.joints.arm || F.arm) * RAD"); swap("arm('R', F.arm * RAD", "arm('R', (m.joints.arm || F.arm) * RAD")
    # turning on the spot: the eyes and head go first, then the shoulders, then the hips, and the hips only as far as his feet have come
    swap('clamp((near(h, S.feet[0].h) + near(h, S.feet[1].h)) / 2, -.6, .6) * .45', 'clamp((near(h, S.feet[0].h) + near(h, S.feet[1].h)) / 2, -.6, .6) * (.45 + .4 * S.pivot)')
    swap("let S = G.life; const fresh", "let S = G.life; const TURN_ = m.joints.turn || 0, fresh")
    swap("S.anew = fresh;", "S.look = (S.look || 0) + (looks_(G) - (S.look || 0)) * (1 - Math.exp(-dt * 7)); S.pivot = (S.pivot || 0) + (TURN_ * clamp(Math.abs(S.w) * 1.6 - .1, 0, 1) - (S.pivot || 0)) * (1 - Math.exp(-dt * 6)); S.anew = fresh;")
    swap('amp = Math.max(go, .22 * S.beat)', 'amp = Math.max(go, (.22 + .38 * S.pivot) * S.beat)')
    # the foot on the side he turns to opens first and furthest; the other comes round to it and stops level, never toes in
    swap('a = h + clamp(S.w * (left + .1), -.7, .7)', 'a = comes_(h + clamp(S.w * (left + .1 + (i === (S.w > 0 ? 0 : 1) ? .34 : .08) * S.pivot), -.7 - .1 * S.pivot, .7 + .1 * S.pivot), S, i)')
    swap('a, clamp(go * 1.3, 0, 1))', 'a, clamp(Math.max(go * 1.3, .75 * S.pivot), 0, 1))')
    swap('(11 + 13 * go)', '(11 + 13 * Math.max(go, .6 * S.pivot))')
    swap('yaw + wind + (W', 'yaw + wind + clamp(S.w * .24 + S.look * .20, -.4, .4) * TURN_ + (W')
    # the sculpted head: the lead of a turn, and his face
    swap('a = bust.turn, c = Math.cos(a)', 'a = bust.turn + (bust.lead || 0), c = Math.cos(a)')
    swap('worn_(p) && bust.turn ? facing(p)', 'worn_(p) && (bust.turn || bust.lead) ? facing(p)')
    swap("[r < .75 ? -.7 : .7, .2];\n", "[r < .75 ? -.7 : .7, .2]; effort(G, w); glance(p);\n")
    (out / 'app.js').write_text(s)


if __name__ == '__main__': main(sys.argv[1])
