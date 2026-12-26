"""Thomas's head as real geometry: face, skull, ears, neck, eyes, teeth and hair, with the shapes that move it.

Units are the page's own (one unit = one pixel of the head drawings), x right, y down, z forward.
measured.npz holds 478 points of his face solved from the drawings (see measure.py).
"""
import numpy as np, scipy.sparse as sp
from scipy.spatial import ConvexHull, cKDTree
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import RegularGridInterpolator
from pathlib import Path

HERE = Path(__file__).parent
MID = np.array([0., 150., -8.])            # everything but the ears and hair is one skin seen from here
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
MOUTH = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
UP, LOW = MOUTH[1:10], MOUTH[11:]
EYES = [dict(ring=[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7], fold=[247, 30, 29, 27, 28, 56, 190], iris=468),
        dict(ring=[263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249], fold=[467, 260, 259, 257, 258, 286, 414], iris=473)]
BROWS = [[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]]
SHAPES = ['jaw', 'blink', 'browUp', 'browDown', 'smile', 'frown', 'wide', 'snarl']
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


# ---- smoothing the measured points into a surface that still passes through them
def loop(F, n):
    """One round of Loop subdivision: a matrix from old points to new ones, and the new triangles."""
    edge, side = {}, {}
    for f in F:
        for a, b, c in ((f[0], f[1], f[2]), (f[1], f[2], f[0]), (f[2], f[0], f[1])):
            k = (min(a, b), max(a, b)); edge.setdefault(k, len(edge)); side.setdefault(k, []).append(c)
    r, c, w = [], [], []
    def put(i, js, ws): r.extend([i] * len(js)); c.extend(js); w.extend(ws)
    near, rim = [set() for _ in range(n)], [[] for _ in range(n)]
    for (a, b), s in side.items():
        near[a].add(b); near[b].add(a)
        if len(s) == 1: rim[a].append(b); rim[b].append(a)
    for i in range(n):
        if len(rim[i]) == 2: put(i, [i, *rim[i]], [.75, .125, .125])
        elif not near[i] or rim[i]: put(i, [i], [1.])
        else:
            k = len(near[i]); b = (5 / 8 - (3 / 8 + np.cos(2 * np.pi / k) / 4) ** 2) / k; put(i, [i, *near[i]], [1 - k * b] + [b] * k)
    for k, e in edge.items():
        s = side[k]
        if len(s) == 2: put(n + e, [*k, *s], [.375, .375, .125, .125])
        else: put(n + e, k, [.5, .5])
    g = lambda a, b: n + edge[(min(a, b), max(a, b))]
    T = np.array([t for a, b, c_ in F for t in ((a, g(a, b), g(c_, a)), (b, g(b, c_), g(a, b)), (c_, g(c_, a), g(b, c_)), (g(a, b), g(b, c_), g(c_, a)))])
    return sp.csr_matrix((w, (r, c)), (n + len(edge), n)), T


def normals(P, F):
    n = np.zeros_like(P); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for j in range(3): np.add.at(n, F[:, j], f)
    return unit(n)


def outward(P, F, mid):
    """Turn every triangle to face away from the middle."""
    f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); bad = np.einsum('ij,ij->i', f, P[F].mean(1) - mid) < 0
    F = F.copy(); F[bad] = F[bad][:, ::-1]; return F


# ---- skull, jaw underside and neck: a solid seen from the middle of the head
def solid(p):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    up = np.where(y < 128, 49., 62.); skull = (np.abs(x) / 43.5) ** 2.4 + (np.abs(z + 8) / np.where(z > -8, 57., 55.)) ** 2.2 + (np.abs(y - 128) / up) ** 2.3 - 1
    zc = -17 - .10 * (y - 190); neck = np.where((y > 160) & (y < 262), (x / np.interp(y, [185, 212, 232, 262], [36, 32, 34, 42])) ** 2 + ((z - zc) / np.interp(y, [185, 215, 262], [31, 31, 36])) ** 2 - 1, 9.)
    jaw = np.where((y > 150) & (y < 212), (np.abs(x) / np.interp(y, [150, 185, 212], [41, 35, 20])) ** 2.4 + (np.abs(z - 8) / np.interp(y, [150, 200, 212], [22, 26, 24])) ** 2.4 - 1, 9.)
    return np.minimum(np.minimum(skull, neck), jaw)


def march(d):
    r = np.full(len(d), 20.); s = np.arange(20, 118, .5)
    for a in s: r = np.where(solid(MID + d * a) < 0, a, r)
    return r


_grid = None
def reach(d):
    """Distance from the middle to the skin, read off a table made once."""
    global _grid
    if _grid is None:
        a, b = np.meshgrid(np.linspace(0, np.pi, 181), np.linspace(-np.pi, np.pi, 361), indexing='ij'); v = np.stack([np.sin(a) * np.sin(b), -np.cos(a), np.sin(a) * np.cos(b)], -1)
        _grid = gaussian_filter(march(v.reshape(-1, 3)).reshape(a.shape), 1.2, mode=['nearest', 'wrap'])
    return map_coordinates(_grid, [np.degrees(np.arccos(np.clip(-d[:, 1], -1, 1))), np.degrees(np.arctan2(d[:, 0], d[:, 2])) + 180], order=1, mode='nearest')


# ---- how the parts move. Each is worked out from where a point sits on the face
def jaw_weight(P, lips=None):
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; a = np.degrees(np.arctan2(y - 160, z + 12)); m = np.interp(x, [0, 9, 15, 30], [26.4, 27.2, 29.8, 31]); s = np.interp(x, [0, 9, 15, 30, 42], [.9, 1.8, 6, 12, 16])
    w = step(m - s, m + s, a) * step(-26, 14, z) * step(258, 216, y - .35 * z + 8)
    if lips is not None: mid = (x < 11.5) & (y > 178) & (y < 200) & (z > 30); w[mid] = (y[mid] > 185.8) * 1.; w[UP] = 0; w[LOW] = 1; w[[78, 308]] = .42
    return w


def swing(P, w, deg=17.):
    o = np.array([0, 160., -12.]); t = np.radians(deg) * w; q = P - o; c, s = np.cos(t), np.sin(t)
    return np.stack([q[:, 0], q[:, 1] * c + q[:, 2] * s, q[:, 2] * c - q[:, 1] * s], 1) + o + np.outer(w, [0, 1.5, 0]) - P


def shapes(P, Q, balls, coarse):
    """Moves for points P; Q is the measured face. The lids only exist among the measured points."""
    D = {k: np.zeros_like(P) for k in SHAPES}; near = lambda ids, s, sy=None: np.exp(-(((P[:, None, 0] - Q[ids][None, :, 0]) / s) ** 2 + ((P[:, None, 1] - Q[ids][None, :, 1]) / (sy or s)) ** 2).min(1)) * step(0, 20, P[:, 2])
    D['jaw'] = swing(P, jaw_weight(P, coarse or None))
    lid = np.zeros(len(P))
    if coarse:
        for e in EYES: lid[e['ring']] = 1; lid[e['fold']] = .45
    for ids in BROWS:
        sx = np.sign(Q[ids, 0].mean()); w = near(ids, 9, 11) * (1 - lid); inner = np.exp(-((P[:, 0] - sx * 8) / 9) ** 2)
        D['browUp'] += w[:, None] * [0, -5.5, .6]; D['browDown'] += w[:, None] * [0, 1.6, .8] + (w * inner)[:, None] * [-sx * 2.4, 2.2, 1.2]
    up = np.r_[UP, 185, 40, 39, 37, 0, 267, 269, 270, 409]
    for c, sx in ((61, -1), (291, 1)):
        w = near([c], 11, 10); o = near([c, 206 if sx < 0 else 426], 10, 13)
        D['smile'] += near([c, 202 if sx < 0 else 422], 9, 8)[:, None] * [sx * 4.4, -7.2, -1.6] + (o * .5)[:, None] * [sx * .6, -3.4, 2.2]; D['frown'] += w[:, None] * [sx * .6, 4.2, -.4]; D['wide'] += w[:, None] * [sx * 5, 0, -2.2]
        n = 129 if sx < 0 else 358; D['snarl'] += near([n], 8, 9)[:, None] * [sx * 1.2, -3.2, .8]
    D['snarl'] += near(list(up), 5, 4)[:, None] * [0, -3.4, .9] * (1 - jaw_weight(P, coarse or None))[:, None]
    if coarse:
        for e in EYES:                                   # a real smile pushes the lower lids up
            r = e['ring']; [D['smile'].__setitem__(c, D['smile'][c] + .30 * (Q[a] - Q[c])) for a, c in zip(r[1:8], r[:8:-1])]
        for e, b in zip(EYES, balls):
            r = e['ring']; hi, lo = r[1:8], r[:8:-1]
            for i, (a, c) in enumerate(zip(hi, lo)):
                meet = .16 * Q[a] + .84 * Q[c]
                for k in (a, c):
                    v = meet - b[0]; l = np.linalg.norm(v); D['blink'][k] = b[0] + v * max(1, (b[1] + .55) / l) - Q[k]
                D['blink'][e['fold'][i]] = D['blink'][a] * .42
    return D


def inside(poly, p):
    a, b = poly, np.roll(poly, -1, 0); x, y = p[:, :1], p[:, 1:]
    cut = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1] + 1e-12) + a[:, 0]); return cut.sum(1) % 2 == 1


# ---- parts
def ear(sx):
    """A bowl with a rolled rim, standing off the head at the back. Laid out from the profile drawings."""
    A, R = 36, [0, .18, .36, .50, .62, .74, .84, .92, 1., 1.02, .93, .74]; out = [.3, .2, .8, 3.2, 4.6, 3.6, 4.0, 5.6, 5.0, 3.0, 1.0, -3.0]
    th = np.arange(A) * 2 * np.pi / A; V = []
    for k, r in enumerate(R):
        c, s = np.cos(th), np.sin(th); half = np.where(s < 0, 11.6, 9.4 - 2.2 * s); z, y = r * half * c, r * np.where(s < 0, 20., 21.5) * s
        z, y = z - .20 * -y, y                                     # leans back at the top
        front = step(-.1, .9, c); d = out[k] * (1 - .80 * front) + (r * .5 * 6 * np.clip(-c, 0, 1) if k < 10 else 0) + .6
        if k in (0, 1, 2): d = d * (1 - .2 * front)
        V.append(np.stack([sx * (40.5 + d + .02 * y), 147 + y, -18.5 + z], 1))
    V = np.concatenate(V); F = []
    for k in range(len(R) - 1):
        for i in range(A):
            a, b = k * A + i, k * A + (i + 1) % A; F += [(a, b, a + A), (b, b + A, a + A)]
    F = np.array(F); return V, F if sx > 0 else F[:, ::-1]


def ball(c, r, n=14, m=24):
    th = np.linspace(0, np.pi * .62, n); ph = np.arange(m) * 2 * np.pi / m
    V = np.array([[c[0] + r * np.sin(a) * np.cos(b), c[1] + r * np.sin(a) * np.sin(b), c[2] + r * np.cos(a)] for a in th for b in ph])
    F = np.array([t for i in range(n - 1) for j in range(m) for t in ((i * m + j, i * m + (j + 1) % m, i * m + m + j), (i * m + (j + 1) % m, i * m + m + (j + 1) % m, i * m + m + j))])
    uv = np.array([[a / np.pi * np.cos(b), a / np.pi * np.sin(b)] for a in th for b in ph]); return V, F, uv


def teeth(mouth, upper):
    """One bent row. Upper teeth stay with the skull, lower ones go with the jaw."""
    c = mouth.mean(0); n, V, UV = 28, [], []; s = -1 if upper else 1
    for i in range(n + 1):
        t = -1 + 2 * i / n; x = 15.5 * np.sin(t * 1.25) / np.sin(1.25); z = c[2] - 6.4 - 13 * (1 - np.cos(t * 1.25)) / (1 - np.cos(1.25)) - (0 if upper else 1.6)
        for j, (dy, dz) in enumerate(((-(2.4 if upper else -.4) * s, 0), (2.4 * s, .3), (6.6 * s, -.8))): V.append([x, c[1] - .6 + dy, z + dz]); UV.append([i / n, j / 2])
    F = np.array([q for i in range(n) for j in range(2) for q in ((i * 3 + j, i * 3 + 3 + j, i * 3 + j + 1), (i * 3 + 3 + j, i * 3 + 4 + j, i * 3 + j + 1))]); V = np.array(V, float)
    return V, outward(V, F, c - [0, 0, 60]), np.array(UV)


def shirt():
    """The band of shirt between his neck and the coat. It closes the body where the stand-in throat is left out."""
    n = 72; a = np.arange(n) * 2 * np.pi / n; f = (1 + np.cos(a)) / 2; V, T = [], []          # a = 0 is his front
    for t in (0., .10, .35, .7, 1.):                                           # it ends on his chest: 38 forward of the middle, opening a little to his right
        k = t ** 1.1; rx, rz = 39 + 25 * k, 37 + 22 * k; y = (196 + 32 * f ** 1.3) * (1 - t) + 242 * t; x, z = rx * np.sin(a), -20 - k + rz * np.cos(a); V.append(np.stack([x, y, z], 1)); T.append(np.stack([np.where(np.cos(a) > 0, np.clip(np.abs(x + 5 * t) / 54, 0, 1), 1.), np.full(n, t)], 1))
    F = np.array([q for r in range(4) for i in range(n) for q in ((r * n + i, r * n + (i + 1) % n, r * n + n + i), (r * n + (i + 1) % n, r * n + n + (i + 1) % n, r * n + n + i))]); V = np.concatenate(V); return V, outward(V, F, np.array([0, 270., -20])), np.concatenate(T)


# ---- hair: overlapping locks combed the way the drawings comb it
def hairline(P):
    """Above zero inside the hair. Peak in the middle, corners cut back, sideburns in front of the ears."""
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; phi = np.degrees(np.arctan2(x, z + 8))
    line = np.interp(phi, [0, 14, 30, 42, 52, 62, 74, 84, 92, 104, 116, 130, 180], [101, 99, 93, 91, 99, 112, 122, 134, 128, 128, 148, 164, 170])
    return line - y


def volume():
    """How far his hair stands out in every direction, from the outlines of all 60 drawings with the loose spikes ignored."""
    z = np.load(HERE / 'outline.npz'); r = RegularGridInterpolator((z['ys'].astype(float), np.r_[z['phi'], 2 * np.pi].astype(float)), np.c_[z['rad'], z['rad'][:, :1]], bounds_error=False, fill_value=0)
    def far(d):
        base = reach(d); out = base.copy()
        for a in np.arange(40, 100, .5):
            p = MID + d * a; ok = np.hypot(p[:, 0], p[:, 2]) < r(np.stack([p[:, 1], np.arctan2(p[:, 2], p[:, 0]) % (2 * np.pi)], 1)); out = np.where(ok, np.maximum(out, a), out)
        y = MID[1] + d[:, 1] * base; lim = np.interp(y, [150, 172, 182], [30, 9, 3.5]); return base + np.clip(out - base, 3., lim)
    return far


def cap(edge):
    """The mass of the hair: one surface, thin at the hairline, full at the crown."""
    n = 6000; G = np.pi * (3 - 5 ** .5); k = np.arange(n); y = 1 - 2 * (k + .5) / n; q = np.sqrt(1 - y * y); d = np.stack([q * np.cos(G * k), y, q * np.sin(G * k)], 1); base = MID + d * reach(d)[:, None]; line = hairline(base); d, line = d[line > -.5], line[line > -.5]
    T = ConvexHull(d).simplices; e = np.linalg.norm(d[T] - d[T][:, [1, 2, 0]], axis=2).max(1); T = T[e < .14]; N = len(d); r0 = reach(d); r1 = edge(d)
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); M = sp.csr_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (N, N)); M.data[:] = 1; M = sp.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M; up = r1 - r0
    for _ in range(12): up = .5 * up + .5 * (M @ up)
    lift = .5 + up * step(-1, 15, line); P = d * (r0 + lift)[:, None]; return MID + P, outward(MID + P, T, MID)


def locks(edge, seed=5):
    """Loose hair on top of the mass: tufts that break the outline, points at the nape, and the fringe."""
    rng = np.random.default_rng(seed); V, F, UV = [], [], []; n0 = 0
    on = lambda x, y, z: unit(np.array([x, y, z], float) - MID)
    def lay(d, way, length, width, lift, flick=(0, 0, 0), bend=0., seg=10, tone=None, root=.22):
        """A lock from direction d, combed along `way`. lift is height over the hair at root, middle and tip; flick throws the tip."""
        nonlocal n0
        v = d.copy(); w = way.astype(float); pts = []; tone = rng.integers(0, 8) if tone is None else tone
        for i in range(seg):
            t = i / (seg - 1); w = unit(w - v * (w @ v)); q = hairline(MID + v[None] * reach(v[None])[0])[0]; r = reach(v[None])[0] * (1 - step(-8, 12, q)) + edge(v[None])[0] * step(-8, 12, q); p = MID + v * (r + np.interp(t, [0, .4, 1], lift)); pts.append(p); w = unit(w + np.cross(v, w) * bend * .12 + np.array([0, .10 + .1 * t, 0])); v = unit(p + w * length / (seg - 1) - MID)
        t = np.linspace(0, 1, seg); pts = np.array(pts) + np.outer(t ** 2.5, flick); tan = unit(np.gradient(pts, axis=0)); nor = unit(pts - MID); sidev = unit(np.cross(tan, nor)); nor = np.cross(sidev, tan); wd = width * np.interp(t, [0, .3, .65, 1], [root, 1, .72, .02])
        for i in range(seg):
            for j, (a, b) in enumerate(((-1, -.12), (-.45, .14), (.05, .22), (.5, .13), (1, -.12))): V.append(pts[i] + sidev[i] * wd[i] * a * .5 + nor[i] * wd[i] * b); UV.append([(tone + (j / 4) * .94 + .03) / 8, .02 + .96 * t[i]])
        for i in range(seg - 1):
            for j in range(4): a = n0 + i * 5 + j; F.extend([(a, a + 1, a + 5), (a + 1, a + 6, a + 5)])
        n0 += seg * 5
    # the crown, combed back, breaking into points along the outline
    for _ in range(46):
        a = rng.uniform(-1.15, 1.15); b = rng.uniform(-.75, .95); d = unit(np.array([np.sin(a) * .85, -1.0 + .25 * abs(a), -b])); lay(d, np.array([.35 * np.sin(a), .1, -1.]), rng.uniform(32, 48), rng.uniform(6, 10), [-2.2, 1., rng.uniform(1, 5)], unit(np.array([.4 * np.sin(a), -.7, -.6])) * rng.uniform(0, 7), rng.normal(0, .4))
    # sides, swept over and behind the ears
    for sx in (-1, 1):
        for i in range(17): z = rng.uniform(-46, -2); y = rng.uniform(90, 114); lay(on(sx * 42, y, z), np.array([0, .38, -1.]), rng.uniform(30, 42), rng.uniform(5.5, 9), [-2., .8, 1.5], np.array([sx * rng.uniform(0, 3.5), 0, -rng.uniform(0, 3)]), rng.normal(0, .3))
    # the nape: short points turning out over the collar
    for i, a in enumerate(np.linspace(-1.25, 1.25, 26)): lay(on(42 * np.sin(a), 138 + rng.uniform(-14, 8), -8 - 52 * np.cos(a)), np.array([.10 * np.sin(a), 1., .1]), rng.uniform(28, 40), rng.uniform(5, 9), [-2.4, .4, 1.5], np.array([np.sin(a), 0, -np.cos(a)]) * rng.uniform(0, 5), rng.normal(0, .3))
    # the front is pushed up off the brow, then goes back
    for x in np.linspace(-27, 25, 15): lay(on(x + rng.normal(0, 1.2), 95 - 5 * np.cos(x / 13), 36 - .022 * x * x), np.array([x * .02 + rng.normal(0, .12), -.8, -.5]), rng.uniform(28, 40), rng.uniform(10, 14), [.5, 6., 4.], np.array([rng.normal(0, 2), -rng.uniform(2, 8), rng.uniform(-3, 3)]), rng.normal(0, .3))
    # the fringe parts left of the middle: a heavy sweep to his right, two strands down the brow, a hook to his left
    for x, dx, dy, L, W, bend, lift, fl in ((-2, -1.15, .50, 40, 15, .55, (2, 9, 5), (-5, 2, 7)), (-5, -1.0, .75, 47, 15, .45, (2, 9, 4), (-5, 3, 6)), (-8, -.75, .85, 46, 13, .30, (2, 8, 3), (-3, 3, 4)), (-13, -.95, .60, 34, 12, .45, (2, 8, 5), (-7, 1, 8)), (-20, -1.0, .55, 27, 10, .40, (1, 6, 4), (-7, -1, 7)),
                                              (-6, -.38, 1., 45, 11, -.10, (3, 8, 2.5), (0, 3, 2)), (-3, -.18, 1., 40, 10, -.25, (3, 9, 3), (1, 2, 3)), (0, .10, 1., 34, 9, -.35, (3, 9, 3), (2, 1, 4)), (2, .60, .75, 38, 13, -.55, (2, 10, 4), (2, 3, 3)), (6, .95, .55, 34, 13, -.55, (2, 9, 4), (3, 2, 2)), (11, 1.1, .35, 28, 11, -.35, (1, 6, 3), (3, 0, 1)), (17, 1.1, .15, 22, 10, -.2, (.5, 4, 2), (2, 0, 0))):
        lay(on(x, 91 + .008 * x * x, 37 - .02 * x * x), np.array([dx, dy, .35]), L, W, lift, fl, bend, 13, None, .7)
    return np.array(V), np.array(F), np.array(UV)


# ---- all of it
def build():
    z = np.load(HERE / 'measured.npz'); Q, F0 = z['P'][:468].copy(), z['F']; iris = z['P'][468:]
    F0 = outward(Q, F0, MID - [0, 0, 10]); holes = [set(MOUTH)] + [set(e['ring']) for e in EYES]
    F0 = np.array([f for f in F0 if not any(set(f) <= h for h in holes)])
    # his lips are shut in every drawing: bring the two inner edges together
    for a, b in zip(UP, LOW[::-1]): m = (Q[a] + Q[b]) / 2; Q[a] = m + [0, .12, 0]; Q[b] = m - [0, .12, 0]
    A1, F1 = loop(F0, 468); A2, F2 = loop(F1, A1.shape[0]); S = A2 @ A1; ctl = Q.copy()
    for _ in range(6): ctl += .9 * (Q - (S @ ctl)[:468])
    face = S @ ctl; nf = len(face)
    balls = []
    for e in EYES:                       # as far forward as it can sit without pushing through a lid
        r = face[np.linalg.norm(face[:, :2] - Q[e['ring']].mean(0)[:2], axis=1) < 11]; R = 7.4; c = Q[e['ring']].mean(0) + [0, .2, 0]; g = (R + .35) ** 2 - ((r[:, :2] - c[:2]) ** 2).sum(1)
        c[2] = (r[:, 2] - np.sqrt(np.maximum(g, 0)))[g > 4].min(); balls.append((c, R))
    # the rest of the skin: points spread over every other direction, sewn to the edge of the face
    rim = [i for i in range(nf)]; cnt = {}
    for f in F2:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])): k = (min(a, b), max(a, b)); cnt[k] = cnt.get(k, 0) + 1
    edge = {}; [edge.setdefault(a, []).append(b) or edge.setdefault(b, []).append(a) for (a, b), n in cnt.items() if n == 1]
    ring, prev, cur = [OVAL[0]], None, OVAL[0]
    while True:
        nx = [k for k in edge[cur] if k != prev][0]
        if nx == ring[0]: break
        ring.append(nx); prev, cur = cur, nx
    rd = unit(face[ring] - MID); G = np.pi * (3 - 5 ** .5); n = 3600; k = np.arange(n); y = 1 - 2 * (k + .5) / n; q = np.sqrt(1 - y * y); d = np.stack([q * np.cos(G * k), y, q * np.sin(G * k)], 1)
    flat = lambda v: v[:, :2] / (np.linalg.norm(v[:, :2], axis=1, keepdims=True) + 1e-9) * np.arccos(np.clip(v[:, 2:], -1, 1))   # the sphere unrolled from the front
    ov = flat(rd); far = cKDTree(rd).query(d)[0]; d = d[~inside(ov, flat(d)) & (far > .035)]
    r = reach(d); allv = np.concatenate([rd, d]); T = ConvexHull(allv).simplices; T = T[~inside(ov, flat(unit(allv[T].mean(1))))]; T = T[~(T < len(rd)).all(1)]
    # let the skull ease into the measured edge
    N = len(allv); e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); M = sp.csr_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (N, N)); M.data[:] = 1; M = sp.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M
    fix = np.linalg.norm(face[ring] - MID, axis=1); R = np.r_[fix, r]; want = R.copy(); near = np.exp(-(cKDTree(rd).query(allv)[0] / .30) ** 2)
    for _ in range(60): R = np.where(np.arange(N) < len(rd), want, (M @ R) * (.25 + .75 * near) + want * (.75 - .75 * near))
    skull = MID + d * R[len(rd):, None]; ids = np.r_[ring, nf + np.arange(len(d))]; T = ids[T]; skin = np.concatenate([face, skull]); tri = outward(skin, np.concatenate([F2, T]), MID)
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]); M = sp.csr_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(skin),) * 2); M.data[:] = 1; M = sp.diags(1 / np.asarray(M.sum(1)).ravel()) @ M
    soft = np.exp(-(cKDTree(face[ring]).query(skin)[0] / 8) ** 2)[:, None] * .6
    for _ in range(50): skin = skin + soft * (M @ skin - skin)          # no crease where the measured face stops
    # his beard and sideburns stand off the jaw: out to the width the outlines give
    x, y, z = np.abs(skin[:, 0]), skin[:, 1], skin[:, 2]; bush = step(20, 33, x) * step(150, 176, y) * step(216, 200, y) * step(-24, -8, z) * step(34, 20, z); skin = skin + (normals(skin, tri) * [1, .35, .5]) * (4. * bush)[:, None]
    skull = skin[nf:]
    # the lids and lips have thickness: their edges turn in
    parts = [dict(name='skin', V=skin, F=tri)]; Dc = shapes(Q, Q, balls, True); Ds = shapes(skull, Q, balls, False); D = {k: np.concatenate([S @ Dc[k], Ds[k]]) for k in SHAPES}; parts[0]['D'] = D
    def walk(start):
        o, p, c = [start], None, start
        while True:
            nx = [k for k in edge[c] if k != p][0]
            if nx == start: return o
            o.append(nx); p, c = c, nx
    def tuck(start, offs, name):
        o = walk(start); base = skin[o]; c = base.mean(0); V = [base] + [c + (base - c) * [s, s2, 1] + [0, dy, dz] for s, s2, dy, dz in offs]; n = len(o); W = np.concatenate(V); F = np.array([t for k in range(len(offs)) for i in range(n) for t in ((k * n + i, k * n + (i + 1) % n, k * n + n + i), (k * n + (i + 1) % n, k * n + n + (i + 1) % n, k * n + n + i))])
        parts.append(dict(name=name, V=W, F=F, D={k: np.concatenate([D[k][o]] * (len(offs) + 1)) for k in SHAPES}, src=o)); return o
    tuck(78, [(.98, 1, 0, -2.2), (.96, 1, 0, -6), (.9, 2.2, 0, -16), (.35, 2.0, 0, -26)], 'mouth')
    for e in EYES: tuck(e['ring'][0], [(1.0, 1.02, 0, -1.6), (1.06, 1.25, 0, -4.5)], 'lid')
    zero = lambda V: {k: np.zeros_like(V) for k in SHAPES}
    for i, b in enumerate(balls): V, F, uv = ball(*b); parts.append(dict(name=f'eye{i}', V=V, F=outward(V, F, b[0]), uv=uv, D=zero(V)))
    for u in (True, False):
        V, F, uv = teeth(Q[MOUTH], u); D_ = zero(V)
        if not u: D_['jaw'] = swing(V, np.ones(len(V)))
        parts.append(dict(name='teeth', V=V, F=F, uv=uv, D=D_))
    for sx in (-1, 1): V, F = ear(sx); parts.append(dict(name='ear', V=V, F=F, D=zero(V)))
    V, F, uv = shirt(); parts.append(dict(name='shirt', V=V, F=F, uv=uv, D=zero(V)))
    edge = volume(); V, F = cap(edge); parts.append(dict(name='cap', V=V, F=F, D=zero(V))); V, F, uv = locks(edge); parts.append(dict(name='hair', V=V, F=F, uv=uv, D=zero(V)))
    return parts, balls


if __name__ == '__main__':
    parts, balls = build(); print([(p['name'], len(p['V']), len(p['F'])) for p in parts]); print('eyes', balls)
