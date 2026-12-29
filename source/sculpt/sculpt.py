"""Thomas's head as real geometry: face, skull, ears, neck, eyes, teeth and hair, with the shapes that move it.

Units are the page's own (one unit = one pixel of the head drawings), x right, y down, z forward.
measured.npz holds 478 points of his face solved from the drawings (see measure.py).
"""
import os, numpy as np, scipy.sparse as sp
from scipy.spatial import ConvexHull, cKDTree
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import RegularGridInterpolator, CubicSpline
from pathlib import Path

HERE = Path(__file__).parent
MID = np.array([0., 150., -8.])            # everything but the ears and hair is one skin seen from here
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
MOUTH = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
UP, LOW = MOUTH[1:10], MOUTH[11:]
EYES = [dict(ring=[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7], fold=[247, 30, 29, 27, 28, 56, 190], iris=468),
        dict(ring=[263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249], fold=[467, 260, 259, 257, 258, 286, 414], iris=473)]
BROWS = [[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]]
INK = os.environ.get('LOOK') == 'ink'          # the look from Thomas's newer drawings, see repaint.py
LIDS = .16                                  # how far shut his eyes are at rest
HALF = {-1: .22, 1: 1.}                                 # his smile is a half one: his left corner lifts, the right barely stirs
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


def forehead(P):
    """How much further forward his forehead is drawn than it was measured: a heavy round mass that runs under the hair. The hair in front of it moves out with it."""
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; return 9.4 * np.exp(-((y - 109) / np.where(y < 109, 24., 19.)) ** 2) * step(50, 16, x) * step(4, 34, z) + 2.2 * np.exp(-((y - 125) / 8.5) ** 2) * step(44, 14, x) * step(8, 34, z)          # and rounded, not dished, above the brow


DRAWN = os.environ.get('THOMAS') != 'heavy'          # brow and nose on the drawn line, in the drawn shapes: Skylar's choice. THOMAS=heavy gives the version before it
TRIM = np.array([[96, 0], [108, 1.6], [120, 2.2], [132, 3.], [138, 3.], [142, 4.9], [146, 4.1], [150, 0], [154, 1.7], [158, 3.3], [163, 5.2], [167, 4.6], [171, 1.6], [173.5, 1.4], [177, 1.], [180, 0]], float)          # height on his head, and how far the heavy version stands past the drawn profiles there
def trim(P):
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; t = np.interp(y, TRIM[:, 0], TRIM[:, 1]); up = step(149, 144, y)
    return t * (up * step(46, 14, x) * step(4, 34, z) + (1 - up) * step(20, 11, x) * np.clip((z - 34) / 20, 0, 1.1))


def fuller(P):
    """His outline in the drawings stands further out than the measured points do: a shelf of brow, and a deeper, rounder beard. His two drawn profiles disagree; this follows his right one (frame 196), the heavier."""
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; o = np.zeros_like(P); face = step(8, 30, z)
    ridge = 143.8 - 4.6 * np.exp(-((x - 18.5) / 9.5) ** 2); o[:, 2] += 12.0 * np.exp(-((y - ridge) / np.where(y < ridge, 14., 3.2)) ** 2) * step(42, 9, x) * face          # the shelf, hard underneath. It arches over the eye and stops above the lids: carry the upper lid out with it and the eye sinks into a hole, black from the side
    o[:, 2] += forehead(P) + step(13, 4, x) * step(36, 46, z) * (4.4 * np.exp(-((y - 150) / 3.6) ** 2) + 5.0 * np.exp(-((y - 157) / 7) ** 2) + 6.9 * np.exp(-((y - 167.5) / 7.5) ** 2))          # forehead, and a nose that isn't dished
    o[:, 2] -= 2.6 * np.exp(-((x - 18.5) / 8) ** 2 - ((y - 154) / 6) ** 2) * face          # the eye sits deep under it
    chin = step(183, 200, y) * step(226, 212, y) * step(34, 16, x) * step(-2, 24, z); o[:, 2] += 4.0 * chin + 1.9 * np.exp(-((y - 204) / 6.5) ** 2) * step(24, 6, x) * step(0, 24, z) + 1.6 * step(202, 209, y) * step(226, 214, y) * step(32, 14, x) * step(0, 24, z) + .5 * np.exp(-((y - 193) / 5.) ** 2) * step(24, 8, x) * step(20, 34, z); o[:, 1] += 2.6 * step(204, 211, y) * step(232, 216, y) * step(38, 22, x) * step(-14, 0, z) * step(34, 20, z); o[:, 1] += 2.8 * step(192, 206, y) * step(230, 214, y) * step(40, 20, x) * step(-10, 20, z)
    side = np.exp(-((y - 184) / 21) ** 2) * step(14, 30, x) * step(-26, -8, z) * step(218, 206, y); o[:, 0] += np.sign(P[:, 0]) * 1.0 * side; o[:, 2] += 3.0 * side * face          # cheek and jaw
    if DRAWN: o[:, 2] -= trim(P)
    o[:, 2] -= np.interp(y, [186, 190, 194, 198, 202, 206, 210], [0, 1.3, 2.7, 2.4, 1.3, .7, 0]) * step(30, 10, x) * step(12, 30, z); o[:, 1] += 1.6 * step(203, 212, y) * step(228, 216, y) * step(30, 10, x) * step(8, 26, z)          # a dip under the lip and a chin that rounds under, as both profiles draw it: not a flat front with a corner
    return P + o


def settle(P, D):
    """After the paint is on: the brow sits lower, the nose is broader and was broken once, the lids are heavier. The paint goes along with the skin. Returns the new points, and how much blink is used up."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; o = D['browDown'] * .12          # the drawn brows are already low and nearly straight: pulling them down further bent them into a scowl
    nose = np.exp(-((y - 166) / 11) ** 2) * step(21, 13, np.abs(x)) * step(44, 54, z); bridge = np.exp(-((y - 155) / 5.5) ** 2) * step(13, 4, np.abs(x)) * step(38, 48, z)
    o[:, 0] += x * (.05 if DRAWN else .20) * nose + x * .30 * np.exp(-((y - 155) / 8) ** 2) * step(16, 9, np.abs(x)) * step(36, 46, z) + .5 * bridge - .7 * np.exp(-((y - 168) / 6) ** 2) * step(16, 6, np.abs(x)) * step(50, 58, z); o[:, 2] += (.6 if DRAWN else 1.8) * bridge
    shut = np.where(x < 0, .17, .14); return P + o + D['blink'] * shut[:, None], shut


BROAD = np.array([[66, 0], [76, 2.2], [87, 4.2], [98, 5.6], [110, 6.4], [122, 6.0], [138, 5.6], [160, 5.8], [180, 5.6], [190, 5.8], [198, 6.2], [205, 5.8], [212, 3.4], [220, 1.0], [228, 0]], float)          # height on his head, and how far each side goes out there
def broad(P):
    """Skylar: his face looks a little narrow. Scaled so the eyes match, the new close-up is drawn about a tenth wider than he was from ear to ear and across the sideburns, while eyes, cheeks, mouth and chin agree. So only the sides go out, taking paint, ears and hair along.
    Then: the front of his face tapers in. The width stopped at the mouth. It runs on down the jaw now, which keeps the square jaw he had before the repaint. The front of his cheeks stays put: seen from three-quarter it already meets the turning clip, and any more reads as puffy.
    Then, on a marked-up picture: the taper is above his eyes. Drawn, and before the repaint, he is as wide at the top of his forehead as at his eyes; he lost 7% there and more toward the crown. So temples, forehead and crown go out as well."""
    x, y, z = P.T; a = np.abs(x); o = P.copy(); low = 1 - step(206, 214, y) * step(4, -10, z)          # his neck stays as it is
    o[:, 0] += np.sign(x) * np.interp(y, BROAD[:, 0], BROAD[:, 1]) * step(np.interp(y, [84, 104, 134, 150, 180, 205], [6, 16, 20, 27, 27, 15]), np.interp(y, [84, 104, 134, 150, 180, 205], [32, 38, 40, 45, 40, 32]), a) * (.45 + .55 * step(-80, -30, z)) * (1 - .85 * step(158, 182, y) * step(-6, -24, z)) * low          # the locks at his collar stay close
    return o


CLOSE = 610.                                # the page is walked up to: about how far off the eye is, in these units, when his face is what you look at
def closeup(P, wide=.55, tall=.35):
    """The drawings are flat, as if seen from far off. The page's eye stands a step away, which shrinks whatever lies further back than his face: sideburns, jaw, ears and crown. Give a third of the crown's height back and half the width: all of it, on top of the hair's own additions, made his head a third taller than drawn beside his body."""
    P = broad(P) if INK else P; x, y, z = P.T; g = np.clip(44 - z, 0, 72) / CLOSE; o = P.copy(); o[:, 0] = x * (1 + wide * g * step(236, 204, y)); o[:, 1] = y - np.clip(128 - y, 0, None) * tall * g; return o


def spread(P):
    """His eyes a little wider apart, from Skylar's notes. Sideways only: they stay as deep under the brow."""
    x, y, z = P.T; o = P.copy(); o[:, 0] += 1.3 * np.tanh(x / 8) * np.exp(-((y - 150) / 9) ** 2) * step(42, 30, np.abs(x)) * step(6, 24, z); return o


def flare(P):
    """His forehead opens outward from the ends of the brows to the temples, from Skylar's notes. Drawn from the front it is about 1.28 times as wide as his two eyes; the head measured 1.15, and read as a block. The brow, eyes and ears stay; the hair and the painted sideburn go out with the skin."""
    x, y, z = P.T; o = P.copy(); o[:, 0] += 2.6 * np.sign(x) * step(12, 36, np.abs(x)) * step(145, 121, y) * (1 - .5 * step(100, 72, y)); return o


def topheavy(P):
    """The hair is drawn a little wider than the jaw under it, and lies closer to the skull than the outlines alone gave. Only the hair moves; it eases out above the ears."""
    x, y, z = P.T; g = step(132, 98, y); o = P.copy(); o[:, 0] *= 1 + .02 * g; o[:, 0] += 5. * step(34, 60, -x) * step(150, 136, y) * step(-30, 0, z) + 3. * step(22, 44, x) * step(142, 116, y) * step(-60, -20, z); o[:, 1] -= 3. * step(100, 82, y) * step(-22, 4, z) * step(52, 34, z); o[:, 2] -= 2.6 * g * step(0, -36, z); a = np.abs(o[:, 0]); lim = np.interp(y, [70, 90, 110, 140], [30, 37, 41, 43]); o[:, 0] = np.sign(o[:, 0]) * np.where(a > lim, lim + (a - lim) * .5, a)
    r = np.hypot(z + 6, y - 128) + 1e-6; k = 1 - 9. * np.exp(-((np.degrees(np.arctan2(128 - y, -z - 6)) - 40) / 24) ** 2) * step(30, 50, r) / r; o[:, 1] += (y - 128) * (k - 1); o[:, 2] += (z + 6) * (k - 1); return o          # head on, the drawn hair hugs his head: about 47 units out each side at the widest


def nape(P):
    """Behind, the drawn hair falls straight from the back of his head into the collar. The outlines alone swelled out over the collar and cut in under it, which read as a bob. Both rows are half-widths and depths read off the full-body turn at the heights in Y."""
    Y = [84, 100, 116, 132, 140, 148, 156, 164, 172, 180, 190]; x, y, z = P.T; o = P.copy()
    back = np.interp(y, Y, [54, 65, 71, 75, 75.5, 75.5, 75.5, 75, 73, 69, 66]) / np.interp(y, Y, [51, 65, 71, 76, 79, 81.5, 79, 71, 62, 53, 50]); side = np.interp(y, Y, [45, 54, 57, 58.5, 57.5, 56.5, 54.5, 53, 49, 45, 44]) / np.interp(y, Y, [45, 52, 54, 56, 53.5, 52, 50, 49.5, 42, 36, 36])
    k = step(-14, -46, z); o[:, 2] = -10 + (z + 10) * (1 + ((back * 1. - 1) * 1.15) * k); o[:, 0] = x * (1 + (side - 1) * step(-18, -40, z)); return o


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
    if lips is not None: mid = (x < 11.5) & (y > 178) & (y < 200) & (z > 30); w[mid] = (y[mid] > 185.8) * 1.; w[UP] = [.17, .05, 0, 0, 0, 0, 0, .05, .17]; w[LOW] = [.70, .90, .98, 1, 1, 1, .98, .90, .70]; w[[78, 308]] = .42
    return w


def swing(P, w, deg=7.):
    o = np.array([0, 160., -12.]); t = np.radians(deg) * w; q = P - o; c, s = np.cos(t), np.sin(t)
    return np.stack([q[:, 0], q[:, 1] * c + q[:, 2] * s, q[:, 2] * c - q[:, 1] * s], 1) + o + np.outer(w, [0, 1.5, 0]) - P


def shapes(P, Q, balls, coarse):
    """Moves for points P; Q is the measured face. The lids only exist among the measured points."""
    D = {k: np.zeros_like(P) for k in SHAPES}; near = lambda ids, s, sy=None: np.exp(-(((P[:, None, 0] - Q[ids][None, :, 0]) / s) ** 2 + ((P[:, None, 1] - Q[ids][None, :, 1]) / (sy or s)) ** 2).min(1)) * step(0, 20, P[:, 2])
    D['jaw'] = swing(P, jaw_weight(P, coarse or None)) * np.interp(P[:, 1], [188, 198, 210], [1., .72, .5])[:, None]          # the lip drops, the chin only follows half way: his face doesn't get longer
    D['jaw'] += near([17, 84, 314, 85, 315], 7, 3.2)[:, None] * [0, -.9, 1.8]          # the lower lip stays heavy as it drops
    lid = np.zeros(len(P))
    if coarse:
        for e in EYES: lid[e['ring']] = 1; lid[e['fold']] = .45
    for ids in BROWS:
        sx = np.sign(Q[ids, 0].mean()); w = near(ids, 9, 11) * (1 - lid); inner = np.exp(-((P[:, 0] - sx * 8) / 9) ** 2)
        D['browUp'] += (w * step(Q[EYES[0]['ring'], 1].mean(), Q[EYES[0]['ring'], 1].mean() - 4, P[:, 1]))[:, None] * [0, -3.7, .5]; D['browDown'] += w[:, None] * [0, 1.6, .8] + (w * inner)[:, None] * [-sx * 2.4, 2.2, 1.2]
    up = np.r_[UP, 185, 40, 39, 37, 0, 267, 269, 270, 409]
    for c, sx in ((61, -1), (291, 1)):
        w = near([c], 11, 10); o = near([c, 206 if sx < 0 else 426], 10, 13)
        k = HALF[sx]; D['smile'] += k * (near([c, 202 if sx < 0 else 422], 12, 10)[:, None] * [sx * 3.0, -4.2, -1.5] + (o * .7)[:, None] * [sx * .6, -3.4, 2.2]); D['frown'] += w[:, None] * [sx * .6, 4.2, -.4]; D['wide'] += w[:, None] * [sx * 5, 0, -2.2]
        n = 129 if sx < 0 else 358; D['snarl'] += near([n], 8, 9)[:, None] * [sx * 1.0, -2.6, .8]
    D['snarl'] += near(list(up), 5, 4)[:, None] * [0, -1.1, .5] * (1 - jaw_weight(P, coarse or None))[:, None]
    if coarse:
        for e, k in zip(EYES, (HALF[-1], HALF[1])):      # a real smile pushes the lower lid up, on the side that smiles
            r = e['ring']; D['browUp'][r[1:8]] += [0, -.8, 0]; [D['smile'].__setitem__(c, D['smile'][c] + .18 * k * (Q[a] - Q[c])) for a, c in zip(r[1:8], r[:8:-1])]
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
        c, s = np.cos(th), np.sin(th); half = np.where(s < 0, 11., 8.9 - 2.1 * s); z, y = r * half * c, r * np.where(s < 0, 18.4, 17.2) * s
        z, y = z - .20 * -y, y                                     # leans back at the top
        front = step(-.1, .9, c); d = .72 * out[k] * (1 - .80 * front) + (r * .5 * 6 * np.clip(-c, 0, 1) if k < 10 else 0) + .6 - 2.4 * step(.35, .95, c) * step(.7, .95, r)
        if k in (0, 1, 2): d = d * (1 - .2 * front)
        V.append(np.stack([sx * (41.5 + 1.25 * d + .02 * y + .30 * np.clip(-6 - z, 0, 20)), 147 + y, -17.5 + z], 1))          # they stand clear of the head: drawn from the front, about 98 units across
    V = np.concatenate(V); F = []
    for k in range(len(R) - 1):
        for i in range(A):
            a, b = k * A + i, k * A + (i + 1) % A; F += [(a, b, a + A), (b, b + A, a + A)]
    F = np.array(F); return V, F if sx > 0 else F[:, ::-1]


def seat(p, rim, skin, behind=.9):
    """A round ball only meets his lids in the middle: from the side you looked past it into a black hole. Bring the front of it up to just behind the lids. It stands still from then on, and a glance slides the paint instead."""
    V = p['V']; mx = rim[:, 0].mean(); lay = lambda x: np.stack([np.ones_like(x), x - mx, (x - mx) ** 2], 1); fit = np.linalg.lstsq(lay(rim[:, 0]), rim[:, 2], rcond=None)[0]
    lo, hi = rim.min(0), rim.max(0); off = np.hypot(np.clip(np.maximum(lo[0] - V[:, 0], V[:, 0] - hi[0]), 0, None), np.clip(np.maximum(lo[1] - V[:, 1], V[:, 1] - hi[1]), 0, None))
    to = lay(np.clip(V[:, 0], lo[0], hi[0])) @ fit - behind - .45 * off ** 1.3
    for n, s in enumerate(skin):                       # never through the lids, open, shut or smiling
        s = s[(np.abs(s[:, 0] - mx) < 20) & (np.abs(s[:, 1] - rim[:, 1].mean()) < 16) & (s[:, 2] > 10)]; d, i = cKDTree(s[:, :2]).query(V[:, :2], 6); w = 1 / (d + .15) ** 2; q = (w * s[i, 2]).sum(1) / w.sum(1) - behind; to = np.minimum(to, q if n < 4 else np.where((V[:, 1] > rim[:, 1].mean() + .9) | (off > .1), q, 99))          # raised brows only drag the skin under the eye
    g = np.exp(-((V[:, None, :2] - V[None, :, :2]) ** 2).sum(2) / 5.) * (off < 6); to = np.minimum(to + .35, (g @ to) / (g.sum(1) + 1e-9))          # smooth, or the iris comes out crooked
    V[:, 2] = np.maximum(V[:, 2], np.where(off < 6, to, -99)); p['uv'] = np.clip(p['uv'], -.60, .60)


def ball(c, r, n=22, m=32):
    th = np.linspace(0, np.pi * .62, n); ph = np.arange(m) * 2 * np.pi / m
    V = np.array([[c[0] + r * np.sin(a) * np.cos(b), c[1] + r * np.sin(a) * np.sin(b), c[2] + r * np.cos(a)] for a in th for b in ph])
    F = np.array([t for i in range(n - 1) for j in range(m) for t in ((i * m + j, i * m + (j + 1) % m, i * m + m + j), (i * m + (j + 1) % m, i * m + m + (j + 1) % m, i * m + m + j))])
    uv = np.array([[a / np.pi * np.cos(b), a / np.pi * np.sin(b)] for a in th for b in ph]); return V, F, uv


def teeth(mouth, upper):
    """One bent row. Upper teeth stay with the skull, lower ones go with the jaw."""
    c = mouth.mean(0); n, V, UV = 28, [], []; s = -1 if upper else 1
    for i in range(n + 1):
        t = -1 + 2 * i / n; x = 15.5 * np.sin(t * 1.25) / np.sin(1.25); z = c[2] - 6.4 - 13 * (1 - np.cos(t * 1.25)) / (1 - np.cos(1.25)) - (0 if upper else 1.6)
        for j, (dy, dz) in enumerate(((-(2.4 if upper else -.4) * s, 0), (2.4 * s, .3), (6.6 * s, -.8))): V.append([x, c[1] - .6 + dy + (0 if upper else 2.6), z + dz]); UV.append([i / n, j / 2])
    F = np.array([q for i in range(n) for j in range(2) for q in ((i * 3 + j, i * 3 + 3 + j, i * 3 + j + 1), (i * 3 + 3 + j, i * 3 + 4 + j, i * 3 + j + 1))]); V = np.array(V, float)
    return V, outward(V, F, c - [0, 0, 60]), np.array(UV)


THROAT_X = -4.5          # his body stands this far to the side of his head's middle
CHEST = ([-50, -35, -20, 0, 20, 35, 50], [40.3, 39.8, 38.8, 37.2, 35.4, 33.2, 31.7])          # how far forward his chest is where the band lands on it, 238 down


def chest(x, y):
    return np.interp(x, *CHEST) + .29 * np.clip(y - 238, 0, None)


OPEN = ([238, 246, 257, 266], [24, 20.5, 9.5, .6])          # half the width of his open shirt, by height


def chest_front(x, y):
    """Where the front of his chest really is, read off the body: the throat lies on it all the way down into the V of his shirt."""
    return np.interp(x, np.arange(-32, 33, 8), [42.3, 42., 41.4, 40.9, 40.3, 39.4, 38.7, 37.6, 36.2]) + np.interp(y, [234, 238, 242, 246, 250, 254, 258, 262, 266, 270], [-3.7, -2.7, -1.5, -.6, 0, .55, .95, 2., 3.5, 5.1])


def shirt():
    """His throat, in one piece from under the jaw to the point of his open shirt. The body's stand-in throat is left out, and the V of skin painted on its chest lies hidden under this one. At the sides and behind it dips into the shirt."""
    n = 120; a = np.arange(n) * 2 * np.pi / n; f = (1 + np.cos(a)) / 2; V = []; T = np.r_[np.linspace(0, .86, 14), 1.]          # a = 0 is his front
    for t in T:
        k = t ** 1.1; rx, rz = 35 + 23 * k, 31.5 + 27 * k; y = (194 + 12 * f ** 1.3) * (1 - t) + 243 * t; x, z = rx * np.sin(a), -20 - k + rz * np.cos(a); w = step(.1, .6, np.cos(a)) * step(.3, .86, t); inner = step(30, 24, np.abs(x)); most = np.interp(y, [214, 224, 243], [60, 39, 30]) + 30 * step(8, -14, z); mid = THROAT_X * step(212, 245, y); x = mid + np.clip(x - mid, -most, most); z = z * (1 - w) + (chest_front(x, y) + (1. if t < .9 else -2.5 + 3.5 * inner)) * w; V.append(np.stack([x, y, z], 1))
    m = 13; edge = V[-1][np.arange(-m, m + 1)]; rows = 7          # the V: the same columns run on, closing to a point
    for r in range(1, rows + 1):
        y = 243 + 23. * r / rows; half = np.interp(y, *OPEN) + 1.; x = edge[:, 0] / np.abs(edge[:, 0]).max() * half + THROAT_X * step(236, 250, y); V.append(np.stack([x, np.full(len(x), y), chest_front(x, y) + 1.], 1))
    R = len(T); F = [q for r in range(R - 1) for i in range(n) for q in ((r * n + i, r * n + (i + 1) % n, r * n + n + i), (r * n + (i + 1) % n, r * n + n + (i + 1) % n, r * n + n + i))]; c = 2 * m + 1; up = (R - 1) * n + np.arange(-m, m + 1) % n; up = np.where(np.arange(-m, m + 1) < 0, (R - 1) * n + n + np.arange(-m, m + 1), (R - 1) * n + np.arange(-m, m + 1))
    for r in range(rows): lo = R * n + r * c + np.arange(c); F += [q for i in range(c - 1) for q in ((up[i], up[i + 1], lo[i]), (up[i + 1], lo[i + 1], lo[i]))]; up = lo
    V = np.concatenate(V); return V, outward(V, np.array(F), np.array([0, 262., -40]))


def twist(P, name):
    """How much of a point stays with his chest when he turns his head: nothing under the jaw, all of it at the collar bones, and an even twist between. The skin of the neck and the throat over it share it, so there is no ring where one slides on the other."""
    x, y, z = P.T; k = step(198, 246, y)
    if name == 'skin': k = k * step(46, 36, np.hypot(x, z + 19)) * (y > 198)          # his chin hangs lower than the top of the throat, but it is all head
    else: k = 1 - (1 - k) * (1 - step(24, 34, np.abs(x - THROAT_X * .5)) * step(212, 230, y))          # out under the shirt collar it lies still, or it comes through the cloth
    return k


def collar(sx):
    """One side of his shirt collar: from the nape, over the side of the neck, down to its point on the chest."""
    top = np.array([[0, 197, -57], [24, 197, -48], [37, 199, -22], [37, 204, 0], [31.5, 213, 19], [25, 226, 32], [19.5, 240, 39.5]], float); low = np.array([[0, 214, -62], [27, 215, -54], [46, 219, -26], [47, 226, 4], [44, 236, 27], [40, 248, 40], [34, 261, 45.5]], float); t = np.linspace(0, 1, 7); s = np.linspace(0, 1, 28); A, B = CubicSpline(t, top)(s), CubicSpline(t, low)(s); V = []
    for r, out in ((0, 0.), (.12, 1.6), (.5, 2.2), (1., 1.4), (.98, -.4)): p = A * (1 - r) + B * r; o = unit(p * [1, 0, 1] - [0, 0, -20]); V.append(p + o * out)
    V = np.concatenate(V) * [sx, 1, 1]; m = 28; x = V[:, 0]; V[:, 0] += -4.5 * step(212, 245, V[:, 1]); V[:, 2] = np.where(V[:, 2] > 15, np.maximum(V[:, 2], chest(V[:, 0], V[:, 1]) + 1.2 * step(15, 30, V[:, 2])), V[:, 2])
    F = np.array([q for r in range(4) for i in range(m - 1) for q in ((r * m + i, r * m + i + 1, r * m + m + i), (r * m + i + 1, r * m + m + i + 1, r * m + m + i))]); return V, F if sx < 0 else F[:, ::-1]


# ---- hair: overlapping locks combed the way the drawings comb it
def hairline(P):
    """Above zero inside the hair. Peak in the middle, corners cut back, sideburns in front of the ears."""
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; phi = np.degrees(np.arctan2(x, z + 8))
    line = np.interp(phi, [0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 74, 84, 92, 104, 116, 130, 180], [115, 111, 107, 103, 100, 97, 95, 94, 95, 99, 105, 113, 122, 134, 128, 128, 148, 164, 170])
    return line - y


def volume():
    """How far his hair stands out in every direction: the drawn outline of its mass from 43 sides of the turning clip (outline.py)."""
    g = gaussian_filter(np.load(HERE / 'spikes.npz')['mass'].astype(float), 1.6, mode=['nearest', 'wrap'])
    def far(d):
        base = reach(d); out = map_coordinates(g, [np.degrees(np.arccos(np.clip(-d[:, 1], -1, 1))), np.degrees(np.arctan2(d[:, 0], d[:, 2])) + 180], order=1, mode='nearest')
        y = MID[1] + d[:, 1] * base; return base + np.clip(out - base, 3., np.interp(y, [142, 160, 174], [30, 10, 3]))          # low down his coat hides it
    return far


def cap(edge):
    """The mass of the hair: one surface, thin at the hairline, full at the crown."""
    n = 9000; G = np.pi * (3 - 5 ** .5); k = np.arange(n); y = 1 - 2 * (k + .5) / n; q = np.sqrt(1 - y * y); d = np.stack([q * np.cos(G * k), y, q * np.sin(G * k)], 1); base = MID + d * reach(d)[:, None]; line = hairline(base); d, line = d[line > -.5], line[line > -.5]
    T = ConvexHull(d).simplices; e = np.linalg.norm(d[T] - d[T][:, [1, 2, 0]], axis=2).max(1); T = T[e < .12]; N = len(d); r0 = reach(d); r1 = edge(d)
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); M = sp.csr_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (N, N)); M.data[:] = 1; M = sp.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M; up = r1 - r0
    for _ in range(5): up = .5 * up + .5 * (M @ up)
    phi = np.arctan2(d[:, 0], d[:, 2]); lump = 1.0 * np.sin(phi * 5 + 1.3 + d[:, 1] * 4) * np.sin(d[:, 1] * 7 + phi * 2) + .5 * np.sin(phi * 11 + d[:, 1] * 9); up = up + (2.5 * step(-.45, -.85, d[:, 1]) + np.maximum(lump, -1.2)) * step(6, 24, line) * step(.12, -.15, d[:, 1])          # crown height, uneven as drawn, so it never rounds off
    ahead = step(48, 20, np.degrees(np.abs(np.arctan2(d[:, 0], d[:, 2])))); lift = .5 + up * step(-1, 15 - 10 * ahead, line); P = d * (r0 + lift)[:, None]; P = MID + P; P[:, 2] += forehead(P); return P, outward(P, T, MID)


# Each clump below is a real one. Its tip, and most of its line, was found by marking it in two or three of the clip's drawings (front, 45 degrees either side, profile) and solving for the
# one place in space that fits them all; they agree to about 2.5 units. Points run root to tip; then width.
CLUMPS = [
    ([(-6, 95, 46), (-12, 101, 53), (-16, 110, 52.5), (-17, 120, 53), (-13, 131, 52)], 9),                       # the curl left of the peak
    ([(9, 92, 44), (17, 98, 53), (21.5, 108, 56), (21, 120, 57.5), (16, 132, 58)], 9.5),                         # the hook right of it
    ([(16, 92, 42), (23, 99, 50), (26.5, 110, 53), (25, 124, 54)], 5.5),                                         # its thin partner
    ([(-6, 91, 45), (-26, 92, 43), (-42, 98, 36), (-52, 107, 32), (-57, 121, 27)], 17),                          # the sweep to his right, three points of it
    ([(-6, 93, 48), (-26, 95, 49), (-40, 106, 45), (-49, 119, 41), (-52, 134, 39)], 16),
    ([(-6, 88, 40), (-30, 88, 37), (-47, 96, 31), (-57, 102, 30), (-60.5, 113, 31)], 14),
    ([(-20, 94, 42), (-37, 103, 38), (-47, 114, 34), (-52, 128, 29), (-52.5, 141, 27)], 13),
    ([(-3, 104, 48), (-1, 100, 57), (2, 95, 62), (7, 91, 62), (14, 88, 57)], 7),                                  # the front, thrown up and back
    ([(-3, 101, 48), (-5, 108, 52), (-4, 114, 49), (-3, 119, 44.5)], 12),                                        # the peak itself
    ([(-12, 80, 22), (-15, 75, 10), (-20, 71, -2)], 10)]
# his right temple: broad locks running from the crown down into the sweep above, so the front hangs from the mass, not in front of it
TEMPLE = [([(-18, 77, 2), (-31, 81, 18), (-43, 89, 30), (-51, 100, 32), (-55, 114, 29)], 17), ([(-26, 78, -10), (-41, 84, 8), (-50, 94, 22), (-55, 107, 26), (-56, 123, 25)], 18), ([(-38, 81, -18), (-49, 90, 0), (-54, 104, 13), (-56, 119, 19), (-54, 134, 21)], 18), ([(-45, 94, -18), (-51, 105, -4), (-53, 119, 6), (-51, 134, 12)], 16)]
# loose strands hanging behind his ears, from the full-body drawing: his left side; the right is the same, turned over and uneven
STRANDS = [([(43, 114, -37), (51, 124, -40), (55, 134, -41), (60, 143, -39)], 8), ([(42, 106, -40), (51, 113, -45), (56, 122, -47), (64, 131, -46)], 7)]          # two more hung past his ears; head on they were wires below the lobes
# the front mass: broad locks thrown up from the peak, then lying back along the crown. Heights over the hair's own surface follow in locks()
SWEPT = [([(-1, 105, 47), (1, 97, 56), (3, 86, 50), (6, 76, 30), (8, 70, 8), (8, 66, -14)], 15), ([(3, 104, 47), (10, 96, 52), (14, 86, 44), (18, 77, 26), (20, 72, 6), (20, 70, -12)], 14), ([(-4, 105, 47), (-9, 96, 55), (-12, 85, 48), (-13, 76, 28), (-13, 71, 6), (-12, 68, -14)], 15),
         ([(-5, 103, 47), (-17, 93, 51), (-24, 85, 41), (-29, 79, 24), (-32, 76, 4), (-34, 76, -14)], 15), ([(6, 103, 46), (18, 94, 47), (25, 86, 36), (30, 81, 18), (34, 80, 0), (36, 82, -18)], 13), ([(-6, 98, 46), (-26, 92, 45), (-37, 87, 30), (-43, 86, 12), (-46, 88, -8)], 15)]

# the strongest spikes behind, placed by hand so that from the back and from either pure side something always breaks the outline: two on his right, one on his left, one on the crown
FLICKS = [([(-22, 84, -34), (-33, 81, -43), (-43, 80, -50), (-52, 80, -54)], 13), ([(-32, 108, -36), (-45, 109, -44), (-54, 113, -49), (-63, 119, -51)], 12.5), ([(30, 99, -40), (41, 98, -48), (49, 101, -54), (55, 107, -58)], 12)]          # three more stood up at the crown and the nape, as drawn; Skylar wants the back smooth

# where on the crown (across, front to back), how far it leans out, stands up and lies back, and its width
CROWN = [(-7, 34, -9, 10, 6, 7), (12, 30, 12, 12, 9, 7.5), (-22, 25, -15, 9, 10, 7.5), (27, 21, 14, 9, 8, 7), (3, 12, 6, 9, 14, 8), (-15, 2, -13, 9, 18, 8.5), (18, -3, 13, 5, 14, 7.5), (-33, 3, -13, 4, 11, 7), (34, -4, 14, 7, 11, 7.5),
         (4, -20, 7, 11, 21, 9.5), (-22, -24, -12, 5, 14, 8), (22, -30, 12, 10, 19, 9), (-6, -44, -8, 9, 19, 9.5)]

def locks(edge, seed=5):
    """The loose clumps: closed, flattened horns that taper to a point."""
    rng = np.random.default_rng(seed); V, F, UV = [], [], []; n0 = 0
    def horn(pts, width, thick=.24, seg=14, tone=None):
        nonlocal n0
        pts = np.array(pts, float); k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]; t = np.linspace(0, 1, seg); p = CubicSpline(k / k[-1], pts)(t); tan = unit(np.gradient(p, axis=0)); nor = unit(p - np.array([0, 128., -6])); side = unit(np.cross(tan, nor)); nor = np.cross(side, tan); nor *= np.sign(np.einsum('ij,ij->i', nor, p - [0, 128., -6]))[:, None]
        w = width * np.interp(t, [0, .25, .6, .85, 1], [.8, 1, .84, .42, .02] if tone != -8 else [1.1, 1, .66, .32, .02]); tone = rng.integers(0, 7) if tone is None else tone; a = np.arange(8) * np.pi / 4; u = np.array([1, .75, .5, .25, 0, .25, .5, .75])
        for i in range(seg):
            for j in range(8): V.append(p[i] + side[i] * w[i] * .5 * np.cos(a[j]) + nor[i] * w[i] * thick * np.sin(a[j]) * (1 if a[j] < np.pi else .6)); UV.append([(tone + u[j] * .94 + .03) / 8, .02 + .96 * t[i]])
        f = np.array([q for i in range(seg - 1) for j in range(8) for q in ((n0 + i * 8 + j, n0 + i * 8 + (j + 1) % 8, n0 + i * 8 + 8 + j), (n0 + i * 8 + (j + 1) % 8, n0 + i * 8 + 8 + (j + 1) % 8, n0 + i * 8 + 8 + j))]); g = np.array(V); c = p[(f[:, 0] - n0) // 8]
        nrm = np.cross(g[f[:, 1]] - g[f[:, 0]], g[f[:, 2]] - g[f[:, 0]]); bad = np.einsum('ij,ij->i', nrm, g[f].mean(1) - c) < 0; f[bad] = f[bad][:, ::-1]; F.extend(f.tolist()); n0 += seg * 8
    def lie(pts, z):
        """Behind his ears the locks lie down on the mass and only their ends lift off it: standing up they read as stray tufts."""
        q = np.array(pts, float) - MID; r = np.linalg.norm(q, axis=1); d = q / r[:, None]; most = edge(d) + np.array([.6, 1.2, 2.2]); k = step(26, 8, z); return MID + d * (r * (1 - k) + np.minimum(r, most) * k)[:, None]
    for p, w in [] if INK else SWEPT:
        q = np.array(p, float); v = q - MID; d = unit(v); far = np.linalg.norm(v, axis=1); top = edge(d); k = np.arange(len(q)); q = MID + d * np.where(k < 2, far, top + np.interp(k, [2, 3, 4, 5], [4.5, 2, .6, -2]))[:, None]; horn(q, w, .2, 18, -9)          # -9: painted with the drawn hair at that spot, so the mass reads as one
    for p, w in [] if INK else CLUMPS:          # both profiles show the front ones hanging further forward than the marks solved to; from the front nothing changes
        q = np.array(p, float); q[:, 2] += (6.5 if q[-1, 0] < 5 else -2.5) * step(44, 53, q[:, 2]) * step(98, 112, q[:, 1]) * step(34, 22, np.abs(q[:, 0])); horn(q, w)
    z = np.load(HERE / 'spikes.npz'); size = np.linalg.norm(z['P'][:, 3] - z['P'][:, 0], axis=1) * z['w'] ** .5; strong = []
    for i in np.argsort(-size):          # the biggest behind and on the crown, well apart: these carry the outline from the side and back
        if len(strong) < 9 and z['P'][i, 0, 2] < 12 and z['P'][i, 3, 1] < 142 and not (z['P'][i, 0, 1] < 88 and z['P'][i, 0, 2] > -14) and not (z['P'][i, 0, 1] > 108 and z['P'][i, 0, 2] > -34) and all(np.linalg.norm(z['P'][i, 0] - z['P'][j, 0]) > 22 for j in strong): strong.append(i)
    for i, ((base, a, b, tip), w, f) in enumerate(zip(z['P'].astype(float), z['w'], z['f'])):          # each spike the drawings show against the sky, rooted back in the mass it leaves
        if base[1] > 112 and base[2] > -24: continue          # over his ear and sideburn: from the side it was a gray blade across them
        if tip[2] > 45 and abs(tip[0]) < 15 and tip[1] < 90: continue          # from the front it stood on his head like a leaf
        if INK and (base[2] > -4 or base[1] > 118): continue          # there the drawn wisps do this
        if base[2] > 38 and tip[1] > 78: continue          # his front, where the hand-solved clumps already are
        if base[2] < 10: g = 1.15 if tip[1] > 150 else 1.75 if 105 < f < 170 and w > 2.6 else 1.4; g *= 1 - .22 * step(112, 98, base[1]); w = w * (1.35 if g > 1.5 and tip[1] > 96 else 1); a, b, tip = (base + (q - base) * g for q in (a, b, tip))          # a shade longer than drawn: each is a thin blade here and only shows whole from one side
        top = step(108, 94, base[1]) * step(62, 48, base[2]) * np.linalg.norm(tip - base); a, b, tip = (q + np.array([0, .22, -.75]) * top * t for q, t in ((a, .15), (b, .5), (tip, 1.)))          # on the crown they lie back the way it is combed, not up like thorns
        if i in strong and not INK: g = (21 - 5 * step(112, 98, base[1])) / max(np.linalg.norm(tip - base), 6); g = max(g, 1); a, b, tip = (base + (q - base) * g for q in (a, b, tip)); w = 7.
        L = np.linalg.norm(tip - base); way = (a - base) / (np.linalg.norm(a - base) + 1e-9); root = []
        for t in (1.7, .8): v = base - way * min(L, 14) * t * .7 - MID; r = np.linalg.norm(v); root.append(MID + v / r * min(r, edge((v / r)[None])[0] - (2.6 if t > 1 else .8)))
        if min(hairline(np.array(root))) < 3: v = base + [0, 0, -6] - MID; root = [base * .5 + (MID + v * (1 - 2.5 / np.linalg.norm(v))) * .5]          # never rooted in bare skin
        if base[2] < 26: a, b, tip = lie((a, b, tip), base[2])
        horn([*root, base, a, b, tip], np.clip(w * 2.3, 6., 14.), .22, 9, -9)
    for p, w in [] if INK else FLICKS: horn([p[0], *lie(p[1:], p[0][2])], w, .22, 10, -9)
    for p, w in [] if INK else TEMPLE: horn(p, w, .22, 14, -9)
    for sx in (1, -1):
        for n, (p, w) in enumerate(STRANDS): horn(np.array(p) * [sx, 1, 1] + [0, 3 * (sx < 0) * (-1) ** n, 0], w, .22, 10)
    for row, (e0, e1, n, w) in enumerate(((58, 6, 7, 20), (34, -10, 9, 17), (16, -20, 11, 14), (6, -29, 13, 11))):          # the back, combed down from the crown in three layers of broad overlapping locks painted as one mass, the lowest flicking out over his collar
        for i in range(n):
            a = np.radians(180 + ((i + .5 * (row % 2)) / (n - 1 + .5 * (row % 2)) - .5) * (116 - 3 * row) + rng.uniform(-6, 6)); el = np.radians(np.linspace(e0, e1 + rng.uniform(-11, 11), 5)); a = a + np.linspace(0, 1, 5) ** 1.5 * rng.choice([-1, 1]) * rng.uniform(.12, .30); q = np.stack([np.cos(el) * np.sin(a), -np.sin(el), np.cos(el) * np.cos(a)], 1); horn(MID + q * (edge(q) + np.array([-3, .1, .6, .9, .9 if INK else 2.6 + .9 * row]))[:, None], w * rng.uniform(.8, 1.15), .10, 12, -9)
    for x, z, lean, up, back, w in [q for q in CROWN if q[1] > 5 and not INK]:          # sharp hooks that break the top of his head from every side, thrown up and back as they are drawn
        up, back = up * (1 - .55 * step(4, -16, z)), back * (1 - .35 * step(4, -16, z))
        v = unit(np.array([x, 58., z]) - MID); b = MID + v * (edge(v[None])[0] - 2.); horn([b + [-lean * .4, 5., 20], b + [-lean * .15, .5, 7], b + [lean * .3, -up * .55, -back * .5], b + [lean * .6, -up * .9, -back * 1.35]], w * 1.15, .20, 12, -8)
    V = np.array(V); v = V - MID; r = np.linalg.norm(v, axis=1); most = edge(v / r[:, None]) + 1.5 + 2.2 * step(104, 124, V[:, 1]); V = MID + v * (np.where(r > most, most + (r - most) * (1 - (.75 - .3 * step(104, 124, V[:, 1])) * step(18, 0, V[:, 2])), r) / r)[:, None]          # nothing behind his ears stands more than a little off the mass
    V = list(V); top = unit(np.array([2., 66., -30.]) - MID); g = np.pi * (3 - 5 ** .5)          # the drawn finish: short points fanning out from the crown over the top and back, close to his head, and ragged ends where it meets the collar
    for i in range(230):
        h = 1 - 1.62 * (i + .5) / 170; c = np.sqrt(max(1 - h * h, 0)); d = unit(np.array([c * np.cos(g * i), -h, c * np.sin(g * i)]) + rng.normal(0, .05, 3)) if i < 170 else unit(top + rng.normal(0, .27, 3)); b = MID + d * edge(d[None])[0]; x, y, z = b
        if z > 34 or z > -8 and y > 102 or np.abs(x) > 26 and z > 4: continue
        if INK and (z > -12 or y > 112): continue          # from the front these stood on his crown like blocks; the drawn wisps are there
        away = np.degrees(np.arccos(np.clip(d @ top, -1, 1))); t = d - top * (d @ top); t = unit(t - d * (t @ d) + [0, 0, -.25 * step(40, 10, away)] + rng.normal(0, .20, 3)); low = step(118, 146, y); up = np.interp(away, [0, 22, 45, 80], [10., 9., 5., 3.6]) * rng.uniform(.55, 1.25) + low; L = np.interp(away, [0, 25, 60], [15., 17., 16.]) * rng.uniform(.8, 1.2) + 4 * low; bend = np.cross(d, t) * rng.normal(0, 2.2)
        if INK: up *= 1 - .7 * step(80, 112, y)
        path = [b - t * L * .6 - d * 2.2, b - t * L * .1 + d * .1, b + t * L * .45 + d * up * .30 + bend * .4, b + t * L + d * up + bend]
        for k in (2, 3): q = path[k] - MID; r = np.linalg.norm(q); far = edge((q / r)[None])[0]; path[k] = MID + q / r * max(min(r, far + up), far + .3 * up)
        if y > 124 and (path[0][1] > path[3][1] or path[0][2] > -40): continue          # those rooted low point up and forward, across the bare side of his neck
        if path[3][1] > 171 or np.abs(path[3][0]) > 32 and path[3][1] > 116 and path[3][2] > -36: continue          # over the collar the ends read as drips, and across his ear as cuts
        horn(path, rng.uniform(5., 8.) * (.7 if INK else 1), .2, 6, -9)
    if INK:          # as drawn: hair lies over the tops of his ears, and behind them it falls close to his neck into the collar
        for sx in (1, -1):
            for z0, y1, w in ((-2, 139, 9), (-9, 143, 10), (-16, 142, 10), (-23, 146, 10), (-30, 152, 11)):
                p = np.array([[sx * 40, 116, z0 + 3], [sx * 46, 124, z0 - 1], [sx * 46, 133, z0 - 6], [sx * 46, y1, z0 - 11.]]); d = unit(p[:3] - MID); p[:3] = MID + d * (edge(d) + np.array([-1.5, .4, .9]))[:, None]; p[:, 0] = sx * np.maximum(np.abs(p[:, 0]), [0, 0, 47.5, 49.5]); horn(p + np.outer([0, .3, .7, 1], [0, rng.uniform(-3, 2), rng.uniform(-3, 3)]), w * rng.uniform(.6, 1.05), .13, 10)
            for z0, y1, w in ((-31, 172, 11), (-37, 178, 12), (-43, 180, 12), (-50, 181, 12)):
                p = np.array([[sx * 44, 138, z0], [sx * 44, 150, z0 - 1], [sx * 43, 162, z0 + 1], [sx * 40, y1, z0 + 3.]]); d = unit(p[:3] - MID); p[:3] = MID + d * (edge(d) + np.array([-2, .3, .6]))[:, None]; p[3, 0] = sx * min(abs(p[2, 0]) - 1.5, 44); p[3, 2] = p[2, 2] + rng.uniform(-3, 4); p[3, 1] += rng.uniform(-6, 3); horn(p, w * rng.uniform(.65, 1.05), .13, 10)
    V = np.array(V); V[:, 2] += forehead(V - [0, 0, 6]); return V, np.array(F), np.array(UV)


def bristles(P, F, D, seed=8):
    """His sideburns and beard end in short hairs in every drawing, so the edge of his face is never a smooth line. Fine hairs, rooted in the skin and moving with it. Each one wears the paint and the light of the spot it grows from, so it only shows at his outline and never as a scale on his cheek."""
    rng = np.random.default_rng(seed); N = normals(P, F); x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; ok = np.flatnonzero((x > np.interp(y, [140, 170, 190, 212], [41, 39, 32, 20])) & (y > 146) & (y < 213) & (z > -7) & (z < 17) & (np.abs(N[:, 2]) < .42)); pick = []          # only where the edge is, seen from the front: over the cheek they look like scales
    for i in rng.permutation(ok):
        if all(((P[i] - P[j]) ** 2).sum() > 9. for j in pick): pick.append(i)
    V, T, src = [], [], []
    for i in pick:
        if INK and src: continue          # the drawn beard has its own ragged edge; from the side these lay on it like scraps
        n = N[i]; way = unit(n * .34 + [0, .95, -.10] + rng.normal(0, .16, 3)); side = unit(np.cross(way, n)); L = rng.uniform(3.5, 7.5); w = rng.uniform(.45, .95); b = P[i] - n * .5; k = len(V); V += [b - side * w, b + side * w, b + n * .8, b + way * L]; T += [(k, k + 1, k + 3), (k + 1, k + 2, k + 3), (k + 2, k, k + 3), (k, k + 2, k + 1)]; src += [i] * 4
    V, T = np.array(V), np.array(T); mid = V.reshape(-1, 4, 3).mean(1)[T[:, 0] // 4]; f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); bad = np.einsum('ij,ij->i', f, V[T].mean(1) - mid) < 0; T[bad] = T[bad][:, ::-1]
    return V, T, np.tile([7.5 / 8, .4], (len(V), 1)), {k: D[k][src] for k in D}, np.array(src)


# ---- all of it
def build():
    z = np.load(HERE / 'measured.npz'); Q, F0 = fuller(z['P'][:468]), z['F']
    F0 = outward(Q, F0, MID - [0, 0, 10]); holes = [set(MOUTH)] + [set(e['ring']) for e in EYES]
    F0 = np.array([f for f in F0 if not any(set(f) <= h for h in holes)])
    # his lips are shut in every drawing: bring the two inner edges together
    for a, b in zip(UP, LOW[::-1]): m = (Q[a] + Q[b]) / 2; Q[a] = m + [0, .12, 0]; Q[b] = m - [0, .12, 0]
    A1, F1 = loop(F0, 468); A2, F2 = loop(F1, A1.shape[0]); S = A2 @ A1; ctl = Q.copy()
    for _ in range(6): ctl += .9 * (Q - (S @ ctl)[:468])
    face = S @ ctl; nf = len(face)
    balls, gaze = [], []
    for e in EYES:                       # as far forward as it can sit without pushing through a lid
        rim = Q[e['ring']]; m = rim.mean(0) + [0, .2, 0]; r = face[np.linalg.norm(face[:, :2] - m[:2], axis=1) < 11]; best = None
        for R in np.arange(8., 13.1, .5):                 # his lids slope back toward the ear: a ball a little nearer the nose fills them right to the corner, so there is an eye to see from the side
            for dx in np.arange(0, 5.1, .5):
                c = m - [np.sign(m[0]) * dx, 0, 0]; far = R ** 2 - ((rim[:, :2] - c[:2]) ** 2).sum(1)
                if far.min() < 2: continue
                g = (R + .25) ** 2 - ((r[:, :2] - c[:2]) ** 2).sum(1); c[2] = (r[:, 2] - np.sqrt(np.maximum(g, 0)))[g > 4].min(); gap = (rim[:, 2] - c[2] - np.sqrt(far)).mean()
                if best is None or gap < best[0]: best = (gap, c, R)
        balls.append(best[1:]); gaze.append(m[0])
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
    skull = MID + d * R[len(rd):, None]; pale = cKDTree(rd).query(d)[0]; skull = skull + (fuller(skull) - skull) * step(.0, .12, pale)[:, None]; ids = np.r_[ring, nf + np.arange(len(d))]; T = ids[T]; skin = np.concatenate([face, skull]); tri = outward(skin, np.concatenate([F2, T]), MID)
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]); M = sp.csr_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(skin),) * 2); M.data[:] = 1; M = sp.diags(1 / np.asarray(M.sum(1)).ravel()) @ M
    soft = np.exp(-(cKDTree(face[ring]).query(skin)[0] / 8) ** 2)[:, None] * .6
    for _ in range(50): skin = skin + soft * (M @ skin - skin)          # no crease where the measured face stops
    x, y, z = np.abs(skin[:, 0]), skin[:, 1], skin[:, 2]; hollow = (step(26, 34, x) * step(110, 122, y) * step(162, 150, y) * step(-6, 6, z) * .7)[:, None]
    for _ in range(80): skin = skin + hollow * (M @ skin - skin)          # flat temples: the least dent there comes out as a hard-edged stain in stepped light
    # his beard and sideburns stand off the jaw: out to the width the outlines give
    x, y, z = np.abs(skin[:, 0]), skin[:, 1], skin[:, 2]; bush = step(20, 33, x) * step(150, 176, y) * step(216, 200, y) * step(-24, -8, z) * step(34, 20, z); skin = skin + (normals(skin, tri) * [1, .35, .5]) * (1.8 * bush)[:, None]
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
    tuck(78, [(.98, 1, 0, -2.2), (.96, 1, 0, -6), (.9, 2.2, 0, -16), (.35, 2.0, 0, -26), (0, 0, 0, -27)], 'mouth')
    for e in EYES: tuck(e['ring'][0], [(1.0, 1.02, 0, -1.6), (1.06, 1.25, 0, -4.5)], 'lid')
    zero = lambda V: {k: np.zeros_like(V) for k in SHAPES}
    for i, b in enumerate(balls): V, F, uv = ball(*b); k = 1.26 * b[1] / 7.4; uv = uv * k - [np.arcsin((gaze[i] - b[0][0]) / b[1]) / np.pi * k, 0]; parts.append(dict(name=f'eye{i}', V=V, F=outward(V, F, b[0]), uv=uv, turn=.75 * k / np.pi, D=zero(V)))
    for u in (True, False):
        V, F, uv = teeth(Q[MOUTH], u); D_ = zero(V)
        if not u: D_['jaw'] = swing(V, np.ones(len(V)))
        parts.append(dict(name='teeth', V=V, F=F, uv=uv, D=D_))
    for sx in (-1, 1): V, F = ear(sx); V = np.stack([sx * (41.5 + (np.abs(V[:, 0]) - 41.5) * .58), V[:, 1] * .9 + 17.9, V[:, 2]], 1) if INK else V; parts.append(dict(name='ear', V=V, F=F, D=zero(V)))
    V, F = shirt(); parts.append(dict(name='shirt', V=V, F=F, D=zero(V)))
    for sx in (-1, 1): V, F = collar(sx); parts.append(dict(name='collar', V=V, F=F, D=zero(V)))
    edge = volume(); V, F = cap(edge); parts.append(dict(name='cap', V=V, F=F, D=zero(V))); V, F, uv = locks(edge); W, T, tuv, WD, src = bristles(skin, tri, D); Z_ = zero(V); parts.append(dict(name='hair', V=np.r_[V, W], F=np.r_[F, T + len(V)], uv=np.r_[uv, tuv], D={k: np.r_[Z_[k], WD[k]] for k in SHAPES}, root=np.r_[np.full(len(V), -1), src]))
    for p in parts:                      # his lids hang low in every drawing: that is his rest, not wide open
        b = p['D']['blink']; p['V'] = p['V'] + LIDS * b; b = p['D']['blink'] = b * (1 - LIDS); p['U'] = p['V']          # U: where the paint is put on
    for p in parts:
        if p['name'] in ('skin', 'lid', 'mouth'):
            p['V'], shut = settle(p['V'], p['D']); p['D']['blink'] = p['D']['blink'] * (1 - shut)[:, None]
        if p['name'] in ('skin', 'lid'): p['V'] = spread(p['V'])
        if p['name'][:3] == 'eye': b = balls[int(p['name'][3])][0]; way = spread(b[None] + [0, 0, 12])[0] - b - [0, 0, 12]; p['V'] = p['V'] + way; b += way          # the whole ball goes, and the point it turns about
        if p['name'] in ('cap', 'hair'): p['V'] = nape(topheavy(p['V']))
        if p['name'] not in ('shirt', 'collar'): p['V'] = closeup(flare(p['V']))
    skin = parts[0]['V']
    for p in parts:
        if p['name'][:3] == 'eye': seat(p, skin[EYES[int(p['name'][3])]['ring']], [skin, skin + parts[0]['D']['blink'], skin + parts[0]['D']['smile'], skin + parts[0]['D']['smile'] + .5 * parts[0]['D']['blink'], skin + parts[0]['D']['browUp'], skin + .5 * parts[0]['D']['browUp']])
    return parts, balls


if __name__ == '__main__':
    parts, balls = build(); print([(p['name'], len(p['V']), len(p['F'])) for p in parts]); print('eyes', balls)
