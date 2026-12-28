"""sculpt.py: Herrin's head as real geometry. Same way of building as Thomas's (source/sculpt/sculpt.py), measured from Herrin's own drawings.

Units are the close-up clip's pixels: x to the viewer's right, y down, z toward the viewer.
  face    478 measured points, smoothed into a surface with holes for the eyes and mouth
  skull   everything else his skin covers, from skin.py, sewn to the edge of the face
  hair, beard, moustache, brows   solid clumps that follow the drawn strands (flow.py)"""
from math import comb
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, label, map_coordinates
from scipy.spatial import ConvexHull, cKDTree

from depth import project
from skin import FACE, MID, NA, NE, angles, rays

OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
MOUTH = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
UP, LOW = MOUTH[1:10], MOUTH[11:]
EYES = [dict(ring=[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7], iris=468),
        dict(ring=[263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249], iris=473)]
BROWS = [[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]]
CROWN = 318.                                                         # from the middle of his head up to the top of it
CENTER = 9.                                                          # the middle of his face stands this far off the axis he turns on
# how far forward his outline reaches on each level, the same in both drawn profiles to within 3
PROFILE = np.array([[240, 248], [270, 249], [300, 252], [330, 262], [345, 262], [360, 257], [390, 274], [420, 289], [450, 304], [465, 300]], float)
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def loop(F, n):
    """One round of Loop subdivision: a matrix from old points to new ones, and the new triangles."""
    edge, side = {}, {}
    for f in F:
        for a, b, c in ((f[0], f[1], f[2]), (f[1], f[2], f[0]), (f[2], f[0], f[1])):
            k = (min(a, b), max(a, b))
            edge.setdefault(k, len(edge))
            side.setdefault(k, []).append(c)
    r, c, w = [], [], []

    def put(i, js, ws):
        r.extend([i] * len(js))
        c.extend(js)
        w.extend(ws)
    near, rim = [set() for _ in range(n)], [[] for _ in range(n)]
    for (a, b), s in side.items():
        near[a].add(b)
        near[b].add(a)
        if len(s) == 1:
            rim[a].append(b)
            rim[b].append(a)
    for i in range(n):
        if len(rim[i]) == 2:
            put(i, [i, *rim[i]], [.75, .125, .125])
        elif not near[i] or rim[i]:
            put(i, [i], [1.])
        else:
            k = len(near[i])
            b = (5 / 8 - (3 / 8 + np.cos(2 * np.pi / k) / 4) ** 2) / k
            put(i, [i, *near[i]], [1 - k * b] + [b] * k)
    for k, e in edge.items():
        s = side[k]
        put(n + e, [*k, *s] if len(s) == 2 else k, [.375, .375, .125, .125] if len(s) == 2 else [.5, .5])
    g = lambda a, b: n + edge[(min(a, b), max(a, b))]
    T = np.array([t for a, b, d in F for t in ((a, g(a, b), g(d, a)), (b, g(b, d), g(a, b)), (d, g(d, a), g(b, d)), (g(a, b), g(b, d), g(d, a)))])
    return sp.csr_matrix((w, (r, c)), (n + len(edge), n)), T


def normals(P, F):
    n = np.zeros_like(P)
    f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for j in range(3):
        np.add.at(n, F[:, j], f)
    return unit(n)


def outward(P, F, mid):
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    bad = (np.cross(b - a, c - a) * ((a + b + c) / 3 - mid)).sum(1) < 0
    F = F.copy()
    F[bad] = F[bad][:, ::-1]
    return F


def average(F, n):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    M = sp.csr_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))
    M.data[:] = 1
    return sp.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M


class Map:
    """The measured skin, what grows on it and which way."""
    def __init__(self):
        f = np.load(FACE / 'flow.npz')
        self.U = rays()
        R = np.load(FACE / 'skin.npz')['R']
        wrap = ('nearest', 'wrap')
        # no drawing in the turn looks down on his crown: round it over from what shows at its edge
        el = (np.arange(NE) + .5) * 180 / NE - 90
        top, edge = el < -56, int(np.argmax(el > -56))
        ring = gaussian_filter(R[edge:edge + 6].mean(0), 14, mode='wrap')
        t = ((el[top] + 90) / 34)[:, None]
        R[top] = CROWN + (ring - CROWN) * t ** 2 * (1.6 - .6 * t)
        self.fine = gaussian_filter(R, 1.6, mode=wrap)
        self.R = gaussian_filter(R, 6, mode=wrap)
        c = f['color']
        self.color = c
        self.D = f['D']
        a = (np.arange(NA) + .5) * 360 / NA - 180
        self.e, self.a = np.meshgrid((np.arange(NE) + .5) * 180 / NE - 90, a, indexing='ij')
        red = c[..., 2] / (c[..., 0] + 8)
        gray = (red < 1.22) & (c.sum(-1) > 0) | (self.e < -42)                    # his skin sits at 1.35 to 1.45, his hair under 1.1
        P = MID + self.U * self.fine[..., None]
        x, y = np.abs(P[..., 0] - CENTER), P[..., 1]
        front = np.abs(self.a) < 78
        beard = gray & front & (y > np.interp(x, [0, 60, 110, 150, 175], [468, 474, 466, 360, 330])) & (np.abs(self.a) < np.interp(self.e, [5, 25, 40, 50, 62], [84, 84, 77, 66, 46])) & (self.e < 62)
        hair = gray & ~beard & (y < np.interp(np.abs(self.a), [70, 100, 180], [330, 590, 590]))
        round_ear = lambda a, b: ((P[..., 2] - EAR['z'] + 6) / a) ** 2 + ((y - EAR['y'] + 4) / b) ** 2 < 1
        ear = round_ear(66, 94)
        hair &= ~(front & (y > 335)) & ~ear & ~(front & (x < 125) & (y > 262))
        beard &= ~round_ear(48, 78)
        clean = lambda m, k: self.main(gaussian_filter(m.astype(float), k, mode=wrap) > .5)
        self.hair, self.beard = clean(hair, 1.5), clean(beard, 1.5)
        # where the drawings disagree about a strand, the way his hair is combed decides
        N = f['N']
        prior = np.stack([combed(p) if h else hang(p) for p, h in zip(P.reshape(-1, 3), self.hair.ravel())]).reshape(P.shape)
        prior -= N * (prior * N).sum(-1, keepdims=True)
        prior = unit(prior)
        D = self.D * np.sign((self.D * prior).sum(-1) + 1e-9)[..., None]
        w = step(.12, .45, f['sure'])[..., None] * np.where(self.e < -50, 0, 1)[..., None] * np.where(self.hair & (np.abs(self.a) < 78) & (self.e > -46), .25, 1)[..., None]
        D = D * w + prior * (1 - w)
        self.D = unit(gaussian_filter(D, (2.5, 2.5, 0), mode=('nearest', 'wrap', 'nearest')))

    @staticmethod
    def main(m):
        """The largest patch only; the map wraps round at the back of his head."""
        n, _ = label(np.concatenate([m, m], 1))
        half = m.shape[1]
        k = np.bincount(n.ravel())
        k[0] = 0
        big = n == k.argmax()
        return big[:, :half] | big[:, half:]

    def at(self, img, p, order=1):
        a, e, _ = angles(p - MID)
        q = [(e + 90) / 180 * NE - .5, np.mod((a + 180) / 360 * NA - .5, NA)]
        pad = np.concatenate([img, img[:, :2]], 1)
        return map_coordinates(pad.astype(float), q, order=order, mode='nearest')

    def on(self, p, up=0.):
        d = unit(p - MID)
        return MID + d * (self.at(self.R, p) + up)[:, None]


def neck(y):
    """Middle and half width, side to side and front to back, of the neck on level y."""
    return (np.interp(y, [380, 560, 700, 800], [-55, -52, -30, -10]), np.interp(y, [380, 520, 640, 740, 800], [118, 116, 117, 126, 150]), np.interp(y, [380, 560, 680, 800], [100, 104, 108, 122]))


def reach(d, m):
    """How far from the middle his bare skin lies: the measured skin, let in under hair and beard, and the neck coming out below."""
    p = MID + d
    r = m.at(m.R, p)
    hair = m.at(gaussian_filter(m.hair.astype(float), 2, mode=('nearest', 'wrap')), p)
    beard = m.at(gaussian_filter(m.beard.astype(float), 2, mode=('nearest', 'wrap')), p)
    r = r - 14 * hair - 10 * beard
    a, e, _ = angles(d)
    low = step(20, 44, e) * step(60, 95, np.abs(a)) + step(44, 58, e) * (1 - step(60, 95, np.abs(a)))
    q = np.arange(60, 460, 4.)
    pts = MID + d[:, None] * q[:, None]
    zc, w, t = neck(pts[..., 1])
    ins = ((pts[..., 0] - 2) / w) ** 2 + ((pts[..., 2] - zc) / t) ** 2 < 1
    n = q[np.where(ins.any(1), ins.shape[1] - 1 - np.argmax(ins[:, ::-1], 1), 0)]
    return r * (1 - low) + np.minimum(n, 430) * low


def face_points():
    z = np.load(FACE / 'points.npz')
    Q, F = z['P'].copy(), z['F'].copy()
    x, y = np.abs(Q[:, 0] - CENTER), Q[:, 1]
    ridge = Q[(x < 14) & (y < 475)]
    ridge = ridge[np.argsort(ridge[:, 1])]
    short = np.interp(y, PROFILE[:, 0], PROFILE[:, 1]) - np.interp(y, ridge[:, 1], ridge[:, 2])          # out to the drawn profile
    Q[:, 2] += np.clip(short, -2, 16) * step(62, 14, x) * step(488, 462, y)
    # across and down, the head-on drawing alone decides
    c = np.load(FACE / 'cameras.npz')
    cam, dc, yc = c['cam'][0], float(c['dc']), float(c['yc'])
    at = z['at'][0]
    ok = np.isfinite(at).all(1)
    for _ in range(12):
        miss = at - project(cam, Q, dc, yc)
        Q[ok, :2] += miss[ok]
    return Q, F


def sphere_points(n):
    k = np.arange(n)
    y = 1 - 2 * (k + .5) / n
    q, g = np.sqrt(1 - y * y), np.pi * (3 - 5 ** .5)
    return np.stack([q * np.cos(g * k), y, q * np.sin(g * k)], 1)


def inside(poly, p):
    x, y = p[:, 0], p[:, 1]
    o = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, 0)):
        o ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0)
    return o


def bare(m):
    """Face and skull as one skin."""
    Q, F0 = face_points()
    Q = Q[:468]
    F0 = F0[(F0 < 468).all(1)]
    F0 = F0 if (np.cross(Q[F0[:, 1]] - Q[F0[:, 0]], Q[F0[:, 2]] - Q[F0[:, 0]])[:, 2]).sum() > 0 else F0[:, ::-1]          # they already agree with each other
    holes = [set(MOUTH)] + [set(e['ring']) for e in EYES]
    F0 = np.array([f for f in F0 if not any(set(f) <= h for h in holes)])
    for e in EYES:                                                   # one even curve round each eye; the finder's depths there are rough
        o = np.array(e['ring'])
        lay = lambda q: np.stack([np.ones(len(q)), q[:, 0] - mid[0], (q[:, 0] - mid[0]) ** 2 / 40, q[:, 1] - mid[1]], 1)
        mid = Q[o].mean(0)
        Q[o, 2] = lay(Q[o]) @ np.linalg.lstsq(lay(Q[o]), Q[o, 2], rcond=None)[0]
    o = np.array(MOUTH)
    mid = Q[o].mean(0)
    Q[o, 2] = np.polyval(np.polyfit(Q[o, 0] - mid[0], Q[o, 2], 2), Q[o, 0] - mid[0])
    for a, b in zip(UP, LOW[::-1]):                                  # his lips are shut in every drawing
        c = (Q[a] + Q[b]) / 2
        Q[a], Q[b] = c - [0, .3, 0], c + [0, .3, 0]
    A1, F1 = loop(F0, 468)
    A2, F2 = loop(F1, A1.shape[0])
    S = A2 @ A1
    ctl = Q.copy()
    for _ in range(6):
        ctl += .9 * (Q - (S @ ctl)[:468])
    face = S @ ctl
    nf = len(face)
    # finer relief the points are too few to carry: cheekbone, the hollow under it, the fold beside the nose
    a, e, r = angles(face - MID)
    rel = m.at(m.fine - gaussian_filter(m.fine, 9, mode=('nearest', 'wrap')), face)
    x, y = np.abs(face[:, 0] - CENTER), face[:, 1]
    keep = step(40, 62, x) * step(385, 410, y) * step(500, 470, y) * step(150, 128, x)
    face = face + unit(face - MID) * (np.clip(rel, -7, 7) * .8 * keep)[:, None]
    count, edge = {}, {}
    for f in F2:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            count[(min(a, b), max(a, b))] = count.get((min(a, b), max(a, b)), 0) + 1
    for (a, b), n in count.items():
        if n == 1:
            edge.setdefault(a, []).append(b)
            edge.setdefault(b, []).append(a)

    def walk(start):
        o, prev, cur = [start], None, start
        while True:
            nx = [k for k in edge[cur] if k != prev][0]
            if nx == start:
                return o
            o.append(nx)
            prev, cur = cur, nx
    ring = walk(OVAL[0])
    rd = unit(face[ring] - MID)
    d = sphere_points(9000)
    flat = lambda v: v[:, :2] / (np.linalg.norm(v[:, :2], axis=1, keepdims=True) + 1e-9) * np.arccos(np.clip(v[:, 2:], -1, 1))
    ov = flat(rd)
    d = d[~inside(ov, flat(d)) & (cKDTree(rd).query(d)[0] > .022)]
    allv = np.concatenate([rd, d])
    T = ConvexHull(allv).simplices
    T = T[~inside(ov, flat(unit(allv[T].mean(1))))]
    want = np.r_[np.linalg.norm(face[ring] - MID, axis=1), reach(d, m)]
    M, rim = average(T, len(allv)), np.arange(len(allv)) < len(rd)
    near = np.exp(-(cKDTree(rd).query(allv)[0] / .22) ** 2)
    R = want.copy()
    for _ in range(80):
        R = np.where(rim, want, (M @ R) * (.15 + .85 * near) + want * (.85 - .85 * near))
    skin = np.concatenate([face, MID + d * R[len(rd):, None]])
    T = np.r_[ring, nf + np.arange(len(d))][T]
    way = unit(skin - MID)
    turned = np.einsum('ij,ij->i', way[T[:, 0]], np.cross(way[T[:, 1]], way[T[:, 2]])) < 0
    T[turned] = T[turned][:, ::-1]
    F = np.concatenate([F2, T])
    M = average(F, len(skin))
    soft = (np.exp(-(cKDTree(face[ring]).query(skin)[0] / 16) ** 2) * .6)[:, None]
    for _ in range(40):
        skin = skin + soft * (M @ skin - skin)
    near = cKDTree(np.concatenate([Q[MOUTH], Q[[98, 97, 2, 326, 327]]])).query(skin)[0]
    lids = cKDTree(np.concatenate([Q[e['ring']] for e in EYES])).query(skin)[0]
    calm = np.maximum(.6 * step(34, 8, near), .35 * step(26, 6, lids))
    for _ in range(14):                                               # the finder's depths are rough right at the lips and lids
        skin[:, 2] += calm * ((M @ skin)[:, 2] - skin[:, 2])
    rims = [walk(78)] + [walk(e['ring'][0]) for e in EYES]
    return skin, F, Q, S, rims


def tuck(skin, o, offs):
    """The lids and lips have thickness: their edges turn in."""
    base, n = skin[o], len(o)
    c = base.mean(0)
    V = np.concatenate([base] + [c + (base - c) * [s, t, 1] + [0, dy, dz] for s, t, dy, dz in offs])
    F = np.array([t for k in range(len(offs)) for i in range(n) for t in ((k * n + i, k * n + (i + 1) % n, k * n + n + i), (k * n + (i + 1) % n, k * n + n + (i + 1) % n, k * n + n + i))])
    return V, F


def ball(rim, n=18, k=28):
    """An eye that fills his lids right to the corners. The lids slope back toward the ear, so a plain ball would push through them."""
    mid = (rim.min(0) + rim.max(0)) / 2
    wide, tall = (np.ptp(rim, 0) / 2)[:2] + [1, 7]
    top = np.sin(np.pi * .42)
    th, ph = np.linspace(0, np.pi * .42, n), np.arange(k) * 2 * np.pi / k
    V = np.array([[mid[0] + wide * np.sin(a) / top * np.cos(b), mid[1] + tall * np.sin(a) / top * np.sin(b), 0] for a in th for b in ph])
    lay = lambda q: np.stack([np.ones(len(q)), q[:, 0] - mid[0], (q[:, 0] - mid[0]) ** 2 / 40, q[:, 1] - mid[1]], 1)
    lo, hi = rim.min(0), rim.max(0)
    q = np.clip(V, lo, hi)
    off = np.hypot(V[:, 0] - q[:, 0], V[:, 1] - q[:, 1])
    V[:, 2] = lay(q) @ np.linalg.lstsq(lay(rim), rim[:, 2], rcond=None)[0] - 3 - 1.6 * off + 2.5 * np.clip(1 - ((V[:, 0] - mid[0]) / 26) ** 2, 0, 1)
    F = np.array([t for i in range(n - 1) for j in range(k) for t in ((i * k + j, i * k + (j + 1) % k, i * k + k + j), (i * k + (j + 1) % k, i * k + k + (j + 1) % k, i * k + k + j))])
    return V, outward(V, F, mid - [0, 0, 60])


EAR = dict(z=-46, y=397, top=74, low=74, half=42)


def ear(sx, m):
    """A bowl with a rolled rim, standing off the head at the back; the lobe hangs. Laid out from the two profile drawings."""
    A = 40
    ring = [0, .18, .36, .50, .62, .74, .84, .92, 1., 1.03, .95, .76]
    out = np.array([-3.5, -3.2, -1.5, 3.8, 6.6, 4.0, 4.2, 7.6, 7.2, 4.4, 1.0, -6.0]) * 2.6
    th = np.arange(A) * 2 * np.pi / A
    c, s = np.cos(th), np.sin(th)
    V = []
    for k, r in enumerate(ring):
        half = np.where(s < 0, EAR['half'] * 1.04, EAR['half'] * (.94 - .30 * s))
        z, y = r * half * c, r * np.where(s < 0, EAR['top'], EAR['low']) * s
        z = z + .22 * y                                              # leans back at the top
        front = step(-.1, .9, c)
        d = out[k] * (1 - .8 * front) + (r * 24 * np.clip(-c, 0, 1) ** .8 if k < 10 else 0) + 2
        V.append(np.stack([d, EAR['y'] + y, EAR['z'] + z], 1))
    V = np.concatenate(V)
    base = np.array([sx * 150, EAR['y'], EAR['z']], float)
    root = np.abs((MID + unit(base - MID) * m.at(m.R, base[None])[0])[0])
    V[:, 0] = sx * (root - 14 + V[:, 0] * 1.0)
    F = np.array([t for k in range(len(ring) - 1) for i in range(A) for t in ((k * A + i, k * A + (i + 1) % A, k * A + A + i), (k * A + (i + 1) % A, k * A + A + (i + 1) % A, k * A + A + i))])
    return V, F if sx > 0 else F[:, ::-1]


# ---- clumps
def trace(m, start, sign, mask, far, back, h=6., give=3):
    """Follow the drawn strands from a point, both ways, until they leave the patch."""
    def go(p, way, n):
        path, last, out = [], None, 0
        for _ in range(int(n / h)):
            d = np.array([m.at(m.D[..., k], p[None], 0)[0] for k in range(3)])
            d = unit(d) * np.sign(d @ (last if last is not None else sign(p) * way) + 1e-9)
            if last is not None:
                d = unit(.55 * last + .45 * d)
            q = m.on((p + d * h)[None])[0]
            out = out + 1 if m.at(mask, q[None], 0)[0] < .5 else 0
            if out > (give if way > 0 else 0):
                break
            last = unit(q - p)
            p = q
            path.append(p)
        return path
    a, b = go(start, -1, back), go(start, 1, far)
    return np.array(a[::-1] + [start] + b), len(a) * h < back - h          # the second: it starts at the edge of the patch


def clump(path, wide, high, root, tip, m, n=12, belly=.36, bend=0., hook=0., square=.7):
    """One solid lock, broad and flat like a brush stroke: a sharp crest off to one side, a cut edge, and a pointed tip. Its root goes in under its neighbors and its tip rides over them."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    t = np.linspace(0, 1, n)
    C = np.stack([np.interp(t * s[-1], s, path[:, k]) for k in range(3)], 1)
    for _ in range(3):
        C[1:-1] = .5 * C[1:-1] + .25 * (C[:-2] + C[2:])
    out = unit(C - MID)
    along = unit(np.gradient(C, axis=0))
    side = unit(np.cross(along, out))
    out = np.cross(side, along)
    w = wide * np.where(t < belly, square + (1 - square) * np.sin(t / belly * np.pi / 2), 1 - np.clip((t - belly) / (1 - belly), 0, 1) ** 1.7)
    w[-1] = .4
    lift = root + (tip - root) * t ** 1.2 + hook * step(.6, 1, t)
    C = C + out * lift[:, None] + side * (bend * np.sin(np.pi * 1.5 * t) * t)[:, None]
    thick = high * (.35 + .65 * w / wide) * step(1.02, .8, t)
    lean = .30 if bend > 0 else -.30
    ring = [(-1, -.55), (-.55, .45), (lean, 1.), (.55, .45), (1, -.55), (0, -.9)]
    V = np.concatenate([C + side * (a * w / 2)[:, None] + out * (b * thick)[:, None] for a, b in ring])
    k = len(ring)
    F = []
    for i in range(k):
        for j in range(n - 1):
            a, b = i * n + j, (i + 1) % k * n + j
            F += [(a, b, a + 1), (b, b + 1, a + 1)]
    F += [(0, (i + 1) * n, i * n) for i in range(1, k - 1)]
    F = np.array(F)
    cen = C.mean(0)
    vol = np.einsum('ij,ij->i', V[F[:, 0]] - cen, np.cross(V[F[:, 1]] - cen, V[F[:, 2]] - cen)).sum()
    return V, F if vol > 0 else F[:, ::-1]


def seeds(m, mask, gap, rng):
    i, j = np.nonzero(mask)
    p = MID + m.U[i, j] * m.R[i, j][:, None]
    keep = rng.random(len(p)) < np.cos(np.radians(m.e[i, j]))
    p = p[keep][rng.permutation(keep.sum())]
    got = np.zeros((0, 3))
    for q in p:
        if not len(got) or ((got - q) ** 2).sum(1).min() > gap ** 2:
            got = np.vstack([got, q])
    return got


def join(parts):
    V, F, n = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(f + n)
        n += len(v)
    return np.concatenate(V), np.concatenate(F)


def combed(p):
    """Swept back off the forehead, down behind the ears and at the nape."""
    back = step(40, -200, p[2])
    side = step(60, 170, abs(p[0]))
    return unit(np.array([.25 * np.sign(p[0]) * (1 - side), .15 + 1.6 * back + .25 * side, -1.2 * (1 - back)]))


def hang(p):
    x = p[0] - CENTER
    return unit(np.array([np.sign(x) * (.9 if p[1] < 545 and abs(x) < 95 else .15) + 1e-3, 1., .15]))


FORELOCKS = [([(-26, 96, 150), (-40, 78, 225), (-64, 118, 262), (-64, 204, 250)], 30), ([(-4, 96, 160), (-20, 76, 238), (-42, 108, 274), (-44, 172, 262)], 34),
             ([(26, 96, 160), (38, 74, 236), (24, 104, 276), (10, 176, 266)], 36), ([(52, 100, 146), (68, 82, 220), (74, 118, 256), (62, 168, 248)], 30)]


def lips(p, z):
    """Inside the red of his mouth, or on the bare patch under it."""
    o = z[MOUTH]
    c = o.mean(0)
    x = (p[:, 0] - c[0]) / 62
    return (np.abs(x) < 1) & (p[:, 1] > c[1] - 4 + 26 * x ** 2) & (p[:, 1] < c[1] + 30 + 6 * x ** 2)


def hair(m, rng):
    out = []
    # two coats: a broad one that closes the surface, then fewer, bolder locks over it
    for gap, wide, far, back, root, tip in ((36, (58, 76), 90, 70, -7, 3), (46, (38, 58), 130, 60, -1, 11)):
        for p in seeds(m, m.hair, gap, rng):
            low = p[1] > 400
            path, first = trace(m, p, combed, m.hair, far * rng.uniform(.8, 1.2), back, give=rng.integers(1, 7) if low else 1)
            if len(path) < 8:
                continue
            a, e, _ = angles(p - MID)
            fine = 1 - .5 * step(100, 70, abs(a)) * step(-42, -28, e)          # short and close at the temples
            w = rng.uniform(*wide) * fine
            end = step(430, 560, path[-1, 1])
            out.append(clump(path, w, .17 * w + 2, root, (tip + rng.uniform(-2, 4)) * fine, m, bend=rng.uniform(4, 13) * rng.choice([-1, 1]), hook=(14 * end + 4) * rng.uniform(.2, 1.2), square=.1 if first else .7))
    # loose ends that break the outline, thickest low at the sides and back
    for p in seeds(m, m.hair, 50, rng):
        a, e, _ = angles(p - MID)
        if abs(a) < 80 and e > -45 or rng.random() > .2 + .8 * step(250, 480, p[1]):
            continue
        path, _ = trace(m, p, combed, m.hair, rng.uniform(80, 130), 30, give=rng.integers(3, 8) if p[1] > 380 else 1)
        if len(path) > 7:
            out.append(clump(path, rng.uniform(17, 27), 6, 2, 12, m, bend=rng.uniform(10, 22) * rng.choice([-1, 1]), hook=rng.uniform(10, 28), square=.3))
    # the locks that have come forward over his forehead, by eye from the front drawing and both profiles
    for q, w in FORELOCKS:
        t = np.linspace(0, 1, 16)
        q = np.array(q, float)
        k = len(q)
        path = sum(np.outer(comb(k - 1, i) * t ** i * (1 - t) ** (k - 1 - i), q[i]) for i in range(k))
        out.append(clump(path, w, .22 * w, 0, 0, m, square=.5, bend=3))
    return join(out)


def beard(m, rng, z):
    out = []
    low = z[MOUTH].mean(0)
    for gap, wide, far, back, root, tip in ((27, (38, 50), 60, 45, -7, 1), (30, (24, 36), 78, 34, -2, 6)):
        for p in seeds(m, m.beard, gap, rng):
            if abs(p[0] - low[0]) < 125 and p[1] < low[1] + 14:          # that is his moustache
                continue
            path, first = trace(m, p, hang, m.beard, far * rng.uniform(.8, 1.25), back, give=3)
            path = path[~lips(path, z)]
            if len(path) < 6 or np.linalg.norm(np.diff(path, axis=0), axis=1).max() > 12:
                continue
            w = rng.uniform(*wide)
            end = step(640, 740, path[-1, 1])
            out.append(clump(path, w, .2 * w + 1, root, tip + rng.uniform(-1, 3), m, n=9, bend=rng.uniform(3, 9) * rng.choice([-1, 1]), hook=8 * end * rng.uniform(0, 1), square=.1 if first else .7))
    return join(out)


def moustache(m, rng, z):
    """Parted under the nose, each half sweeping out over the corner of his mouth and down into the beard."""
    c, out = z[MOUTH].mean(0), []
    nose = z[2]
    for sx in (-1, 1):
        for row, (y0, y1, w, up) in enumerate(((-26, 34, 26, 4), (-34, 14, 28, 8), (-44, -4, 28, 11))):
            for k in range(6):
                a = k / 6 * .62 + rng.uniform(-.02, .02)
                t = np.linspace(max(a, 0), a + .46, 14)
                x = 4 + 132 * t
                y = c[1] + y0 + (y1 - y0) * t ** 1.5 + 44 * t ** 2.2 + rng.uniform(-2, 2)
                P = np.c_[c[0] + sx * x, y, np.zeros(14)]
                zz = np.full(14, 230.)
                for _ in range(6):                                   # down onto the skin
                    P[:, 2] = zz
                    q = m.on(P)
                    zz = zz + (q[:, 2] - zz) + (q[:, 1] - P[:, 1]) * 0
                out.append(clump(P, w * rng.uniform(.85, 1.1), 8, up - 3, up + rng.uniform(1, 5), m, n=9, bend=sx * rng.uniform(1, 5), hook=3))
    return join(out)


def brows(m, rng, skin):
    out = []
    z = np.load(FACE / 'points.npz')['P']
    skin = skin[skin[:, 2] > 90]
    tree = cKDTree(skin[:, :2])
    for k, sx in enumerate((-1, 1)):
        q = z[BROWS[k]]
        q = q[np.argsort(np.abs(q[:, 0] - CENTER))]
        up, lo = z[BROWS[k][:5]], z[BROWS[k][5:]]
        cen = np.sort(np.abs(q[:, 0] - CENTER))
        fit = np.polyfit(np.abs(q[:, 0] - CENTER), q[:, 1], 2)
        for t in np.linspace(0, .84, 13):
            x = cen[0] - 2 + (cen[-1] - cen[0]) * np.linspace(t, min(t + .30, 1.06), 7)
            y = np.polyval(fit, x) + rng.uniform(-3, 3) + np.linspace(3, -3, 7) * (1 - t) + 9 * (1 - (x - cen[0]) / (cen[-1] - cen[0])) ** 2
            P = np.c_[CENTER + sx * x, y]
            P = np.c_[P, skin[tree.query(P, 3)[1], 2].mean(1)]
            out.append(clump(P, 20 * (1.05 - .45 * t), 7, 2, 6, m, n=7, bend=sx * 2.))
    return join(out)


def build(seed=3):
    m, rng = Map(), np.random.default_rng(seed)
    skin, F, Q, S, rims = bare(m)
    parts = [dict(name='skin', V=skin, F=F)]
    V, G = tuck(skin, rims[0], [(.98, 1, 0, -5), (.96, 1, 0, -14), (.9, 1, 0, -40)])
    parts.append(dict(name='mouth', V=V, F=G))
    z = np.load(FACE / 'points.npz')['P']
    for e, o in zip(EYES, rims[1:]):
        V, G = tuck(skin, o, [(1., 1.02, 0, -4), (1.05, 1.2, 0, -11)])
        parts.append(dict(name='lid', V=V, F=G))
        rim = skin[o]
        V, G = ball(rim)
        parts.append(dict(name='eye', V=V, F=G))
    for sx in (-1, 1):
        V, G = ear(sx, m)
        parts.append(dict(name='ear', V=V, F=G))
    V, G = hair(m, rng)
    parts.append(dict(name='hair', V=V, F=G))
    for name, V, G in (('beard', *beard(m, rng, Q)), ('moustache', *moustache(m, rng, Q)), ('brow', *brows(m, rng, skin))):
        parts.append(dict(name=name, V=V, F=G))
    return parts


if __name__ == '__main__':
    p = build()
    for q in p:
        print(q['name'], len(q['V']), len(q['F']))
    np.save(FACE / 'parts.npy', np.array(p, object), allow_pickle=True)
