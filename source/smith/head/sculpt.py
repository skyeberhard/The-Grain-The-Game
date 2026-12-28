"""sculpt.py: Herrin's head as real geometry. Same way of building as Thomas's (source/sculpt/sculpt.py), measured from Herrin's own drawings.

Units are the close-up clip's pixels: x to the viewer's right, y down, z toward the viewer.
  face    478 measured points, smoothed into a surface with holes for the eyes and mouth
  skull   everything else his skin covers, from skin.py, sewn to the edge of the face
  hair, beard, moustache, brows   solid clumps that follow the drawn strands (flow.py)"""
from math import comb
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, label, map_coordinates
from scipy.spatial import ConvexHull, cKDTree

from depth import project
from skin import FACE, MID, NA, NE, angles, rays

OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
MOUTH = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
UP, LOW = MOUTH[1:10], MOUTH[11:]
EYES = [dict(ring=[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7], fold=[247, 30, 29, 27, 28, 56, 190], iris=468),
        dict(ring=[263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249], fold=[467, 260, 259, 257, 258, 286, 414], iris=473)]
BROWS = [[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]]
BEARD = ([540, 560, 600, 640, 675, 700, 720, 735, 748], [330, 207, 197, 172, 144, 118, 88, 52, 8])          # half its width by height, on the front drawing: broad and rounded
SOCKET = ([30, 50, 67, 85, 100, 116], [221, 225, 223, 213, 198, 176])          # how far forward his eye lies, by distance from the middle of his face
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

# the back corner of his beard, under each ear: how far back it reaches on every height, off the two side drawings, and how wide he is there, off the front one
CORNER = dict(y=[462, 485, 505, 525, 560, 590, 620, 640, 660, 680, 702], wide=[186, 196, 201, 204, 205, 199, 184, 172, 157, 138, 112],
              back={-1: [-6, -20, -28, -34, -29, -16, 6, 24, 48, 76, 100], 1: [2, -12, -20, -25, -23, -14, 3, 18, 38, 64, 100]})


def corner(m, sx):
    """That corner as distances from the middle of his head, on the map's own grid; not a number where it isn't."""
    y = np.arange(462, 702, 4.)[:, None]
    u = np.linspace(0, 1, 16)[None]
    wide, back = np.interp(y, CORNER['y'], CORNER['wide']), np.interp(y, CORNER['y'], CORNER['back'][sx])
    x = wide * (1 - .17 * (1 - u) ** 2.4)
    P = np.stack(np.broadcast_arrays(CENTER + sx * x, y, back + 74 * u), -1).reshape(-1, 3)
    a, e, r = angles(P - MID)
    q = LinearNDInterpolator(np.c_[a, e], np.c_[r, np.broadcast_to(u, x.shape).ravel()])(m.a, m.e)
    return q[..., 0], q[..., 1]


class Map:
    """The measured skin, what grows on it and which way."""
    def __init__(self):
        f = np.load(FACE / 'flow.npz')
        self.U = rays()
        R = np.load(FACE / 'skin.npz')['R']
        wrap = ('nearest', 'wrap')
        top = gaussian_filter(np.load(FACE / 'skin.npz')['top'], 3, mode=wrap)
        self.fine = gaussian_filter(R, 1.6, mode=wrap)
        self.R = gaussian_filter(R, 6, mode=wrap)
        smooth_top = gaussian_filter(top, 4, mode=wrap)
        c = f['color']
        self.color = c
        self.D = f['D']
        a = (np.arange(NA) + .5) * 360 / NA - 180
        self.e, self.a = np.meshgrid((np.arange(NE) + .5) * 180 / NE - 90, a, indexing='ij')
        red = c[..., 2] / (c[..., 0] + 8)
        gray = (red < 1.22) & (c.sum(-1) > 0) | (self.e < -50)                    # his skin sits at 1.35 to 1.45, his hair under 1.1
        gray |= (c.sum(-1) == 0) & (np.abs(self.a) < 60) & (self.e > 40) & (self.e < 62)          # under his chin, where no drawing sees
        P = MID + self.U * self.fine[..., None]
        x, y = np.abs(P[..., 0] - CENTER), P[..., 1]
        front = np.abs(self.a) < 78
        beard = gray & front & (y > np.interp(x, [0, 60, 110, 150, 175], [468, 474, 466, 345, 285])) & (np.abs(self.a) < np.interp(self.e, [5, 25, 40, 50, 62], [84, 84, 77, 66, 46])) & (self.e < 62)
        hair = gray & ~(beard & (y > 372)) & (y < np.interp(np.abs(self.a), [70, 88, 100, 125, 180], [330, 460, 500, 538, 546]) + step(95, 115, np.abs(self.a)) * (14 * np.sin(self.a / 7.3) + 11 * np.sin(self.a / 4.1 + 1)))
        round_ear = lambda a, b: ((P[..., 2] - EAR['z'] + 6) / a) ** 2 + ((y - EAR['y'] + 4) / b) ** 2 < 1
        ear = round_ear(46, 72)
        hair &= ~(front & (y > 372)) & ~ear & ~(front & (x < 125) & (y > 262))
        beard &= ~round_ear(48, 78)
        clean = lambda m, k: self.main(gaussian_filter(m.astype(float), k, mode=wrap) > .5)
        self.hair, self.beard = clean(hair, 1.5), clean(beard, 1.5)
        # his hair is one full rounded mass: there his outline is a truer guide than the measured depths, which come out narrow at the crown
        w = np.maximum(gaussian_filter(self.hair.astype(float), 3, mode=wrap), step(-50, -62, self.e))
        self.R = self.R * (1 - w) + (smooth_top - 5) * w
        # his beard is widest at the jaw and tapers from there; the shoulders behind it hide that from the outline
        q = np.arange(40, 470, 3.)
        x, y = self.U[..., 0, None] * q, MID[1] + self.U[..., 1, None] * q
        over = (np.abs(x) > np.interp(y, *BEARD)) & (y > 540) & (self.U[..., 2, None] > 0)
        lim = np.where(over.any(2), q[np.argmax(over, 2)], 999)
        low = step(20, 30, self.e) * step(95, 80, np.abs(self.a))
        self.R = gaussian_filter(np.minimum(self.R, np.maximum(lim, 120)), 1.5, mode=wrap) * low + self.R * (1 - low)
        for sx in (-1, 1):
            r, u = corner(self, sx)
            on = np.isfinite(r)
            low = MID[1] + self.U[..., 1] * np.nan_to_num(r)
            k = np.where(on, step(1, .55, np.nan_to_num(u)) * step(702, 655, low), 0)
            self.R = self.R * (1 - k) + np.where(on, r, 0) * k
            self.beard |= on & (k > .02) & ~self.hair
        # where the drawings disagree about a strand, the way his hair is combed decides
        N = f['N']
        prior = np.stack([combed(p) if h else hang(p) for p, h in zip(P.reshape(-1, 3), self.hair.ravel())]).reshape(P.shape)
        prior -= N * (prior * N).sum(-1, keepdims=True)
        prior = unit(prior)
        D = self.D * np.sign((self.D * prior).sum(-1) + 1e-9)[..., None]
        w = step(.12, .45, f['sure'])[..., None] * np.where(self.hair & (np.abs(self.a) < 78) & (self.e > -46) & (np.abs(self.a) > 40), .25, 1)[..., None]
        w = w * np.where(self.hair, step(545, 480, P[..., 1]), np.where(self.beard, 1 - step(50, 64, np.abs(self.a)) * step(28, 12, self.e), 1))[..., None]          # at the hem the collar's line would pull them sideways
        D = D * w + prior * (1 - w)
        self.D = unit(gaussian_filter(D, (2.5, 2.5, 0), mode=('nearest', 'wrap', 'nearest')))

    def lips(self, z):
        P = MID + self.U * self.R[..., None]
        return lips(P.reshape(-1, 3), z).reshape(NE, NA)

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

    def normal(self, p):
        """Hair takes the light as one smooth mass. Its strokes are already drawn; light on every bump would draw them twice."""
        R = gaussian_filter(self.R, 5, mode=('nearest', 'wrap'))
        P = MID + self.U * R[..., None]
        du = np.gradient(np.concatenate([P[:, -2:], P, P[:, :2]], 1), axis=1)[:, 2:-2]
        n = np.cross(np.gradient(P, axis=0), du)
        n = unit(n * np.sign((n * self.U).sum(-1))[..., None])
        return unit(np.stack([self.at(n[..., k], p) for k in range(3)], -1))

    def at_fine(self, img, p):
        a, e, _ = angles(p - MID)
        h, w = img.shape
        return map_coordinates(np.concatenate([img, img[:, :2]], 1).astype(float), [(e + 90) / 180 * h - .5, np.mod((a + 180) / 360 * w - .5, w)], order=1, mode='nearest')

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
    r = r - 24 * hair - 14 * beard
    a, e, _ = angles(d)
    low = step(20, 44, e) * step(60, 95, np.abs(a)) + step(44, 58, e) * (1 - step(60, 95, np.abs(a)))
    q = np.arange(60, 460, 4.)
    pts = MID + d[:, None] * q[:, None]
    zc, w, t = neck(pts[..., 1])
    ins = ((pts[..., 0] - 2) / w) ** 2 + ((pts[..., 2] - zc) / t) ** 2 < 1
    n = q[np.where(ins.any(1), ins.shape[1] - 1 - np.argmax(ins[:, ::-1], 1), 0)]
    return r * (1 - low) + np.minimum(n, 430) * low


OUTLINE = np.array([(270, 247), (285, 249), (300, 254), (315, 260), (328, 264.5), (340, 266), (350, 263), (360, 255.5), (368, 258), (378, 266), (390, 274)], float)          # forehead, brow and the dip under it, between the two side drawings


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
    # his brow stands out over eyes that are set well back, as both side drawings have it
    x = np.abs(Q[:, 0] - CENTER)
    Q[:, 2] += 5 * np.exp(-((Q[:, 1] - 330) / 13) ** 2) * step(108, 80, x) * step(8, 26, x)
    # the finder's depths round his eyes are rough and differ from side to side. Both rims lie on one curve, as deep under the brow as the side drawings show
    for e in EYES:
        o = np.array(e['ring'] + e['fold'])
        mid = Q[e['ring']].mean(0)
        want = np.interp(np.abs(Q[o, 0] - CENTER), *SOCKET) - .3 * (Q[o, 1] - mid[1])
        want[len(e['ring']):] = np.interp(np.abs(Q[o[len(e['ring']):], 0] - CENTER), *SOCKET) + 5
        short = want - Q[o, 2]
        near = np.exp(-((Q[:, None, :2] - Q[o][None, :, :2]) ** 2).sum(2) / (2 * 9 ** 2))
        far = cKDTree(Q[o, :2]).query(Q[:, :2])[0]
        brow = np.zeros(len(Q))
        brow[sum(BROWS, [])] = 1
        Q[:, 2] += (near @ short) / (near.sum(1) + 1e-9) * np.exp(-(far / 16) ** 2) * (1 - brow)
        Q[o, 2] = want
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


# on the front drawing: folds from the nose, hollows of the cheeks, bags under the eyes, the frown
FOLDS = [([(338, 398), (331, 445), (312, 486)], 9, 7), ([(442, 402), (459, 450), (479, 488)], 9, 7), ([(248, 412), (264, 458), (284, 500)], 9, 9), ([(522, 408), (511, 455), (497, 502)], 9, 9),
         ([(276, 376), (308, 393), (342, 384)], 4, 5), ([(434, 384), (468, 393), (502, 376)], 4, 5), ([(368, 326), (373, 352)], 5, 5), ([(402, 322), (398, 350)], 5, 5)]


def to_line(p, line):
    """Distance from a bent line, and how far along it."""
    t = np.linspace(0, 1, 40)
    q = np.stack([np.interp(t, np.linspace(0, 1, len(line)), line[:, k]) for k in range(2)], 1)
    for _ in range(6):
        q[1:-1] = .5 * q[1:-1] + .25 * (q[:-2] + q[2:])
    d, i = cKDTree(q).query(p)
    return d, t[i]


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
    # a blunt, broad nose, and the folds the drawing cuts deep into his cheeks
    x, y = np.abs(face[:, 0] - CENTER), face[:, 1]
    face[:, 2] += 9 * step(44, 30, x) * step(4, 20, x) * step(425, 452, y) * step(486, 474, y) + 6 * step(34, 20, x) * step(3, 12, x) * step(365, 385, y) * step(450, 425, y)
    lip = Q[MOUTH].mean(0)[1]
    face[:, 2] += 6 * step(46, 26, x) * step(lip + 2, lip + 8, y) * step(lip + 24, lip + 14, y)          # the lower lip
    c = np.load(FACE / 'cameras.npz')
    uv = project(c['cam'][0], face, float(c['dc']), float(c['yc']))
    for line, deep, wide in FOLDS:
        far, along = to_line(uv, np.array(line, float))
        fade = np.sin(np.pi * np.clip(along * .86 + .07, 0, 1)) ** .6
        face[:, 2] -= deep * fade * (np.exp(-(far / wide) ** 2) - .35 * np.exp(-((np.abs(far) - 2.4 * wide) / (1.3 * wide)) ** 2))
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
    # last, his outline from forehead to nose is laid on the drawn one, which all the smoothing has softened
    for _ in range(3):
        x, y = np.abs(skin[:, 0] - CENTER), skin[:, 1]
        front = (x < 9) & (skin[:, 2] > 150) & (y > 270) & (y < 470)
        i = np.argsort(y[front])
        ridge = gaussian_filter(skin[front, 2][i], 1.5)
        short = np.interp(y, *OUTLINE.T) - np.interp(y, y[front][i], ridge)
        reach_out = step(64, 10, x) * np.where(y < 352, 1, step(30, 8, x))
        skin[:, 2] += np.clip(short, -8, 8) * reach_out * step(272, 290, y) * step(384, 370, y) * (skin[:, 2] > 120)
    rims = [walk(78)] + [walk(e['ring'][0]) for e in EYES]
    return skin, F, Q, S, rims


def sink(V, ears):
    """Press the side of his head in behind each ear, so that it can't come through the bowl."""
    V = V.copy()
    for sx, E in zip((-1, 1), ears):
        c = np.array([EAR['y'], EAR['z']])
        o = E[8 * 40:9 * 40, 1:] - c                                 # the ear's own outline
        th, k = np.arctan2(o[:, 0], o[:, 1]), np.hypot(*o.T)
        i = np.argsort(th)
        q = V[:, 1:] - c
        far = np.interp(np.arctan2(q[:, 0], q[:, 1]), th[i], k[i], period=2 * np.pi)
        t = step(.98, .8, np.hypot(*q.T) / far) * (V[:, 0] * sx > 90)
        V[:, 0] -= sx * 34 * t
    return V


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


EAR = dict(z=-48, y=397)
# the drawing that sees each ear squarely, and the ear's outline traced on it
EARS = {1: (60, [(448, 314), (464, 319), (477, 331), (486, 349), (490, 371), (489, 393), (482, 415), (469, 435), (453, 453), (439, 466), (421, 473), (407, 470), (398, 459), (396, 445), (395, 431), (398, 419), (402, 407), (402, 393), (402, 378), (403, 363), (408, 347), (416, 331), (430, 319)]),
        -1: (151, [(349, 320), (332, 326), (318, 338), (309, 355), (306, 375), (308, 397), (316, 418), (330, 439), (346, 456), (360, 470), (376, 477), (389, 472), (396, 459), (397, 445), (395, 431), (392, 418), (388, 407), (388, 391), (391, 377), (391, 361), (387, 347), (377, 333), (364, 323)])}


def seen(frame, p):
    """Where points land on one of the drawings."""
    c = np.load(FACE / 'cameras.npz')
    return project(c['cam'][frame - 1], p, float(c['dc']), float(c['yc']))


def ear(sx, m):
    """A bowl with a rolled rim, standing off the head at the back; the lobe hangs. Its outline is the drawn one."""
    A = 40
    ring = [0, .18, .36, .50, .62, .74, .84, .92, 1., 1.03, .95, .76]
    out = np.array([-3.5, -3.2, -1.5, 3.8, 6.6, 4.0, 4.2, 7.6, 7.2, 4.4, 1.0, -6.0]) * 2.6
    th = np.arange(A) * 2 * np.pi / A
    c, s = np.cos(th), np.sin(th)
    # the traced outline, as a distance from the ear's middle in every direction
    frame, line = EARS[sx]
    o = np.array([sx * 200., EAR['y'], EAR['z']])
    at = seen(frame, np.array([o, o + [0, 0, 10], o + [0, 10, 0]]))
    q = (np.array(line, float) - at[0]) @ np.linalg.inv((at[1:] - at[0]) / 10)
    turn = np.arctan2(q[:, 1], q[:, 0])
    k = np.argsort(turn)
    far = np.interp(np.where(th > np.pi, th - 2 * np.pi, th), turn[k], np.hypot(*q.T)[k], period=2 * np.pi)
    V = []
    for k, r in enumerate(ring):
        z, y = r * far * c, r * far * s
        front = step(-.1, .9, c)
        d = out[k] * (1 - .8 * front) + (r * 30 * np.clip(-c, 0, 1) ** .8 if k < 10 else 0) + 2
        V.append(np.stack([d, EAR['y'] + y, EAR['z'] + z], 1))
    V = np.concatenate(V)
    # it stands on the flat that best fits the side of his head there
    w = np.array([sx * 150., EAR['y'], EAR['z']]) + np.array([[0, y, z] for y in range(-70, 80, 10) for z in range(-40, 45, 10)])
    for _ in range(4):
        w[:, 0] = (MID + unit(w - MID) * m.at(m.R, w)[:, None])[:, 0]
    fit = np.linalg.lstsq(np.c_[np.ones(len(w)), w[:, 1:]], np.abs(w[:, 0]), rcond=None)[0]
    root = np.c_[np.ones(len(V)), V[:, 1:]] @ fit
    V[:, 0] = sx * (root - 6 + V[:, 0] * .42)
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


def clump(path, wide, high, root, tip, m, n=16, belly=.4, wave=0., phase=0., long=120., curl=0., hook=0., square=.6, strands=3, wear=None, point=2.2):
    """One solid lock: a flat bundle of a few strands with grooves between them that run its whole length. It sways as it goes and narrows to a curled end.
    wear: the drawn lock whose paint it carries, as a path. Past the drawn hem there is only shadow to paint it with."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    t = np.linspace(0, 1, n)
    C = np.stack([np.interp(t * s[-1], s, path[:, k]) for k in range(3)], 1)
    for _ in range(4):
        C[1:-1] = .5 * C[1:-1] + .25 * (C[:-2] + C[2:])
    def frame(C):
        out = unit(C - MID)
        along = unit(np.gradient(C, axis=0))
        side = unit(np.cross(along, out))
        return np.cross(side, along), side
    out, side = frame(C)
    worn = C
    if wear is not None:
        q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(wear, axis=0), axis=1))]
        worn = np.stack([np.interp(t * q[-1], q, wear[:, k]) for k in range(3)], 1)
    across = frame(worn)[1]
    sway = wave * (np.sin(2 * np.pi * t * s[-1] / long + phase) - np.sin(phase) * (1 - t)) * step(0, .35, t) + curl * step(.55, 1, t) ** 1.5
    lift = root + (tip - root) * step(0, .9, t) + hook * step(.6, 1, t) ** 1.3
    C = C + out * lift[:, None] + side * sway[:, None]
    out, side = frame(C)
    w = wide * np.where(t < belly, square + (1 - square) * np.sin(t / belly * np.pi / 2), 1 - np.clip((t - belly) / (1 - belly), 0, 1) ** point)
    w[-1] = .5
    thick = high * (.3 + .7 * w / wide)
    k = 2 * strands + 1
    a = np.linspace(-1, 1, k)
    b = 1 - .9 * np.abs(a) ** 2.2                                     # a rounded back
    b[2:-1:2] -= .55                                                  # cut by the grooves
    b[[0, -1]] = -.5
    ring = [*zip(a, b), (0, -.9)]
    V = np.concatenate([C + side * (a * w / 2)[:, None] + out * (b * thick)[:, None] for a, b in ring])
    X = np.concatenate([worn + across * (a * w / 2)[:, None] for a, b in ring])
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
    return V, F if vol > 0 else F[:, ::-1], X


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
    """Points, triangles, and where each point takes its paint from."""
    V, F, X, n = [], [], [], 0
    for v, f, *x in parts:
        V.append(v)
        F.append(f + n)
        X.append(x[0] if x else v)
        n += len(v)
    return np.concatenate(V), np.concatenate(F), np.concatenate(X)


def combed(p):
    """Swept back off the forehead, down behind the ears and at the nape."""
    back = step(40, -200, p[2])
    side = step(60, 170, abs(p[0]))
    return unit(np.array([.25 * np.sign(p[0]) * (1 - side), .15 + 1.6 * back + .25 * side, -1.2 * (1 - back)]))


def hang(p):
    x = p[0] - CENTER
    return unit(np.array([np.clip(x / (30 if p[1] < 545 else 110), -1, 1) * (.9 if p[1] < 545 and abs(x) < 95 else .15) + 1e-3, 1., .15]))


def coat(m, mask, thick, bold, fine, ragged, cut=None, gap=1.25, thin_middle=False, edge=2.2, skin=None):
    """The mass of his hair or beard: one closed surface with the drawn locks standing up on it (relief.py). At its edges it rolls under and goes into the skin, further in some locks than in others."""
    z = np.load(FACE / 'relief.npz')
    a, e = np.meshgrid(np.radians(np.arange(0, 360, gap) - 180), np.radians(np.arange(-90 + gap / 2, 90, gap)))
    U = np.stack([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)], -1).reshape(-1, 3)
    p = MID + U

    def look(q):
        return m.at_fine(q, p)
    B, S = look(z['bold']), look(z['fine'])
    if thin_middle:
        mid = step(6, 34, np.abs((MID + U * 300)[:, 0] - CENTER))
        B, S = B * (.15 + .85 * mid), S * (.2 + .8 * mid)
    soft = m.at(gaussian_filter(mask.astype(float), edge, mode=('nearest', 'wrap')), p)
    f = soft + ragged * (.6 * B + .4 * S)
    full = m.at(m.R, p) + thick
    under = reach(U, m)
    if skin is not None:                                             # it grows out of the face as sculpted
        sa, se, sr = angles(skin - MID)
        k = np.abs(sa) < 110
        got = LinearNDInterpolator(np.c_[sa[k], se[k]], sr[k])(np.c_[np.degrees(a.ravel()), np.degrees(e.ravel())])
        under = np.where(np.isfinite(got), got, under)
        full = np.maximum(full, under + 4)
    t = step(.36, .72, f) ** .6
    if cut is not None:                                              # where it hangs free it keeps its thickness almost to the end
        free = step(*cut, (MID + U * full[:, None])[:, 1])
        t = t * (1 - free) + step(.30, .46, f) * free
    R = under - 9 + (full - under + 9) * t + (bold * B + fine * S) * t
    h, w = a.shape
    i = np.arange(h * w).reshape(h, w)
    j = np.roll(i, -1, 1)
    F = np.r_[np.c_[i[:-1].ravel(), j[:-1].ravel(), i[1:].ravel()], np.c_[j[:-1].ravel(), j[1:].ravel(), i[1:].ravel()]]
    F = F[(t[F] > .0).any(1)]
    V = MID + U * R[:, None]
    use = np.unique(F)
    new = np.zeros(len(V), int)
    new[use] = np.arange(len(use))
    return V[use], outward(V[use], new[F], MID)


def lips(p, z):
    """Inside the red of his mouth, or on the bare patches under it, either side of the tuft."""
    o = z[MOUTH]
    c = o.mean(0)
    x = (p[:, 0] - c[0]) / 62
    return (np.abs(x) < 1) & (p[:, 1] > c[1] - 4 + 26 * x ** 2) & (p[:, 1] < c[1] + 30 + 6 * x ** 2 + 30 * step(.35, .7, np.abs(x)))


def hair(m, rng):
    side = lambda: rng.choice([-1, 1])
    y = (MID + m.U * m.R[..., None])[..., 1]
    out = [coat(m, m.hair & (y < 505), 1., 4, 0, .05, (430, 520))]
    turn = lambda q: np.abs(np.degrees(np.arctan2(*(q - MID)[[0, 2]])))
    # small hooks that lift off all down his sides and crown, as in the drawn outline
    for p in seeds(m, m.hair, 84, rng):
        if turn(p) < 52 or p[1] > 480:
            continue
        path, _ = trace(m, p, combed, m.hair, rng.uniform(80, 130), 20, give=3)
        if len(path) < 8:
            continue
        w = rng.uniform(20, 32)
        out.append(clump(path, w, .2 * w + 2, -4, 5, m, n=14, wave=rng.uniform(3, 7), phase=rng.uniform(0, 6.3), long=rng.uniform(80, 110), curl=side() * rng.uniform(14, 32), hook=rng.uniform(10, 24), square=.3, strands=1, point=1.4))
    return join(out)


def full(V):
    """The crown a little higher, most at its two corners: measured against the front drawing it fell short by 10 to 35 there."""
    x, y = V[:, 0], V[:, 1]
    lift = step(250, 130, y) * step(190, 90, np.abs(V[:, 2])) * (7 + 17 * np.exp(-((x + 160) / 62) ** 2) + 10 * np.exp(-((x - 140) / 60) ** 2))
    return V - lift[:, None] * [0, 1, 0]


def hang_hair(m, top=425., low=632., rows=20, cols=150):
    """The ends of his hair, from ear to ear round the back: the drawn curls themselves, cut out along their own edge (paint.py hem()), on two sheets that hang off the mass and kick out at the hem. The inner one is turned a little, so there are other curls behind the gaps."""
    from paint import H, HEM, W
    e = np.radians(np.linspace(-15, 56, 240))
    V, F, at = [], [], []
    y = np.linspace(top, low, rows)
    around = np.linspace(HEM[0] + .3, HEM[1] - .3, cols)
    for sheet, (inward, shift) in enumerate(((0, 0), (15, 14))):
        far = []
        up = []
        for a in np.radians(around):
            U = np.stack([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)], 1)
            r = m.at(m.R, MID + U)
            ys, h = MID[1] + U[:, 1] * r, np.cos(e) * r
            ys = np.maximum.accumulate(ys + np.arange(len(ys)) * 1e-3)
            far.append(np.interp(np.minimum(y, 478), ys, h))
            up.append(np.degrees(np.interp(np.where(y < 470, y, 470 + (y - 470) / 1.18), ys, e)))          # a little longer than the side drawings have it: the front one shows them down at his collar
        far, up = np.array(far), np.array(up)
        far = gaussian_filter(far, (2.5, 1.5), mode='nearest')
        up = gaussian_filter(up, (2.5, .8), mode='nearest')
        t = step(top, top + 60, y)
        lock, side = np.clip(np.sin(np.radians(around) * 27 + 2 * sheet), 0, 1)[:, None], np.sin(np.radians(around) * 17 + 1 + 3 * sheet)[:, None]          # each lock turns out by its own amount, and to its own side
        wave = 4 * np.sin(np.radians(around) * 23)[:, None] + 3 * np.sin(np.radians(around) * 41 + 1)[:, None]
        out = far - 5 + 11 * t - inward * t + (wave + 4 * step(480, 540, y) - 12 * step(520, 600, y) + (44 + 40 * lock) * step(532, 628, y) ** 2) * step(480, 560, y)
        a = np.radians(around[:, None] + 4.2 * side * step(525, 630, y) ** 2)
        P = np.stack([MID[0] + out * np.sin(a), np.broadcast_to(y, out.shape), MID[2] + out * np.cos(a)], -1)
        seen_at = np.clip(around[:, None] + shift * np.sin(np.radians(around[:, None] - 90)), HEM[0], HEM[1])          # the ends of the sheet stay where they are
        at.append(np.stack(np.broadcast_arrays((seen_at - HEM[0]) / 360 * W, (up - HEM[2]) / 180 * H), -1).reshape(-1, 2))
        i = np.arange(cols * rows).reshape(cols, rows) + sheet * cols * rows
        F += [np.stack([i[:-1, :-1], i[1:, :-1], i[:-1, 1:]], -1).reshape(-1, 3), np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)]
        V.append(P.reshape(-1, 3))
    V = np.concatenate(V)
    return V, outward(V, np.concatenate(F), MID), np.concatenate(at)


def beard(m, rng, z, skin):
    low = z[MOUTH].mean(0)
    out = [coat(m, m.beard & ~m.lips(z), 1., 4, 0, .16, (640, 720), thin_middle=True, skin=skin)]
    for p in seeds(m, m.beard, 27, rng):                             # the ragged lower edge
        if p[1] < 655:
            continue
        path, _ = trace(m, p, hang, m.beard, rng.uniform(70, 120), 50, give=rng.integers(2, 6))
        x, y = np.abs(path[:, 0] - CENTER), path[:, 1]
        path = path[(x < np.interp(y, *BEARD) + 4) & (y < 744)]          # none hangs below the drawn end
        if len(path) < 9 or path[0, 2] < 90 or (path[-1, 1] - MID[1]) > 1.35 * np.hypot(*(path[-1] - MID)[[0, 2]]):
            continue
        w = np.exp(rng.uniform(np.log(18), np.log(34)))
        out.append(clump(path, w, .16 * w + 2.5, -12, 4, m, wave=rng.uniform(2, 6), phase=rng.uniform(0, 6.3), long=100, curl=rng.choice([-1, 1]) * rng.uniform(3, 13), hook=rng.uniform(-6, 6), square=.4, strands=2))
    return join(out)


MOUSTACHE = [(387, 474), (335, 482), (292, 504), (258, 536), (232, 572), (240, 592), (272, 584), (306, 566), (338, 545), (366, 532), (387, 528)]          # its left half, on the front drawing


def moustache(m, skin):
    """Heavy and hanging, a mass of its own over the beard, so that it stays put when his jaw drops."""
    c = np.load(FACE / 'cameras.npz')
    half = np.array(MOUSTACHE, float)
    line = np.r_[half, (half * [-1, 1] + [774, 0])[::-1]]
    P = MID + m.U * m.R[..., None]
    uv = project(c['cam'][0], P.reshape(-1, 3), float(c['dc']), float(c['yc']))
    mask = inside(line, uv).reshape(NE, NA) & (m.U[..., 2] > .2)
    V, F = coat(m, mask, 10., 4, 0, .10, gap=.8, edge=3.2, skin=skin)
    out = unit((V - [CENTER, 0, 60]) * [1, 0, 1])                    # full under his nose, thin where its long ends lie on the beard
    return join([(V - 8.5 * out * step(30, 72, np.abs(V[:, 0] - CENTER))[:, None], F)])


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
            out.append(clump(P, 22 * (1.05 - .45 * t), 6, 2, 5, m, n=8, strands=2))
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
        parts.append(dict(name='ear', V=V, F=G, frame=EARS[sx][0], at=seen(EARS[sx][0], V)))          # painted straight from its drawing
    ears = [q['V'] for q in parts if q['name'] == 'ear']
    parts[0]['V'] = sink(skin, ears)
    V, G, X = hair(m, rng)
    parts.append(dict(name='hair', V=sink(full(V), ears), F=G, N=m.normal(V), wear=X))
    V, G, X = hang_hair(m)
    parts.append(dict(name='hem', V=V, F=G, N=m.normal(V), at=X))
    for name, V, G, X in (('beard', *beard(m, rng, Q, skin)), ('moustache', *moustache(m, skin)), ('brow', *brows(m, rng, skin))):
        parts.append(dict(name=name, V=V, F=G) if name == 'brow' else dict(name=name, V=sink(V, ears), F=G, N=m.normal(V), wear=X))
    return parts


if __name__ == '__main__':
    p = build()
    for q in p:
        print(q['name'], len(q['V']), len(q['F']))
    np.save(FACE / 'parts.npy', np.array(p, object), allow_pickle=True)
