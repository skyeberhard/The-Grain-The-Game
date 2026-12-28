"""sculpt.py: Corra's head as real geometry. The way of building is Thomas's and Herrin's; the small tools come straight from source/smith/head/sculpt.py. Writes corra/parts.npy.

  skin    478 marks on her face solved in 3D, smoothed, with holes for eyes and mouth, sewn to the rest of her head and neck
  hair    one mass with the drawn locks standing slightly up on it, and the bun behind
  curls   loose strands, traced on the front and side drawings"""
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import ConvexHull, cKDTree

import depth
from form import BUN, CENTER, FACE, HAIR, HEAD, MID, angles, cameras, reach, ridge, step, unit
import sculpt_tools as base

OVAL, MOUTH, EYES, BROWS = base.OVAL, base.MOUTH, base.EYES, base.BROWS
UP, LOW = MOUTH[1:10], MOUTH[11:]
SOCKET = ([28, 42, 60, 80, 100, 116], [214, 219, 219, 212, 199, 186])          # how far forward her eye lies, by distance from the middle of her face; from the side drawings
BROW = ([20, 50, 80, 110, 130], [242, 235, 222, 202, 186])
# where her hair ends, going round her: degrees round, degrees down. Read off chart.py
LINE = np.array([(-180, 62), (-130, 61), (-112, 57), (-100, 50), (-94, 36), (-90, 17), (-82, 7), (-74, 12), (-66, 17), (-58, 18), (-50, 15), (-43, 11), (-38, 7), (-30, 3), (-22, 0), (-16, -2), (-12, -8), (-7, -15), (0, -21), (4, -21), (9, -15), (14, -9),
                 (18, -4), (26, 0), (34, 7), (42, 12), (52, 15), (62, 17), (68, 16), (74, 12), (82, 7), (90, 17), (95, 36), (101, 50), (113, 57), (130, 61), (180, 62)], float)


def pairs(models='/tmp/models'):
    """Which mark on her left goes with which on her right."""
    v = np.array([[float(q) for q in ln.split()[1:]] for ln in open(f'{models}/canonical_face_model.obj') if ln.startswith('v ')])
    F = np.array([[int(q.split('/')[0]) - 1 for q in ln.split()[1:]] for ln in open(f'{models}/canonical_face_model.obj') if ln.startswith('f ')])
    return cKDTree(v).query(v * [-1, 1, 1])[1], F, v


def face_points():
    """Her 478 marks in 3D. Across and down the head-on drawing alone decides; the side drawings decide how deep."""
    keep = FACE / 'face.npz'
    if keep.exists():
        z = np.load(keep)
        return z['Q'], z['F']
    twin, F, _ = pairs()
    cam, dc, yc = cameras()
    m = np.load(FACE / 'marks.npz')
    fr = m['frames']
    use = [i for i, f in enumerate(fr) if f == 1 or 24 <= f <= 38 or 45 <= f <= 54 or 226 <= f <= 231]
    uv = np.nan_to_num(m['at'][use].transpose(1, 0, 2)).astype(float)
    c = np.broadcast_to(cam[fr[use] - 1], (478, len(use), 5))
    P = np.zeros((478, 3))
    P[:, :2] = uv[:, 0] - [cam[0, 2], 0]
    P[:, 2] = 230
    w = np.ones(uv.shape[:2])
    for _ in range(12):
        P = depth.points(c, uv, w, dc, yc, P, 3)
        e = np.linalg.norm(uv - depth.project(c, P[:, None], dc, yc), axis=2)
        w = 1 / (1 + (e / 5) ** 2)
        # a mark on the far side of her face is a guess
        n = np.zeros((478, 3))
        t = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        for j in range(3):
            np.add.at(n, F[:, j], t)
        n = unit(n) * np.sign(unit(n)[1, 2])
        n[468:] = [0, 0, 1]
        w *= np.clip(n[:, :1] * np.sin(c[..., 0]) + n[:, 2:] * np.cos(c[..., 0]), .03, 1) ** 2
    print('marks in 3D, off by', np.median(e).round(1), 'px')
    Q = P.copy()
    tw = np.r_[twin, np.arange(468, 478)]
    tw[468:] = np.r_[np.arange(473, 478), np.arange(468, 473)]
    Q[:, 2] = (Q[:, 2] + Q[tw, 2]) / 2                                # equally deep on both sides
    y, z = ridge()
    for _ in range(4):
        x = np.abs(Q[:, 0] - CENTER)
        mid = x < 9
        o = np.argsort(Q[mid, 1])
        short = np.interp(Q[:, 1], y, z) - np.interp(Q[:, 1], Q[mid, 1][o], Q[mid, 2][o])
        wide = np.interp(Q[:, 1], [380, 420, 500, 520, 620], [150, 60, 60, 110, 120])          # her nose is narrow: only it moves there
        Q[:, 2] += short * step(1, 0, x / wide)
    for _ in range(15):
        miss = uv[:, 0] - depth.project(cam[0], Q, dc, yc)
        Q[:, :2] += miss
    np.savez(keep, Q=Q, F=F)
    return Q, F


def bare(near_hair):
    """Face, head and neck as one skin."""
    Q, F0 = face_points()
    irises = Q[468:].copy()
    Q = Q[:468].copy()
    F0 = F0[(F0 < 468).all(1)]
    if np.cross(Q[F0[:, 1]] - Q[F0[:, 0]], Q[F0[:, 2]] - Q[F0[:, 0]])[:, 2].sum() < 0:
        F0 = F0[:, ::-1]
    holes = [set(MOUTH)] + [set(e['ring']) for e in EYES]
    F0 = np.array([f for f in F0 if not any(set(f) <= h for h in holes)])
    # both rims of each eye lie on one curve, as deep as the side drawings show; the lids round them follow
    for e in EYES:
        o = np.array(e['ring'] + e['fold'])
        n = len(e['ring'])
        x = np.abs(Q[o, 0] - CENTER)
        want = np.interp(x, *SOCKET) - .22 * (Q[o, 1] - Q[e['ring'], 1].mean())
        want[n:] += 5
        short = want - Q[o, 2]
        near = np.exp(-((Q[:, None, :2] - Q[o][None, :, :2]) ** 2).sum(2) / (2 * 10 ** 2))
        far = cKDTree(Q[o, :2]).query(Q[:, :2])[0]
        Q[:, 2] += (near @ short) / (near.sum(1) + 1e-9) * np.exp(-(far / 18) ** 2)
        Q[o, 2] = want
    for b in BROWS:
        Q[b, 2] = .3 * Q[b, 2] + .7 * np.interp(np.abs(Q[b, 0] - CENTER), *BROW)
    o = np.array(MOUTH)
    mid = Q[o].mean(0)
    Q[o, 2] = np.polyval(np.polyfit(Q[o, 0] - mid[0], Q[o, 2], 2), Q[o, 0] - mid[0])
    for a, b in zip(UP, LOW[::-1]):                                  # her lips are shut
        c = (Q[a] + Q[b]) / 2
        Q[a], Q[b] = c - [0, .3, 0], c + [0, .3, 0]
    # the finder's depths are lumpy, and lumps read as age. Her skin is one even sheet, looser at nose, lips and lids
    from scipy.interpolate import RBFInterpolator
    y0, z0 = ridge()
    x, y = np.abs(Q[:, 0] - CENTER), Q[:, 1]
    firm = np.minimum(cKDTree(Q[MOUTH, :2]).query(Q[:, :2])[0] / 20, np.min([cKDTree(Q[e['ring'], :2]).query(Q[:, :2])[0] for e in EYES], 0) / 12)
    firm = np.minimum(firm, np.where((y > 420) & (y < 515), x / 60, 1))
    loose = np.where(firm < 1, .3, 1.) * 60
    even = RBFInterpolator(Q[:, :2], Q[:, 2], smoothing=loose, kernel='thin_plate_spline', neighbors=None)(Q[:, :2])
    lay = step(.5, 1.1, firm)
    Q[:, 2] = Q[:, 2] * (1 - lay) + even * lay
    mid = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 11, 12, 15, 16, 17, 18, 200, 199, 175]
    for _ in range(2):                                               # the marks down the middle go right onto the drawn line and draw their neighbors along
        short = np.interp(Q[mid, 1], y0, z0) - Q[mid, 2]
        wide = np.interp(Q[:, 1], [380, 420, 500, 525, 620], [70, 26, 26, 50, 60])
        near = np.exp(-((Q[:, None, 1] - Q[None, mid, 1]) / 9) ** 2)
        Q[:, 2] += (near @ short) / (near.sum(1) + .05) * np.exp(-((Q[:, 0] - CENTER) / (.7 * wide)) ** 2)
    print('middle of her face off the drawn line by', np.abs(np.interp(Q[mid, 1], y0, z0) - Q[mid, 2]).round(1).max())
    A1, F1 = base.loop(F0, 468)
    A2, F2 = base.loop(F1, A1.shape[0])
    S = A2 @ A1
    ctl = Q.copy()
    for _ in range(4):
        ctl += .8 * (Q - (S @ ctl)[:468])
    face = S @ ctl
    nf = len(face)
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
    d = base.sphere_points(12000)
    flat = lambda v: v[:, :2] / (np.linalg.norm(v[:, :2], axis=1, keepdims=True) + 1e-9) * np.arccos(np.clip(v[:, 2:], -1, 1))
    ov = flat(rd)
    d = d[~base.inside(ov, flat(d)) & (cKDTree(rd).query(d)[0] > .02) & (d[:, 1] < .985)]
    allv = np.concatenate([rd, d])
    T = ConvexHull(allv).simplices
    T = T[~base.inside(ov, flat(unit(allv[T].mean(1))))]
    far = reach(d, HEAD, 2.1)
    want = np.r_[np.linalg.norm(face[ring] - MID, axis=1), far]
    M, rim = base.average(T, len(allv)), np.arange(len(allv)) < len(rd)
    near = np.exp(-(cKDTree(rd).query(allv)[0] / .16) ** 2) * (1 - .97 * step(.5, .72, allv[:, 1]))          # tight under the jaw, so that its edge stays
    R = want.copy()
    for _ in range(90):
        R = np.where(rim, want, (M @ R) * (.2 + .8 * near) + want * (.8 - .8 * near))
    skin = np.concatenate([face, MID + d * R[len(rd):, None]])
    T = np.r_[ring, nf + np.arange(len(d))][T]
    way = unit(skin - MID)
    turned = np.einsum('ij,ij->i', way[T[:, 0]], np.cross(way[T[:, 1]], way[T[:, 2]])) < 0
    T[turned] = T[turned][:, ::-1]
    F = np.concatenate([F2, T])
    F = F[(skin[F][..., 1] < 735).any(1)]
    skin[:, 1] = np.minimum(skin[:, 1], 735)
    M = base.average(F, len(skin))
    soft = (np.exp(-(cKDTree(face[ring]).query(skin)[0] / 16) ** 2) * .6)[:, None] * (1 - .6 * step(560, 600, skin[:, 1:2]))
    for _ in range(40):
        skin = skin + soft * (M @ skin - skin)
    lips = cKDTree(Q[MOUTH]).query(skin)[0]
    lids = cKDTree(np.concatenate([Q[e['ring']] for e in EYES])).query(skin)[0]
    calm = np.maximum(.4 * step(16, 4, lips), .35 * step(24, 6, lids))
    for _ in range(10):
        skin[:, 2] += calm * ((M @ skin)[:, 2] - skin[:, 2])
    # last, her outline from the side is laid right on the drawn one
    y0, z0 = ridge()
    lv = np.arange(262, 634, 4.)
    slit = Q[MOUTH, 1].mean()
    for _ in range(6):
        x, y = np.abs(skin[:, 0] - CENTER), skin[:, 1]
        near = (x < 12) & (skin[:, 2] > 150)
        top = np.array([skin[near & (np.abs(y - q) < 4), 2].max(initial=0) for q in lv])
        ok = (top > 0) & (np.abs(lv - slit) > 5)
        short = np.interp(lv, y0, z0) - np.interp(lv, lv[ok], top[ok])
        short = gaussian_filter(np.interp(lv, lv[ok], short[ok]), .7)
        wide = np.interp(y, [330, 370, 400, 430, 500, 512, 530, 575, 620], [95, 80, 40, 30, 30, 60, 60, 60, 70])
        skin[:, 2] += .8 * np.interp(y, lv, short) * step(1, .12, x / wide) * step(262, 275, y) * step(634, 622, y) * (skin[:, 2] > 120)
    skin[:, 1] += 8 * step(590, 628, skin[:, 1]) * step(700, 655, skin[:, 1]) * step(70, 150, skin[:, 2])          # the finder stops short of the bottom of her chin
    print('her outline is off the drawn one by at most', np.abs(short[ok]).max().round(1))
    rims = [walk(78)] + [walk(e['ring'][0]) for e in EYES]
    return skin, F, Q, irises, rims


def line_at(a):
    return np.interp(a, LINE[:, 0], LINE[:, 1])


def relief(a, e):
    """The painted strands as a little height."""
    p = FACE / 'relief.npz'
    if not p.exists():
        return np.zeros(a.shape), np.zeros(a.shape)
    z = np.load(p)
    out = []
    for q in (z['bold'], z['fine']):
        h, w = q.shape
        out.append(map_coordinates(np.concatenate([q, q[:, :2]], 1).astype(float), [(e + 90) / 180 * h - .5, np.mod((a + 180) / 360 * w - .5, w)], order=1, mode='nearest'))
    return out


def hair(skin):
    """One closed mass. At its edge it rolls under and goes into the skin."""
    gap = .9
    a, e = np.meshgrid(np.arange(-180, 180, gap), np.arange(-90 + gap / 2, 72, gap))
    ra, re = np.radians(a), np.radians(e)
    U = np.stack([np.cos(re) * np.sin(ra), np.sin(re), np.cos(re) * np.cos(ra)], -1)
    full = gaussian_filter(reach(U, HAIR).reshape(a.shape), 2.5, mode=('nearest', 'wrap'))
    B, S = relief(a, e)
    # the skin under it
    sa, se, sr = angles(skin - MID)
    W = np.r_[sa, sa + 360, sa - 360]
    k = (W > -200) & (W < 200)
    from scipy.interpolate import LinearNDInterpolator
    under = LinearNDInterpolator(np.c_[W[k], np.r_[se, se, se][k]], np.r_[sr, sr, sr][k])(np.c_[a.ravel(), e.ravel()]).reshape(a.shape)
    under = np.where(np.isfinite(under), under, reach(U, HEAD).reshape(a.shape))
    ragged = .5 * np.sin(ra * 41) + .5 * np.sin(ra * 67 + 1) + .8 * np.sin(ra * 23 + 2) + .5 * B + .4 * S
    inwards = line_at(a) + ragged * step(12, 30, np.abs(a)) * step(104, 96, np.abs(a) * (e < 30) + 0) + ragged * 1.3 * step(100, 112, np.abs(a)) - e          # degrees inside the hair's edge
    t = step(-3.5, 9, inwards) ** .7
    front = step(75, 45, np.abs(a)) * step(-34, -20, e)
    full = np.maximum(full, under + 5)
    thin = under + 5 + 7 * step(0, 14, inwards)                       # over her forehead and temples it lies close
    full = full * (1 - front) + np.minimum(full, thin + 36 * step(3, 22, inwards)) * front
    part = np.exp(-((a - 3) / 1.6) ** 2) * step(-66, -56, e) * step(-18, -24, e)
    R = under - 8 + (full - under + 8) * t + (2.8 * B + 1.0 * S) * t * step(4, 16, inwards) - 4 * part
    h, w = a.shape
    i = np.arange(h * w).reshape(h, w)
    j = np.roll(i, -1, 1)
    F = np.r_[np.c_[i[:-1].ravel(), j[:-1].ravel(), i[1:].ravel()], np.c_[j[:-1].ravel(), j[1:].ravel(), i[1:].ravel()]]
    F = F[(t.ravel()[F] > 0).any(1)]
    V = (MID + U * R[..., None]).reshape(-1, 3)
    use = np.unique(F)
    new = np.zeros(len(V), int)
    new[use] = np.arange(len(use))
    return V[use], base.outward(V[use], new[F], MID)


def bun_shape(th, ph):
    """Direction and place on the coil: strands wound round a low, loose knot."""
    U = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)], -1)          # its middle points straight back
    wound = np.sin(3 * ph + 5.5 * th) * .5 + np.sin(5 * ph + 9 * th + 1) * .3 + np.sin(9 * ph + 15 * th) * .2
    r = 1 + .055 * wound * np.sin(th) + (.05 * np.sin(2 * ph + 1) + .04 * np.sin(3 * ph + 4 * th)) * np.sin(th)
    return U, BUN['mid'] + U * BUN['size'] * r[..., None]


def bun():
    n, m = 90, 141
    th, ph = np.meshgrid(np.linspace(.02, np.pi - .02, n), np.linspace(0, 2 * np.pi, m), indexing='ij')
    V = bun_shape(th, ph)[1].reshape(-1, 3)
    i = np.arange(n * m).reshape(n, m)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    return V, base.outward(V, np.r_[np.c_[a, b, c], np.c_[b, d, c]], BUN['mid']), np.c_[th.ravel(), ph.ravel()]


def strand(path, wide, m=5, n=40):
    """One tapering lock with a soft point."""
    path = np.array(path, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    C = CubicSpline(s, path)(np.linspace(0, s[-1], n))
    t = np.linspace(0, 1, n)
    along = unit(np.gradient(C, axis=0))
    out = unit((C - MID) * [1, .2, 1])
    side = unit(np.cross(along, out))
    out = np.cross(side, along)
    w = wide * np.minimum(1, .2 + 4 * t) * (1 - np.clip((t - .35) / .65, 0, 1) ** 1.6) + .7
    ph = np.arange(m) * 2 * np.pi / m
    V = (C[:, None] + side[:, None] * (np.cos(ph)[None, :, None] * w[:, None, None] / 2) + out[:, None] * (np.sin(ph)[None, :, None] * w[:, None, None] * .32)).reshape(-1, 3)
    F = np.array([q for i in range(n - 1) for k in range(m) for q in ((i * m + k, i * m + (k + 1) % m, i * m + m + k), (i * m + (k + 1) % m, i * m + m + (k + 1) % m, i * m + m + k))])
    return V, F


def curls(lying, skin):
    from strands import paths
    d = skin - MID
    r = np.linalg.norm(d, axis=1)
    tree = cKDTree(d / r[:, None])

    def clear(p, w):                                                 # a loose strand hangs in front of her skin, never in it
        s = np.linspace(0, len(p) - 1, 24)
        p = CubicSpline(np.arange(len(p)), p)(s)
        far = np.linalg.norm(p - MID, axis=1)
        gap, i = tree.query((p - MID) / far[:, None])
        short = np.where((gap < .06) & (p[:, 1] < 725), np.maximum(r[i] + w / 2 + 2 - far, 0), 0)
        short = np.maximum(short, gaussian_filter(short, 3))
        return p + unit(p - MID) * short[:, None]
    return base.join([strand(q[0] if lying else clear(q[0], q[1]), q[1]) for q in paths() if (len(q) > 2) == lying])


def build():
    skin, F, Q, irises, rims = bare(None)
    parts = [dict(name='skin', V=skin, F=F)]
    V, G = base.tuck(skin, rims[0], [(.98, 1, 0, -5), (.96, 1, 0, -14), (.9, 1, 0, -40)])
    parts.append(dict(name='mouth', V=V, F=G))
    for o in rims[1:]:
        V, G = base.tuck(skin, o, [(1., 1.02, 0, -4), (1.05, 1.2, 0, -11)])
        parts.append(dict(name='lid', V=V, F=G))
        V, G = base.ball(skin[o])
        parts.append(dict(name='eye', V=V, F=G))
    ears = []
    for sx in (-1, 1):
        V, G = base.ear(sx)
        ears.append(V)
        parts.append(dict(name='ear', V=V, F=G, side=sx))
    parts[0]['V'] = base.sink(skin, ears)
    V, G = hair(skin)
    parts.append(dict(name='hair', V=base.sink(V, ears), F=G))
    V, G, at = bun()
    parts.append(dict(name='bun', V=V, F=G, at=at))
    for n in ('locks', 'curls'):                                     # those that lie on the mass, and those that hang free
        V, G = curls(n == 'locks', skin)
        parts.append(dict(name=n, V=V, F=G))
    return parts


if __name__ == '__main__':
    p = build()
    print(*[(q['name'], len(q['F'])) for q in p])
    np.save(FACE / 'parts.npy', np.array(p, object), allow_pickle=True)
