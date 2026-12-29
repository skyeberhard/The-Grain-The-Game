"""parts.py: the new Herrin as cloth and skin round a skeleton. Same part names as rig/parts.py, shapes read off the new turning clip."""
import numba as nb                                  # noqa: F401  show.py takes these from here
import cv2                                          # noqa: F401
import math                                         # noqa: F401
import numpy as np
from scipy import ndimage as ndi

from body3 import (A, DC, F, H, HERE, I, J, S, T, WHO, X, Y, YC, Z, along, side, solid, ss, xx, yy, zz)      # noqa: F401
from body3 import BONES as BONES0
import hand as HM

BONES = BONES0 + [s + b for s in 'LR' for b in ('fingers', 'mids', 'tips', 'thumb', 'thumbtip', 'elbow', 'kneecap', 'blade')]
B = {b: i for i, b in enumerate(BONES)}
_v, _f, _D = HM.make(1.75)
MESH = (_v, _f, *HM.weights(_v, _D), HM.uv(_v))
# the close-up turning clip against the full-body one: measured on the front, both sides and the back, which agree within 1 unit
FACE = np.load('/home/user/forge/face/solid.npz')
FACE_SCALE, FACE_AT = 3.85, (-5., 12., 15.)
HAND_SIZE = 1.13                                    # his drawn hands against the modelled one

ARMHOLE = I(Y, (0, 98), (200, 98), (300, 101), (380, 108), (440, 116), (520, 128), (660, 150))[:, None, None]
smooth = lambda f, g=.9: ndi.gaussian_filter(f.astype(np.float32), g)
WHOLE = smooth(H, .8)
FEET = smooth(solid(.74), .7)
TORSO = smooth(np.where(np.abs(xx) < ARMHOLE, H, -1))


def samp(f, P):
    return ndi.map_coordinates(f, [(P[..., 1] - Y[0]) / S, (P[..., 2] - Z[0]) / S, (P[..., 0] - X[0]) / S], order=1, mode='nearest')


def tube(f, C, U, W, nu, limit, start=6., step=1.5, sm=(1.5, 1.2)):
    """Rings round a centre line C, spread along U and W, each point as far out as the solid reaches unbroken."""
    a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    D = np.cos(a)[None, :, None] * U[:, None] + np.sin(a)[None, :, None] * W[:, None]
    far = np.broadcast_to(np.broadcast_to(limit, len(C))[:, None], (len(C), nu))
    R, on = np.full((len(C), nu), start), np.ones((len(C), nu), bool)
    look = f if callable(f) else lambda P: samp(f, P)
    for q in np.arange(start, 170, step):
        on &= (look(C[:, None] + D * q) > 0) | (q < 14)
        R = np.where(on & (q <= far), q, R)
    return ndi.gaussian_filter(R, sm, mode=('nearest', 'wrap')), D


def frame(C):
    t = np.gradient(C, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    u = np.cross(t, [0, 0, 1.])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return u, np.cross(u, t), t


def weigh(n, **k):
    w = np.zeros((n, len(BONES)), np.float32)
    for b, v in k.items():
        w[:, B[b]] = np.reshape(v, -1)
    return w


parts, HAND = [], {}


def add(name, P, cls, w, **more):
    parts.append(dict(name=name, P=P.astype(np.float32), W=w, cls=cls, cap=None, **more))


EX, EZ = np.eye(3)[:1], np.eye(3)[2:]


def rings(y, x, z):
    C = np.stack([np.broadcast_to(x, y.shape), y, np.broadcast_to(z, y.shape)], 1)
    return C, np.repeat(EX, len(y), 0), np.repeat(EZ, len(y), 0)


def trunk():
    """Collar to seat. The top edge is his collar: high behind, low at the sides, and the open throat in front."""
    nu, rows = 192, 128
    y = np.arange(144, 690, 3.)
    cz = I(y, (150, -16), (260, -14), (450, -12), (690, -14))
    C, U, W = rings(y, 0., cz)
    R, D = tube(TORSO, C, U, W, nu, 170.)
    a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    front = np.degrees(np.arccos(np.clip(np.sin(a), -1, 1)))                        # 0 straight ahead, 180 behind
    # his beard is in the solid too: the throat behind it is his own guess
    throat = I(y, (150, 34), (185, 42), (205, 49), (225, 58), (250, 69), (275, 82), (300, 98), (330, 170))[:, None]
    soft = ss(84, 50, front)[None]
    R = R * (1 - soft) + np.minimum(R, throat + 26 * (1 - soft)) * soft
    neck = I(y, (150, 52), (165, 57), (180, 70), (200, 170))[:, None]
    R = np.minimum(R, neck)
    # below the waist: the seat as drawn behind, and in front a belly that stays inside the apron
    low = y[:, None] > 452
    px, pz = I(y, (440, 200), (460, 112), (560, 122), (640, 120), (675, 92), (690, 50)), I(y, (440, 200), (460, 90), (560, 84), (640, 74), (675, 54), (690, 28))
    oval = 1 / np.sqrt((np.cos(a)[None] / px[:, None]) ** 2 + (np.sin(a)[None] / pz[:, None]) ** 2)
    seat = np.minimum(R, I(y, (450, 170), (600, 170), (650, 116), (690, 60))[:, None])
    R = np.where(low, np.where(np.sin(a)[None] < -.05, np.maximum(seat, oval * .7), np.minimum(R - 8, oval)), R)
    R = ndi.gaussian_filter(R, (1.6, 1.4), mode=('nearest', 'wrap'))
    # the points of his vest's shoulders, which the smoothing rounded off: out to where the drawn outline has them
    flat = np.abs(np.cos(a))[None]
    out = I(y, (188, 40), (193, 82), (198, 96), (206, 104), (300, 104), (330, 60))[:, None] / np.maximum(flat, .3)
    R = np.where((y[:, None] > 190) & (y[:, None] < 320), np.maximum(R, out * ss(.90, .97, flat)), R)
    top = np.interp(front, [0, 48, 66, 90, 118, 150, 180], [186, 184, 180, 173, 164, 157, 155])
    s = np.linspace(0, 1, rows)[:, None] ** 1.06
    yy_ = top[None] + (688 - top[None]) * s
    at = (yy_ - y[0]) / 3.
    j = np.broadcast_to(np.arange(nu)[None], at.shape)
    r = ndi.map_coordinates(R, [at, j], order=1, mode='nearest')
    z = np.interp(yy_, y, cz)
    P = np.stack([np.cos(a)[None] * r, yy_, z + np.sin(a)[None] * r], 2)
    lip = P[0] * 1.
    tuck = ss(40, 62, front)[:, None]                                                # the collar has an inside; at the throat skin carries on up instead
    lip[:, [0, 2]] = (lip[:, [0, 2]] - [0, -16]) * (1 - .16 * tuck - .03) + [0, -16]
    lip[:, 1] += (9 * tuck - 4 * (1 - tuck))[:, 0]
    P = np.concatenate([lip[None], P])
    v = P.reshape(-1, 3)
    yv = v[:, 1]
    nk, ch, pl = ss(215, 178, yv) * .4, ss(455, 350, yv), ss(445, 525, yv)
    st, lf = ss(560, 670, yv) * .55, ss(-44, 44, v[:, 0])
    add('trunk', P, 'trunk', weigh(len(v), neck=nk, chest=(1 - nk) * ch, spine=(1 - nk) * (1 - ch) * (1 - pl), pelvis=(1 - nk) * (1 - ch) * pl * (1 - st),
                                   Lthigh=pl * st * lf, Rthigh=pl * st * (1 - lf)))


def neck():
    """One surface from inside his jaw down behind the collar and the open shirt. It meets the chest at the throat and moves with it."""
    nu = 160
    y = np.arange(138, 214, 2.5)
    a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    f = np.degrees(np.arccos(np.clip(np.sin(a), -1, 1)))[None]
    front = I(y, (138, 24), (160, 33), (186, 41.5), (205, 48), (214, 51))[:, None]
    sides = I(y, (138, 42), (165, 45), (190, 47), (214, 52))[:, None]
    back = I(y, (138, 42), (155, 44), (180, 48), (214, 54))[:, None]
    R = front + (sides - front) * ss(20, 84, f) + (back - sides) * ss(96, 160, f)
    z = I(y, (138, -10), (170, -15), (190, -16))[:, None]
    P = np.stack([np.cos(a)[None] * R, np.broadcast_to(y[:, None], R.shape), z + np.sin(a)[None] * R], 2)
    yv = P.reshape(-1, 3)[:, 1]
    hd, nk = ss(188, 146, yv), ss(215, 178, yv) * .4
    add('neck', P, 'neck', weigh(len(yv), head=hd, neck=(1 - hd) * (nk + (1 - nk) * ss(196, 160, yv)), chest=(1 - hd) * (1 - nk) * (1 - ss(196, 160, yv))))


def face_field(level):
    f = FACE['V'] / len(FACE['F']) - level
    f = ndi.gaussian_filter(np.clip(f, -.12, .12).astype(np.float32), .9)
    at = np.array(FACE_AT)
    def sample(P):
        q = (P - at) * FACE_SCALE
        return ndi.map_coordinates(f, [(q[..., 1] - 16) / 4, (q[..., 2] + 370) / 4, (q[..., 0] + 310) / 4], order=1, mode='nearest')
    return sample


def head():
    """The shell his close-up drawings are laid on, carved out of the close-up turn: tight on the face, roomy where strands of hair
    stick out. The neck goes down inside his collar."""
    nu = 160
    y = np.arange(20, 236, 3.)
    cz = I(y, (20, -4), (120, -2), (200, 4), (236, 8))
    C, U, W = rings(y, -4., cz)
    a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    f = np.degrees(np.arccos(np.clip(np.sin(a), -1, 1)))[None]
    R, D = tube(face_field(.90), C, U, W, nu, 100., sm=(1.6, 1.8))
    hair = np.maximum(ss(44, 84, f), ss(74, 42, y)[:, None]) * ss(176, 166, y)[:, None]
    R = R + 1 + hair * 10
    R += 3 * ss(140, 160, y)[:, None] * ss(80, 50, f)                               # the ragged edge of his beard
    inside = I(y, (150, 110), (166, 62), (176, 50), (190, 44), (236, 36))[:, None]   # the neck, behind and beside the beard
    R = np.minimum(R, inside + (110 - inside) * ss(88, 62, f))
    R = np.minimum(R, I(y, (20, 20), (23, 38), (27, 50), (33, 62), (42, 73), (54, 84), (72, 100), (236, 100))[:, None])
    chin = I(y, (208, 100), (220, 90), (227, 64), (236, 36))[:, None]
    R = ndi.gaussian_filter(np.minimum(R, chin), (.8, 1.), mode=('nearest', 'wrap'))
    P = C[:, None] + D * R[..., None]
    wide = I(y, (150, 100), (165, 66), (180, 57), (200, 50), (214, 38), (224, 26), (236, 20))[:, None]          # his beard narrows; the shoulders in the solid don't
    P[..., 0] = -4 + np.clip(P[..., 0] + 4, -wide, wide)
    top = np.repeat(P[:1].mean(1, keepdims=True) - [[[0, 2, 0]]], nu, 1)
    P = np.concatenate([top, P])
    v = P.reshape(-1, 3)
    hd = np.maximum(ss(232, 186, v[:, 1]), ss(20, 40, v[:, 2]))
    add('head', P, 'head', weigh(len(v), head=hd, neck=1 - hd))


def arm(s, n):
    nu = 96
    sh, el, wr = side('sh', s), side('el', s), side('wr', s)
    L1, L2 = np.linalg.norm(el - sh), np.linalg.norm(wr - el)
    q = np.arange(-56, L1 + L2 + 6, 4.)
    C = np.where((q < L1)[:, None], sh + (el - sh) / L1 * q[:, None], el + (wr - el) / L2 * (q - L1)[:, None])
    C = ndi.gaussian_filter1d(C, 3., axis=0, mode='nearest')
    u, w_, t = frame(C)
    mine = smooth(np.where((xx * s > ARMHOLE - 26) & (yy < 640), H, -1))
    limit = np.interp(q, [-56, -44, -28, -8, 20, 90, L1 - 20, L1 + 24, L1 + 60, L1 + L2 - 20, L1 + L2 + 10], [6, 34, 58, 76, 78, 72, 62, 54, 48, 33, 31])
    R, D = tube(mine, C, u, w_, nu, limit)
    # nobody drew the inside of his arm: keep it nearly as round as the outside
    out = np.clip(D[..., 0] * s, 0, 1)
    round_ = ndi.gaussian_filter1d((R * out).sum(1) / (out.sum(1) + 1e-6), 2)[:, None]
    keep = np.interp(q, [-56, -20, 30, L1 - 40, L1 + 10, L1 + L2], [.30, .55, .80, .86, .84, .84])[:, None]
    R = np.clip(R, round_ * keep, round_ * 1.32 + 3)
    R = ndi.gaussian_filter(R, (1.2, 1.5), mode=('nearest', 'wrap'))
    # sleeve, then the arm inside the rolled cuff, then bare skin
    c0, c1 = L1 - 44, L1 + 14
    cuff = R.copy()
    R = R - 9 * (ss(c0 - 4, c0 + 6, q) * ss(c1 + 16, c1 - 2, q))[:, None]
    P = C[:, None] + D * R[..., None]
    # the shoulder seam, as drawn from the front
    P[..., 1] = np.where(q[:, None] < 90, np.maximum(P[..., 1], I(P[..., 0] * s, (60, 196), (96, 206), (122, 221), (145, 237), (165, 259), (180, 292))), P[..., 1])
    P[0] = P[1].mean(0) - t[0] * 3
    v = P.reshape(-1, 3)
    e = along(v, el, el - sh, wr - el, 34)
    blade = np.repeat(ss(42, -26, q), nu)
    w = weigh(len(v), **{n + 'arm': (1 - e) ** 2, n + 'elbow': 2 * e * (1 - e), n + 'fore': e ** 2}) * (1 - blade)[:, None]
    w[:, B[n + 'blade']] = blade
    add(n + ' arm', P, 'arm', w, skin=ss(c1 - 24, c1 - 14, q), start=.18)
    cq = np.r_[c0 - 3, c0 - 2, c0 + 1, np.linspace(c0 + 5, c1 - 4, 11), c1, c1 + 2, c1]
    puff = np.r_[-10, -1, 2, np.full(11, 3.), 1, -3, -13]
    ring = lambda a: np.stack([np.interp(cq, q, a[:, k]) for k in range(a.shape[1])], 1)
    rr = ring(cuff) + puff[:, None]
    ang = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    # drawn, the cuff hangs lower on the inside of the arm than on the outside, and lower behind
    PC = ring(C)[:, None] + (np.cos(ang)[None, :, None] * ring(u)[:, None] + np.sin(ang)[None, :, None] * ring(w_)[:, None]) * rr[..., None]
    away = (PC - ring(C)[:, None]) / np.maximum(rr[..., None], 1)
    PC[..., 1] -= (away[..., 0] * s * 11 + away[..., 2] * 13) * np.linspace(.3, 1, len(cq))[:, None]
    e = np.repeat(ss(c1 - 30, c1 + 30, cq), nu) * .35
    add(n + ' cuff', PC, 'sleeve', weigh(PC.shape[0] * nu, **{n + 'arm': 1 - e, n + 'elbow': e}))


def leg(s, n):
    nu = 112
    hp, kn, an = side('hip', s), side('knee', s), side('ankle', s)
    y = np.arange(530, 1064, 4.)
    x = np.interp(y, [530, hp[1], 700, kn[1], 950, an[1], 1064], [hp[0], hp[0] + 4 * s, s * 88, kn[0], (kn[0] + an[0]) / 2 + s * 3, an[0], an[0]])
    z = np.interp(y, [530, hp[1], kn[1], an[1], 1064], [hp[2], hp[2], kn[2], an[2], an[2]])
    mine = np.where((xx * s > I(Y, (500, 0), (700, 2), (790, 12), (850, 30), (1150, 40))[:, None, None]) & (xx * s < I(Y, (500, 122), (600, 136), (690, 148), (700, 400))[:, None, None]), H, -1)
    # above the hem the apron is in the solid with him; his thigh is an oval inside it, but his back is as drawn
    rx, rz = I(Y, (530, 52), (600, 62), (700, 66), (800, 58))[:, None, None], I(Y, (530, 60), (600, 68), (700, 70), (800, 66))[:, None, None]
    cx, cz = (np.interp(Y, y, v)[:, None, None] for v in (x, z))
    oval = np.clip((1 - np.sqrt(((xx - cx) / rx) ** 2 + ((zz - cz) / rz) ** 2)) * 10, -1, 1)
    front = np.clip((zz - cz + 14) / 26, 0, 1)
    below = ss(780, 815, yy)
    mine = np.where(below > .5, mine, np.minimum(mine, oval * front + mine * (1 - front)))
    C, U, W = rings(y, x, z)
    R, D = tube(smooth(mine), C, U, W, nu, I(y, (530, 16), (545, 42), (570, 62), (610, 84), (1064, 84)))
    P = C[:, None] + D * R[..., None]
    v = P.reshape(-1, 3)
    k = along(v, kn, kn - hp, an - kn, 54)
    p, ft = ss(620, 545, v[:, 1]) * .35, ss(1030, 1066, v[:, 1]) * .5
    add(n + ' leg', P, 'dark', weigh(len(v), pelvis=p, **{n + 'thigh': (1 - p) * (1 - k) ** 2, n + 'kneecap': (1 - p) * 2 * k * (1 - k),
                                                          n + 'shin': (1 - p) * k ** 2 * (1 - ft), n + 'foot': (1 - p) * k ** 2 * ft}))
    # boot: level slices from inside the trouser leg down to the sole
    y = np.arange(1028, 1106, 3.)
    C, U, W = rings(y, np.interp(y, [1028, 1060, 1104], [an[0], an[0] + 3 * s, s * 138]), np.interp(y, [1028, 1060, 1104], [an[2], an[2] + 6, an[2] + 36]))
    f = np.where(xx * s > 40, FEET, -1)
    last = int((1093 - Y[0]) / S)
    f = np.where(yy > Y[last], f[last][None], f)
    R, D = tube(f, C, U, W, nu, I(y, (1028, 34), (1046, 42), (1060, 58), (1074, 170), (1106, 170)), sm=(.8, 1.))
    P = C[:, None] + D * R[..., None]
    P = np.concatenate([P, C[-1:, None] + (P[-1:] - C[-1:, None]) * .55, np.repeat(C[-1:, None], nu, 1)])
    add(n + ' boot', P, 'dark', weigh(P.shape[0] * nu, **{n + 'foot': 1}))


def hand(s, n):
    """rig/hand.py's modelled hand on the end of the arm. The left one is its mirror."""
    wr, tp = side('wr', s), side('tip', s)
    t = (tp - wr) / np.linalg.norm(tp - wr)
    W = np.array([0, 0, 1.]) - t * t[2]
    W /= np.linalg.norm(W)
    U = np.cross(t, W)
    U *= np.sign(U[0] * s)
    q, f, w, dg, tc = MESH
    k, o = HAND_SIZE, wr + t * 2
    P = o + (q[:, :1] * W + q[:, 1:2] * t + q[:, 2:] * U) * k
    if np.linalg.det(np.stack([W, t, U])) < 0:
        f = f[:, ::-1]
    names = ('hand', 'fore', 'fingers', 'mids', 'tips', 'thumb', 'thumbtip')
    at = lambda g, j: o + k * (W * HM.g(g['x'][j], 0)[0] + t * HM.g(0, g['y'][j])[1] + U * g['z'][j] / HM.K_)
    HAND[n] = dict(t=t, U=U, W=W, wr=wr, k=[(at(HM.FG[1], j) + at(HM.FG[2], j)) / 2 for j in range(3)], th=[at(HM.TH, j) for j in (1, 2)], ta=at(HM.TH, 3) - at(HM.TH, 1))
    add(n + ' hand', P[:, None], 'hand', weigh(len(P), **{n + b: w[:, i] for i, b in enumerate(names)}), F=f, dg=dg, tc=tc)


def hammer():
    """A two-pound cross-peen in his right fist, as before."""
    h = HAND['R']
    o = h['wr'] + h['t'] * (2 + 38 * HAND_SIZE) - h['U'] * 19.5 * HAND_SIZE
    ax = h['W'] + h['t'] * .30
    ax /= np.linalg.norm(ax)
    f = -(h['t'] - ax * (h['t'] @ ax))
    f /= np.linalg.norm(f)
    u = np.cross(ax, f)
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    put = lambda n, P: add(n, P, 'prop', weigh(P.shape[0] * P.shape[1], Rhand=1))
    q = np.r_[-46, -46, np.linspace(-45, 184, 24), 184]
    r = np.interp(q, [-46, -42, -22, 0, 32, 118, 184], [8.6, 10, 9.2, 9.6, 9, 7.5, 8])
    r[0] = r[-1] = .1
    put('handle', o + ax * q[:, None, None] + (np.cos(a)[:, None] * f * 1.08 + np.sin(a)[:, None] * u * .9) * r[:, None, None])
    HAND['face'] = (o + ax * 176 + f * -36, -f, ax)
    q = np.r_[-34, -34, -31, -26, -14, -11, 11, 14, 24, 36, 41, 41] * 1.07
    rx, ry = np.r_[.1, 11.5, 13.5, 13.5, 11, 13, 13, 11, 9.5, 5.5, 3, .1] * 1.07, np.r_[.1, 11.5, 13.5, 13.5, 11, 13, 13, 11, 12.5, 13, 13, .1] * 1.07
    sq = lambda c: np.sign(c) * np.abs(c) ** .55
    put('steel', o + ax * 176 + f * q[:, None, None] + sq(np.cos(a))[None, :, None] * ax * rx[:, None, None] + sq(np.sin(a))[None, :, None] * u * ry[:, None, None])


def apron():
    """Below the waist the apron is a hanging sheet: angle round the body by height. Its torn edge is cut later, in finish.py."""
    ph = np.radians(np.linspace(-104, 104, 105))
    ys = np.arange(444, 858, 6.)
    r = np.arange(20, 200, 1.)
    R = np.zeros((len(ys), len(ph)))
    f = ndi.gaussian_filter(H.astype(np.float32), 1.2)
    for i, y in enumerate(ys):
        x, z = r[None] * np.sin(ph)[:, None], -10 + r[None] * np.cos(ph)[:, None]
        k = int(round((min(y, 742) - Y[0]) / S))
        c = ndi.map_coordinates(f[k], [(z - Z[0]) / S, (x - X[0]) / S], order=1)
        c = np.where(np.abs(x) > np.interp(y, [440, 500, 560, 660, 700], [114, 120, 128, 146, 175]), -1, c)
        R[i] = np.where((c > 0).any(1), r[c.shape[1] - 1 - np.argmax(c[:, ::-1] > 0, 1)], 60)
    R = ndi.gaussian_filter(R, (2.5, 2), mode='nearest') + 1.5
    P = np.stack([R * np.sin(ph), np.broadcast_to(ys[:, None], R.shape), -10 + R * np.cos(ph)], 2)
    pl = ss(445, 525, P[..., 1])
    add('apron', P, 'dark', weigh(P.shape[0] * P.shape[1], pelvis=pl, spine=1 - pl), open=True)


def build():
    parts.clear()
    trunk()
    neck()
    head()
    for s, n in ((1, 'L'), (-1, 'R')):
        arm(s, n)
        leg(s, n)
    for s, n in ((1, 'L'), (-1, 'R')):
        hand(s, n)
    hammer()
    apron()
    return parts


def tris(p):
    if 'F' in p:
        return p['F']
    n, m = p['P'].shape[:2]
    q = np.arange(n * m).reshape(n, m)
    a, b, c, e = (q[:-1, :-1], q[:-1, 1:], q[1:, :-1], q[1:, 1:]) if p.get('open') else (q[:-1], np.roll(q, -1, 1)[:-1], q[1:], np.roll(q, -1, 1)[1:])
    a, b, c, e = (k.ravel() for k in (a, b, c, e))
    return np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, e], 1)]).astype(np.int32)


def normals(P, op=False):
    if P.shape[1] == 1:
        return np.zeros_like(P)
    du = np.gradient(P, axis=1) if op else np.roll(P, -1, 1) - np.roll(P, 1, 1)
    n = np.cross(du, np.gradient(P, axis=0))
    return n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-6)
