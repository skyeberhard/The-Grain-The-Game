"""parts.py: Corra's body and clothes as grids of points round a skeleton. Same part names as rig/parts.py.

Every ring is an oval through what the front and side drawings show at that height, so her outline is the drawn one from four sides."""
import numpy as np
from scipy import ndimage as ndi

from body3 import BONES as BONES0
from body3 import I, along, side, ss
import hand as HM

BONES = BONES0 + [s + b for s in 'LR' for b in ('fingers', 'mids', 'tips', 'thumb', 'thumbtip', 'elbow', 'kneecap', 'blade')]
B = {b: i for i, b in enumerate(BONES)}
_v, _f, _D = HM.make(1.75)
MESH = (_v, _f, *HM.weights(_v, _D), HM.uv(_v))
HAND_SIZE = .86
parts, HAND = [], {}
EX, EZ = np.eye(3)[0], np.eye(3)[2]


def weigh(n, **k):
    w = np.zeros((n, len(BONES)), np.float32)
    for b, v in k.items():
        w[:, B[b]] = np.reshape(v, -1)
    return w


def add(name, P, cls, w, **more):
    parts.append(dict(name=name, P=P.astype(np.float32), W=w, cls=cls, cap=None, **more))


def oval(a, p):
    """Distance out at angle a for a unit oval; p 2 is an ellipse, more is squarer."""
    return (np.abs(np.cos(a)) ** p + np.abs(np.sin(a)) ** p) ** (-1 / p)


def rings(y, half, front, back, nu, p=2.2, x=0.):
    """Level rings: half as wide as the front drawing shows, reaching z front and back as the side drawings show."""
    a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    p = np.broadcast_to(p, y.shape)[:, None]
    r = oval(a[None], p)
    mid = (front + back) / 2
    X = np.cos(a)[None] * r * half[:, None]
    s = np.sin(a)[None] * r
    Z = mid[:, None] + np.where(s > 0, s * (front - mid)[:, None], s * (mid - back)[:, None])
    return np.stack([np.broadcast_to(x, y.shape)[:, None] + X, np.broadcast_to(y[:, None], X.shape), Z], 2)


TRUNK = dict(half=[(196, 38), (206, 41), (214, 44), (221, 50), (228, 66), (234, 83), (240, 94), (248, 98), (262, 96), (285, 88), (310, 81), (350, 78), (390, 77), (414, 76), (428, 71), (436, 67), (446, 66), (456, 68), (470, 70)],
             front=[(196, 14), (212, 26), (228, 38), (250, 48), (270, 60), (300, 71), (330, 77), (370, 79), (400, 79), (424, 77), (436, 75), (456, 70), (470, 68)],
             back=[(196, -44), (210, -54), (230, -62), (260, -70), (300, -75), (330, -74), (370, -67), (400, -61), (424, -57), (436, -54), (456, -52), (470, -50)])
SKIRT = dict(half=[(432, 68), (446, 69), (456, 74), (480, 89), (500, 99), (550, 109), (600, 115), (650, 120.5), (700, 125.5), (750, 131), (800, 136.5), (838, 140), (860, 141)],
             front=[(432, 77), (446, 77), (460, 79), (500, 87), (550, 92), (600, 97), (700, 106), (800, 113), (840, 116), (860, 117)],
             back=[(432, -55), (446, -54), (460, -57), (480, -63), (500, -70), (550, -79), (600, -86), (700, -101), (800, -112), (840, -116), (860, -117)])


def hem(a):
    """How low the dress hangs, by direction round her: lowest in front where the wrap crosses, shortest at her sides."""
    d = np.degrees(a) % 360                              # 0 her left, 90 ahead, 180 her right, 270 behind
    return I(d, (0, 836), (25, 840), (45, 847), (62, 850), (80, 860), (95, 863), (118, 851), (140, 847), (158, 839), (180, 836), (205, 840), (225, 846), (250, 849), (290, 849), (315, 846), (335, 840), (360, 836))


def trunk():
    nu, y = 176, np.arange(198, 471, 3.)
    P = rings(y, *(I(y, *TRUNK[k]) for k in ('half', 'front', 'back')), nu, I(y, (198, 2.), (240, 2.5), (300, 2.3), (470, 2.2)))
    # her collar line is high behind and low in front, and the shoulders slope: lift the back, drop the front of the top rings
    a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    k = ss(262, 198, y)[:, None]
    P[..., 1] += k * (np.maximum(np.sin(a), 0) ** 2 * 26 - np.maximum(-np.sin(a), 0) ** 1.5 * 4)[None]
    v = P.reshape(-1, 3)
    yv = v[:, 1]
    nk, ch, pl = ss(228, 200, yv) * .4, ss(430, 335, yv), ss(425, 480, yv)
    add('trunk', P, 'trunk', weigh(len(v), neck=nk, chest=(1 - nk) * ch, spine=(1 - nk) * (1 - ch) * (1 - pl), pelvis=(1 - nk) * (1 - ch) * pl))


def skirt():
    """The dress below the belt, one hanging sheet by angle round her."""
    m, rows = 145, 56
    a = np.linspace(0, 2 * np.pi, m)
    t = np.linspace(0, 1, rows)[:, None]
    y = 434 + (hem(a)[None] - 434) * t
    P = np.zeros((rows, m, 3))
    for j in range(m):
        q = rings(y[:, j], *(I(y[:, j], *SKIRT[k]) for k in ('half', 'front', 'back')), 1440, 2.15)
        P[:, j] = q[:, int(round(np.degrees(a[j]) * 4)) % 1440]
    # soft folds, opening toward the hem
    d = np.degrees(a)
    fold = (np.cos(np.radians(d * 11 + 20)) * .6 + np.cos(np.radians(d * 7 + 75)) * .5)[None] * ss(.12, 1, t) * 2.6
    r = P[..., [0, 2]]
    P[..., [0, 2]] = r + r / np.linalg.norm(r, axis=2, keepdims=True) * (fold * (1 - .7 * np.abs(np.cos(a))[None] ** 6))[..., None]
    P[:, -1] = P[:, 0]
    pl = ss(425, 480, P[..., 1])
    add('apron', P, 'dark', weigh(P.shape[0] * P.shape[1], pelvis=pl, spine=1 - pl), open=True, round=True)


def belt():
    a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    y0 = np.array([427, 427.5, 430, 438, 446, 449.5, 450])
    out = np.array([-2, 1.6, 3, 3.6, 3, 1.6, -2])
    P = rings(np.full(7, 438.), 70 + out, 78.5 + out, -56.5 - out, 120, 2.2)
    P[..., 1] = y0[:, None] + 5 * np.maximum(np.sin(a), 0)[None] * np.cos(a)[None] ** 2 + 2.5 * np.cos(a)[None] * (np.sin(a)[None] > 0)     # tied on her left, it sags that way
    w = weigh(P.shape[0] * 120, spine=.5, pelvis=.5)
    add('belt', P, 'dark', w)


ARM = dict(R=[(-46, 6), (-40, 16), (-24, 27), (-6, 32), (14, 32), (45, 30), (90, 30.5), (130, 32), (163, 33), (176, 32)],
           fore=[(150, 17), (176, 20), (205, 21), (235, 19.5), (270, 17), (300, 15.5), (322, 15), (330, 15)])


def limb(s, q):
    sh, el, wr = side('sh', s), side('el', s), side('wr', s)
    L1, L2 = np.linalg.norm(el - sh), np.linalg.norm(wr - el)
    C = np.where((q < L1)[:, None], sh + (el - sh) / L1 * q[:, None], el + (wr - el) / L2 * (q - L1)[:, None])
    C = ndi.gaussian_filter1d(C, 3., axis=0, mode='nearest')
    t = np.gradient(C, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    u = np.cross(t, EZ)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return C, u, np.cross(u, t), L1, L2


def arm(s, n):
    nu = 72
    a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    el, sh, wr = side('el', s), side('sh', s), side('wr', s)

    def tube(q, rx, rz, name, cls, **more):
        C, u, w, L1, L2 = limb(s, np.arange(-46, 340, 4.))
        g = np.arange(-46, 340, 4.)
        at = lambda v: np.stack([np.interp(q, g, v[:, k]) for k in range(3)], 1)
        P = at(C)[:, None] + np.cos(a)[None, :, None] * at(u)[:, None] * rx[..., None] + np.sin(a)[None, :, None] * at(w)[:, None] * rz[..., None]
        return P
    q = np.arange(-46, 177, 4.)
    r = I(q, *ARM['R'])[:, None] * np.ones(nu)
    # the sleeve gathers above the cuff
    push = ss(105, 160, q)[:, None] * (np.cos(q[:, None] * .34 + 1.3 * np.sin(a)[None]) * 1.7)
    P = tube(q, r * .96 + push, r * 1.08 + push, '', '')
    # the shoulder as drawn: no higher than the seam's slope
    top = I(np.abs(P[..., 0]), (60, 226), (80, 233), (96, 240), (106, 248), (118, 264), (130, 300))
    P[..., 1] = np.where(q[:, None] < 70, np.maximum(P[..., 1], top), P[..., 1])
    P[0] = P[1].mean(0)
    v = P.reshape(-1, 3)
    e = along(v, el, el - sh, wr - el, 30)
    blade = np.repeat(ss(34, -22, q), nu)
    w = weigh(len(v), **{n + 'arm': (1 - e) ** 2, n + 'elbow': 2 * e * (1 - e), n + 'fore': e ** 2}) * (1 - blade)[:, None]
    w[:, B[n + 'blade']] = blade
    add(n + ' arm', P, 'arm', w)
    # rolled cuff: wide, and lower on the inside of the arm
    q = np.r_[164, 163, 165, 170, 178, 186, 194, 201, 206, 208, 206]
    r = np.r_[24, 33, 37, 38.5, 38, 37, 37, 36, 34.5, 31, 24.]
    P = tube(q, r[:, None] * np.ones(nu), r[:, None] * np.ones(nu) * 1.0, '', '')
    c = P.mean(1, keepdims=True)
    tilt = (P[..., 0] - c[..., 0]) * s / 36
    P[..., 1] -= tilt * np.linspace(4, 9, len(q))[:, None]
    e = np.repeat(ss(140, 215, q), nu)
    add(n + ' cuff', P, 'sleeve', weigh(P.shape[0] * nu, **{n + 'elbow': 1 - e, n + 'fore': e}))
    q = np.arange(150, 331, 4.)
    r = I(q, *ARM['fore'])[:, None] * np.ones(nu)
    P = tube(q, r * .96 * I(q, (235, 1), (300, .74), (330, .68))[:, None], r * I(q, (290, 1), (330, 1.06))[:, None], '', '')
    v = P.reshape(-1, 3)
    e = along(v, el, el - sh, wr - el, 30)
    add(n + ' fore', P, 'skin', weigh(len(v), **{n + 'arm': (1 - e) ** 2, n + 'elbow': 2 * e * (1 - e), n + 'fore': e ** 2}))


FOOT = {1: 65., -1: -59.}                             # how far each foot is from her middle
LEG = dict(half=[(520, 40), (600, 47), (700, 42), (800, 32), (840, 30), (880, 30.5), (910, 29), (940, 26), (970, 22.5), (985, 21.5), (996, 24), (1012, 24)],
           front=[(520, 44), (600, 48), (700, 38), (800, 20), (850, 14), (880, 13), (910, 12), (940, 8), (970, 2), (985, 0), (1000, 3), (1012, 3)],
           back=[(520, -56), (600, -58), (700, -56), (800, -56), (850, -58), (880, -60), (910, -60), (940, -57), (970, -54), (985, -52), (1000, -55), (1012, -55)])
BOOT = dict(half=[(1002, 25.5), (1008, 26.5), (1030, 26), (1050, 27), (1065, 30), (1078, 36), (1090, 41), (1100, 43), (1107, 44), (1109, 45), (1122, 45), (1124, 43)],
            front=[(1002, 6), (1008, 7), (1030, 13), (1043, 24), (1056, 38), (1066, 54), (1075, 74), (1084, 89), (1093, 97), (1103, 100), (1107, 100), (1109, 103), (1122, 103), (1124, 100)],
            back=[(1002, -58), (1008, -59), (1040, -58), (1056, -60), (1082, -64), (1100, -65), (1107, -65), (1109, -67), (1122, -67), (1124, -65)])


def leg(s, n):
    nu = 80
    hp, kn, an = side('hip', s), side('knee', s), side('ankle', s)
    y = np.arange(520, 1013, 5.)
    P = rings(y, *(I(y, *LEG[k]) for k in ('half', 'front', 'back')), nu, 2.1, I(y, (520, 50 * s), (800, 62 * s), (870, FOOT[s] + s), (1012, FOOT[s])))
    v = P.reshape(-1, 3)
    k = along(v, kn, kn - hp, an - kn, 50)
    p, ft = ss(590, 525, v[:, 1]) * .35, ss(985, 1012, v[:, 1]) * .4
    add(n + ' leg', P, 'dark', weigh(len(v), pelvis=p, **{n + 'thigh': (1 - p) * (1 - k) ** 2, n + 'kneecap': (1 - p) * 2 * k * (1 - k), n + 'shin': (1 - p) * k ** 2 * (1 - ft), n + 'foot': (1 - p) * k ** 2 * ft}))
    # boot: rings level with the ground. Her toes turn out, so what is far ahead moves outward
    nu = 96
    y = np.r_[1004, 1002, 1003, np.arange(1008, 1106, 4.), 1107, 1109, 1110, 1116, 1122, 1124]
    P = rings(y, *(I(y, *BOOT[k]) for k in ('half', 'front', 'back')), nu, I(y, (1002, 2.1), (1080, 2.2), (1123, 2.5)), FOOT[s])
    z = P[..., 2]
    far = np.clip((z + 20) / 124, -.4, 1)
    wide = 1 - .33 * ss(.45, -.35, far) - .10 * ss(.75, 1.05, far)
    mid = FOOT[s]
    long_ = ss(1046, 1090, y)[:, None]
    P[..., 0] = mid + (P[..., 0] - mid) * (1 - long_ * (1 - wide)) * 1. + s * 22 * far * long_
    P[0] = P[0].mean(0) + (P[0] - P[0].mean(0)) * .8
    # the sole has a heel block and a waist cut up between heel and ball
    P = np.concatenate([P, P[-1:].mean(1, keepdims=True) + (P[-1:] - P[-1:].mean(1, keepdims=True)) * .5, np.repeat(P[-1:].mean(1, keepdims=True), nu, 1)])
    arch = np.exp(-((P[..., 2] + 14) / 13) ** 4) * (P[..., 1] > 1113)
    P[..., 1] -= arch * 9
    ank = np.repeat(ss(1034, 1004, np.r_[y, 1124, 1124]), nu) * .55
    add(n + ' boot', P, 'dark', weigh(P.shape[0] * nu, **{n + 'foot': 1 - ank, n + 'shin': ank}))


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


def build():
    parts.clear()
    trunk()
    skirt()
    belt()
    for s, n in ((1, 'L'), (-1, 'R')):
        arm(s, n)
        leg(s, n)
        hand(s, n)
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
