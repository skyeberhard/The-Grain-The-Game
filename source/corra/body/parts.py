"""parts.py: Corra's body and clothes as grids of points round a skeleton. Same part names as rig/parts.py.

Every ring is an oval through what the front and side drawings show at that height, so her outline is the drawn one from four sides."""
import numpy as np
from scipy import ndimage as ndi

from body3 import BONES as BONES0
from body3 import SECOND, THIRD, TRY, I, along, side, ss
import hands as HM

BONES = BONES0 + [s + b for s in 'LR' for b in ('fingers', 'mids', 'tips', 'thumb', 'thumbtip', 'elbow', 'kneecap', 'blade')]
B = {b: i for i, b in enumerate(BONES)}
MESH = HM.make()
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


TRUNK = dict(half=[(196, 37), (206, 41), (212, 46), (218, 54), (222, 63), (227, 76), (232, 88), (238, 96), (248, 99), (262, 97), (285, 88), (310, 81), (350, 78), (390, 77), (414, 76), (428, 71), (436, 67), (446, 66), (456, 68), (470, 70)],
             front=[(196, 14), (212, 26), (228, 36), (250, 46), (270, 59), (290, 69), (308, 76), (326, 79.5), (345, 79), (370, 76.5), (400, 73), (418, 71.5), (436, 73), (456, 70), (470, 68)],
             back=[(196, -44), (210, -54), (230, -62), (260, -70), (300, -75), (330, -74), (370, -67), (400, -61), (424, -57), (436, -54), (456, -52), (470, -50)])
SKIRT = dict(half=[(432, 68), (446, 69), (456, 74), (480, 89), (500, 99), (550, 109), (600, 115), (650, 120.5), (700, 125.5), (750, 131), (800, 136.5), (838, 140), (860, 141)],
             front=[(432, 77), (446, 77), (460, 79), (500, 87), (550, 92), (600, 97), (700, 106), (800, 113), (840, 116), (860, 117)],
             back=[(432, -55), (446, -54), (460, -57), (480, -63), (500, -70), (550, -79), (600, -86), (700, -101), (800, -112), (840, -116), (860, -117)])

BELT = 70., 78.5, -56.5
if TRY['shape']:                                     # back on the drawn outline: a narrower waist, a hollow at the small of her back, cloth that blouses over the belt
    TRUNK = dict(half=TRUNK['half'][:11] + [(310, 82), (350, 78), (385, 76.5), (404, 74.5), (416, 70), (428, 63), (436, 60), (470, 62)],
                 front=[(196, 14), (212, 26), (228, 35), (250, 44), (265, 51.5), (280, 59), (296, 68), (312, 75), (330, 78.5), (350, 78), (375, 76), (400, 76), (414, 75), (428, 70), (436, 67), (470, 64)],
                 back=[(196, -44), (210, -54), (230, -62), (260, -71), (300, -75), (325, -73), (345, -69), (365, -65), (385, -60.5), (400, -56.5), (414, -52.5), (428, -49), (436, -47), (470, -44)])
    SKIRT = dict(half=[(432, 63), (446, 66), (456, 74)] + SKIRT['half'][3:], front=[(432, 72), (446, 72.5), (460, 77.5)] + SKIRT['front'][3:], back=[(432, -48), (446, -48), (460, -53), (480, -62)] + SKIRT['back'][4:])
    BELT = 64.5, 73.5, -49.5

if SECOND:                                           # read off the two new drawings: fuller chest and skirt, the same narrow waist
    TRUNK = dict(half=TRUNK['half'][:11] + [(310, 82), (350, 79), (385, 77), (404, 75), (416, 71), (428, 64), (436, 61), (470, 63)],
                 front=[(196, 14), (212, 26), (228, 35), (250, 46), (265, 56), (282, 66), (302, 76.5), (320, 82), (336, 84.5), (356, 83.5), (380, 80.5), (404, 78), (414, 76), (428, 71), (436, 68), (470, 65)], back=TRUNK['back'])
    SKIRT = dict(half=[(432, 63), (446, 67), (456, 76), (492, 92), (520, 101), (560, 110), (628, 121), (696, 130), (766, 138), (820, 143.5), (860, 145)],
                 front=[(432, 73), (446, 74), (460, 79.5), (500, 89), (565, 99), (632, 106), (700, 113), (765, 120), (820, 124), (860, 126)],
                 back=[(432, -49), (446, -50), (460, -57), (500, -73), (520, -80), (560, -90), (632, -101), (700, -108), (765, -115), (820, -121), (860, -123)])
    BELT = 64, 74, -50
if THIRD:                                            # measured on the finished model against the side drawing, her chest still sat 3 to 4 units short of its line
    TRUNK['front'] = [(196, 14), (212, 26), (228, 35), (250, 46), (265, 56.5), (282, 67.5), (302, 79), (320, 85.5), (336, 88), (356, 87), (380, 83), (404, 78.5), (414, 76), (428, 71), (436, 68), (470, 65)]


def hem(a):
    """How low the dress hangs, by direction round her: lowest in front where the wrap crosses, shortest at her sides."""
    if SECOND:                                       # the two drawings disagree about her sides (822 and 857): halfway
        return I(np.degrees(a) % 360, (0, 841), (34, 844), (62, 854), (80, 859), (95, 859), (118, 854), (146, 844), (180, 841), (225, 845), (250, 849), (290, 849), (315, 845), (360, 841))
    d = np.degrees(a) % 360                              # 0 her left, 90 ahead, 180 her right, 270 behind
    return I(d, (0, 836), (25, 840), (45, 847), (62, 850), (80, 860), (95, 863), (118, 851), (140, 847), (158, 839), (180, 836), (205, 840), (225, 846), (250, 849), (290, 849), (315, 846), (335, 840), (360, 836))


def neckline(x):
    """How high her undershirt comes: just under the collarbones, a shallow scoop."""
    if SECOND:                                       # as drawn
        return 255 - 9.5 * np.minimum(np.abs(x) / 28, 1.2) ** 2
    return 237 - 10 * np.minimum(np.abs(x) / 30, 1.2) ** 2


# the opening of her dress: how far its edge is from her middle on either side, read off the front picture; and the skin in it, which lies well back from the cloth
OPEN = dict(R=[(198, 27.5), (214, 28.5), (226, 31), (238, 29.8), (250, 26.4), (262, 21.8), (274, 16.8), (286, 11.4), (298, 6.4), (308, 2), (315, .3)],
            L=[(198, 29), (214, 31), (226, 33.6), (238, 31.8), (250, 28.2), (262, 23.2), (274, 17.8), (286, 12.3), (298, 6.8), (308, 2), (315, .3)])
CHEST = [(181, 9), (191, 3.4), (201, 2.4), (214, 3.4), (221, 3.6), (231, 2.6), (244, 6), (257, 13), (272, 22), (293, 34), (326, 44)]          # down the middle of her throat and chest
if SECOND:
    OPEN = dict(R=[(198, 30), (212, 32.6), (231, 31), (246, 27.9), (257, 24.5), (267, 20.4), (277, 15.7), (286.5, 11.8), (296, 7.7), (306, 3.6), (314, .6), (315, .3)],
                L=[(198, 30), (212, 34), (231, 32.6), (246, 29.1), (257, 25.6), (267, 21.4), (277, 17), (286.5, 12.5), (296, 8.3), (306, 3.4), (314, .6), (315, .3)])
EDGE = (28, 60)                                      # the two columns of the grid that run down that edge. The skin starts on the next one


def bare(x, y):
    """How far forward her throat and chest lie."""
    h = I(y, (190, 28), (208, 33), (221, 34.5), (240, 46), (283, 67))
    f = I(y, *CHEST)
    return -17 + (f + 17) * np.maximum(1 - (np.abs(x) / h) ** 2.2, .02) ** (1 / 2.2)


def trunk():
    nu, y = 176, np.arange(198, 471, 3.)
    ring = lambda n: rings(y, *(I(y, *TRUNK[k]) for k in ('half', 'front', 'back')), n, I(y, (198, 2.), (240, 2.2), (300, 2.3), (470, 2.2)))
    fine = ring(3600)
    a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    A = np.repeat(a[None], len(y), 0)
    cl, cr = EDGE
    back = ss(315, 385, y)                             # below the opening the columns spread out again
    for i in range(len(y)):
        front = fine[i, :1801, 0]                      # from her left round the front to her right
        at = lambda x: np.interp(-x, -front, np.arange(1801)) * np.pi / 1800
        l, r = at(float(I(y[i], *OPEN['L']))), at(-float(I(y[i], *OPEN['R'])))
        l, r = l + (a[cl] - l) * back[i], r + (a[cr] - r) * back[i]
        A[i, :89] = np.interp(np.arange(89), [0, cl, cl + 1, cr - 1, cr, 88], [0, l, l, r, r, np.pi])
        if back[i] > 0:                                # and the doubled ones part
            A[i, :89] = np.interp(np.arange(89), [0, cl, cr, 88], [0, l, r, np.pi]) * back[i] + A[i, :89] * (1 - back[i])
    f = A / (2 * np.pi) * 3600
    lo = f.astype(int) % 3600
    k = (f - f.astype(int))[..., None]
    rows = np.arange(len(y))[:, None]
    P = fine[rows, lo] * (1 - k) + fine[rows, (lo + 1) % 3600] * k
    # her shoulders fall away in front of and behind their ridge
    if TRY['shape']:                                     # not a barrel: the cloth hangs a little back between and beside, so firelight finds a chest under it
        k = np.exp(-((P[..., 1] - 330) / 34) ** 2) * (P[..., 2] > 0)
        P[..., 2] -= k * (3.2 * np.exp(-(P[..., 0] / 13) ** 2) + 5 * ss(50, 68, np.abs(P[..., 0])))
    k = ss(275, 225, y)[:, None] * ss(38, 62, np.abs(P[..., 0])) * ss(100, 88, np.abs(P[..., 0]))
    P[..., 1] += k * np.minimum(((P[..., 2] + 24) / 40) ** 2, 1.6) * 13
    # the cloth ends just inside the fold of the collar (whole.py lays the collar on it), high behind and lower in front
    flat = P[..., 1].copy()
    top = I(P[0, :, 2], (-50, 191), (-34, 193), (-19, 201), (-5, 211), (8, 220), (40, 222))
    k = np.clip((262 - P[..., 1]) / 64, 0, 1)
    P[..., 1] = np.where(P[..., 1] < 262, 262 - k * (262 - top), P[..., 1])
    # the skin in the opening: her throat above, and lower down not far behind the cloth
    s = np.s_[:, cl + 1:cr]
    x, y0, z0 = P[s][..., 0], flat[s], P[s][..., 2]
    share = (x - x[:, -1:]) / np.maximum(x[:, :1] - x[:, -1:], 1e-6)
    high = 200 + 21 * np.abs(2 * share - 1) ** 4         # it meets the cloth where that begins
    y1 = np.where(y0 < 262, 262 - (262 - y0) / 64 * (262 - high), y0)
    lap = 1.2 if SECOND else .2                          # how far it goes on behind the edge of the dress; at .2 the page showed through in dashes
    left, right = I(y1, *OPEN['L']) + lap, -I(y1, *OPEN['R']) - lap
    x = np.where(y0 < 262, right + (left - right) * share, x)
    z = np.maximum(bare(x, y1) + .6, z0 - I(y1, (222, 60), (262, 9), (290, 6), (315, .3)))
    if TRY['shift']:                                     # her undershirt: close to her skin at its edge, then it bridges over to just behind the dress
        n = neckline(x)
        k = ss(0, 40, y1 - n)
        z = np.where(y1 > n, np.maximum(z, (bare(x, y1) + 2.2) * (1 - k) + (z0 - I(y1, (250, 9), (285, 4.5), (315, .3))) * k), z)
    P[s] = np.stack([x, y1, np.where(y0 < 315, np.minimum(z, z0), z0)], -1)
    v = P.reshape(-1, 3)
    yv = v[:, 1]
    skin = np.zeros(P.shape[:2], bool)
    skin[s] = y0 < 315
    nk, ch, pl = I(yv, (192, 1), (221.8, 0)) * skin.ravel(), ss(430, 335, yv), ss(425, 480, yv)          # her skin twists with her neck: held() in whole.py
    add('trunk', P, 'trunk', weigh(len(v), neck=nk, chest=(1 - nk) * ch, spine=(1 - nk) * (1 - ch) * (1 - pl), pelvis=(1 - nk) * (1 - ch) * pl), keep=[cl, cl + 1, cr - 1, cr], open_to=int((y < 315).sum()))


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
    P = rings(np.full(7, 438.), BELT[0] + out, BELT[1] + out, BELT[2] - out, 120, 2.2)
    P[..., 1] = y0[:, None] + 5 * np.maximum(np.sin(a), 0)[None] * np.cos(a)[None] ** 2 + 2.5 * np.cos(a)[None] * (np.sin(a)[None] > 0)     # tied on her left, it sags that way
    w = weigh(P.shape[0] * 120, spine=.5, pelvis=.5)
    add('belt', P, 'dark', w)


ARM = dict(R=[(-46, 6), (-40, 18), (-24, 31), (-6, 34), (14, 32), (45, 30), (90, 30.5), (130, 32), (163, 33), (176, 32)],
           fore=[(150, 17), (176, 20), (205, 21), (235, 19.5), (270, 17), (300, 15.5), (322, 15), (330, 15)])

if TRY['shape']:                                     # her sleeves were 3 to 5 wider than drawn at the shoulder
    ARM['R'] = [(-46, 6), (-40, 17), (-24, 28.5), (-6, 31), (14, 28.5), (45, 27), (90, 28), (130, 30), (163, 31), (176, 30)]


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
    out = np.abs(P[..., 0])
    if TRY['shape']:                                 # and round, in front and behind as at the side: it had a square corner from three-quarter views
        out = out + 17 * np.minimum(np.abs(P[..., 2] + 24) / 33, 1.3) ** 2 * ss(62, 90, out)
    top = I(out, (54, 217), (78, 229.5), (96, 237), (104, 242), (110, 248), (120, 266), (131, 300))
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
    q[-1] = 203                                      # rolled in under itself until it meets her arm
    r = np.r_[24, 33, 37, 38.5, 38, 37, 37, 36, 34.5, 30, 21.5]
    if TRY['shape']:
        r = r * np.r_[1, np.full(9, .91), 1]
    P = tube(q, r[:, None] * np.ones(nu), r[:, None] * np.ones(nu) * 1.0, '', '')
    c = P.mean(1, keepdims=True)
    tilt = (P[..., 0] - c[..., 0]) * s / 36
    P[..., 1] -= tilt * np.linspace(4, 9, len(q))[:, None]
    e = np.repeat(ss(140, 215, q), nu)
    add(n + ' cuff', P, 'sleeve', weigh(P.shape[0] * nu, **{n + 'elbow': 1 - e, n + 'fore': e}))
    q = np.arange(150, 331, 4.)
    r = I(q, *ARM['fore'])[:, None] * np.ones(nu)
    P = tube(q, r * .96 * I(q, (235, 1), (300, .74), (330, .67))[:, None], r * I(q, (270, 1), (330, .97))[:, None], '', '')
    v = P.reshape(-1, 3)
    e = along(v, el, el - sh, wr - el, 30)
    add(n + ' fore', P, 'skin', weigh(len(v), **{n + 'arm': (1 - e) ** 2, n + 'elbow': 2 * e * (1 - e), n + 'fore': e ** 2}))


FOOT = {1: 65., -1: -59.}                             # how far each foot is from her middle
LEG = dict(half=[(520, 40), (600, 47), (700, 42), (800, 32), (840, 30), (880, 31.5), (910, 29.5), (940, 25), (970, 21), (985, 20.5), (996, 23), (1012, 24)],
           front=[(520, 44), (600, 48), (700, 38), (800, 20), (850, 14), (880, 13), (910, 12), (940, 8), (970, 2), (985, 0), (1000, 3), (1012, 3)],
           back=[(520, -56), (600, -58), (700, -56), (800, -56), (850, -58), (880, -60), (910, -59), (940, -54.5), (970, -50), (985, -49), (1000, -55), (1012, -55)])
BOOT = dict(half=[(1002, 24.5), (1008, 25), (1030, 23.5), (1050, 24), (1065, 27), (1078, 32), (1090, 36.5), (1100, 39), (1107, 40), (1109, 41.5), (1122, 41.5), (1124, 39.5)],
            front=[(1002, 6), (1008, 7), (1030, 13), (1043, 25), (1056, 43), (1064, 62), (1070, 78), (1077, 88), (1085, 95), (1095, 99), (1107, 100), (1109, 103), (1122, 103), (1124, 100)],
            back=[(1002, -57), (1008, -58), (1030, -55), (1046, -55), (1060, -58), (1082, -62), (1100, -63), (1107, -63), (1109, -65), (1122, -65), (1124, -63)])

if SECOND:                                           # slimmer below the knee, a neater boot
    FOOT = {1: 57., -1: -54.}
    LEG['half'] = [(520, 40), (600, 45), (700, 39), (800, 31), (860, 30.5), (900, 28), (930, 23.5), (960, 20), (985, 20), (1000, 21.5), (1012, 22)]
    BOOT['half'] = [(1002, 23), (1008, 23.2), (1030, 21.6), (1050, 21.4), (1065, 23.2), (1078, 26.5), (1090, 30), (1100, 31.8), (1107, 32.3), (1109, 34), (1122, 34), (1124, 32.5)]
    BOOT['front'] = [(1002, 6), (1008, 7), (1025, 10), (1048, 22), (1062, 32), (1071, 43), (1078, 61), (1083, 80), (1088, 93), (1097, 99), (1107, 100), (1109, 103), (1122, 103), (1124, 100)]


def leg(s, n):
    nu = 80
    hp, kn, an = side('hip', s), side('knee', s), side('ankle', s)
    y = np.arange(520, 1013, 5.)
    P = rings(y, *(I(y, *LEG[k]) for k in ('half', 'front', 'back')), nu, 2.1, I(y, (520, 50 * s), (800, (57 if SECOND else 62) * s), (870, FOOT[s] + s), (1012, FOOT[s])))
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
    if TRY['shape'] and not SECOND:                  # as long as drawn, a tenth narrower: drawn, they are as wide as a man's
        P[..., 0] = mid + (P[..., 0] - mid) * (1 - .10 * ss(1040, 1080, y))[:, None]
    P[0] = P[0].mean(0) + (P[0] - P[0].mean(0)) * .8
    # the sole has a heel block and a waist cut up between heel and ball
    P = np.concatenate([P, P[-1:].mean(1, keepdims=True) + (P[-1:] - P[-1:].mean(1, keepdims=True)) * .5, np.repeat(P[-1:].mean(1, keepdims=True), nu, 1)])
    arch = np.exp(-((P[..., 2] + 14) / 13) ** 4) * (P[..., 1] > 1113)
    P[..., 1] -= arch * 9
    ank = np.repeat(ss(1034, 1004, np.r_[y, 1124, 1124]), nu) * .55
    add(n + ' boot', P, 'dark', weigh(P.shape[0] * nu, **{n + 'foot': 1 - ank, n + 'shin': ank}))


def hand(s, n):
    """The hand drawn in the full-body picture (hands.py) on the end of the arm, palm to her thigh. The left one is its mirror."""
    wr, tp = side('wr', s), side('tip', s)
    t = (tp - wr) / np.linalg.norm(tp - wr)
    W = np.array([0, 0, 1.]) - t * t[2]
    W /= np.linalg.norm(W)
    U = np.cross(t, W)
    U *= np.sign(U[0] * s)
    q, f, w, dg = MESH
    at = lambda v: wr + v[..., :1] * W + v[..., 1:2] * t + (v[..., 2:] if v.shape[-1] > 2 else 0) * U
    if np.linalg.det(np.stack([W, t, U])) < 0:
        f = f[:, ::-1]
    names = ('hand', 'fore', 'fingers', 'mids', 'tips', 'thumb', 'thumbtip')
    D = at(HM.to_hand(HM.DIGIT))
    HAND[n] = dict(t=t, U=U, W=W, wr=wr, k=[(D[1, j] + D[2, j]) / 2 for j in range(3)], th=[D[4, 1], D[4, 2]], ta=D[4, 3] - D[4, 1])
    add(n + ' hand', at(q)[:, None], 'hand', weigh(len(q), **{n + b: w[:, i] for i, b in enumerate(names)}), F=f, dg=dg, flat=q[:, :2])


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
