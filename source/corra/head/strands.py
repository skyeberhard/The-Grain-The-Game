"""strands.py: Corra's loose hair. The curls are traced on the head-on drawing (across, down) with their depth read off the side drawings; the fine hairs that break her outline are placed by rule."""
import numpy as np
from scipy.interpolate import CubicSpline

from form import BUN, HAIR, HEAD, MID, cameras, reach, unit

# (across, down, depth) on the head-on drawing, and how thick
CURLS = [
    (17, [(236, 320, 62), (222, 395, 45), (200, 465, 32), (188, 530, 26), (204, 588, 38), (230, 640, 58), (220, 700, 66), (184, 742, 56), (196, 790, 50)]),
    (12, [(246, 350, 40), (226, 440, 22), (206, 515, 14), (214, 585, 14), (196, 645, 26), (178, 700, 34), (194, 756, 28)]),
    (8, [(262, 290, 190), (250, 370, 180), (254, 440, 166), (248, 500, 152), (262, 540, 138)]),
    (6, [(172, 380, -50), (142, 455, -62), (164, 520, -70), (134, 580, -66), (130, 628, -60), (166, 652, -58)]),
    (10, [(190, 440, -70), (160, 520, -86), (182, 585, -92), (162, 640, -86), (186, 700, -80)]),
    (9, [(214, 480, -40), (232, 560, -52), (212, 620, -56), (232, 680, -50)]),
    (15, [(562, 320, 84), (580, 405, 82), (600, 460, 88), (636, 520, 82), (624, 575, 72), (592, 622, 66), (610, 682, 62), (626, 728, 58)]),
    (10, [(556, 350, 56), (572, 440, 44), (590, 520, 36), (572, 590, 40), (596, 650, 48), (640, 690, 48), (600, 716, 44)]),
    (6, [(546, 320, 186), (562, 395, 172), (553, 450, 162), (542, 500, 156), (549, 548, 142)]),
    (6, [(648, 380, -56), (672, 455, -66), (640, 530, -74), (660, 595, -70), (640, 640, -64)]),
    (9, [(606, 450, -70), (578, 530, -86), (590, 590, -92), (566, 640, -86), (584, 690, -80)]),
    # over her forehead
    (6, [(398, 218, 262), (386, 256, 272), (362, 288, 274), (326, 306, 268)]),
    (9, [(352, 232, 252), (330, 285, 262), (324, 326, 262), (308, 352, 254)]),
    (9, [(318, 250, 240), (304, 306, 250), (312, 340, 250), (318, 356, 246)]),
    (9, [(284, 262, 218), (276, 316, 226), (262, 352, 218)]),
    (6, [(478, 240, 254), (476, 285, 264), (488, 318, 262), (508, 336, 254)]),
    (9, [(498, 260, 244), (508, 306, 252), (524, 338, 244), (540, 352, 232)]),
    (7, [(520, 280, 232), (538, 332, 232), (554, 390, 210)]),
    (4, [(420, 214, 262), (452, 236, 286), (474, 290, 300), (480, 350, 296)]),
    (4, [(370, 222, 262), (330, 262, 290), (300, 320, 298), (296, 372, 284)]),
]
# down her nape, and out of the bottom of the bun: where it really is, in her own space
NAPE = [
    (12, [(-52, 535, -196), (-66, 600, -214), (-40, 660, -210), (-62, 720, -214), (-44, 775, -206)]),
    (12, [(44, 535, -200), (60, 595, -220), (32, 655, -214), (58, 715, -218), (40, 780, -208)]),
    (9, [(-14, 540, -236), (-34, 600, -250), (-8, 655, -240), (-26, 712, -246)]),
    (9, [(70, 520, -224), (90, 580, -250), (66, 640, -244), (88, 690, -250), (70, 730, -240)]),
    (9, [(-78, 520, -222), (-96, 575, -246), (-72, 635, -242), (-92, 692, -246), (-76, 738, -236)]),
    (8, [(-128, 500, -130), (-140, 570, -146), (-118, 630, -142), (-138, 690, -146)]),
    (8, [(130, 500, -130), (142, 565, -146), (120, 625, -142), (140, 688, -146)]),
]


LINE = np.array([(-180, 62), (-130, 61), (-112, 57), (-100, 50), (-94, 36), (-90, 14), (-82, 5), (-54, 16), (-38, 7), (-22, 0), (-7, -15), (3, -21), (9, -15), (18, -4), (34, 7), (62, 8), (82, 5), (90, 14), (95, 36), (101, 50), (113, 57), (130, 61), (180, 62)], float)
line_at = lambda a: np.interp((np.asarray(a) + 180) % 360 - 180, LINE[:, 0], LINE[:, 1])


def wave(p, w):
    """From the side a curl winds as much as it does from the front, a quarter turn out of step: it is a loose corkscrew."""
    t = np.linspace(0, len(p) - 1, 5 * len(p) - 4)
    q = np.stack([CubicSpline(np.arange(len(p)), p[:, k])(t) for k in range(3)], 1)
    trend = np.stack([np.convolve(np.pad(q[:, 0], 7, 'edge'), np.ones(15) / 15, 'valid')], 1)[:, 0]
    q[:, 2] += 1.1 * np.gradient(q[:, 0] - trend) / (np.abs(np.gradient(q[:, 0] - trend)).max() + 1e-6) * np.clip(np.abs(q[:, 0] - trend).max(), 5, 20) * np.clip(t / 3, 0, 1)
    return q


def place(p):
    """From the head-on drawing into her space."""
    cam, dc, yc = cameras()
    _, n, a, b, s = cam[0]
    u, v, z = np.array(p, float).T
    k = s * (1 + z / dc)
    x, y = (u - a) / k, (v - yc - b) / k
    return np.stack([x, yc + (y + z * np.sin(n)) / np.cos(n), z], 1)


def paths(seed=5):
    rng = np.random.default_rng(seed)
    out = [(wave(place(p), w) if p[0][2] < 150 else place([(u, v, z - (24 if i == 0 else 12) if z > 200 else z) for i, (u, v, z) in enumerate(p)]), w * .8) for w, p in CURLS] + [(wave(np.array(p, float), w), w) for w, p in NAPE]
    # each traced curl is a bundle: one or two finer hairs run with it and part from it lower down
    for p, w in list(out):
        for _ in range(2 if w > 8 else 1):
            t = np.linspace(0, 1, len(p))[:, None]
            out.append((p + rng.normal(0, 1, 3) * 3 + t * rng.normal(0, 1, 3) * [13, 10, 13] + 5 * np.sin(6 * t + rng.uniform(0, 6, 3)), max(w * .32, 2.4)))
    # fine hairs that lift off the mass and curl back in
    for _ in range(230):
        a, e = rng.uniform(-180, 180), np.degrees(np.arcsin(rng.uniform(-.93, .42)))
        if abs(a) < 34 and e > -30 or e > line_at(a) - 26:
            continue
        side = np.sign(a) if a else 1
        turn, drop = rng.uniform(12, 34) * side * (1 if abs(a) < 120 else -.6), rng.uniform(14, 34)
        t = np.linspace(0, 1, 6)
        aa, ee = np.radians(a + turn * t), np.radians(np.clip(e + drop * t ** 1.2, -88, line_at(a + turn * t) + 2))
        U = np.stack([np.cos(ee) * np.sin(aa), np.sin(ee), np.cos(ee) * np.cos(aa)], 1)
        lift = rng.uniform(8, 26) * np.sin(np.pi * np.minimum(t * rng.uniform(.75, 1.05), 1)) - 5
        out.append((MID + U * (reach(U, HAIR) + lift)[:, None], rng.uniform(1.6, 3.)))
    # wisps along the hairline, so that it never ends in a hard hem
    for _ in range(170):
        a = rng.choice([-1, 1]) * rng.uniform(30, 118)
        e0 = float(line_at(a)) - rng.uniform(4, 16 if abs(a) < 88 else 44)
        t = np.linspace(0, 1, 6)
        ln = rng.uniform(10, 26) if abs(a) < 88 else rng.uniform(8, 18)
        aa = np.radians(a + rng.uniform(-3, 9) * np.sign(a) * t + rng.uniform(1, 3) * np.sin(5 * t + rng.uniform(0, 6)))
        ee = np.radians(e0 + ln * t)
        U = np.stack([np.cos(ee) * np.sin(aa), np.sin(ee), np.cos(ee) * np.cos(aa)], 1)
        base = np.minimum(reach(U, HAIR), reach(U, HEAD) + 12 + 16 * (1 - t))
        out.append((MID + U * (base + rng.uniform(0, 5))[:, None], rng.uniform(2.4, 5.5)))
    # locks gathered off the back of her head into the bun
    for _ in range(46):
        ph = rng.uniform(0, 2 * np.pi)
        o = np.array([np.cos(ph), np.sin(ph)])
        start = MID + (lambda d: d * (reach(d[None], HAIR)[0] - 7))(unit(np.array([o[0] * 200, 40 + o[1] * 150, -230.])))
        r = BUN['size'] * [.98, .98, 1]
        t = rng.uniform(.5, 1.6) * rng.choice([1, 1, -1])
        on = lambda th, p: BUN['mid'] + np.array([np.sin(th) * np.cos(p), np.sin(th) * np.sin(p), -np.cos(th)]) * r * rng.uniform(1., 1.06)
        out.append((np.array([start, (start + on(2.0, ph)) / 2 + [0, 0, -4], on(1.75, ph + .1 * t), on(1.4, ph + .5 * t), on(1.05, ph + t)]), rng.uniform(3, 7)))
    for _ in range(60):                                              # and round the bun
        a, n0, bend = rng.uniform(0, 2 * np.pi), rng.uniform(.9, 1.9), rng.uniform(.8, 1.7) * rng.choice([-1, 1])
        t = np.linspace(0, 1, 6)
        ph, th = a + bend * t, n0 + .3 * np.sin(3 * t)
        U = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)], 1)
        r = 1 + rng.uniform(.08, .26) * np.sin(np.pi * t * .9) - .04
        out.append((BUN['mid'] + U * BUN['size'] * r[:, None], rng.uniform(1.6, 3.2)))
    return out
