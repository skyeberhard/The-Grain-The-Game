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


def line_at(a):
    from sculpt import LINE
    return np.interp((np.asarray(a) + 180) % 360 - 180, LINE[:, 0], LINE[:, 1])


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
    out = [(wave(place(p), w) if p[0][2] < 150 else place([(u, v, z - (24 if i == 0 else 12) if z > 200 else z) for i, (u, v, z) in enumerate(p)]), max(w * .55, 2.8)) for w, p in CURLS] + [(wave(np.array(p, float), w), w * .55) for w, p in NAPE]
    # each traced curl has a finer hair running with it that parts from it lower down
    for p, w in list(out) * 3:
        u = np.linspace(0, 1, len(p))[:, None]
        out.append((p + rng.normal(0, 1, 3) * 3 + u * rng.normal(0, 1, 3) * [16, 12, 16] + 6 * np.sin(6 * u + rng.uniform(0, 6, 3)), rng.uniform(1.5, 2.8)))

    def lie(aa, ee, lift):
        ra, re = np.radians(aa), np.radians(ee)
        U = np.stack([np.cos(re) * np.sin(ra), np.sin(re), np.cos(re) * np.cos(ra)], 1)
        hair_, head_ = reach(U, HAIR), reach(U, HEAD)
        front = np.interp(np.abs((aa + 180) % 360 - 180), [45, 75], [1, 0])
        return MID + U * (np.minimum(hair_, head_ + 14 + 60 * (1 - front)) + lift)[:, None]
    q = np.linspace(0, 1, 9)
    # her hair is swept back off the temples, over the tops of her ears, to the bun. These locks lie on the mass and wear its paint
    for sx in (-1, 1):
        for _ in range(26):
            a0, a1 = rng.uniform(24, 84), rng.uniform(100, 160)
            aa = a0 + (a1 - a0) * q
            edge = np.interp(aa, [20, 40, 60, 78, 92, 110, 150], [-2, 5, 9, 4, 6, 22, 26])
            up = rng.uniform(0, 34) * (1 - .4 * q)
            out.append((lie(sx * aa, edge - up + 2 * np.sin(rng.uniform(4, 8) * q + rng.uniform(0, 6)), rng.uniform(-1.5, 1.5) + 4 * np.sin(np.pi * q)), rng.uniform(2.5, 7), 1))
        for _ in range(12):                                          # its edge in front of her ear ends in points that sweep down and back
            a0 = rng.uniform(34, 70)
            aa = a0 + rng.uniform(2, 8) * q ** 1.3
            e0 = line_at(sx * a0) - rng.uniform(10, 18)
            out.append((lie(sx * aa, e0 + (line_at(sx * a0) - e0 + rng.uniform(0, 12)) * q, 1.5 + 2 * np.sin(np.pi * q) - 3 * q), rng.uniform(2.5, 6), 1))
        for _ in range(6):                                           # a few fine ones slip out of the hairline and hang
            a0 = rng.uniform(40, 80)
            out.append((lie(sx * (a0 + rng.uniform(-2, 6) * q + 1.6 * np.sin(5 * q + rng.uniform(0, 6))), float(line_at(sx * a0)) - 6 + rng.uniform(14, 30) * q, 9 + 5 * np.sin(np.pi * q)), rng.uniform(1.6, 2.6)))
        for _ in range(34):                                          # up from the nape
            a0 = rng.uniform(100, 178)
            e0 = line_at(a0) + rng.uniform(-4, 2)
            aa, ee = a0 + (rng.uniform(158, 184) - a0) * q, e0 + (rng.uniform(22, 34) - e0) * q ** .9
            out.append((lie(sx * aa, ee, -1 + 4 * np.sin(np.pi * q)), rng.uniform(2.5, 6), 1))
        for _ in range(20):                                          # and short ones that escape there
            a0 = rng.uniform(98, 176)
            out.append((lie(sx * (a0 + rng.uniform(-7, 7) * q ** 1.5 + 1.5 * np.sin(6 * q + rng.uniform(0, 6))), line_at(a0) - 5 + rng.uniform(8, 20) * q, -2 + 6 * q), rng.uniform(1.4, 2.4)))
    # fine hairs that lift off the mass and curl back in, combed the same way
    for _ in range(330):
        a, e = rng.uniform(-180, 180), np.degrees(np.arcsin(rng.uniform(-.93, .3)))
        if abs(a) < 34 and e > -30 or e > line_at(a) - 26:
            continue
        side = np.sign(a) if a else 1
        turn, drop = rng.uniform(24, 72) * side * (1 if abs(a) < 130 else -.5), rng.uniform(6, 26)
        lift = rng.uniform(8, 30) * np.sin(np.pi * np.minimum(q * rng.uniform(.75, 1.05), 1)) - 5
        out.append((lie(a + turn * q, np.clip(e + drop * q ** 1.4, -88, line_at(a + turn * q) - 2), lift), rng.uniform(1.2, 2.4), 1))
    # what hangs: loose waves from beside and behind her ears, her nape, and the bottom of the bun. Hairs go in small bundles that wind together and part at the ends
    def hang(root, low, out_, many, thick):
        n = 14
        t = np.linspace(0, 1, n)
        away = unit((root - MID) * [1, 0, 1])
        side = np.array([away[2], 0, -away[0]])
        far, start, big, drift = rng.uniform(140, 230), rng.uniform(0, 6), rng.uniform(5, 17), rng.uniform(-22, 22)
        for k in range(many):
            down = low - rng.uniform(0, 70) * (k > 0)
            y = root[1] + (down - root[1]) * t
            turn = 2 * np.pi * (y - root[1]) / far + start + rng.normal(0, .25)
            b = big * rng.uniform(.75, 1.25) * np.minimum(1, 2.5 * t)
            p = root + rng.normal(0, 3.5, 3) + np.outer(3 * np.sin(np.pi * t) + (out_ + rng.normal(0, 9)) * np.sin(np.pi / 2 * t) + b * np.cos(turn), away) + np.outer(b * np.sin(turn) + (drift + rng.normal(0, 9)) * t, side)
            p[:, 1] = y
            out.append((p, thick if k == 0 else rng.uniform(1.3, 2.4)))
    spot = lambda a, e, lift=-3.: lie(np.array([a]), np.array([e]), lift)[0]
    for sx in (-1, 1):
        for _ in range(8):
            hang(spot(sx * rng.uniform(98, 150), rng.uniform(8, 44)), rng.uniform(570, 770), rng.uniform(-30, 22), 4, rng.uniform(3, 6))
        for _ in range(3):
            hang(spot(sx * rng.uniform(56, 80), rng.uniform(-8, 6)), rng.uniform(520, 740), rng.uniform(-14, 14), 3, rng.uniform(2.5, 4))
        for _ in range(4):
            hang(spot(sx * rng.uniform(118, 166), rng.uniform(44, 58)), rng.uniform(590, 740), rng.uniform(-25, 5), 3, rng.uniform(2, 3.6))
        for _ in range(16):                                          # over the top, from her parting down
            a0, a1, e0, e1 = rng.uniform(14, 44), rng.uniform(70, 118), rng.uniform(-68, -50), rng.uniform(-34, -10)
            out.append((lie(sx * (a0 + (a1 - a0) * q), e0 + (e1 - e0) * q ** 1.4, -1 + 4 * np.sin(np.pi * q)), rng.uniform(3, 7.5), 1))
    for _ in range(10):
        ph, th = rng.uniform(.1, np.pi - .1), rng.uniform(.7, 2.2)
        hang(BUN['mid'] + BUN['size'] * .96 * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)]), rng.uniform(590, 790), rng.uniform(-20, 20), 4, rng.uniform(3, 5.5))
    # locks gathered off the back of her head into the bun
    for _ in range(46):
        ph = rng.uniform(0, 2 * np.pi)
        o = np.array([np.cos(ph), np.sin(ph)])
        start = MID + (lambda d: d * (reach(d[None], HAIR)[0] - 7))(unit(np.array([o[0] * 200, 40 + o[1] * 150, -230.])))
        r = BUN['size'] * [.98, .98, 1]
        t = rng.uniform(.5, 1.6) * rng.choice([1, 1, -1])
        on = lambda th, p: BUN['mid'] + np.array([np.sin(th) * np.cos(p), np.sin(th) * np.sin(p), -np.cos(th)]) * r * rng.uniform(1., 1.06)
        out.append((np.array([start, (start + on(2.0, ph)) / 2 + [0, 0, -4], on(1.75, ph + .1 * t), on(1.4, ph + .5 * t), on(1.05, ph + t)]), rng.uniform(3, 7), 1))
    for _ in range(170):                                              # and round the bun
        a, n0, bend = rng.uniform(0, 2 * np.pi), rng.uniform(.9, 1.9), rng.uniform(.8, 1.7) * rng.choice([-1, 1])
        t = np.linspace(0, 1, 6)
        ph, th = a + bend * t, n0 + .3 * np.sin(3 * t)
        U = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)], 1)
        r = 1 + rng.uniform(.08, .5) * np.sin(np.pi * t * .9) - .04
        out.append((BUN['mid'] + U * BUN['size'] * r[:, None], rng.uniform(1.6, 3.2)))
    return out
