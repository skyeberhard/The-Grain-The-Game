"""Herrin's own hands, and the pieces the other two's are drawn with (their_hands.py). The peeled body had one hand, mirrored. Here each gets its own skin and thicker fingers.
Right: burn across the heel [ch09], split thumbnail [ch08, which thumb is Skylar's sheet's choice], soot in the creases.
Left: the same worn hand without the burns.

Drawn in the chart of rig/hand.py: x towards the thumb, y from the wrist to the fingertips, three pixels to a unit."""
import numpy as np

from ink import INK, lay, line, noise, shape

TILE = (648, 1472, 692, 460)              # back and palm of the shared hand on the skin sheet
OWN = 692                                 # the right hand's copy sits this far to the right of it
BACK, PALM = (4, 1), (348, 1)             # where chart (0, -10) falls inside the tile
# each finger: x at knuckle, middle joint, end joint, tip; the same for y; thickness
FINGERS = [((64.5, 67, 67.5, 68), (60, 90, 108, 127), (7.6, 7.3, 6.7, 5.7)), ((48.5, 49.5, 50, 50), (61, 95, 116, 134), (7.8, 7.5, 6.9, 5.8)),
           ((32.5, 32.3, 33, 34), (61, 94, 113, 127), (7.4, 7.0, 6.4, 5.4)), ((18, 17, 17.7, 19.5), (60, 89, 104, 114.5), (6.8, 6.2, 5.6, 4.9))]
THUMB = ((58, 71, 80.5, 85.5), (24, 45, 71, 98), (10.5, 9.2, 7.9, 6.2))
SKIN, SHADE = np.float32([168, 124, 96]), np.float32([128, 91, 70])
SOOT = np.float32([58, 44, 38])


def on(tile, pts):
    return (np.asarray(pts, float) + [0, 10]) * 3 + tile


def finger_backs(img, tone=(SKIN, SHADE), fold=1., nails=None):
    """Redrawn: the peeled fingers had a stair-stepped shadow over two of them and no clean nails."""
    SKIN, SHADE = tone
    size = img.shape[:2]
    at = lambda pts: on(BACK, pts)
    yy = np.mgrid[:size[0], :size[1]][0]
    below = np.clip((yy - (62 + 10) * 3) / 14, 0, 1)
    side = np.zeros(size, np.float32)
    side[:, :BACK[0] + 78 * 3] = 1
    lay(img, below * side, SKIN)
    for x, y, r in FINGERS:
        far = [(x[i] - r[i] * 1.6, y[i]) for i in range(4)]
        near = [(x[i] - r[i] * .30, y[i]) for i in range(4)]
        lay(img, shape(size, at([(far[0][0], 66), *far[1:], (far[3][0], y[3] + 8), (near[3][0], y[3] + 8), *near[1:][::-1], (near[0][0], 72)])), SHADE)
        for j, tall in ((1, 5.0), (2, 3.6)):                          # knuckle: a pale swelling with folds across it
            c, w = np.array([x[j], y[j]]), r[j]
            t = np.linspace(0, 2 * np.pi, 20)
            lay(img, shape(size, at(c + np.stack([np.cos(t) * w * .72, np.sin(t) * tall], 1))), SKIN * 1.09, .75)
            for d, k in ((-tall * .75, .62), (-.6, .8), (tall * .6, .66)):
                lay(img, line(size, at([c + [-w * k, d - .7], c + [0, d + .7], c + [w * k, d - .5]]), 1.7), INK, .72 * fold)
        # nail: short, square, dark all round
        c, w = np.array([x[3], y[3] - 5.4]), r[3] * .80
        nail(img, at([c + [-w, -4.6], c + [-w * .6, -6.0], c + [w * .6, -6.0], c + [w, -4.6], c + [w * .95, 5], c + [-w * .95, 5]]), **(nails or {}))
    for a, b in ((0, 1), (1, 2), (2, 3)):                             # the webs between the fingers
        x = (FINGERS[a][0][0] + FINGERS[b][0][0]) / 2
        lay(img, line(size, at([(x + .4, 52), (x, 60), (x - .2, 72)]), 2.2), INK, .7)


def nail(img, pts, split=None, base=(172, 146, 122), light=(196, 172, 148), edge=.95):
    size = img.shape[:2]
    lay(img, shape(size, pts), base)
    low = np.array(pts)
    mid = low.mean(0)
    lay(img, shape(size, mid + (low - mid) * [.45, .8] + [-3, 0]), light, .8)
    lay(img, line(size, [*pts, pts[0]], 2.6), INK, edge)
    if split is not None:
        lay(img, line(size, split, 3.4), INK)


def thumb_back(img, split, tone=(SKIN, SHADE), fold=1., nails=None):
    SKIN, SHADE = tone
    size = img.shape[:2]
    (x, y, r) = THUMB
    a, b = np.array([x[2], y[2]]), np.array([x[3], y[3]])
    along = (b - a) / np.linalg.norm(b - a)
    across = np.array([along[1], -along[0]])
    p = lambda c, s, t: c + across * s + along * t
    at = lambda pts: on(BACK, pts)
    lay(img, shape(size, at([(70, 62), (100, 62), (104, 112), (74, 112)])), SKIN)
    lay(img, shape(size, at([p(a, -9, -8), p(b, -9, 6), p(b, -2.6, 6), p(a, -3.4, -6)])), SHADE)
    for d in (-3.2, 0, 3):
        lay(img, line(size, at([p(a, -5.6, d - .6), p(a, 0, d + .8), p(a, 5.4, d - .4)]), 1.8), INK, .75 * fold)
    c = p(b, .4, -6.6)
    pts = [p(c, -4.9, -4.6), p(c, -3.2, -6.8), p(c, 3.2, -6.8), p(c, 4.9, -4.6), p(c, 4.6, 6.2)]
    if split:                                                          # a notch bitten out of the end, and the crack above it
        pts += [p(c, 2.0, 6.6), p(c, .9, 1.6), p(c, -.6, 6.4)]
        crack = at([p(c, .9, 2.4), p(c, 1.5, -1.4), p(c, .5, -4.2), p(c, 1.0, -6.6)])
    pts += [p(c, -4.6, 6.2)]
    nail(img, at(pts), crack if split else None, **(nails or {}))


def grime(img, tile, seed, much, dirt=SOOT):
    """Soot sits in patches with hard edges, as his face shadows do."""
    size = img.shape[:2]
    n = noise(size, 9, seed) * .7 + noise(size, 4, seed + 1) * .5
    window = np.zeros(size, np.float32)
    window[:, tile[0]:tile[0] + 336] = 1
    lay(img, np.clip((n - (1.02 - much)) * 9, 0, 1) * window, dirt, .50)


def scars(img, seed, count, box, tile):
    size = img.shape[:2]
    rng = np.random.default_rng(seed)
    for _ in range(count):
        c, a, k = np.array([rng.uniform(*box[0]), rng.uniform(*box[1])]), rng.uniform(-.9, .9), rng.uniform(2, 4.6)
        d = np.array([np.cos(a), np.sin(a)]) * k
        lay(img, line(size, on(tile, [c - d, c + d * .1 + [0, .6], c + d]), 3.4), [120, 66, 50], .85)
        lay(img, line(size, on(tile, [c - d * .8, c + d * .1 + [0, .6], c + d * .8]), 1.6), [206, 164, 138])


def burn_bar(img):
    """'A bar of white ran across the heel of it with a red edge coming up.' [ch09] It runs round the outer edge of the hand,
    so some of it shows while he holds the hammer."""
    size = img.shape[:2]
    wob = noise((1, 80), 5, 77)[0]
    def bar(tile, x0, x1, y0, y1, grow):
        s = np.linspace(0, 1, 40)
        mid = np.stack([x0 + (x1 - x0) * s, y0 + (y1 - y0) * s], 1)
        half = (3.3 + grow) * np.clip(np.sin(np.linspace(np.pi * .5, np.pi, 40)) * 2.2, 0, 1)      # it thins out to nothing
        up = mid - np.stack([0 * s, half + wob[:40] * 1.6], 1)
        dn = mid + np.stack([0 * s, half + wob[40:] * 1.6], 1)
        return shape(size, on(tile, np.concatenate([up, dn[::-1]])))
    for tile, x0, x1, y0, y1 in ((PALM, -6, 62, 25, 15), (BACK, -6, 24, 25, 28)):
        lay(img, bar(tile, x0, x1 + 2.5, y0, y1, 2.6), [158, 78, 58])
        lay(img, bar(tile, x0, x1 + 1.2, y0, y1, 1.0), [126, 48, 38])
        lay(img, bar(tile, x0, x1, y0, y1, 0), [214, 184, 158])
        lay(img, bar(tile, x0, x1 - 3, y0 + 1.6, y1 + 1.6, -2.8), [192, 156, 130])


def palm_side(img, dark):
    """Calluses at the root of every finger, and black in the creases."""
    size = img.shape[:2]
    for x, y, r in FINGERS:
        t = np.linspace(0, 2 * np.pi, 20)
        lay(img, shape(size, on(PALM, np.array([x[0], y[0] - 4]) + np.stack([np.cos(t) * r[0] * .8, np.sin(t) * 3.4], 1))), [166, 122, 92], .9)
        for j in (0, 1, 2):
            lay(img, line(size, on(PALM, [(x[j] - r[j] * .9, y[j] + (9 if j == 0 else 0)), (x[j], y[j] + (10.4 if j == 0 else 1.4)), (x[j] + r[j] * .9, y[j] + (9 if j == 0 else 0))]), 2.4), INK, dark)


def skins(skin):
    """Paints both hands and points out where the right one now lives."""
    x, y, w, h = TILE
    left = skin[y:y + h, x:x + w].copy()
    finger_backs(left)
    right = left.copy()
    for img, split, dark, much, seed in ((left, False, .45, .20, 61), (right, True, .8, .42, 71)):
        thumb_back(img, split)
        palm_side(img, dark)
        grime(img, BACK, seed, much)
        grime(img, PALM, seed + 5, much + .05)
    scars(left, 5, 4, ((16, 66), (14, 56)), BACK)
    scars(right, 8, 9, ((14, 70), (4, 58)), BACK)
    scars(right, 9, 6, ((18, 66), (64, 100)), BACK)
    burn_bar(right)
    skin[y:y + h, x:x + w] = left
    skin[y:y + h, x + OWN:x + OWN + w] = right[:, :skin.shape[1] - x - OWN]


def thicken(body, side, grow, knuckle, tile=TILE):
    """Fattens each finger round its own middle line, most at the joints, nothing where it leaves the palm."""
    k = body.verts(side + ' hand')
    first = 210 if side == 'L' else 215
    chart = body.uv[k] - [tile[0], tile[1]]
    chart = np.where(chart[:, :1] < PALM[0], chart - BACK, chart - PALM) / 3 - [0, 10]
    for d in range(5):
        mine = body.part[k] == first + d
        q, p = chart[mine], body.pos[k[mine]]
        x, y, _ = THUMB if d == 4 else FINGERS[d]
        if d == 4:
            a, b = np.array([x[1], y[1]]), np.array([x[3], y[3]])
            s = (q - a) @ (b - a) / np.linalg.norm(b - a)
            joints = [np.hypot(x[2] - x[1], y[2] - y[1])]
        else:
            s = q[:, 1]
            joints = [y[1], y[2]]
        cuts = np.linspace(s.min(), s.max(), 13)
        slot = np.clip(np.digitize(s, cuts) - 1, 0, 11)
        mid = np.array([(p[slot == i].min(0) + p[slot == i].max(0)) / 2 if (slot == i).any() else [np.nan] * 3 for i in range(12)])
        ok = ~np.isnan(mid[:, 0])
        spots = (cuts[:-1] + cuts[1:]) / 2
        axis = np.stack([np.interp(s, spots[ok], mid[ok, i]) for i in range(3)], 1)
        g = grow + knuckle * sum(np.exp(-((s - j) / 5.) ** 2) for j in joints)
        g = g * np.clip((s - s.min()) / 9, 0, 1) * np.clip((s.max() - s) / 4 + .5, 0, 1)
        body.pos[k[mine]] = p + (p - axis) * g[:, None]


def hands(body, skin):
    skins(skin)
    thicken(body, 'L', .12, .10)
    thicken(body, 'R', .19, .14)
    body.uv[body.verts('R hand'), 0] += OWN
