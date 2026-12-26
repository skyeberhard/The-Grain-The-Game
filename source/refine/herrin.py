"""Herrin: apron burned mostly to holes [ch02], right forearm half as big again [ch02], fingers that don't all bend [ch05],
a rag hanging from the apron pocket [ch08]. Also paints out the smears the peeling left on his hips."""
import cv2
import numpy as np
from scipy import ndimage as ndi

from body import BONE
from herrin_hands import hands
from ink import INK, lay, line, noise, shape

ELBOW, WRIST = np.array([-172., 420, -16]), np.array([-224., 531, 2])      # rig/body3.py
APRON = (5, 1475, 640, 453)              # on the skin sheet: x, y, width, height
BIB = (118, 160, 300, 270)
BIB_TILE = (1660, 40)                    # its own patch of the sheet, now that it is a layer of its own
FRONT = {61: (8, 258), 62: (8, 258)}      # which columns of each leg face forward
VEST = np.float32([64, 60, 60])
TROUSERS = np.float32([50, 40, 36])

# clusters of holes in the hanging part: middle x, middle y, half width, half height, in pixels of APRON
HOLES = [(150, 150, 74, 74), (300, 128, 84, 46), (236, 268, 86, 66), (120, 330, 50, 84), (348, 330, 74, 74), (500, 330, 66, 92),
         (558, 150, 34, 62), (72, 210, 30, 60), (440, 412, 70, 40), (212, 408, 60, 44)]
# and in the bib, in pixels of BIB
BIB_HOLES = [(92, 82, 58, 46), (214, 112, 46, 66), (112, 188, 80, 38), (238, 214, 40, 34), (22, 150, 26, 34), (272, 60, 18, 30)]
RAG_SPOT = (392, 130, 96, 120)           # kept free of holes


def burn(size, holes, seed, big=13):
    """Signed distance into the burned part, in pixels (positive where the leather is gone). Each cluster is a lace of ragged holes:
    big ones that have run together, with small ones round them."""
    yy, xx = np.mgrid[:size[0], :size[1]].astype(np.float32)
    f = np.full(size, -9., np.float32)
    for x, y, a, b in holes:
        f = np.maximum(f, 1 - np.hypot((xx - x) / a, (yy - y) / b))
    f = f + noise(size, big, seed) * .95 + noise(size, big * .4, seed + 1) * .42 + noise(size, 2.2, seed + 2) * .10
    return distance(f > .22)


def distance(gone):
    if not gone.any():
        return np.full(gone.shape, -99., np.float32)
    return (ndi.distance_transform_edt(gone) - ndi.distance_transform_edt(~gone)).astype(np.float32)


def tidy(d, crumbs=60):
    """No leather left hanging in mid air, and no pinholes too small to read as holes."""
    lab, n = ndi.label(d < 0)
    size = ndi.sum(d < 0, lab, range(1, n + 1))
    gone = (d >= 0) | ((lab > 0) & (lab != 1 + int(np.argmax(size))))
    lab, n = ndi.label(gone)
    size = np.r_[1e9, ndi.sum(gone, lab, range(1, n + 1))]
    return distance(gone & (size[lab] > crumbs))


def scorch(img, d, seed):
    """Leather round a hole: a black char line, a hard-edged burned band, and a rust-colored rim where the edge has curled to the light."""
    wide = 8 + 5 * noise(d.shape, 14, seed)
    lay(img, np.clip((d + wide) / 1.5, 0, 1), [38, 26, 20], .85)
    rim = -2.6 - 3.4 * np.clip(noise(d.shape, 10, seed + 3) * 1.6 + .1, 0, 1)            # thick in places, gone in others
    lay(img, ((d > rim) & (d < -2.6)).astype(np.float32), [122, 78, 48], .9)
    lay(img, np.clip((d + 2.6) / 1.2, 0, 1), INK)


def apron(skin, alpha):
    x, y, w, h = APRON
    img = skin[y:y + h, x:x + w]
    d = burn((h, w), HOLES, 11, 15)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    # the hem is burned back too, in torn points
    along = np.arange(w)
    torn = 30 * np.clip(noise((1, w), 17, 5)[0], -.2, 1) + 13 * np.abs((along / 23 + noise((1, w), 9, 6)[0]) % 1 - .5) * 2
    d = np.maximum(d, yy - (h - 12 - torn))
    rx, ry, rw, rh = RAG_SPOT
    keep = np.clip(1 - np.maximum(np.abs(xx - rx - rw / 2) / (rw / 2 + 6), np.abs(yy - ry - rh / 2) / (rh / 2 + 6)), -.3, .3) * 80
    d = np.minimum(d, -keep)
    d = np.where(yy < 26, np.minimum(d, -14), d)                      # the waist band holds it all together
    d = tidy(d)
    scorch(img, d, 21)
    alpha[y:y + h, x:x + w] = np.clip(.5 - d * .5, 0, 1) * 255
    rag(img)


def rag(img):
    """A stitched pocket with an oily rag hanging out of it. Which hip is a guess."""
    img = img[:, :RAG_SPOT[0] + RAG_SPOT[2] + 20]
    img = img[:, -(RAG_SPOT[2] + 40):]                                # a window whose left edge is 20 before the spot
    size = img.shape[:2]
    pocket = [(24, 150), (112, 144), (114, 236), (98, 247), (38, 250), (26, 240)]
    lay(img, shape(size, np.add(pocket, (3, 4))), INK, .55)
    lay(img, shape(size, pocket), [66, 48, 36])
    lay(img, shape(size, [(24, 150), (112, 144), (112, 158), (24, 164)]), [84, 62, 46])
    lay(img, line(size, pocket + pocket[:1], 2.2), INK)
    inner = [(30, 168), (31, 236), (41, 244), (95, 241), (108, 233), (107, 162)]
    for a, b in zip(inner[:-1], inner[1:]):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / 6))
        for t in np.arange(n) / n:
            p = np.add(a, np.subtract(b, a) * t)
            lay(img, line(size, [p, p + np.subtract(b, a) / n * .5], 1.1), [128, 98, 72], .8)
    cloth = [(42, 140), (56, 132), (74, 137), (90, 131), (99, 142), (96, 164), (103, 186), (96, 212), (88, 204),
             (81, 224), (71, 210), (62, 219), (56, 196), (48, 200), (50, 172), (40, 156)]
    lay(img, shape(size, np.add(cloth, (4, 5))), INK, .6)
    lay(img, shape(size, cloth), [146, 134, 116])
    lay(img, shape(size, [(74, 137), (90, 131), (99, 142), (96, 164), (103, 186), (96, 212), (88, 204), (86, 176), (78, 156)]), [98, 88, 77])
    lay(img, shape(size, [(54, 178), (68, 172), (72, 190), (64, 200), (55, 194)]), [72, 62, 54], .8)       # oil
    lay(img, line(size, cloth + cloth[:1], 2.2), INK)
    for fold in ([(58, 140), (61, 160), (57, 184)], [(76, 142), (74, 166), (80, 200)], [(90, 140), (87, 158)]):
        lay(img, line(size, fold, 1.3), INK, .85)


def bib(body, skin, alpha):
    """The top half was painted on his trunk, so its holes could only be painted too. Now it is a second skin just off his chest,
    with real holes, and his vest is drawn underneath."""
    x, y, w, h = BIB
    under = skin[y:y + h, x:x + w]
    img = under.copy()
    edge = np.subtract([(147, 168), (166, 168), (170, 178), (377, 178), (380, 168), (404, 168), (407, 212), (410, 300), (410, 360),
                        (404, 429), (122, 429), (124, 368), (131, 320), (136, 240)], (x, y))
    whole = shape((h, w), edge)
    d = burn((h, w), BIB_HOLES, 37, 12)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    tabs = np.minimum(np.hypot((xx - (158 - x)) / 22, (yy - (190 - y)) / 30), np.hypot((xx - (392 - x)) / 22, (yy - (190 - y)) / 30))
    d = np.where(tabs < 1, np.minimum(d, -12), d)                     # the straps still have something to hold
    d = np.where((yy < 24) & (np.abs(xx - w * .5) > 24), np.minimum(d, -12), d)
    d = np.where(yy > h - 14, np.minimum(d, -12), d)
    d = tidy(d)
    scorch(img, d, 41)
    lay(img, line((h, w), [*edge, edge[0]], 3.4), INK)
    solid = np.minimum(whole, np.clip(.5 - d * .5, 0, 1))

    vest = np.ones_like(under) * VEST
    for px, py, bend, k in ((40, 70, 9, 90), (84, 20, -8, 120), (120, 120, 12, 90), (190, 30, -10, 110), (226, 110, 9, 110), (258, 60, -7, 90)):
        fold = [(px, py), (px + bend, py + k * .5), (px + bend * .3, py + k)]
        lay(vest, shape((h, w), [*fold, (px + bend * .3 + 9, py + k * .9), (px + bend + 12, py + k * .5)]), VEST * .62)
        lay(vest, line((h, w), fold, 2.0), INK)
    mid = w * .5
    lay(vest, line((h, w), [(mid, 0), (mid + 2, h * .5), (mid, h)], 2.4), INK)
    for by in (36, 92, 148, 204):                                     # his vest's buttons
        t = np.linspace(0, 2 * np.pi, 16)
        lay(vest, shape((h, w), np.stack([mid + 11 + 5.5 * np.cos(t), by + 5.5 * np.sin(t)], 1)), INK)
        lay(vest, shape((h, w), np.stack([mid + 10.4 + 3.8 * np.cos(t), by - .6 + 3.8 * np.sin(t)], 1)), [104, 88, 70])
    shadow = ndi.shift(solid, (8, 5), order=1, mode='nearest')        # the leather's shadow falls down and to one side
    lay(vest, (shadow > .5).astype(np.float32), VEST * .42)
    m = whole * np.clip((h - 6 - yy) / 3, 0, 1)
    under[...] = under * (1 - m[..., None]) + vest * m[..., None]

    tx, ty = BIB_TILE
    skin[ty:ty + h, tx:tx + w] = img
    alpha[ty:ty + h, tx:tx + w] = solid * 255
    alpha[ty - 4:ty, tx - 4:tx + w + 4] = 0
    alpha[ty - 4:ty + h + 4, tx - 4:tx] = 0
    alpha[ty - 4:ty + h + 4, tx + w:tx + w + 4] = 0
    alpha[ty + h:ty + h + 4, tx - 4:tx + w + 4] = 0
    start, count = body.meta['range']['trunk']
    faces = body.index[start:start + count].reshape(-1, 3)
    uv = body.uv[faces]
    inside = ((uv > [x, y]) & (uv < [x + w, y + h])).all(2).any(1) & (np.ptp(uv, axis=1).max(1) < 60)
    inside &= (uv > [x - 40, y - 40]).all((1, 2)) & (uv < [x + w + 40, y + h + 4]).all((1, 2))
    old, faces = np.unique(faces[inside], return_inverse=True)
    lift = np.interp(body.uv[old, 1], [y, y + 40, y + h - 60, y + h], [2.5, 5, 5, 2])
    body.layer('bib', old, faces.reshape(-1, 3), body.pos[old] + body.normal[old] * lift[:, None], body.uv[old] - [x, y] + [tx, ty], 201)


def plain(skin, box, base, mask, seed):
    """Flat cloth with a few drawn folds, over a patch the peeling smeared."""
    x, y, w, h = box
    img = skin[y:y + h, x:x + w]
    cloth = np.ones_like(img) * base
    cloth *= (1 - .16 * (noise((h, w), 26, seed) > .25))[..., None]
    rng = np.random.default_rng(seed)
    for _ in range(max(3, w * h // 26000)):
        px, py, k = rng.integers(20, w - 20), rng.integers(10, h - 40), rng.integers(28, 70)
        bend = rng.integers(-14, 15)
        lay(cloth, line((h, w), [(px, py), (px + bend * .3, py + k * .5), (px + bend, py + k)], 1.6), INK, .6)
    a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 7)[..., None]
    img[...] = img * (1 - a) + cloth * a


def shade_front(size, seed):
    cols = np.arange(size[1])[None] + 9 * noise(size, 20, seed)
    a, b = FRONT[seed]
    rows = np.arange(size[0])[:, None] + 7 * noise(size, 15, seed + 9)
    return ((cols > a) & (cols < b) & (rows < size[0] - 34)).astype(np.float32)


def smears(skin):
    # upper legs, seen only through the apron and from behind
    for box, seed in (((1086, 4, 536, 330), 51), ((2, 748, 538, 372), 52)):
        m = np.ones((box[3], box[2]), np.float32)
        m[-16:] = 0
        plain(skin, box, TROUSERS, m, seed)
    # the front of his legs is in the apron's shade, so what shows through the holes is darker than the leather round them
    for x, seed in ((1086, 61), (2, 62)):
        top = 4 if seed == 61 else 748
        img = skin[top:top + 336, x:x + 536]
        lay(img, shade_front((336, 536), seed), [27, 21, 20], .8)
    # hips, all the way round except his tied apron strings at the back
    x, y, w, h = 5, 484, 1077, 257
    m = np.ones((h, w), np.float32)
    m[:, 660:930] = 0
    m[:6] = 0
    plain(skin, (x, y, w, h), TROUSERS, m, 53)
    # a skin-colored fleck on the apron's edge
    x, y, w, h = APRON
    side = skin[y:y + h, x + w - 42:x + w]
    fleck = ndi.binary_dilation(side @ np.float32([.3, .59, .11]) > 95, iterations=5)
    lay(side, fleck.astype(np.float32), [58, 45, 38])


def forearm(body):
    """Thickens the right forearm round its own bone; nothing at the elbow bend moves out from under the cuff."""
    bone = (WRIST - ELBOW) / np.linalg.norm(WRIST - ELBOW)
    length = np.linalg.norm(WRIST - ELBOW)
    for name in ('R arm', 'R cuff'):
        k = body.verts(name)
        t = (body.pos[k] - ELBOW) @ bone / length
        grow = np.interp(t, [-.75, -.35, 0, .18, .5, .75, 1.0, 1.1], [0, .16, .42, .56, .54, .38, .14, .05])
        if name == 'R cuff':                                          # the rolled cloth stays outside the arm
            grow = np.interp(t, [-.4, -.15, .05, .5], [.22, .50, .70, .74])
        axis = ELBOW + np.outer(t * length, bone)
        inside = np.where(t < 0, .55, 1)                              # above the elbow the bone bends away
        body.pos[k] += (body.pos[k] - axis) * (grow * inside)[:, None]


def stiff(body, side, digit, middle, end):
    """One finger that won't curl: its middle and end joints pass some of their bend back to the joint before."""
    first = 210 if side == 'L' else 215
    k = np.where(body.part == first + digit)[0]
    root, mid, tip = (BONE[side + n] for n in ('fingers', 'mids', 'tips'))
    w = body.weight
    moved = w[k, tip] * end
    w[k, tip] -= moved
    w[k, mid] += moved
    moved = w[k, mid] * middle
    w[k, mid] -= moved
    w[k, root] += moved


def soft_neck(heads, cell):
    """The head drawing used to stop in a hard line across his collar when you looked down at him. Now it fades into the body."""
    cw, ch = cell
    fade = np.clip((223 - np.arange(ch)) / 13, 0, 1)
    for r in range(6):
        heads[r * ch:(r + 1) * ch, :, 3] = (heads[r * ch:(r + 1) * ch, :, 3] * fade[:, None]).round()


def refine(body, skin, heads):
    alpha = np.full(skin.shape[:2], 255, np.float32)
    smears(skin)
    apron(skin, alpha)
    bib(body, skin, alpha)
    hands(body, skin)
    soft_neck(heads, body.meta['cell'])
    forearm(body)
    stiff(body, 'R', 0, .45, .75)        # first finger lies along the hammer
    stiff(body, 'L', 3, .70, .90)        # little finger stands off the tongs
    stiff(body, 'L', 2, .25, .60)
    return alpha, heads
