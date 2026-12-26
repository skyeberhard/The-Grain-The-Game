"""Herrin: apron burned mostly to holes [ch02], right forearm half as big again [ch02], fingers that don't all bend [ch05],
a rag hanging from the apron pocket [ch08]. Also paints out the smears the peeling left on his hips."""
import cv2
import numpy as np
from scipy import ndimage as ndi

from body import BONE
from ink import INK, lay, line, noise, shape

ELBOW, WRIST = np.array([-172., 420, -16]), np.array([-224., 531, 2])      # rig/body3.py
APRON = (5, 1475, 640, 453)              # on the skin sheet: x, y, width, height
BIB = (138, 190, 270, 226)
VEST = np.float32([33, 31, 32])
TROUSERS = np.float32([50, 40, 36])

# holes in the hanging part: middle x, middle y, half width, half height, in pixels of APRON
HOLES = [(148, 128, 46, 40), (118, 176, 26, 58), (244, 150, 26, 60), (330, 112, 50, 24), (330, 208, 34, 44), (214, 268, 62, 34),
         (276, 300, 30, 52), (128, 320, 24, 74), (178, 396, 26, 60), (356, 336, 30, 66), (404, 392, 44, 34), (300, 416, 18, 40),
         (530, 300, 30, 60), (500, 392, 30, 52), (566, 180, 20, 50), (72, 250, 14, 44), (460, 318, 20, 26),
         (208, 74, 12, 8), (456, 70, 13, 9), (250, 222, 9, 8), (298, 58, 8, 7), (508, 96, 10, 9), (92, 100, 9, 10)]
BIB_HOLES = [(66, 66, 34, 27), (206, 104, 25, 50), (98, 172, 54, 22), (134, 104, 11, 14), (150, 40, 9, 6), (56, 122, 7, 8),
             (184, 194, 13, 9), (110, 36, 5, 5), (160, 138, 5, 6)]
RAG_SPOT = (392, 130, 96, 120)           # kept free of holes


def burn(size, holes, seed, rough=1.0):
    """Signed distance into the nearest hole (positive inside), with a ragged edge."""
    yy, xx = np.mgrid[:size[0], :size[1]].astype(np.float32)
    ragged = (noise(size, 11, seed) * .62 + noise(size, 4, seed + 1) * .34) * rough
    d = np.full(size, -99., np.float32)
    for x, y, a, b in holes:
        d = np.maximum(d, (1 - np.hypot((xx - x) / a, (yy - y) / b) + ragged) * min(a, b))
    return d


def drop_islands(d):
    """No leather left hanging in mid air: a scrap joined to nothing is burned away too."""
    lab, n = ndi.label(d < 0)
    size = ndi.sum(d < 0, lab, range(1, n + 1))
    scrap = (lab > 0) & (lab != 1 + int(np.argmax(size)))
    return np.where(scrap, np.maximum(3, d), d)


def scorch(img, d, seed):
    """Leather round a hole: a black char line, a brown scorched band, a dull ash rim on the side that catches light."""
    wide = 9 + 5 * noise(d.shape, 14, seed)
    lay(img, np.clip((d + wide) / 2, 0, 1), [40, 27, 20], .78)
    lit = np.roll(d, (-2, -2), (0, 1))
    lay(img, ((lit > -5) & (lit < -3.2)).astype(np.float32), [112, 86, 66], .55)
    lay(img, np.clip((d + 3.6) / 1.4, 0, 1), INK)


def apron(skin, alpha):
    x, y, w, h = APRON
    img = skin[y:y + h, x:x + w]
    d = burn((h, w), HOLES, 11)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    # the hem is burned back too
    hem = yy - (h - 13 - 16 * np.clip(noise((1, w), 16, 5), 0, 1) - 26 * np.exp(-((xx - 330) / 40) ** 2)) + 3 * noise((h, w), 3, 8)
    d = np.maximum(d, hem)
    rx, ry, rw, rh = RAG_SPOT
    keep = np.clip(1 - np.maximum(np.abs(xx - rx - rw / 2) / (rw / 2 + 6), np.abs(yy - ry - rh / 2) / (rh / 2 + 6)), -.3, .3) * 80
    d = np.minimum(d, -keep)
    d = np.where(yy < 34, np.minimum(d, -14), d)                      # the waist band holds it all together
    d = drop_islands(d)
    scorch(img, d, 21)
    alpha[y:y + h, x:x + w] = np.clip(.5 + d * -.5, 0, 1) * 255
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


def bib(skin):
    """The top half is part of his trunk, so its holes are painted: dark vest behind, in shadow at the upper edge."""
    x, y, w, h = BIB
    img = skin[y:y + h, x:x + w]
    d = burn((h, w), BIB_HOLES, 37, .75)
    edge = np.minimum(np.minimum(np.arange(w)[None] - 8, w - 14 - np.arange(w)[None]), np.arange(h)[:, None] - 6)
    d = np.minimum(d, edge * .8)
    d = drop_islands(d)
    scorch(img, d, 41)
    lay(img, np.clip(d * .6, 0, 1), VEST)
    lay(img, np.clip(d * .6, 0, 1) * (np.roll(d, (7, 5), (0, 1)) < 1), VEST * .55)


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


def smears(skin):
    # upper legs, seen only through the apron and from behind
    for box, seed in (((1086, 4, 536, 330), 51), ((2, 748, 538, 372), 52)):
        m = np.ones((box[3], box[2]), np.float32)
        m[-16:] = 0
        plain(skin, box, TROUSERS, m, seed)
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
        grow = np.interp(t, [-.75, -.35, 0, .28, .5, .8, 1.0, 1.1], [0, .12, .30, .44, .38, .20, .07, .03])
        grow = grow + (.12 if name == 'R cuff' else 0)                # the rolled cloth stays outside the arm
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
    bib(skin)
    soft_neck(heads, body.meta['cell'])
    forearm(body)
    stiff(body, 'R', 0, .45, .75)        # first finger lies along the hammer
    stiff(body, 'L', 3, .70, .90)        # little finger stands off the tongs
    stiff(body, 'L', 2, .25, .60)
    return alpha, heads
