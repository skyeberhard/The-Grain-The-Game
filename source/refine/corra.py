"""Corra: gray eyes [ch04] and the pen she forgets behind her ear [ch03]. Which ear is a guess."""
import cv2
import numpy as np

from eyes import gray_eyes
from ink import INK, lay, line, noise, shape
import collars
import stance
import their_hands

# top of her left ear in the drawings that show it: x, y
EAR = {0: (192, 134), 1: (188, 134), 2: (188, 134), 3: (190, 134), 4: (188, 133), 6: (187, 133), 8: (184, 133), 9: (183, 132.5),
       10: (180, 131), 12: (174, 130), 13: (172, 130), 14: (167, 130), 15: (158, 129), 16: (126, 128), 17: (118, 128),
       18: (105, 128), 19: (104, 128), 20: (97, 128), 22: (92, 128)}


def pen(heads, cell):
    cw, ch = cell
    at = sorted(EAR)
    for f in range(at[0], at[-1] + 1):
        r, c = divmod(f, 10)
        q = heads[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
        ex, ey = (np.interp(f, at, [EAR[k][i] for k in at]) for i in (0, 1))
        side, front = np.sin(np.radians(6 * f)), np.cos(np.radians(6 * f))
        point = lambda u: np.array([ex - u * side - 7 * front * max(u, 0) / 40, ey - 2.5 - u * .20 + max(u, 0) * .10 * front])
        tail, neck, nib = point(-24), point(15), point(24)
        along = (nib - tail) / (np.linalg.norm(nib - tail) + 1e-6)
        across = np.array([-along[1], along[0]])
        size = (ch, cw)
        rgb = q[..., :3].astype(np.float32)
        yy, xx = np.mgrid[:ch, :cw]
        # her ear sits in front of it
        ear = (np.abs(xx - ex) < 13) & (yy > ey - .5) & (rgb[..., 0] > 95) & (rgb[..., 0] > rgb[..., 2] * 1.35)
        free = np.where(ear, 0., 1.) * (q[..., 3] > 120)
        shaft = [tail + across * 1.3, neck + across * 1.7, neck - across * 1.7, tail - across * 1.3]
        lay(rgb, line(size, [tail, neck], 5.6) * free, INK)
        lay(rgb, shape(size, [neck + across * 2.6, nib + along * 1.2, neck - across * 2.6]) * free, INK)
        lay(rgb, shape(size, shaft) * free, [168, 112, 62])
        lay(rgb, line(size, [tail + across * .9, neck + across * 1.1], 1.0) * free, [110, 68, 38])
        lay(rgb, shape(size, [neck + across * 1.4, nib, neck - across * 1.4]) * free, [138, 138, 142])
        q[..., :3] = rgb.clip(0, 255).round()


def shoulders(skin):
    """Behind and beside her neck the peeling left bare skin in patches, which showed through her hair as orange streaks.
    It is the collar of her smock there, in the shade of her hair."""
    x, y, w, h = 1, 1406, 869, 62
    img = skin[y:y + h, x:x + w]
    cols, rows = np.arange(w)[None], np.arange(h)[:, None]
    slope = rows * .28                                                # past the dark smudges the peeling left there
    beside = np.clip((136 - slope - cols) / 3, 0, 1) + np.clip((cols - 299 - slope) / 3, 0, 1)
    m = beside.clip(0, 1) * np.clip((h - 2 - rows) / 5, 0, 1)
    cloth = np.ones_like(img) * np.float32([99, 97, 93])
    cloth *= (.55 + .45 * np.clip((rows - 36) / 24, 0, 1))[..., None]                 # deep inside her collar
    img[...] = img * (1 - m[..., None]) + cloth * m[..., None]


def tidy(skin):
    """Scraps the peeling left: a dashed black line down one shin, and dark squiggles across her shoulders that were never folds."""
    for x, y, w, h in ((5, 560, 396, 166), (408, 560, 396, 166)):
        img = skin[y:y + h, x:x + w].clip(0, 255).astype(np.uint8)
        dark = (cv2.medianBlur(img, 31).astype(int) - img).max(2) > 34
        dark = cv2.dilate(dark.astype(np.uint8), np.ones((5, 5), np.uint8))
        skin[y:y + h, x:x + w] = cv2.inpaint(img, dark, 5, cv2.INPAINT_TELEA)
    x, y, w, h = 1, 1462, 869, 60
    img = skin[y:y + h, x:x + w]
    smooth = cv2.GaussianBlur(cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), (0, 0), 3)
    cols, rows = np.arange(w)[None], np.arange(h)[:, None]
    m = np.clip((cols - 330) / 20, 0, 1) * np.clip((h - rows) / 20, 0, 1)
    img[...] = img * (1 - m[..., None]) + smooth * m[..., None]

    # the smudge beside her badge, where the front and side pictures meet: brought up to the shade of the cloth round it
    x, y, w, h = 5, 1510, 862, 190
    img = skin[y:y + h, x:x + w]
    light = cv2.GaussianBlur(img.mean(2), (0, 0), 16)
    cols = np.arange(w)[None]
    m = np.clip((96 - cols) / 16, 0, 1) + np.clip((cols - 810) / 20, 0, 1)
    img *= (1 + m * (np.clip(np.median(light) / light, 1, 1.6) - 1))[..., None]


def shoes(body, skin):
    """Slip-ons as they are in her full-body picture: plain brown-gray leather, a few creases, a thin sole. The peeled ones were smudges."""
    for n, seed in (('L boot', 3), ('R boot', 4)):
        v = body.verts(n)
        lo, hi = np.floor(body.uv[v].min(0)).astype(int), np.ceil(body.uv[v].max(0)).astype(int) + 1
        w, h = hi - lo
        size = (h, w)
        high = np.interp(np.arange(h), *_height(body, v, lo[1]))
        rows, cols = high[:, None] * np.ones(size), np.arange(w)[None] * np.ones(size)
        img = np.ones((h, w, 3), np.float32) * np.float32([102, 88, 73])
        img *= (1 + .10 * noise(size, 3, seed) + .10 * noise(size, 12, seed + 1))[..., None]
        rng = np.random.default_rng(seed)
        for _ in range(26):
            c, r = rng.uniform(0, w), rng.uniform(h * .15, h * .6)
            lay(img, line(size, [(c, r), (c + rng.uniform(6, 20), r + rng.uniform(-3, 5))], 1.4), [70, 58, 48], rng.uniform(.3, .7))
        top, foot = rows.min(), 1073.
        lay(img, np.clip((top + 7 - rows) / 2, 0, 1).astype(np.float32), [78, 66, 56])
        lay(img, np.clip(1.6 - np.abs(rows - top - 8), 0, 1).astype(np.float32), INK, .8)
        lay(img, np.clip((rows - foot + 10) / 1.5, 0, 1).astype(np.float32), [72, 58, 46])
        lay(img, np.clip(1.6 - np.abs(rows - foot + 10), 0, 1).astype(np.float32), INK, .85)
        skin[lo[1]:hi[1], lo[0]:hi[0]] = img


def _height(body, v, y0):
    """Which height on her each row of the shoe's picture shows."""
    r = np.unique(np.round(body.uv[v, 1], 1))
    return r - y0, [body.pos[v][np.abs(body.uv[v, 1] - k) < .6][:, 1].mean() for k in r]


def stand(body):
    stance.hang(body, 'rest', 'L', (15, 180, 2), (12, 118, 26))
    stance.hang(body, 'rest', 'R', (-15, 180, 6), (-9, 118, 40))
    for s in 'LR':
        stance.curl(body, 'rest', s, .7, .5, .5, .5)
    stance.slope(body, [(58, 226), (74, 235), (90, 244), (104, 256), (118, 277), (128, 305)])


def refine(body, skin, heads):
    cell = body.meta['cell']
    stand(body)
    shoulders(skin)
    tidy(skin)
    shoes(body, skin)
    their_hands.move(body, skin, 'corra', their_hands.corra(body, skin))
    heads = gray_eyes(heads, cell)
    collars.undress(heads, cell, collars.CORRA)
    collars.fit(body, heads, cell, collars.CORRA)
    collars.collar(body, skin, collars.CORRA)
    collars.tuck(body, heads, cell)
    pen(heads, cell)
    return None, heads
