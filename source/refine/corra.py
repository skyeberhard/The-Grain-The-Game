"""Corra: gray eyes [ch04] and the pen she forgets behind her ear [ch03]. Which ear is a guess."""
import numpy as np

from eyes import gray_eyes
from ink import INK, lay, line, shape
import collars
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
        tail, neck, nib = point(-30), point(33), point(43)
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


def refine(body, skin, heads):
    cell = body.meta['cell']
    shoulders(skin)
    their_hands.move(body, skin, 'corra', their_hands.corra(body, skin))
    heads = gray_eyes(heads, cell)
    collars.undress(heads, cell, collars.CORRA)
    collars.fit(body, heads, cell, collars.CORRA)
    collars.collar(body, skin, collars.CORRA)
    collars.tuck(body, heads, cell)
    pen(heads, cell)
    return None, heads
