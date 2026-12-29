"""Thomas: the coat back to near black [he can't stand Society green, ch18], the right little finger short and healed smooth
[ch01, ch15], nails rimmed black [ch01], the scar over the left ear [ch10, ch35]."""
import cv2
import numpy as np

import collars
from ink import INK, lay, line, noise, shape
import stance
import their_hands

LUM = np.float32([.3, .59, .11])
KEEP = [(1105, 1505, 640, 442), (1790, 1505, 90, 250), (1058, 2002, 110, 110)]          # hands, spade handle, blade
# top of his left ear in the drawings that show it
EAR = {3: 170, 4: 168, 6: 166, 8: 164, 10: 162, 12: 152, 14: 146, 15: 141, 16: 127, 17: 120, 18: 113, 20: 103, 22: 97}


def charcoal(rgb, dark, floor=40):
    """Takes the olive out. Grok drew this coat a warm near-black; brightening it for the game had turned it green."""
    lum = rgb @ LUM
    warm = np.clip((rgb[..., 0] / (rgb[..., 2] + 4) - 1.36) / .12, 0, 1) * np.clip((lum - floor) / 25, 0, 1)      # skin stays
    gray = (lum * dark)[..., None] * np.float32([1.01, .985, 1.02])
    return rgb * warm[..., None] + gray * (1 - warm[..., None])


def coat(skin):
    saved = [(b, skin[b[1]:b[1] + b[3], b[0]:b[0] + b[2]].copy()) for b in KEEP]
    boots = skin[2000:2175, :1056].copy()
    skin[...] = charcoal(skin, .80)
    skin[2000:2175, :1056] = boots * .85
    for (x, y, w, h), was in saved:
        skin[y:y + h, x:x + w] = was


def collar(heads, cell):
    """The same coat where it shows on the head drawings. The face and hair above it aren't touched."""
    cw, ch = cell
    for f in range(60):
        r, c = divmod(f, 10)
        q = heads[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
        rgb = q[..., :3].astype(np.float32)
        olive = np.clip((rgb[..., 1] - rgb[..., 2] - 2) / 5, 0, 1) * np.clip((rgb[..., 1] - rgb[..., 0] + 11) / 5, 0, 1)
        olive = cv2.GaussianBlur(cv2.morphologyEx(olive, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), (0, 0), 1)
        olive *= np.clip((np.arange(ch)[:, None] - 158) / 8, 0, 1)
        m = olive[..., None]
        q[..., :3] = (rgb * (1 - m) + charcoal(rgb, .80, 25) * m).clip(0, 255).round()


def finger(body):
    """Ends the right little finger a little past its last joint and rounds it off."""
    k = np.where(body.part == 218)[0]
    p = body.pos[k]
    mid = p.mean(0)
    axis = np.linalg.svd(p - mid, full_matrices=False)[2][0]
    axis *= np.sign(axis[1])                             # toward the tip, y runs down
    s = (p - mid) @ axis
    top = s.max()
    cut = top - 15.                                      # about 14 mm shorter
    beyond = np.clip((s - cut) / (top - cut), 0, 1)
    core = mid + np.outer(s, axis)
    ring = p - core
    centre = ring[(s > cut - 6) & (s < cut)].mean(0)
    dome = np.sqrt(np.clip(1 - beyond ** 2, 0, 1))
    p2 = mid + np.outer(np.minimum(s, cut) + 4.0 * np.sin(beyond * np.pi / 2), axis) + centre + (ring - centre) * np.where(s > cut, dome, 1)[:, None]
    body.pos[k] = np.where((s > cut)[:, None], p2, p)
    # smooth skin at the end: every point there borrows its color from just before the cut, so no nail
    row = body.uv[k][(s > cut - 3) & (s < cut)][:, 1]
    body.uv[k, 1] = np.where(s > cut - 1, np.minimum(body.uv[k, 1], row.min()), body.uv[k, 1])


def scar(heads, cell):
    """A pale parting through the hair over his left ear, wrapped round the head so it holds as you walk past."""
    cw, ch = cell
    at = sorted(EAR)
    for f in range(at[0], at[-1] + 1):
        r, c = divmod(f, 10)
        q = heads[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
        turn = np.arcsin(np.clip((np.interp(f, at, [EAR[k] for k in at]) - 141) / 48, -1, 1))
        az = turn + np.linspace(-.24, .34, 26)
        t = np.linspace(0, 1, 26)
        pts = np.stack([141 + 48 * np.sin(az), 119.5 - 5 * t + 1.6 * np.sin(t * np.pi)], 1)[np.abs(az) < 1.25]
        if len(pts) < 5:
            continue
        rgb = q[..., :3].astype(np.float32)
        solid = (q[..., 3] > 200).astype(np.float32)
        lay(rgb, line((ch, cw), pts, 3.0) * solid, [22, 15, 17], .8)
        for i in range(0, len(pts) - 1, 5):                # hair falls across it
            lay(rgb, line((ch, cw), pts[i:i + 4], 1.3) * solid, [128, 96, 88], .75)
        q[..., :3] = rgb.clip(0, 255).round()


def yoke(skin):
    """Under his collar the peeling left scrambled strips of cloth and skin. The coat below carries on up instead."""
    x, y, w, h = 4, 4, 1149, 96
    cols = np.arange(w)[None]
    below = cv2.GaussianBlur(skin[y + h + 4:y + h + 18, x:x + w].mean(0)[None], (0, 0), 3)
    coat = np.repeat(below, h, 0) * (1 + .07 * noise((h, w), 4, 12))[..., None]
    coat = np.minimum(coat, 74)
    front = np.clip(np.minimum(cols - 170, 410 - cols) / 10, 0, 1)      # his throat and shirt, seen between the collar's points
    m = (1 - front) * np.clip((h + 6 - np.arange(h)[:, None]) / 12, 0, 1)
    skin[y:y + h, x:x + w] = skin[y:y + h, x:x + w] * (1 - m[..., None]) + coat * m[..., None]


def throat(skin):
    """His open shirt ended in a square of speckled skin. Now it comes to a point above the buttons."""
    x, y, w, h = 170, 4, 262, 126
    img = skin[y:y + h, x:x + w]
    size = (h, w)
    flesh, shade = np.float32([137, 103, 82]), np.float32([92, 68, 56])
    rows, cols = np.arange(h)[:, None], np.arange(w)[None]
    lay(img, np.clip((94 - rows) / 6, 0, 1) * np.ones(size, np.float32), [36, 35, 38])                          # his shirt, in shade
    scrap = np.clip((112 - rows) / 3, 0, 1) * np.clip((rows - 80) / 4, 0, 1) * np.clip((62 - np.abs(cols - 132)) / 4, 0, 1)
    lay(img, scrap, [30, 29, 31])                                                                               # what was left of the square
    m = shape(size, [(64, 8), (200, 8), (198, 84), (190, 94), (168, 108), (132, 127), (96, 108), (74, 94), (66, 84)])
    lay(img, m, flesh)
    lay(img, m * np.clip((70 - rows) / 4, 0, 1), shade)                                                         # under his jaw
    lay(img, m * shape(size, [(72, 88), (84, 92), (132, 117), (180, 92), (192, 88), (168, 108), (132, 127), (96, 108)]), shade, .6)
    lay(img, line(size, [(74, 94), (96, 108), (132, 127), (168, 108), (190, 94)], 2.4), INK, .9)


def stand(body):
    stance.hang(body, 'rest', 'L', (26, 150, 0), (22, 140, 26))
    stance.curl(body, 'rest', 'L', .7, .5, .4, .5)
    stance.hang(body, 'rest', 'R', (-26, 148, 10), (-34, 125, 46))
    stance.twist(body, 'rest', 'R', 0, (-32, 0, 0))
    stance.hold(body, 'rest', 'R')
    stance.slope(body, [(66, 191), (82, 210), (100, 224), (118, 237), (134, 250), (148, 267), (162, 292), (172, 325)])
    stance.spade(body)


def refine(body, skin, heads):
    cell = body.meta['cell']
    stand(body)
    coat(skin)
    right = their_hands.thomas(body, skin)
    finger(body)
    their_hands.move(body, skin, 'thomas', right)
    collar(heads, cell)
    collars.undress(heads, cell, collars.THOMAS)
    collars.fit(body, heads, cell, collars.THOMAS)
    yoke(skin)
    throat(skin)
    collars.collar(body, skin, collars.THOMAS)
    collars.tuck(body, heads, cell, True)
    scar(heads, cell)
    return None, heads
