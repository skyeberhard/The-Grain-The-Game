"""collar.py PAGE_COPY: his collar, open shirt, vest and straps beside the beard, painted from the full-body drawing alone. Run on a page copy before pack.py.

Pieced together from several drawings, the collar broke up where his old, wrapped head covered it. The full-body drawing shows it whole, from under his hair down to the open shirt.
Behind the beard nothing is drawn, so the shadowed throat already there stays."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from pack import AT, SCALE, mark
from paint import FACE
from sculpt import EARS, step
from sculpt import seen as on_drawing

REF = Path(__file__).parents[3] / 'reference/Herrin new style full body.jpg'
VERT = np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)])
# the edge of his beard and jaw on that drawing
BEARD = np.array([(478, 180), (491, 255), (497, 276), (508, 297), (522, 316), (541, 330), (561, 337), (590, 338), (612, 328), (632, 311), (640, 288), (647, 262), (650, 180)], np.int32)


# the bare side of his neck on each side drawing
THROAT = {1: [(472, 460), (492, 520), (527, 555), (570, 585), (500, 620), (395, 700), (357, 725), (365, 675), (422, 600), (417, 495)],
          -1: [(315, 460), (305, 520), (275, 560), (220, 590), (280, 620), (360, 670), (430, 725), (435, 700), (390, 630), (365, 590), (365, 500)]}


HIGH, PLAIN = 200., (70., 76.)                                      # how far down the part-turned drawings are used; where the vest starts outside each strap, his left and right
LOW = 204.                                                           # how far down his shoulders the side drawings are used


def turned(f):
    """One drawing of him turned part way, with the paper round him painted over from what lies beside it."""
    art = cv2.imread(str(FACE / f'up/{f:04d}.png'))
    alpha = cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1)[..., 3]
    near = distance_transform_edt(cv2.dilate((alpha < 200).astype(np.uint8), np.ones((9, 9))), return_indices=True, return_distances=False)
    return art[near[0], near[1]][..., ::-1].astype(np.float32)


def pick(img, p):
    """Colors at scattered points. OpenCV won't take a list longer than 32,767."""
    n = -(-len(p) // 1000)
    q = np.resize(p, (n * 1000, 2)).reshape(n, 1000, 2).astype(np.float32)
    got = cv2.remap(img, q[..., 0], q[..., 1], cv2.INTER_LINEAR)
    return got.reshape(n * 1000, *got.shape[2:])[:len(p)]


# each sleeve on the sheet: x, y, width, height, and the columns where the drawing shows it, in chart pixels from x
SLEEVES = dict(R=(5, 1397, 430, 246, 136, 303), L=(1283, 768, 447, 246, 322, 447 + 74))


def sleeves(skin):
    """The far side of each upper arm is in no drawing. It was filled line by line, which tore the strokes into gray blotches that showed when he raised the arm. Each now wears the drawn cloth of the other arm there: both run from light to dark, so the shading carries on round."""
    seen, fade = {}, 12
    for s, (x, y, w, h, a, b) in SLEEVES.items(): seen[s] = skin[y:y + h, x:x + w][:, np.arange(a, b) % w].copy()
    for s, (x, y, w, h, a, b) in SLEEVES.items():
        was = skin[y:y + h, x:x + w].copy(); gap = w - (b - a); d = np.arange(-fade, gap + fade); new = cv2.resize(seen['L' if s == 'R' else 'R'], (len(d), h), interpolation=cv2.INTER_CUBIC)
        k = np.clip(np.minimum(d + fade, gap + fade - 1 - d) / (2. * fade), 0, 1)
        at = (b + d) % w; edge = was[:, np.where(d < gap / 2, np.minimum(b + d, b - 1), np.maximum(a + w + d - gap, a + w)) % w]
        k = k[None, :, None]; was[:, at] = edge * (1 - k) + new * k; skin[y:y + h, x:x + w] = was
        for i in range(1, 4): skin[y:y + h, x - i] = was[:, w - i]; skin[y:y + h, x + w - 1 + i] = was[:, i - 1]


# the rolled cuffs, the same way
CUFFS = dict(R=(1042, 1912, 448, 103, 141, 298), L=(578, 1912, 456, 103, 398, 531))


def cuffs(skin):
    """Only the front of each rolled cuff is drawn; the rest was the same torn filling. The far side now wears the other cuff's drawn front and then its own again, so no fold sits beside its own copy."""
    seen, fade = {}, 9
    for s, (x, y, w, h, a, b) in CUFFS.items(): seen[s] = skin[y:y + h, x:x + w][:, np.arange(a, b) % w].copy()
    for s, (x, y, w, h, a, b) in CUFFS.items():
        gap = w - (b - a); one, two = seen['L' if s == 'R' else 'R'], seen[s]; n = round(gap * one.shape[1] / (one.shape[1] + two.shape[1])); was = skin[y:y + h, x:x + w].copy()
        for start, wide, new in ((b, n, one), (b + n, gap - n, two)):
            d = np.arange(-fade, wide + fade); new = cv2.resize(new, (len(d), h), interpolation=cv2.INTER_CUBIC); k = np.clip((d + fade) / (2. * fade), 0, 1)[None, :, None]; k[:, d >= 0 if start == b else d >= fade] = 1
            if start != b: k = k * np.clip((wide + fade - 1 - d) / (2. * fade), 0, 1)[None, :, None]
            at = (start + d) % w; was[:, at] = was[:, at] * (1 - k) + new * k
        skin[y:y + h, x:x + w] = was
        for i in range(1, 4): skin[y:y + h, x - i] = was[:, w - i]; skin[y:y + h, x + w - 1 + i] = was[:, i - 1]


def main(page):
    page = Path(page)
    m = json.loads((page / 'herrin.json').read_text())
    raw = (page / m['bin']).read_bytes()
    v = np.frombuffer(raw, VERT, m['verts'])
    sheet = np.array(Image.open(page / m['skin']))
    skin = sheet[..., :3].astype(np.float32)
    h, w = skin.shape[:2]
    F = np.concatenate([np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4).reshape(-1, 3) for s, n in (m['range'][k] for k in ('trunk', 'neck'))]).astype(np.int64)
    P, N, t = v['p'][:, :3] / 16., v['n'][:, :3] / 127., v['t'] / 65535. * [w, h]
    F = F[(P[F][..., 1].min(1) < 330) & (N[F][..., 2].mean(1) > -.1)]

    def flat(points, z, value, size):
        """value, spread over triangles laid out at points; the nearest one wins."""
        buf, ids = np.full(size, -1e9), np.full(size, -1)
        mark(points, z, F, buf, ids)
        y, x = np.nonzero(ids >= 0)
        T = F[ids[y, x]]
        a, b, c = points[T[:, 0]], points[T[:, 1]], points[T[:, 2]]
        cross = lambda p, q: p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
        d = cross(b - a, c - a)
        q = np.stack([x, y], 1)
        s, r = cross(q - a, c - a) / d, cross(b - a, q - a) / d
        out = value[T[:, 0]] * (1 - s - r)[:, None] + value[T[:, 1]] * s[:, None] + value[T[:, 2]] * r[:, None]
        return y, x, out
    # where the drawing lies on him: his chest, seen straight on, against the drawing
    y, x, uv = flat((P[:, :2] - [-120, 150]) * 2, P[:, 2], t, (360, 480))
    now = np.zeros((360, 480, 3), np.float32)
    now[y, x] = pick(skin, uv)
    art = cv2.imread(str(REF))[..., ::-1].astype(np.float32)
    gray = lambda q: cv2.GaussianBlur(cv2.cvtColor(q, cv2.COLOR_RGB2GRAY), (0, 0), 2)
    s = 1.43
    M = np.float32([[s / 2, 0, 578 - 120 * s], [0, s / 2, 332 + (150 - 208) * s]])
    on = np.zeros(art.shape[:2], np.uint8)
    on[365:505, 440:715] = 255                                          # from the chest, which was right already
    cc, M = cv2.findTransformECC(gray(now), gray(art), M, cv2.MOTION_AFFINE, (3, 300, 1e-7), on, 5)
    print('the drawing on his chest: match', round(cc, 3), M.round(3).tolist())
    # his shoulders are a little higher than drawn: carry vest and straps on up past their drawn edge
    empty = np.zeros(np.add(art.shape[:2], 2), np.uint8)
    for corner in ((2, 2), (art.shape[1] - 3, 2)):
        cv2.floodFill(np.ascontiguousarray(art), empty, corner, 0, (9, 9, 9), (9, 9, 9), cv2.FLOODFILL_MASK_ONLY | 4 | (1 << 8))
    empty = cv2.dilate(empty[1:-1, 1:-1], np.ones((11, 11), np.uint8))
    near = distance_transform_edt(empty, return_indices=True, return_distances=False)
    art = art[near[0], near[1]]
    # onto his sheet
    y, x, X = flat(t, P[:, 2] * 0, np.c_[P, N], (h, w))
    px = np.c_[(X[:, 0] + 120) * 2, (X[:, 1] - 150) * 2, np.ones(len(X))] @ M.T
    new = pick(art, px)
    old = skin[y, x]
    same = (X[:, 1] > 270) & (X[:, 1] < 320) & (np.abs(X[:, 0]) < 90) & (X[:, 5] > .5)
    tone = np.clip(np.median(old[same].mean(1)) / np.median(new[same].mean(1)), .6, 1.4)
    new = new * tone
    hid = np.zeros(art.shape[:2], np.uint8)
    cv2.fillPoly(hid, [BEARD], 1)
    hid = cv2.GaussianBlur(hid.astype(np.float32), (0, 0), 1.2)
    seen = 1 - np.clip(pick(hid, px) * 1.6, 0, 1)
    top = np.interp(np.abs(X[:, 0] + 4), [40, 50, 60, 80], [182, 172, 168, 172])          # above this it is hair and neck on the drawing
    k = seen * step(300, 280, X[:, 1]) * step(100, 92, np.abs(X[:, 0])) * step(-.02, .1, X[:, 5]) * step(top - 2, top + 2, X[:, 1])
    skin[y, x] = old * (1 - k[:, None]) + new * k[:, None]
    # the side of his neck, from the two side drawings: the long muscle, and the shadow under his jaw
    s, n = m['range']['neck']
    F = np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4).reshape(-1, 3).astype(np.int64)
    y, x, X = flat(t, P[:, 2] * 0, np.c_[P, N], (h, w))
    for sx, line in THROAT.items():
        side = cv2.imread(str(FACE / f'up/{EARS[sx][0]:04d}.png'))[..., ::-1].astype(np.float32)
        open_ = cv2.fillPoly(np.zeros(side.shape[:2], np.uint8), [np.array(line, np.int32)], 1)
        near = distance_transform_edt(cv2.erode(open_, np.ones((5, 5))) == 0, return_indices=True, return_distances=False)
        side = side[near[0], near[1]]
        turn = np.degrees(np.arctan2(sx * X[:, 0], X[:, 2] + 15))
        k = step(38, 62, turn)[:, None] * (turn > 0)[:, None]
        skin[y, x] = skin[y, x] * (1 - k) + pick(side, on_drawing(EARS[sx][0], (X[:, :3] - AT) * SCALE)) * k
    # and the shirt collar, strap and vest over his shoulder, which the front drawing sees only edge on
    s, n = m['range']['trunk']
    F = np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4).reshape(-1, 3).astype(np.int64)
    F = F[P[F][..., 1].min(1) < 300]
    y, x, X = flat(t, P[:, 2] * 0, np.c_[P, N], (h, w))
    for sx, (frame, _) in EARS.items():
        side = cv2.imread(str(FACE / f'up/{frame:04d}.png'))[..., ::-1].astype(np.float32)
        clear = (side.min(-1) > 170) & (np.ptp(side, axis=-1) < 14)
        near = distance_transform_edt(cv2.dilate(clear.astype(np.uint8), np.ones((9, 9))), return_indices=True, return_distances=False)
        side = side[near[0], near[1]]
        px = on_drawing(frame, (X[:, :3] - AT) * SCALE)
        k = step(.3, .55, X[:, 3] * sx) * step(LOW + 8, LOW, X[:, 1]) * step(24, 8, X[:, 2])
        skin[y, x] = skin[y, x] * (1 - k[:, None]) + pick(side, px) * k[:, None]
    # between those views, from under his beard to the lapels: the two drawings of him turned part way
    cam = np.load(FACE / 'cameras.npz')['cam']
    for f in (38, 172):
        c = cam[f - 1, 0]
        k = step(.5, .8, X[:, 3] * np.sin(c) + X[:, 5] * np.cos(c)) * step(HIGH + 12, HIGH, X[:, 1]) * step(62, 52, np.abs(X[:, 0]))
        skin[y, x] = skin[y, x] * (1 - k[:, None]) + pick(turned(f), on_drawing(f, (X[:, :3] - AT) * SCALE)) * k[:, None]
    # his chest is broader than drawn, so the drawing runs out before the armhole: the strip of vest beside each strap is stretched to reach it
    across = np.abs(X[:, 0])
    a = np.where(X[:, 0] > 0, *PLAIN) + .14 * np.maximum(X[:, 1] - 215, 0)
    fold = np.sign(X[:, 0]) * (a + (across - a) * .3)
    cloth = pick(art, np.c_[(fold + 120) * 2, (np.maximum(X[:, 1], 222) - 150) * 2, np.ones(len(X))] @ M.T) * tone
    b = a + 2
    k = step(b - 2, b + 2, across) * step(200, 210, X[:, 1]) * step(300, 288, X[:, 1]) * step(-.1, .1, X[:, 5])
    skin[y, x] = skin[y, x] * (1 - k[:, None]) + cloth * k[:, None]
    sleeves(skin); cuffs(skin)
    sheet[..., :3] = np.clip(skin, 0, 255)
    np.savez(FACE / 'collar.npz', M=M, tone=tone)
    Image.fromarray(sheet).save(page / m['skin'], quality=92, method=4, exact=True)


if __name__ == '__main__':
    main(sys.argv[1])
