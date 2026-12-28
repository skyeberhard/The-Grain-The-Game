"""Heads that fit their drawings, and collars that are real pieces of clothing (Corra and Thomas).

Each head is drawings laid on a 3D shell. Where the shell was smaller than the drawings it cut things off: Corra's chin and loose
curls, the tip of Thomas's nose. fit() grows it. Each drawing also ends in a slice of collar, which never met the collar painted on
the body: undress() and tuck() take that out, and collar() builds the collar from the reference pictures as its own piece."""
from types import SimpleNamespace as Spec

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator

from body import BONES
from ink import INK, lay, line, noise

PART = 208
MID = -14.              # the middle of every neck, front to back
# last: last drawn row of the head drawings, the rows below only repeat it. tile: the collar's cloth, in an empty part of the skin sheet.
# fold: angle from the back of the neck, height, distance from the middle of the neck. hem: angle, height. Both run from the back to the
# front point. deep: how far down the inside is seen. roll: how round the turned part is
CORRA = Spec(last=227, first=202, light=52, spread=15, tile=(760, 2120, 900, 96), cloth=(99, 97, 93), seed=8, pulls=34, stitch=(80,),
             fold=([0, 45, 90, 116, 134, 146], [203, 204, 210, 219, 231, 246], [52, 52, 50, 51, 53, 54]),
             hem=([0, 45, 90, 116, 136, 150], [225, 227, 235, 243, 254, 268]), deep=16, roll=4,
             skirt=198, face=(92, 192), nose=140, beard=False)
THOMAS = Spec(last=230, first=150, light=42, spread=14, tile=(60, 2300, 1000, 96), cloth=(51, 50, 53), seed=21, pulls=26, stitch=(84, 78),
              fold=([0, 45, 90, 112, 124, 132], [157, 159, 169, 182, 194, 206], [61, 62, 65, 67, 68, 68]),
              hem=([0, 45, 88, 108, 126, 146], [198, 204, 228, 236, 242, 262]), deep=40, roll=3,
              skirt=1e4, face=(100, 215), nose=128, beard=True)

HERRIN = Spec(last=209, face=(88, 185), nose=118, skirt=1e4, stop=178)


def each(heads, cell):
    cw, ch = cell
    for f in range(60):
        r, c = divmod(f, 10)
        yield f, heads[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]


def undress(heads, cell, o):
    LAST = o.last
    for f, q in each(heads, cell):
        rgb, a = q[..., :3].astype(np.float32), q[..., 3].astype(np.float32)
        yy = np.arange(q.shape[0])[:, None]
        spread, light = rgb.max(2) - rgb.min(2), rgb.max(2)
        cloth = (spread < o.spread) & (light > o.light) & (yy > o.first) & (yy < LAST + 14) & (a > 20)
        cloth = ndi.binary_opening(cloth, np.ones((3, 3)))
        label, _ = ndi.label(cloth)
        cloth &= np.bincount(label.ravel())[label] > 40                 # stray gray specks in her hair stay
        if o.beard:                                                     # gray stubble is not cloth: the coat runs off the bottom
            label, _ = ndi.label(cloth)
            cloth &= np.isin(label, np.setdiff1d(label[LAST - 3:LAST + 1], 0))
        near = cv2.dilate(cloth.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        gone = cloth | near & (yy > o.first) & (yy < LAST + 14) & (spread < o.spread + 1)
        gone = cv2.GaussianBlur(cv2.dilate(gone.astype(np.float32), np.ones((3, 3))), (0, 0), .6)
        a *= 1 - np.clip(gone * 1.4, 0, 1)
        skin = (rgb[..., 0] > 95) & (spread > 30)
        # a column that never changes below the last row is a streak. Hair cut off there thins out instead
        streak = np.abs(rgb[LAST + 1:LAST + 13] - rgb[LAST]).max(2).max(0) < 14
        streak = ndi.binary_opening(streak, np.ones(3))
        a *= np.where(streak & ~skin, np.clip((LAST + 1 - yy) / 9, 0, 1), 1)
        q[..., 3] = a.clip(0, 255).round()


def fit(body, heads, cell, o):
    """Push the shell out until it covers every drawing, row by row and direction by direction."""
    m = body.meta
    shell = body.verts('head')
    if 'tail' in m['range']:
        shell = np.setdiff1d(shell, body.verts('tail'))
    rows, turn = np.arange(cell[1]), np.radians(np.arange(0, 360, 3))
    need = np.full((len(rows), len(turn)), -np.inf)
    for f, q in each(heads, cell):
        th, axis = m['heads'][f]
        solid = q[..., 3] > 60
        some = np.flatnonzero(solid[:o.last + 12].any(1))
        for sign, edge in ((1, cell[0] - 1 - solid[some][:, ::-1].argmax(1)), (-1, solid[some].argmax(1))):
            # which way that edge of the drawing lies, seen from above: x = sin, z = cos
            way = np.radians(90 + th) if sign > 0 else np.radians(th - 90)
            k = int(round((way % (2 * np.pi)) / (2 * np.pi) * len(turn))) % len(turn)
            reach = sign * (edge - axis) + 2.5
            for d in (-1, 0, 1):
                need[some, (k + d) % len(turn)] = np.maximum(need[some, (k + d) % len(turn)], reach * np.cos(d * np.radians(3)))
    p = body.pos[shell]
    have = np.full_like(need, -np.inf)
    flat = p[:, [0]] * np.sin(turn) + p[:, [2]] * np.cos(turn)
    for y in rows:
        near = np.abs(p[:, 1] - y) < 5
        if near.any():
            have[y] = flat[near].max(0)
    grow = np.where(np.isfinite(need) & np.isfinite(have), need - np.where(np.isfinite(have), have, 0), 0).clip(0, 40)
    tail_side = np.cos(turn) < -.5                                      # Corra's tail has its own shell behind
    grow[:, tail_side] = grow[:, tail_side].clip(0, 6)
    grow = ndi.maximum_filter(grow, (9, 3), mode=('nearest', 'wrap'))
    grow = np.maximum(ndi.gaussian_filter(grow, (3, 1.5), mode=('nearest', 'wrap')), 0)
    # the face keeps its shape, or the eyes and cheeks would stretch when you stand close: only nose, lips and chin come forward
    side = np.abs(np.degrees((turn + np.pi) % (2 * np.pi) - np.pi))
    ahead = np.clip((66 - side) / 16, 0, 1)
    upper = np.clip((np.arange(cell[1])[:, None] - o.face[0]) / 18, 0, 1) * np.clip((o.face[1] - np.arange(cell[1])[:, None]) / 12, 0, 1)
    ridge = np.clip((22 - side) / 14, 0, 1) * np.clip((np.arange(cell[1])[:, None] - o.nose) / 12, 0, 1)
    grow = grow * (1 - ahead * upper) + np.minimum(grow, 6) * ahead * upper * ridge
    middle = np.array([-2, -8])
    out = p[:, [0, 2]] - middle
    way = (np.arctan2(out[:, 0], out[:, 1]) % (2 * np.pi)) / (2 * np.pi) * len(turn)
    d = ndi.map_coordinates(grow, [p[:, 1], way], order=1, mode='grid-wrap')
    d *= np.clip((getattr(o, 'stop', o.last + 12) - p[:, 1]) / 8, 0, 1)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-6
    body.pos[shell[:, None], [0, 2]] += out * d[:, None]
    m['skirt'] = o.skirt                                                # below her chin the shell is mostly empty: no shadow from it


def tuck(body, heads, cell, all_of_it=False):
    """The drawn neck goes down behind the collar, not over it. Hair still falls in front."""
    m = body.meta
    s, c = m['range']['collar']
    F = body.index[s:s + c].reshape(-1, 3)
    P = body.pos
    for f, q in each(heads, cell):
        th, axis = np.radians(m['heads'][f][0]), m['heads'][f][1]
        C, S = np.cos(th), np.sin(th)
        k = 1 + (P[:, 0] * S + P[:, 2] * C) / m['dc']
        at = np.stack([axis + (P[:, 0] * C - P[:, 2] * S) * k, m['yc'] + (P[:, 1] - m['yc']) * k], 1)
        toward = (P[F].mean(1) - [0, 0, -16]) @ np.array([S, 0, C]) > 4      # the near side of it
        cover = np.zeros(q.shape[:2], np.uint8)
        for t in F[toward]:
            cv2.fillConvexPoly(cover, np.int32(at[t].round()), 1)
        rgb = q[..., :3].astype(int)
        if all_of_it:                                                   # leave a rim behind the fold, or light shows through between hair and collar
            cover = cv2.erode(cover, np.ones((7, 7), np.uint8))
        skin = (rgb[..., 0] > 84) & (rgb[..., 0] - rgb[..., 2] > 24)
        skin = cv2.dilate(skin.astype(np.uint8), np.ones((3, 3), np.uint8))
        gone = cv2.GaussianBlur((cover if all_of_it else cover & skin).astype(np.float32), (0, 0), .6)
        q[..., 3] = (q[..., 3] * (1 - np.clip(gone * 1.4, 0, 1))).round()
        if all_of_it:                                                   # and the odd scraps of coat left hanging
            label, _ = ndi.label(q[..., 3] > 40)
            size = np.bincount(label.ravel())
            size[0] = 0
            q[..., 3] *= (label == size.argmax()) | (np.arange(q.shape[0])[:, None] < 150)


def cloth(skin, o):
    x, y, w, h = o.tile
    CLOTH = np.float32(o.cloth)
    size = (h, w)
    img = np.ones((h, w, 3), np.float32) * CLOTH
    img *= (1 + .10 * noise(size, 3, 5) + .06 * noise(size, 14, 6))[..., None]
    rng = np.random.default_rng(o.seed)
    for c in np.linspace(14, w - 14, o.pulls):                               # pulls in the cloth, following the fold
        c += rng.uniform(-8, 8)
        top, long, lean = rng.uniform(16, 38), rng.uniform(26, 40), rng.uniform(-9, 9)
        lay(img, line(size, [(c, top), (c + lean * .4, top + long * .5), (c + lean, top + long)], 1.6), CLOTH * .5, rng.uniform(.3, .75))
    lay(img, np.clip((14 - np.arange(h))[:, None] / 1., 0, 1) * np.ones(size, np.float32), CLOTH * .55)          # inside the fold
    for row in o.stitch:
        lay(img, line(size, [(c, row + 1.3 * np.sin(c / 17)) for c in range(0, w, 5)], 1.9), INK, .75)
    lay(img, line(size, [(c, 94) for c in range(0, w, 9)], 4), INK, .9)
    skin[y:y + h, x:x + w] = img


def collar(body, skin, o):
    """A turned-down collar between two lines: the fold, standing round the neck, and the hem, lying on shoulders and chest. Both are
    read off the reference pictures, by angle from the back of the neck. The front ends in the point where the two lines stop."""
    cloth(skin, o)
    TILE = o.tile
    trunk = body.verts('trunk')
    trunk = trunk[body.pos[trunk][:, 1] < 330]
    p = body.pos[trunk]
    ys = np.unique(p[:, 1].round(1))
    turn = np.radians(np.arange(-180, 181, 3))                          # 0 is behind
    wall = np.zeros((len(ys), len(turn)))
    for i, y in enumerate(ys):
        ring = p[np.abs(p[:, 1] - y) < .6]
        a = np.arctan2(ring[:, 0], -(ring[:, 2] - MID))
        k = np.argsort(a)
        wall[i] = np.interp(turn, a[k], np.hypot(ring[:, 0], ring[:, 2] - MID)[k], period=2 * np.pi)
    chest = lambda t, y: ndi.map_coordinates(wall, [np.interp(y, ys, np.arange(len(ys))), np.interp(t, turn, np.arange(len(turn)))], order=1, mode='nearest')

    n = 97
    s = np.linspace(-1, 1, n)
    step = np.linspace(0, 1, len(o.fold[0])), np.linspace(0, 1, len(o.hem[0]))
    curve = lambda at, v: PchipInterpolator(at, v)(np.abs(s))
    where = lambda deg, y, r: np.stack([r * np.sin(np.radians(deg) * np.sign(s)), y, MID - r * np.cos(np.radians(deg))], 1)
    fdeg, fy, fr = (curve(step[0], v) for v in o.fold)
    hdeg, hy = (curve(step[1], v) for v in o.hem)
    out = lambda P, off: _outside(P, off, chest)
    F = out(where(fdeg, fy, fr), .5)
    H = out(where(hdeg, hy, chest(np.radians(hdeg) * np.sign(s), hy)), 2.5)
    r = np.maximum(np.hypot(F[:, 0], F[:, 2] - MID) - 3, 1)
    behind = np.interp(fdeg, *o.hem)                                    # the inside stops short of the hem, or it shows through there
    inside = out(where(fdeg, np.minimum(fy + o.deep, np.maximum(behind - 16, fy + 8)), r), .3)
    rows = [(inside, 2), (F - (F - [0, 0, MID]) * [.035, 0, .035], 8)]
    for v in (0, .06, .2, .4, .6, .8, .95):
        Q = F * (1 - v) + H * v
        full = o.roll * np.sin(np.pi * min(v * 1.15, 1)) * np.clip((1.04 - np.abs(s)) / .2, .3, 1)
        d = (Q - [0, 0, MID]) * [1, 0, 1]
        Q = Q + d / np.linalg.norm(d, axis=1, keepdims=True) * full[:, None]
        rows.append((out(Q, 2.5 * min(v * 4, 1) + .5), 15 + 79 * v))
    rows += [(H, 94), (out(H * [.985, 1, 1] - [0, 1, 0], .2), 95)]
    pos = np.stack([q for q, _ in rows])
    uv = np.stack([np.stack([TILE[0] + 6 + (TILE[2] - 12) * np.arange(n) / (n - 1), np.full(n, TILE[1] + v + .5)], 1) for _, v in rows])
    k = len(rows)
    a, b = np.gradient(pos, axis=1), np.gradient(pos, axis=0)
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True) + 1e-9
    at = np.arange(k * n).reshape(k, n)
    q = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], -1).reshape(-1, 4)
    faces = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    pos, uv, normal = pos.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3)
    away = pos - np.stack([0 * pos[:, 0], pos[:, 1], 0 * pos[:, 0] + MID], 1)
    leaf = np.arange(len(pos)) >= 2 * n
    if (normal * away)[leaf].sum() < 0:
        normal, faces = -normal, faces[:, ::-1]
    body.add('collar', pos, normal, uv, 'chest', faces, PART)
    # it moves with the cloth under it
    near = np.argmin(((pos[:, None] - p[None]) ** 2).sum(2), 1)
    body.weight[-len(pos):] = body.weight[trunk[near]]
    assert body.weight.shape[1] == len(BONES)


def _outside(P, off, chest):
    """Moves points straight out from the neck until they clear the body."""
    d = P - [0, 0, MID]
    r = np.hypot(d[:, 0], d[:, 2])
    need = np.maximum(r, chest(np.arctan2(d[:, 0], -d[:, 2]), P[:, 1]) + off) / (r + 1e-9)
    return np.stack([d[:, 0] * need, P[:, 1], MID + d[:, 2] * need], 1)
