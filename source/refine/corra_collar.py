"""Corra's jaw and collar.

Her head is drawings laid on a 3D shell. The shell was smaller than the drawings, which cut off her chin from the side and the
loose curls by her neck: fit() grows it. Each drawing also ended in a slice of collar with its last row pulled down into streaks:
undress() takes that out, and collar() builds the turned-down collar from her reference pictures as a real piece of the smock."""
import cv2
import numpy as np
from scipy import ndimage as ndi

from body import BONES
from ink import INK, lay, line, noise

LAST = 227                                      # last row of the head drawings that is drawn; the rows below only repeat it
TILE = (760, 2120, 900, 96)                     # the collar's cloth, in an empty part of the skin sheet
PART = 208
CLOTH = np.float32([99, 97, 93])


def each(heads, cell):
    cw, ch = cell
    for f in range(60):
        r, c = divmod(f, 10)
        yield f, heads[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]


def undress(heads, cell):
    for f, q in each(heads, cell):
        rgb, a = q[..., :3].astype(np.float32), q[..., 3].astype(np.float32)
        yy = np.arange(q.shape[0])[:, None]
        spread, light = rgb.max(2) - rgb.min(2), rgb.max(2)
        cloth = (spread < 15) & (light > 52) & (yy > 202) & (yy < LAST + 14) & (a > 20)
        cloth = ndi.binary_opening(cloth, np.ones((3, 3)))
        label, _ = ndi.label(cloth)
        cloth &= np.bincount(label.ravel())[label] > 40                 # stray gray specks in her hair stay
        near = cv2.dilate(cloth.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        gone = cloth | near & (yy > 202) & (yy < LAST + 14) & (spread < 16)
        gone = cv2.GaussianBlur(cv2.dilate(gone.astype(np.float32), np.ones((3, 3))), (0, 0), .6)
        a *= 1 - np.clip(gone * 1.4, 0, 1)
        skin = (rgb[..., 0] > 95) & (spread > 30)
        # a column that never changes below the last row is a streak. Hair cut off there thins out instead
        streak = np.abs(rgb[LAST + 1:LAST + 13] - rgb[LAST]).max(2).max(0) < 14
        streak = ndi.binary_opening(streak, np.ones(3))
        a *= np.where(streak & ~skin, np.clip((LAST + 1 - yy) / 9, 0, 1), 1)
        q[..., 3] = a.clip(0, 255).round()


def fit(body, heads, cell):
    """Push the shell out until it covers every drawing, row by row and direction by direction."""
    m = body.meta
    tail = body.verts('tail')
    shell = np.setdiff1d(body.verts('head'), tail)
    rows, turn = np.arange(cell[1]), np.radians(np.arange(0, 360, 3))
    need = np.full((len(rows), len(turn)), -np.inf)
    for f, q in each(heads, cell):
        th, axis = m['heads'][f]
        solid = q[..., 3] > 60
        some = np.flatnonzero(solid[:LAST + 12].any(1))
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
    tail_side = np.cos(turn) < -.5                                      # her tail has its own shell behind
    grow[:, tail_side] = grow[:, tail_side].clip(0, 6)
    grow = ndi.maximum_filter(grow, (9, 3), mode=('nearest', 'wrap'))
    grow = np.maximum(ndi.gaussian_filter(grow, (3, 1.5), mode=('nearest', 'wrap')), 0)
    # her face keeps its shape, or the eyes and cheeks would stretch when you stand close: only nose, lips and chin come forward
    side = np.abs(np.degrees((turn + np.pi) % (2 * np.pi) - np.pi))
    ahead = np.clip((66 - side) / 16, 0, 1)
    upper = np.clip((np.arange(cell[1])[:, None] - 92) / 18, 0, 1) * np.clip((192 - np.arange(cell[1])[:, None]) / 12, 0, 1)
    ridge = np.clip((22 - side) / 14, 0, 1) * np.clip((np.arange(cell[1])[:, None] - 140) / 12, 0, 1)
    grow = grow * (1 - ahead * upper) + np.minimum(grow, 6) * ahead * upper * ridge
    middle = np.array([-2, -8])
    out = p[:, [0, 2]] - middle
    way = (np.arctan2(out[:, 0], out[:, 1]) % (2 * np.pi)) / (2 * np.pi) * len(turn)
    d = ndi.map_coordinates(grow, [p[:, 1], way], order=1, mode='grid-wrap')
    d *= np.clip((LAST + 12 - p[:, 1]) / 8, 0, 1)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-6
    body.pos[shell[:, None], [0, 2]] += out * d[:, None]
    m['skirt'] = 198                                                    # below her chin the shell is mostly empty: no shadow from it


def tuck(body, heads, cell):
    """Her drawn neck goes down behind the collar, not over it. Hair still falls in front."""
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
        skin = (rgb[..., 0] > 84) & (rgb[..., 0] - rgb[..., 2] > 24)
        skin = cv2.dilate(skin.astype(np.uint8), np.ones((3, 3), np.uint8))
        gone = cv2.GaussianBlur((cover & skin).astype(np.float32), (0, 0), .6)
        q[..., 3] = (q[..., 3] * (1 - np.clip(gone * 1.4, 0, 1))).round()


def cloth(skin):
    x, y, w, h = TILE
    size = (h, w)
    img = np.ones((h, w, 3), np.float32) * CLOTH
    img *= (1 + .10 * noise(size, 3, 5) + .06 * noise(size, 14, 6))[..., None]
    rng = np.random.default_rng(8)
    for c in np.linspace(14, w - 14, 34):                               # pulls in the cloth, following the fold
        c += rng.uniform(-8, 8)
        top, long, lean = rng.uniform(16, 38), rng.uniform(26, 40), rng.uniform(-9, 9)
        lay(img, line(size, [(c, top), (c + lean * .4, top + long * .5), (c + lean, top + long)], 1.6), CLOTH * .5, rng.uniform(.3, .75))
    lay(img, np.clip((14 - np.arange(h))[:, None] / 1., 0, 1) * np.ones(size, np.float32), CLOTH * .55)          # inside the fold
    lay(img, line(size, [(c, 80 + 1.3 * np.sin(c / 17)) for c in range(0, w, 5)], 1.9), INK, .75)               # her stitching
    lay(img, line(size, [(c, 94) for c in range(0, w, 9)], 4), INK, .9)
    skin[y:y + h, x:x + w] = img


def collar(body, skin):
    cloth(skin)
    trunk = body.verts('trunk')
    trunk = trunk[body.pos[trunk][:, 1] < 330]
    p = body.pos[trunk]
    ys = np.unique(p[:, 1].round(1))
    mid = lambda y: np.interp(y, [206, 230, 250, 330], [-14, -20, -16, -8])
    turn = np.radians(np.arange(-180, 181, 3))                          # 0 is behind her
    wall = np.zeros((len(ys), len(turn)))
    for i, y in enumerate(ys):
        ring = p[np.abs(p[:, 1] - y) < .6]
        a = np.arctan2(ring[:, 0], -(ring[:, 2] - mid(y)))
        o = np.argsort(a)
        wall[i] = np.interp(turn, a[o], np.hypot(ring[:, 0], ring[:, 2] - mid(y))[o], period=2 * np.pi)
    chest = lambda t, y: ndi.map_coordinates(wall, [np.interp(y, ys, np.arange(len(ys))), np.interp(t, turn, np.arange(len(turn)))], order=1, mode='nearest')

    n, reach = 97, np.radians(141)
    t = np.linspace(-reach, reach, n)
    deg = np.abs(np.degrees(t))
    top = np.interp(deg, [0, 60, 95, 120, 141], [203, 205, 212, 226, 250])
    low = np.interp(deg, [0, 50, 90, 120, 141], [231, 233, 243, 256, 262])
    end = np.clip((141 - deg) / 16, .12, 1)                             # flattens into the lapel drawn on the smock
    down = [(0, 14, 1.5, 0), (0, 0, 2.5, 6), (0, 0, 6.5, 14), (.22, 0, 9.5, 28), (.5, 0, 9, 48), (.78, 0, 7, 70), (1, 0, 4.5, 94), (1, -1, .2, 95)]
    pos, uv = [], []
    lift = chest(t, np.maximum(top, 206))
    for along, inside, off, v in down:
        y = top + (low - top) * along + inside * end
        r = np.maximum(chest(t, np.maximum(y, 206)), lift + 0 * y if along < .3 else 0) + off * end + .8
        if inside > 0:
            r = chest(t, np.maximum(y, 206)) - .5
        pos.append(np.stack([r * np.sin(t), y, mid(y) - r * np.cos(t)], 1))
        uv.append(np.stack([TILE[0] + 6 + (TILE[2] - 12) * np.arange(n) / (n - 1), np.full(n, TILE[1] + v + .5)], 1))
    k = len(down)
    pos, uv = np.stack(pos), np.stack(uv)
    a, b = np.gradient(pos, axis=1), np.gradient(pos, axis=0)
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True) + 1e-9
    at = np.arange(k * n).reshape(k, n)
    q = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], -1).reshape(-1, 4)
    faces = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    pos, uv, normal = pos.reshape(-1, 3), uv.reshape(-1, 2), normal.reshape(-1, 3)
    out = pos - np.stack([0 * pos[:, 0], pos[:, 1], mid(pos[:, 1])], 1)
    if (normal * out).sum() < 0:
        normal = -normal
    T = pos[faces]
    if (np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]) * out[faces[:, 0]]).sum() < 0:
        faces = faces[:, ::-1]
    body.add('collar', pos, normal, uv, 'chest', faces, PART)
    # it moves with the cloth under it
    near = np.argmin(((pos[:, None] - p[None]) ** 2).sum(2), 1)
    body.weight[-len(pos):] = body.weight[trunk[near]]
    assert body.weight.shape[1] == len(BONES)
