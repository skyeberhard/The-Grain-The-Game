"""lapel.py: the two sides of his open shirt collar as cloth that stands off his chest, so from the side a collar shows in front of his throat. Used by pack.py.

Their shape and paint are the full-body drawing's (REF). How far they stand out is read off the side drawings by eye."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

REF = Path(__file__).parents[3] / 'reference/Herrin new style full body.jpg'
VERT = np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)])
# on the drawing, twice its size from (330, 200): the edge along his throat, and the outer edge along the vest. From beside his neck down to the last button
SIDES = [([(620, 176), (606, 222), (586, 262), (560, 300), (534, 345), (512, 395), (490, 445)], [(650, 200), (634, 252), (625, 290), (592, 325), (585, 372), (562, 412), (520, 470)]),
         ([(354, 176), (366, 222), (384, 262), (406, 300), (428, 345), (446, 395), (466, 445)], [(330, 200), (335, 255), (366, 292), (380, 332), (392, 372), (410, 412), (440, 470)])]
STAND = [2, 10, 15, 14, 9, 5, 2]                                       # how far the throat edge stands off his chest, going down
ALONG, ACROSS = 22, 6
BOX = (480, 240, 190, 210)                                          # the piece of drawing they are painted with: left, top, width, height


def lapels(page, M, tone):
    """Points in the body's units, triangles, and where each falls on the piece of drawing; and that piece."""
    m = json.loads((page / 'herrin.json').read_text())
    raw = (page / m['bin']).read_bytes()
    v = np.frombuffer(raw, VERT, m['verts'])
    k = np.concatenate([np.unique(np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4)) for s, n in (m['range'][q] for q in ('trunk', 'neck'))])
    P = v['p'][k, :3] / 16.
    P = P[(P[:, 1] > 130) & (P[:, 1] < 330) & (v['n'][k, 2] > 10)]
    V, F, at, n = [], [], [], 0
    back = np.linalg.inv(np.vstack([M, [0, 0, 1]]))
    t, u = np.linspace(0, 1, ALONG), np.linspace(0, 1, ACROSS)
    for lines in SIDES:
        a, b = (PchipInterpolator(np.linspace(0, 1, len(q)), np.array(q, float) / 2 + [330, 200])(t) for q in lines)
        px = a[:, None] * (1 - u[None, :, None]) + b[:, None] * u[None, :, None]
        q = np.concatenate([px.reshape(-1, 2), np.ones((ALONG * ACROSS, 1))], 1) @ back.T
        x, y = q[:, 0] / 2 - 120, q[:, 1] / 2 + 150
        # the frontmost of his chest there
        d = np.hypot(P[None, :, 0] - x[:, None], P[None, :, 1] - y[:, None])
        near = np.argsort(d, 1)[:, :6]
        w = 1 / (np.take_along_axis(d, near, 1) + .5) ** 2
        z = (w * P[near, 2]).sum(1) / w.sum(1)
        z = cv2.GaussianBlur(z.reshape(ALONG, ACROSS).astype(np.float32), (3, 5), 0)
        off = PchipInterpolator(np.linspace(0, 1, len(STAND)), STAND)(t)[:, None] * (1 - u[None]) ** 1.3 + 1.2
        V.append(np.stack([x, y, (z + off).ravel()], 1))
        i = np.arange(ALONG * ACROSS).reshape(ALONG, ACROSS) + n
        f = np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[:-1, 1:]], -1).reshape(-1, 3), np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])
        p = V[-1]
        c = np.cross(p[f[:, 1] - n] - p[f[:, 0] - n], p[f[:, 2] - n] - p[f[:, 0] - n])
        F.append(f if c[:, 2].mean() > 0 else f[:, ::-1])
        at.append(px.reshape(-1, 2) - BOX[:2])
        n += len(x)
    art = np.clip(cv2.imread(str(REF))[BOX[1]:BOX[1] + BOX[3], BOX[0]:BOX[0] + BOX[2]] * tone, 0, 255).astype(np.uint8)
    return np.concatenate(V), np.concatenate(F), np.concatenate(at), art
