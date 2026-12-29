"""throat.py: her neck from the second front drawing, so chin shadow, throat and chest are one drawing. Used by whole.py when LOOK=second.

The first close-up had a wide, hard-edged shadow there that stopped where the drawing for her chest began."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np

from body3 import LIFT
from form import HEAD, step

spec = importlib.util.spec_from_file_location('head_paint', Path(__file__).resolve().parent.parent / 'head/paint.py')          # two files are called paint
HP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(HP)


def front(V, drop, FRONT, art, tone):
    """The new front drawing at points of her, in the head's units."""
    X = V * .259 + [0, 23.7, -5.4]
    k = np.linalg.inv(np.vstack([FRONT, [0, 0, 1]]))[:2]
    t = np.radians(4.7) * np.clip((765 - V[..., 1]) / 115, 0, 1)          # drawn looking down a little, as nod() in whole.py
    X[..., 1] -= LIFT * np.clip((765 - V[..., 1]) / 115, 0, 1)
    y, z = X[..., 1] - 205, X[..., 2] + 26
    y = 205 + y * np.cos(t) + z * np.sin(t)
    y = drop(y.ravel()).reshape(y.shape)
    x = 391 + X[..., 0] * (1 + X[..., 2] / 2700)
    uv = np.stack([x * k[0, 0] + k[0, 2], y * k[1, 1] + k[1, 2]], -1).astype(np.float32)
    return uv


def wear(parts, drop, FRONT, art, tone):
    L = HP.Laid(HP.far(next(q['V'] for q in parts if q['name'] == 'skin'), HEAD))
    a, e = L.a, L.e
    uv = front(L.P.astype(np.float64), drop, FRONT, art, tone)
    new = cv2.remap(art, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) * tone
    for q in parts:
        if q['name'] == 'skin':
            old = q['tex'].astype(np.float32)
            clean = np.median(old[(np.abs(a) > 34) & (np.abs(a) < 46) & (e > 30) & (e < 38)], 0)
            rng = np.random.default_rng(2)
            g = cv2.GaussianBlur(rng.normal(size=a.shape).astype(np.float32), (0, 0), 1.6)
            flat = clean + (g / g.std() * 2)[..., None]
            line = np.interp(np.abs(a), [0, 12, 24, 36, 50, 74, 180], [47, 47.6, 49.6, 51.6, 53, 51.5, 51.5])
            # what the drawing shows of her neck, where it is her neck: hair and collar stand beside it
            soft = cv2.GaussianBlur(new, (0, 0), 4)
            skin = ((soft[..., 2] > 1.22 * soft[..., 0]) | (np.abs(a) < 40)).astype(np.float32)
            skin = cv2.GaussianBlur(cv2.erode(skin, np.ones((15, 15), np.uint8)), (0, 0), 5)
            near = skin * step(72, 52, np.abs(a))
            x, y, z = np.moveaxis(L.P, -1, 0)
            w, _, fr = HEAD(np.array(720.))
            out = np.abs((x - 2) / w) ** 2.2 + np.abs((z + 45) / (fr + 45)) ** 2.2          # beyond the column of her neck
            down = cv2.GaussianBlur((step(0, .14, out - .98 - (4 * step(25, -45, z) ** 2 if LIFT else 0)) * step(690, 660, y) * (z > -45)).astype(np.float32), (0, 0), 3)          # the underside of her jaw, which no drawing faces: one shade
            ink = step(1.08, .96, ((x - 3) / 66) ** 2 + ((y - 630) / 29) ** 2) * down           # black close under her chin, as drawn, with a clean edge
            neck = new * near[..., None] + flat * .8 * (1 - near[..., None])
            under = flat * (.62 * (1 - ink) + .3 * ink)[..., None]
            neck = neck * (1 - down[..., None]) + under * down[..., None]
            t = step(0, 1.4, e - line - 1.5) * (1 if LIFT else step(100, 76, np.abs(a)))          # no loose hair hides the sides and back of it any more
            q['tex'] = np.clip(old * (1 - t[..., None]) + neck * t[..., None], 0, 255).astype(np.uint8)
        elif q['name'] == 'throat':
            uv = front(q['V'].astype(float), drop, FRONT, art, tone)
            q['tex'], q['T'] = np.clip(art.astype(np.float32) * tone, 0, 255).astype(np.uint8), np.c_[uv, np.zeros(len(uv))]
