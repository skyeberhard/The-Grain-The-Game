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


def locks(tex, L, a, e):
    """The locks that hang over her cheeks in the side drawings, on her own skin too: from in front she wears that, and they were gone when she turned to face you."""
    L.art = HP.depth.OLD
    turn = np.degrees(L.cam[:231, 0]) % 360
    for way, look in ((1, 45), (-1, 311)):
        side, see = L.view(int(np.argmin(np.abs(turn - look))) + 1)
        lum = side.mean(-1)
        dark = step(.80, .55, lum / (cv2.GaussianBlur(cv2.dilate(cv2.resize(lum, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), np.ones((15, 15))), (0, 0), 12).repeat(4, 0).repeat(4, 1) + 1))
        dark *= step(40, 47, a * way) * (step(60, 54, a) if way > 0 else step(80, 70, -a)) * step(-14, -6, e) * step(64, 48, e) * (see > .15)
        n, lab, st, _ = cv2.connectedComponentsWithStats((dark > .4).astype(np.uint8), connectivity=8)
        long_ = st[:, 3] > 60
        long_[0] = False
        dark = dark * cv2.dilate(long_[lab].astype(np.uint8), np.ones((3, 3)))
        tex = tex * (1 - dark[..., None]) + side * dark[..., None]
    return tex


def wisps(tex, a, e):
    """Fine hairs loose at her nape, as the clip has them: brush strokes that run out to a point."""
    h, w = a.shape
    rng, m = np.random.default_rng(9), np.zeros((h, w), np.uint8)
    for _ in range(80):
        a0, long_ = rng.uniform(106, 254), rng.uniform(9, 24)
        q = np.linspace(0, 1, 30)
        x = a0 + (180 - a0) * .05 * q + rng.uniform(-5, 5) * q ** 2 + rng.uniform(.4, 1.3) * np.sin(q * rng.uniform(3, 7) + rng.uniform(0, 6)) * q
        y = 47 + (long_ + 3) * q
        px, py = ((x + 180) % 360) / 360 * w, (y + 90) / 180 * h
        for i in range(29):
            if abs(px[i + 1] - px[i]) < 60:
                cv2.line(m, (int(px[i] * 16), int(py[i] * 16)), (int(px[i + 1] * 16), int(py[i + 1] * 16)), 255, max(1, round(rng.uniform(9, 15) * (1 - q[i]))), cv2.LINE_AA, 4)
    m = m[..., None] / 255.
    return tex * (1 - m) + np.array([20., 21, 26]) * m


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
            shade = .8
            if LIFT:                                     # one tone right round; the black under her chin starts at her jaw and runs out along it, as drawn
                shade = (.9 - .1 * step(96, 150, np.abs(a)))[..., None]
                deep = np.interp(np.abs(a), [0, 10, 22, 34, 46, 54], [17, 15.5, 9.5, 4.2, 1.4, 0])
                ink = step(0, .7, line + deep - e) * step(55, 46, np.abs(a))
                down = np.maximum(down * step(100, 70, np.abs(a)), ink)
            neck = new * near[..., None] + flat * shade * (1 - near[..., None])
            under = flat * (.62 * (1 - ink) + .3 * ink)[..., None] if not LIFT else flat * (.70 * (1 - ink) + .2 * ink)[..., None]
            neck = neck * (1 - down[..., None]) + under * down[..., None]
            t = step(0, 1.4, e - line - 1.5) * (1 if LIFT else step(100, 76, np.abs(a)))          # no loose hair hides the sides and back of it any more
            if LIFT:
                t = np.maximum(t, step(0, .8, e - line) * step(66, 50, np.abs(a)))
                old = old * (1 - .1 * step(30, 50, e) * step(70, 95, np.abs(a)))[..., None]          # and no step where it meets the skin behind her ears
            tex = old * (1 - t[..., None]) + neck * t[..., None]
            if LIFT:
                tex = wisps(locks(tex, L, a, e), a, e)
            q['tex'] = np.clip(tex, 0, 255).astype(np.uint8)
        elif q['name'] == 'throat':
            uv = front(q['V'].astype(float), drop, FRONT, art, tone)
            q['tex'], q['T'] = np.clip(art.astype(np.float32) * tone, 0, 255).astype(np.uint8), np.c_[uv, np.zeros(len(uv))]
