"""expressions.py: a blink and three expressions for his 60 head drawings. Nothing here changes his face at rest.

The blink is his own: the clip shows him shutting his eyes once, head on, in drawings 8 to 12. Those lids are carried to every other drawing.
The expressions move the 3D face from face_points.py and bend each drawing along with it, so it is always the drawn face.

herrin-lids.webp    half shut, then shut: only the strip of rows round his eyes
herrin-moods.webp   where each spot of a drawing is taken from: red is sideways, green is up and down, 128 is no move, 4 steps to a pixel"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from face_points import FACE, frame, see

FORGE = Path('/home/user/forge')
DRAWN = [*range(18), *range(43, 60)]                                # the drawings that show his face, in the order they are packed: ten to a row
HALF, SHUT = 12, 10                                                 # drawings of the clip
MOODS = ['squint', 'amused', 'hard']                                # at the anvil, at Corra's desk, when he stops
STEP, FINE = 4, 4                                                   # a move for every fourth pixel; steps to a pixel
# marks by the face finder's numbers. "R" is his right, on the left of the picture
EYE = dict(R=[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7], L=[263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249])
FOLD = dict(R=[247, 30, 29, 27, 28, 56, 190], L=[467, 260, 259, 257, 258, 286, 414])
BROW = dict(R=[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], L=[300, 293, 334, 296, 336, 285, 295, 282, 283, 276])


class Face:
    def __init__(self):
        z, s = np.load(FACE / 'points.npz'), np.load(FACE / 'solid.npz')
        self.P, self.F = z['P'], z['F']
        self.dc, self.yc = float(s['DC']), float(s['YC'])
        self.when = {int(f): i for i, f in enumerate(z['frames'])}
        self.turn, self.mid, self.at = z['turn'], z['mid'], z['at']

    def marks(self, f, P=None):
        """Where the points are in one drawing: the solved face, nudged to what was followed there."""
        i = self.when[f]
        q = see(self.P, self.turn[i], self.mid[i], self.dc, self.yc)
        e = self.at[i] - q
        ok = np.isfinite(e[:, 0]) & (np.linalg.norm(np.nan_to_num(e), axis=1) < 30)
        w = np.exp(-((q[:, None] - q[None, ok]) ** 2).sum(2) / (2 * 22 ** 2))
        nudge = (w @ e[ok]) / (w.sum(1)[:, None] + .3)
        return (q if P is None else see(P, self.turn[i], self.mid[i], self.dc, self.yc)) + nudge

    def facing(self, f):
        """How far each point is turned toward the viewer, 1 to -1."""
        n = np.zeros_like(self.P)
        a = np.cross(self.P[self.F[:, 1]] - self.P[self.F[:, 0]], self.P[self.F[:, 2]] - self.P[self.F[:, 0]])
        for j in range(3):
            np.add.at(n, self.F[:, j], a)
        n[468:473], n[473:] = n[159], n[386]
        n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
        n *= np.sign(n[1, 2])
        t = self.turn[self.when[f]]
        return n[:, 0] * np.sin(t) + n[:, 2] * np.cos(t)


def bend(a, b, w):
    """The smooth curve sheet that takes points a to points b: x', y' as square-law functions of x, y."""
    c, s = a.mean(0), 60.
    lay = lambda p: np.stack([np.ones(p.shape[:-1]), *(q := ((p - c) / s)).transpose(-1, *range(p.ndim - 1)), q[..., 0] * q[..., 1], q[..., 0] ** 2, q[..., 1] ** 2], -1)
    A = lay(a) * w[:, None]
    k = np.linalg.solve(A.T @ A + np.diag([0, 0, 0, .3, .3, .3]), A.T @ (b * w[:, None]))
    return lambda p: lay(p) @ k


def lids(face, cells, sheet, cw, ch):
    first, count = 118, 60
    out = np.zeros((count * 4 * 2, cw * 10, 4), np.uint8)
    gx, gy = np.meshgrid(np.arange(cw), np.arange(first, first + count))
    spots = np.stack([gx, gy], -1).astype(float)
    for s, src in enumerate((HALF, SHUT)):
        pic, a = frame(src).astype(np.float32), face.marks(src)
        for n, i in enumerate(DRAWN):
            f, M = cells[i][0], np.array(cells[i][1])
            clip = spots @ M[:, :2].T + M[:, 2]
            b, toward = face.marks(f), face.facing(f)
            q = sheet[i // 10 * ch:, i % 10 * cw:][first:first + count, :cw].astype(np.float32)
            done = np.zeros((count, cw, 4), np.float32)
            for side in 'RL':
                ring = EYE[side] + FOLD[side]
                if toward[ring].mean() < .25:
                    continue
                mid = a[EYE[side]].mean(0)
                near = np.linalg.norm(a - mid, axis=1) < 85
                near[ring] = False
                near[468:] = False
                w = np.clip(toward, .02, 1) * near
                back = bend(b, a, w)(clip).astype(np.float32)           # from this drawing to the one with the lids shut
                patch = cv2.remap(pic, back[..., 0], back[..., 1], cv2.INTER_LINEAR)
                hull = cv2.convexHull(a[ring].astype(np.float32))
                m = np.zeros(pic.shape[:2], np.uint8)
                cv2.fillConvexPoly(m, hull.astype(np.int32), 255)
                m = cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))), (0, 0), 3)
                m = cv2.remap(m, back[..., 0], back[..., 1], cv2.INTER_LINEAR).astype(np.float32) / 255
                m *= np.linalg.norm(clip - b[EYE[side]].mean(0), axis=2) < 75   # the curve sheet folds back on itself further out
                edge = (m > .02) & (m < .5) & (q[..., 3] > 250)
                gain = np.clip(np.median(q[edge][:, :3], 0) / np.maximum(np.median(patch[edge], 0), 1), .8, 1.25) if edge.sum() > 20 else 1
                done[..., :3] = np.where((m > done[..., 3])[..., None], patch * gain, done[..., :3])
                done[..., 3] = np.maximum(done[..., 3], m)
            y, x = (s * 4 + n // 10) * count, n % 10 * cw
            out[y:y + count, x:x + cw] = np.dstack([done[..., :3], done[..., 3] * 255]).clip(0, 255).round()
    return out, [first, count]


def push(face, mood):
    """How each point of the 3D face moves, in the clip's pixels: x to his left, y down, z out of his face."""
    P, D = face.P, np.zeros_like(face.P)
    near = lambda ids, sx, sy: np.exp(-(((P[:, None, 0] - P[ids][None, :, 0]) / sx) ** 2 + ((P[:, None, 1] - P[ids][None, :, 1]) / sy) ** 2).min(1))[:, None]
    for side, sx in (('R', -1), ('L', 1)):
        eye, brow = EYE[side], BROW[side]
        upper, lower = eye[1:8] + FOLD[side], eye[9:]
        inner, outer = brow[3:7], [brow[0], brow[1], brow[9], brow[8]]
        corner, cheek, wing, under = (61, 205, 129, 230) if sx < 0 else (291, 425, 358, 450)
        if mood == 'squint':                                        # reading hot metal: brows down and in, lower lids up
            D += near(brow, 22, 16) * [-sx * 1.5, 5., 1] + near(inner, 12, 14) * [-sx * 3, 2.5, 0]
            D += near(lower, 14, 7) * [0, -4.5, 0] + near([cheek], 34, 26) * [sx * 1, -4, 2] + near([under], 22, 12) * [0, -2.5, 0]
        elif mood == 'amused':                                      # dry: more on his left, and the eyes do half of it
            k = 1 if sx > 0 else .4
            D += near([corner], 24, 20) * [sx * 7 * k, -9 * k, -4 * k] + near([cheek], 32, 26) * [sx * 2 * k, -8 * k, 4 * k]
            D += near(lower, 14, 7) * [0, -3.5 * k, 0] + near(outer, 20, 14) * [0, -5 * k, 0] + near(inner, 16, 12) * [sx * 1, -2, 0]
        elif mood == 'hard':                                        # brows clamped, corners down, nose tight
            D += near(brow, 20, 15) * [-sx * 1, 4, 1] + near(inner, 14, 15) * [-sx * 5, 5, 2] + near(upper, 14, 5) * [0, 1.5, 0]
            D += near([corner], 20, 18) * [sx * 1, 7, -1] + near([wing], 14, 14) * [sx * 1.5, -3.5, 1] + near(lower, 14, 7) * [0, -1.5, 0]
    return D * dict(squint=1.9, amused=2.3, hard=1.9)[mood]


def moves(face, cells, cw, ch):
    w, h = cw // STEP, ch // STEP
    out = np.full((h * 4 * len(MOODS), w * 10, 3), 128, np.uint8)
    gx, gy = np.meshgrid((np.arange(w) + .5) * cw / w, (np.arange(h) + .5) * ch / h)
    spots = np.stack([gx, gy], -1).reshape(-1, 2)
    for m, mood in enumerate(MOODS):
        D = push(face, mood)
        for n, i in enumerate(DRAWN):
            f, M = cells[i][0], np.array(cells[i][1])
            inv = np.linalg.inv(M[:, :2])
            a, b, toward = face.marks(f), face.marks(f, face.P + D), face.facing(f)
            seen = np.clip((toward + .05) / .3, 0, 1)
            seen[468:] = 0
            d, at = (b - a) @ inv.T, (b - M[:, 2]) @ inv.T
            k = np.exp(-((spots[:, None] - at[None]) ** 2).sum(2) / (2 * 6. ** 2)) * seen
            total = k.sum(1)[:, None]
            field = -(k @ d) / (total + .15)                        # the spot is fed from where the skin came from
            field = cv2.GaussianBlur(field.reshape(h, w, 2).astype(np.float32), (0, 0), 1.)
            y, x = (m * 4 + n // 10) * h, n % 10 * w
            out[y:y + h, x:x + w, :2] = np.clip(np.round(field * FINE + 128), 0, 255)
        print(mood, 'bends a drawing by up to', round(float(np.abs(out[m * 4 * h:(m + 1) * 4 * h, :, :2].astype(int) - 128).max()) / FINE, 1), 'pixels')
    return out


def main(sheet, out):
    """sheet: his 60 drawings as they ship. Returns what the page needs to know."""
    face, meta = Face(), json.loads((FORGE / 'heads.json').read_text())
    cw, ch = meta['cell']
    pic, band = lids(face, meta['came'], sheet[..., [2, 1, 0, 3]], cw, ch)
    Image.fromarray(pic[..., [2, 1, 0, 3]]).save(out / 'herrin-lids.webp', quality=88, method=4, exact=True)
    Image.fromarray(moves(face, meta['came'], cw, ch)).save(out / 'herrin-moods.webp', lossless=True, exact=True)
    return dict(lids='herrin-lids.webp', band=band, moods='herrin-moods.webp', mood=[0, 0, len(MOODS)], bend=[1 / STEP, 1 / FINE])
