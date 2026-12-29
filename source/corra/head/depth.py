"""depth.py: where each drawing was seen from, and how deep every part of Corra's head lies. Writes corra/cameras.npz and corra/cloud.npz.

Same method as Herrin's (source/smith/head/depth.py), whose solver this uses. Hers is not a full circle: good drawings stop 38 degrees short of the front.
Herrin's turn is closed by following marks from the last drawing on to the first. Here the marks the face finder puts on both ends do that job (`ties`)."""
import importlib.util
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from solid import GUESS, LAST

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location('smith_depth', HERE.parents[1] / 'smith/head/depth.py')
smith = importlib.util.module_from_spec(_s)
_s.loader.exec_module(smith)
project, points = smith.project, smith.points
OLD = Path('/home/user/forge/corra')                                # the close-up clip: her face, always
THIRD = os.environ.get('LOOK') == 'third'                            # her hair and bun from the second full-body clip (third.py)
FACE = smith.FACE = OLD / 'third' if THIRD else OLD
smith.round_ = lambda f: int(np.clip(f, 1, LAST))
# marks that sit on real features: eye corners, nose, mouth, brows. The outline of the face slides as she turns, so it can't be used
FIRM = [33, 133, 362, 263, 1, 2, 4, 5, 6, 168, 195, 197, 98, 327, 61, 291, 0, 17, 13, 14, 37, 267, 84, 314, 70, 63, 105, 66, 107, 300, 293, 334, 296, 336, 152, 199, 200, 9, 8, 49, 279, 129, 358, 78, 308, 159, 386, 145, 374]

# the same features where her outline shows them, read off the two side drawings. Without these her profile came out 25 deeper on one side than on the other
SIDES = {85: {4: (117, 452), 2: (151, 482), 0: (148, 517), 17: (156, 547), 200: (168, 600), 168: (167, 384)},
         200: {4: (705, 467), 2: (664, 498), 0: (676, 526), 17: (665, 558), 200: (652, 615), 168: (659, 392)}}


def ties():
    m = np.load(FACE / 'marks.npz')
    fr = m['frames']
    use = [i for i, f in enumerate(fr) if f in (1, 8, 16, 22, 28, 34, 37, 46, 48, 50, 52, 54, 56, 58, 222, 224, 226, 227, 228, 230, 231)]
    uv = np.concatenate([m['at'][use][:, FIRM].transpose(1, 0, 2), np.full((len(FIRM), 4, 2), np.nan)], 1)
    for k, (f, marks) in enumerate(SIDES.items()):
        for i, p in marks.items():
            uv[FIRM.index(i), len(use) + 2 * k:len(use) + 2 * k + 2] = p          # twice, so they count for more
    return uv, np.tile(np.r_[fr[use], np.repeat(list(SIDES), 2)] - 1, (len(uv), 1))


def main(quick=False):
    s = np.load(FACE / 'solid.npz')
    dc, yc = float(s['DC']), float(s['YC'])
    f = np.arange(1, LAST + 1)
    g = np.array(GUESS, float)
    turn = np.radians(np.interp(f, g[:, 0], g[:, 1]))
    turn = np.convolve(np.pad(turn, 3, 'reflect', reflect_type='odd'), np.ones(7) / 7, 'valid')
    cam = np.stack([turn, 0 * turn, np.interp(f, s['F'], s['A']), 0 * turn, 1 + 0 * turn], 1)
    prior = cam.copy()
    raw = {i: smith.frame(i) for i in f}
    gray = {i: cv2.cvtColor(q[..., :3], cv2.COLOR_BGR2GRAY) for i, q in raw.items()}
    solid = {i: cv2.erode((cv2.morphologyEx(q[..., 3], cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 250).astype(np.uint8), np.ones((7, 7), np.uint8)) for i, q in raw.items()}
    for i in f:
        solid[i][700:] = 0
    t0, reach = time.time(), 12
    keys = range(1, LAST + 1, 5)
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda k: smith.follow(gray, cv2.goodFeaturesToTrack(gray[k], 500, .01, 9, mask=solid[k])[:, 0], k, reach), keys))
    who = [np.arange(k - reach, k + reach + 1) for k in keys]
    for q, w in zip(got, who):
        q[:, (w < 1) | (w > LAST)] = np.nan
    who = [np.tile(np.clip(w, 1, LAST) - 1, (len(q), 1)) for q, w in zip(got, who)]
    uv, who = np.concatenate(got), np.concatenate(who)
    keep = np.isfinite(uv[..., 0]).sum(1) >= 10
    uv, who = uv[keep], who[keep]
    tu, tw = ties()
    n0 = len(uv)
    assert tu.shape[1] == uv.shape[1], tu.shape
    uv, who = np.concatenate([uv, tu]), np.concatenate([who, tw])
    seen = np.isfinite(uv[..., 0])
    uv = np.nan_to_num(uv)
    heavy = np.where(np.arange(len(uv)) < n0, 1., 12.)[:, None]
    print(n0, 'marks followed', round(time.time() - t0), 's')
    mid = np.argmax(seen, 1)                                        # a first guess at depth: on the front of a ball
    c0, u0 = cam[who[np.arange(len(uv)), mid]], uv[np.arange(len(uv)), mid]
    x, y = u0[:, 0] - c0[:, 2], u0[:, 1]
    z = np.sqrt(np.maximum(210 ** 2 - x ** 2 - .5 * (y - 330) ** 2, 30 ** 2))
    P = np.stack([x * np.cos(c0[:, 0]) + z * np.sin(c0[:, 0]), y, -x * np.sin(c0[:, 0]) + z * np.cos(c0[:, 0])], 1)
    w = seen * heavy
    tight = np.array([.10, .05, 30, 12, .04])
    for it in range(30):
        P = points(cam[who], uv, w, dc, yc, P, 2)
        c = cam[who]
        q = project(c, P[:, None], dc, yc)
        r = uv - q
        e = np.linalg.norm(r, axis=2)
        size = np.interp(it, [0, 20], [10, 1.8]) * np.where(heavy > 1, 3, 1)
        w = seen * heavy / (1 + (e / size) ** 2) ** 1.5
        w *= (np.linalg.norm(P[:, [0, 2]], axis=1) < 340)[:, None]
        step = np.array([1e-4, 1e-4, .1, .1, 1e-4])
        J = np.stack([(project(c + d, P[:, None], dc, yc) - q) / d.sum() for d in np.diag(step)], -1)
        H, b = np.zeros((LAST, 5, 5)), np.zeros((LAST, 5))
        np.add.at(H, who.ravel(), np.einsum('mfij,mfik,mf->mfjk', J, J, w).reshape(-1, 5, 5))
        np.add.at(b, who.ravel(), np.einsum('mfij,mfi,mf->mfj', J, r, w).reshape(-1, 5))
        hold = np.diag(20 / tight ** 2)
        cam += np.linalg.solve(H + hold, (b - (cam - prior) @ hold)[..., None])[..., 0]
        near = np.pad(cam - prior, ((2, 2), (0, 0)), 'edge')         # neighboring drawings move evenly
        cam = prior + .5 * (cam - prior) + .5 * np.stack([np.convolve(near[:, j], np.ones(5) / 5, 'valid') for j in range(5)], 1)
        cam[:, 0] -= cam[0, 0]                                      # the first drawing is head on
    print('marks sit', np.median(e[:n0][seen[:n0]]).round(2), 'px off; ties', np.median(e[n0:][seen[n0:]]).round(2), '; turn moved by up to', np.degrees(np.abs(cam - prior)[:, 0].max()).round(1), 'degrees', round(time.time() - t0), 's')
    for i in (1, 22, 46, 60, 70, 85, 100, 125, 150, 175, 200, 215, 225, 231):
        print(i, np.degrees(cam[i - 1, :2]).round(1), cam[i - 1, 2:].round(2), 'by eye', np.degrees(prior[i - 1, 0]).round(1))
    np.savez(FACE / 'cameras.npz', cam=cam, dc=dc, yc=yc)
    np.savez(FACE / 'ties.npz', P=P[n0:], id=FIRM)

    if quick:
        return

    def dense(k, reach=8, grid=4):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        v, u = np.nonzero(solid[k][::grid, ::grid])
        start = np.stack([u, v], 1).astype(np.float32) * grid
        uv, idx, ok = [start], [k - 1], [np.ones(len(start))]
        look = lambda m, p: cv2.remap(m, p[:, 0], p[:, 1], cv2.INTER_LINEAR).reshape(len(p), -1)
        for way in (-1, 1):
            cur, good = start.copy(), np.ones(len(start))
            for i in range(1, reach + 1):
                a, b = k + way * (i - 1), k + way * i
                if not 1 <= b <= LAST:
                    break
                fl, bk = dis.calc(gray[a], gray[b], None), dis.calc(gray[b], gray[a], None)
                new = cur + look(fl, cur)
                good = good * (np.linalg.norm(new + look(bk, new) - cur, axis=1) < 1.) * (look(solid[b].astype(np.float32), new)[:, 0] > .5)
                cur = new.astype(np.float32)
                uv.append(cur)
                idx.append(b - 1)
                ok.append(good.copy())
        uv, w = np.stack(uv, 1), np.stack(ok, 1).astype(float)
        c = np.broadcast_to(cam[idx], (len(uv), len(idx), 5))
        t = cam[k - 1, 0]
        x, y = start[:, 0] - cam[k - 1, 2], start[:, 1]
        z = np.sqrt(np.maximum(210 ** 2 - x ** 2 - .5 * (y - 330) ** 2, 30 ** 2))
        P = np.stack([x * np.cos(t) + z * np.sin(t), y, -x * np.sin(t) + z * np.cos(t)], 1)
        few = w.sum(1) >= 7
        uv, w, c, P, start = uv[few], w[few], c[few], P[few], start[few]
        for _ in range(3):
            P = points(c, uv, w, dc, yc, P, 3)
            e = np.linalg.norm(uv - project(c, P[:, None], dc, yc), axis=2)
            w = (w > 0) / (1 + (e / 1.5) ** 2)
        e = (e * w).sum(1) / w.sum(1)
        good = e < 1.8
        return np.c_[P, e, np.full(len(P), k), raw[k][start[:, 1].astype(int), start[:, 0].astype(int), :3]][good]

    with ThreadPoolExecutor(4) as ex:
        cloud = np.concatenate(list(ex.map(dense, range(25, LAST + 1, 4))))          # before 25 she hardly turns, which says nothing about depth
    np.savez_compressed(FACE / 'cloud.npz', cloud=cloud.astype(np.float32))
    print(len(cloud), 'points with a depth', round(time.time() - t0), 's')


if __name__ == '__main__':
    main('quick' in sys.argv)
