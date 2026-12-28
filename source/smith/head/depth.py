"""depth.py: how deep every part of his head really is, read off the close-up turning clip. Writes face/cameras.npz and face/cloud.npz.

1. Thousands of small marks are followed from drawing to drawing. One camera per drawing and one place in space per mark have to explain them all.
2. With the cameras known, every fourth pixel of every fourth drawing is followed a few drawings either way, and how fast it slides says how deep it lies."""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

FACE = Path('/home/user/forge/face')
LAST = 209                                                           # one full turn: it ends where it began, so marks are followed on from the last drawing to the first
round_ = lambda f: (f - 1) % LAST + 1
cv2.setNumThreads(1)


def frame(f):
    return cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1)


def project(c, P, dc, yc):
    """c: turn, nod, across, down, size. P: points, one each."""
    t, n, a, b, s = np.moveaxis(c, -1, 0)
    x = P[..., 0] * np.cos(t) - P[..., 2] * np.sin(t)
    z = P[..., 0] * np.sin(t) + P[..., 2] * np.cos(t)
    y = P[..., 1] - yc
    y, z = y * np.cos(n) - z * np.sin(n), y * np.sin(n) + z * np.cos(n)
    k = s * (1 + z / dc)
    return np.stack([a + x * k, yc + b + y * k], -1)


def points(c, uv, w, dc, yc, P, rounds=4):
    """Where in space each mark is. uv: marks x drawings x 2, c: marks x drawings x 5"""
    for _ in range(rounds):
        q = project(c, P[:, None], dc, yc)
        J = np.stack([(project(c, P[:, None] + d, dc, yc) - q) / 1. for d in np.eye(3)], -1)
        r = np.where(w[..., None] > 0, uv - q, 0)
        A = np.einsum('mfij,mfik,mf->mjk', J, J, w) + 1e-4 * np.eye(3)
        P = P + np.linalg.solve(A, np.einsum('mfij,mfi,mf->mj', J, r, w)[..., None])[..., 0]
    return P


def follow(img, start, key, reach):
    out = np.full((len(start), 2 * reach + 1, 2), np.nan, np.float32)
    out[:, reach] = start
    kw = dict(winSize=(21, 21), maxLevel=3)
    for way in (-1, 1):
        cur, ok = start.reshape(-1, 1, 2).astype(np.float32), np.ones(len(start), bool)
        for i in range(1, reach + 1):
            a, b = round_(key + way * (i - 1)), round_(key + way * i)
            new, st, _ = cv2.calcOpticalFlowPyrLK(img[a], img[b], cur, None, **kw)
            back = cv2.calcOpticalFlowPyrLK(img[b], img[a], new, None, **kw)[0]
            ok &= (np.linalg.norm(back - cur, axis=2)[:, 0] < .8) & (st[:, 0] > 0)
            cur = new
            out[ok, reach + way * i] = cur[ok, 0]
    return out


def main():
    s = np.load(FACE / 'solid.npz')
    dc, yc = float(s['DC']), float(s['YC'])
    f = np.arange(1, LAST + 1)
    turn = np.interp(f, s['F'], np.unwrap(np.radians(s['T'])))
    cam = np.stack([turn, 0 * turn, np.interp(f, s['F'], s['A']), 0 * turn, 1 + 0 * turn], 1)
    prior = cam.copy()
    raw = {i: frame(i) for i in f}
    gray = {i: cv2.cvtColor(q[..., :3], cv2.COLOR_BGR2GRAY) for i, q in raw.items()}
    solid = {i: cv2.erode((q[..., 3] > 250).astype(np.uint8), np.ones((9, 9), np.uint8)) for i, q in raw.items()}
    for i in f:
        solid[i][800:] = 0
    t0, reach = time.time(), 12
    keys = range(1, LAST, 6)
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda k: follow(gray, cv2.goodFeaturesToTrack(gray[k], 500, .01, 9, mask=solid[k])[:, 0], k, reach), keys))
    uv = np.concatenate(got)
    who = np.concatenate([np.tile(round_(np.arange(k - reach, k + reach + 1)) - 1, (len(g), 1)) for k, g in zip(keys, got)])
    seen = np.isfinite(uv[..., 0])
    keep = seen.sum(1) >= 12
    uv, who, seen = np.nan_to_num(uv[keep]), who[keep], seen[keep]
    print(len(uv), 'marks followed', round(time.time() - t0), 's')
    # a first guess at depth: on the front of a ball
    c = cam[who]
    mid = c[:, reach]
    x, y = uv[:, reach, 0] - mid[:, 2], uv[:, reach, 1]
    z = np.sqrt(np.maximum(200 ** 2 - x ** 2 - .5 * (y - 380) ** 2, 30 ** 2))
    P = np.stack([x * np.cos(mid[:, 0]) + z * np.sin(mid[:, 0]), y, -x * np.sin(mid[:, 0]) + z * np.cos(mid[:, 0])], 1)
    w = seen.astype(float)
    tight = np.array([.05, .02, 8, 6, .02])                          # how far each number may drift from the first solve
    for it in range(24):
        P = points(cam[who], uv, w, dc, yc, P, 2)
        c = cam[who]
        q = project(c, P[:, None], dc, yc)
        r = uv - q
        e = np.linalg.norm(r, axis=2)
        size = np.interp(it, [0, 16], [8, 1.5])
        w = seen / (1 + (e / size) ** 2) ** 1.5
        w *= (np.linalg.norm(P[:, [0, 2]], axis=1) < 330)[:, None]
        step = np.array([1e-4, 1e-4, .1, .1, 1e-4])
        J = np.stack([(project(c + d, P[:, None], dc, yc) - q) / d.sum() for d in np.diag(step)], -1)
        H, g = np.zeros((LAST, 5, 5)), np.zeros((LAST, 5))
        np.add.at(H, who.ravel(), np.einsum('mfij,mfik,mf->mfjk', J, J, w).reshape(-1, 5, 5))
        np.add.at(g, who.ravel(), np.einsum('mfij,mfi,mf->mfj', J, r, w).reshape(-1, 5))
        hold = np.diag(40 / tight ** 2)
        cam += np.linalg.solve(H + hold, (g - (cam - prior) @ hold)[..., None])[..., 0]
        # neighboring drawings move evenly
        near = np.pad(cam - prior, ((2, 2), (0, 0)), 'wrap')
        cam = prior + .5 * (cam - prior) + .5 * np.stack([np.convolve(near[:, j], np.ones(5) / 5, 'valid') for j in range(5)], 1)
    print('marks sit', np.median(e[seen]).round(2), 'px from where the cameras put them; turn moved by up to', np.degrees(np.abs(cam - prior)[:, 0].max()).round(1), 'degrees', round(time.time() - t0), 's')
    np.savez(FACE / 'cameras.npz', cam=cam, dc=dc, yc=yc)

    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def dense(k, reach=8, grid=4):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        v, u = np.nonzero(solid[k][::grid, ::grid])
        start = np.stack([u, v], 1).astype(np.float32) * grid
        uv, idx = [start], [k - 1]
        ok = [np.ones(len(start))]
        for way in (-1, 1):
            cur, good = start.copy(), np.ones(len(start))
            for i in range(1, reach + 1):
                a, b = round_(k + way * (i - 1)), round_(k + way * i)
                fl, bk = dis.calc(gray[a], gray[b], None), dis.calc(gray[b], gray[a], None)
                look = lambda m, p: cv2.remap(m, p[:, 0], p[:, 1], cv2.INTER_LINEAR).reshape(len(p), -1)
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
        z = np.sqrt(np.maximum(200 ** 2 - x ** 2 - .5 * (y - 380) ** 2, 30 ** 2))
        P = np.stack([x * np.cos(t) + z * np.sin(t), y, -x * np.sin(t) + z * np.cos(t)], 1)
        few = w.sum(1) >= 8
        uv, w, c, P, start = uv[few], w[few], c[few], P[few], start[few]
        for _ in range(3):
            P = points(c, uv, w, dc, yc, P, 3)
            e = np.linalg.norm(uv - project(c, P[:, None], dc, yc), axis=2)
            w = (w > 0) / (1 + (e / 1.5) ** 2)
        e = (e * w).sum(1) / w.sum(1)
        rgb = raw[k][start[:, 1].astype(int), start[:, 0].astype(int), :3]
        good = e < 1.6
        return np.c_[P, e, np.full(len(P), k), rgb][good]

    with ThreadPoolExecutor(4) as ex:
        cloud = np.concatenate(list(ex.map(dense, range(1, LAST, 4))))
    np.savez_compressed(FACE / 'cloud.npz', cloud=cloud.astype(np.float32))
    print(len(cloud), 'points with a depth', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
