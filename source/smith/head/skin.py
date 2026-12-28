"""skin.py: the measured points settled into one skin, seen from the middle of his head: how far out it lies in every direction. Writes face/skin.npz."""
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import cg

from depth import project

FACE = Path('/home/user/forge/face')
MID = np.array([0., 360., -45.])
NA, NE = 480, 240                                                   # three quarters of a degree each way


def angles(d):
    r = np.linalg.norm(d, axis=-1)
    return np.degrees(np.arctan2(d[..., 0], d[..., 2])), np.degrees(np.arcsin(d[..., 1] / np.maximum(r, 1e-6))), r


def rays():
    a = np.radians((np.arange(NA) + .5) * 360 / NA - 180)
    e = np.radians((np.arange(NE) + .5) * 180 / NE - 90)
    e, a = np.meshgrid(e, a, indexing='ij')
    return np.stack([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)], -1)


def outline(thin=9):
    """How far each direction can reach before some drawing shows it bare. Loose hairs thinner than `thin` don't count. As outlines do, this bridges every hollow."""
    c = np.load(FACE / 'cameras.npz')
    cam, dc, yc = c['cam'], float(c['dc']), float(c['yc'])
    U = rays()
    q = np.arange(60, 480, 2.)
    miss = np.zeros((NE, NA, len(q)), np.uint8)
    at = (MID + U[:, :, None] * q[:, None]).reshape(-1, 3).astype(np.float32)
    k = np.ones((thin, thin), np.uint8)
    for f in range(1, 210, 6):
        a = (cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1)[..., 3] > 128).astype(np.uint8)
        a = cv2.morphologyEx(cv2.morphologyEx(a, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
        a[-1] = a[-2]
        uv = project(cam[f - 1].astype(np.float32), at, dc, yc)
        u, v = np.clip(uv[:, 0], 0, a.shape[1] - 1).astype(int), np.clip(uv[:, 1], 0, a.shape[0] - 1).astype(int)
        miss += (a[v, u] == 0).reshape(miss.shape)
    out = miss > 1
    return np.where(out.any(2), q[np.argmax(out, 2)], q[-1])


def bridge(R, U):
    """The same bridging done to a measured skin: around each level, a line pulled tight."""
    P = MID + U * R[..., None]
    lv = np.arange(P[..., 1].min(), P[..., 1].max(), 6.)
    flat = np.hypot(U[..., 0], U[..., 2])
    turn = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    way = np.stack([np.sin(turn), np.cos(turn)])
    p2 = P[..., [0, 2]] - MID[[0, 2]]
    reach = np.stack([(p2[np.abs(P[..., 1] - y) < 7] @ way).max(0) if (np.abs(P[..., 1] - y) < 7).any() else np.zeros(72) for y in lv])
    level = np.clip(((P[..., 1] - lv[0]) / 6).round().astype(int), 0, len(lv) - 1)
    for t in range(72):
        c = (U[..., [0, 2]] @ way[:, t])
        with np.errstate(divide='ignore', invalid='ignore'):
            lim = np.where(c > .15, reach[level, t] / c, 1e9)
        far = lim if t == 0 else np.minimum(far, lim)
    return np.where(flat > .3, np.maximum(far, R), R)


def settle(rough=1., rounds=7):
    z = np.load(FACE / 'cloud.npz')['cloud']
    c = np.load(FACE / 'cameras.npz')
    U = rays()
    top = outline()
    a, e, r = angles(z[:, :3] - MID)
    i = np.clip(((e + 90) / 180 * NE).astype(int), 0, NE - 1)
    j = ((a + 180) / 360 * NA).astype(int) % NA
    u = U[i, j]
    t = c['cam'][z[:, 4].astype(int) - 1, 0]
    facing = u[:, 0] * np.sin(t) + u[:, 2] * np.cos(t)
    ok = (r < top[i, j] + 8) & (r > .55 * top[i, j]) & (facing > .35)
    i, j, r = i[ok], j[ok], r[ok]
    base = facing[ok] ** 2 / (.3 + z[ok, 3])
    cell = i * NA + j
    n = NA * NE
    idx = np.arange(n).reshape(NE, NA)
    # neighbors, so that the skin bends evenly
    cosine = np.repeat(np.cos(np.radians((np.arange(NE) + .5) * 180 / NE - 90)), NA)
    right, left = np.roll(idx, -1, 1).ravel(), np.roll(idx, 1, 1).ravel()
    down, up = idx[np.minimum(np.arange(NE) + 1, NE - 1)].ravel(), idx[np.maximum(np.arange(NE) - 1, 0)].ravel()
    one, I = np.ones(n), np.arange(n)
    wide = 1 / np.maximum(cosine, .08)
    Lx = sp.csr_matrix((np.r_[one, one, -2 * one], (np.r_[I, I, I], np.r_[right, left, I])), (n, n))
    Ly = sp.csr_matrix((np.r_[one, one, -2 * one], (np.r_[I, I, I], np.r_[down, up, I])), (n, n))
    L = sp.diags(wide) @ Lx + Ly
    R = top.ravel() - 6
    for it in range(rounds):
        size = np.interp(it, [0, rounds - 1], [25, 4])
        w = base / (1 + ((r - R[cell]) / size) ** 2) ** 1.5
        W = np.bincount(cell, w, n)
        B = np.bincount(cell, w * r, n)
        W, B = np.minimum(W, 4.) / np.maximum(W, 1e-9) * W, np.minimum(W, 4.) / np.maximum(W, 1e-9) * B
        A = sp.diags(W + .002) + rough * np.interp(it, [0, rounds - 1], [4, 1]) * (L.T @ L)
        R = cg(A, B + .002 * (top.ravel() - 6), R, rtol=1e-5, maxiter=600, M=sp.diags(1 / A.diagonal()))[0]
        R = np.minimum(R, top.ravel() + 3)
    R = R.reshape(NE, NA)
    # following a drawing pulls everything a little toward what is around it, so the skin comes out shallow. His outline says how much.
    tight = bridge(R, U)
    raw = top / tight
    y, front = (MID + U * R[..., None])[..., 1], U[..., 2] > .5 * np.hypot(U[..., 0], U[..., 2])
    raw = np.where((y > 600) & ~(front & (y < 740)), 1.06, raw)       # below that his shoulders are the outline
    grow = np.clip(gaussian_filter(np.clip(raw, .9, 1.3), (5, 8), mode=('nearest', 'wrap')), .9, 1.25)
    print('stretched to his outline by', np.percentile(grow, [5, 50, 95]).round(3))
    R = R * grow
    print('points used', len(r), ' skin to outline, median', np.median(top - R).round(1))
    return R, top, np.bincount(cell, None, n).reshape(NE, NA)


if __name__ == '__main__':
    R, top, count = settle()
    np.savez_compressed(FACE / 'skin.npz', R=R, top=top, count=count)
