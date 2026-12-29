"""flow.py: what grows where on him, and which way it lies, read off every drawing in the turn and laid on the measured skin. Writes face/flow.npz."""
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from depth import project
from skin import FACE, MID, NA, NE, rays


TOP = 287                                                            # the clip ends looking down on him


def above(q):
    """Where a point lands in that last picture. Set by his nose, the back of his head and its width."""
    return np.stack([374 + (q[..., 0] - 9) * 1.26, 952 - (300 - q[..., 2]) * 1.26], -1).astype(np.float32)


def main():
    c = np.load(FACE / 'cameras.npz')
    cam, dc, yc = c['cam'], float(c['dc']), float(c['yc'])
    R = gaussian_filter(np.load(FACE / 'skin.npz')['R'], 3, mode=('nearest', 'wrap'))
    U = rays()
    P = MID + U * R[..., None]
    du = np.gradient(np.concatenate([P[:, -2:], P, P[:, :2]], 1), axis=1)[:, 2:-2]
    dv = np.gradient(P, axis=0)
    n = np.cross(dv, du)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    n *= np.sign((n * U).sum(-1))[..., None]
    e1 = du / (np.linalg.norm(du, axis=-1, keepdims=True) + 1e-9)
    e2 = np.cross(n, e1)
    T, W, col = np.zeros((NE, NA, 3)), np.zeros((NE, NA)), np.zeros((NE, NA, 4))
    for f in [*range(1, 210, 6), TOP]:
        im = cv2.imread(str(FACE / f'{"up" if f == TOP else "fq"}/{f:04d}.png'), -1)
        g = cv2.GaussianBlur(cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
        gx, gy = cv2.Sobel(g, 5, 1, 0), cv2.Sobel(g, 5, 0, 1)
        t = [cv2.GaussianBlur(q, (0, 0), 9) for q in (gx * gx, gx * gy, gy * gy)]
        smooth = cv2.GaussianBlur(im[..., :3], (0, 0), 3).astype(np.float32)
        if f == TOP:
            p = above
            facing = -n[..., 1]
        else:
            cm = cam[f - 1]
            p = lambda q: project(cm, q, dc, yc).astype(np.float32)
            facing = n[..., 0] * np.sin(cm[0]) + n[..., 2] * np.cos(cm[0])
        uv = p(P)
        look = lambda m: cv2.remap(m, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
        a, b, d = map(look, t)
        half = .5 * np.arctan2(2 * b, a - d) + np.pi / 2                    # along the strand, not across it
        sure = np.hypot(a - d, 2 * b) / (a + d + 1e-3)
        w = np.clip(facing, 0, 1)
        w = np.where(w > .5, w ** 3 * (4 if f == TOP else 1), 0) * (look(im[..., 3]) > 200 if f != TOP else P[..., 1] < 230)
        j1, j2 = p(P + e1) - uv, p(P + e2) - uv
        det = j1[..., 0] * j2[..., 1] - j2[..., 0] * j1[..., 1]
        det = np.where(np.abs(det) < .2, .2, det)
        x, y = np.cos(half), np.sin(half)
        s, r = (x * j2[..., 1] - y * j2[..., 0]) / det, (y * j1[..., 0] - x * j1[..., 1]) / det
        m = np.hypot(s, r) + 1e-6
        s, r, k = s / m, r / m, w * sure
        T += np.stack([s * s, s * r, r * r], -1) * k[..., None]
        W += k
        col += np.concatenate([look(smooth), np.ones((NE, NA, 1))], -1) * w[..., None]
    near = lambda q, s: gaussian_filter(q, (s, s) + (0,) * (q.ndim - 2), mode=('nearest', 'wrap') + ('nearest',) * (q.ndim - 2))
    T, W = near(T, 2.5), near(W, 2.5)
    way = .5 * np.arctan2(2 * T[..., 1], T[..., 0] - T[..., 2])
    D = np.cos(way)[..., None] * e1 + np.sin(way)[..., None] * e2
    color = col[..., :3] / np.maximum(col[..., 3:], 1e-6)
    sure = np.hypot(T[..., 0] - T[..., 2], 2 * T[..., 1]) / (T[..., 0] + T[..., 2] + 1e-6)
    np.savez_compressed(FACE / 'flow.npz', D=D.astype(np.float32), color=color.astype(np.float32), seen=col[..., 3], sure=sure, N=n.astype(np.float32))


if __name__ == '__main__':
    main()
