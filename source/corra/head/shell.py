"""shell.py: how far out Corra's hair and skin lie in every direction from the middle of her head. Writes corra/skin.npz.

The settling is Herrin's (source/smith/head/skin.py); only the drawings used, the middle and the outline are hers."""
import sys
from pathlib import Path

import cv2
import numpy as np

import depth
from solid import LAST

sys.path.append(str(Path(__file__).resolve().parents[2] / 'smith/head'))
import skin                                                          # noqa: E402

FACE = skin.FACE = depth.FACE
MID = skin.MID = np.array([4., 350., -40.])
NA, NE, rays, angles = skin.NA, skin.NE, skin.rays, skin.angles
SEEN = [1, *range(28, LAST + 1, 6)]


def outline(thin=15):
    """Loose curls thinner than `thin` don't count as part of the mass."""
    c = np.load(FACE / 'cameras.npz')
    cam, dc, yc = c['cam'], float(c['dc']), float(c['yc'])
    U, q = rays(), np.arange(60, 480, 2.)
    miss = np.zeros((NE, NA, len(q)), np.uint8)
    at = (MID + U[:, :, None] * q[:, None]).reshape(-1, 3).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thin, thin))
    for f in SEEN:
        a = (cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1)[..., 3] > 128).astype(np.uint8)
        a = cv2.morphologyEx(a, cv2.MORPH_OPEN, k)
        uv = depth.project(cam[f - 1].astype(np.float32), at, dc, yc)
        u, v = uv[:, 0].astype(int), np.clip(uv[:, 1], 0, a.shape[0] - 1).astype(int)
        out = (u < 0) | (u >= a.shape[1])
        miss += ((a[v, np.clip(u, 0, a.shape[1] - 1)] == 0) & ~out).reshape(miss.shape)
    out = miss > 1
    return np.where(out.any(2), q[np.argmax(out, 2)], q[-1])


skin.outline = outline

if __name__ == '__main__':
    R, top, count = skin.settle()
    np.savez_compressed(FACE / 'skin.npz', R=R, top=top, count=count)
    show = lambda q: cv2.applyColorMap(np.clip((q - 120) / 260 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    cv2.imwrite('/tmp/c/skin.png', np.vstack([show(R), show(top), np.repeat((count > 0)[..., None] * 255, 3, 2).astype(np.uint8)]))
