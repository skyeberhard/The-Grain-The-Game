"""chart.py: every direction from the middle of her head, and what color the drawings show there. A first look, used to tell hair from skin. Writes corra/chart.npz."""
import cv2
import numpy as np

import depth
from form import FACE, HAIR, MID, cameras, reach, step
from scipy.ndimage import gaussian_filter

W, H = 1440, 720


def grid(w=W, h=H):
    e, a = np.meshgrid((np.arange(h) + .5) * 180 / h - 90, (np.arange(w) + .5) * 360 / w - 180, indexing='ij')
    ra, re = np.radians(a), np.radians(e)
    return a, e, np.stack([np.cos(re) * np.sin(ra), np.sin(re), np.cos(re) * np.cos(ra)], -1)


def view(f, P):
    cam, dc, yc = cameras()
    im = cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1)
    uv = depth.project(cam[f - 1], P, dc, yc).astype(np.float32)
    return cv2.remap(im, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)


if __name__ == '__main__':
    a, e, U = grid()
    R = gaussian_filter(reach(U, HAIR).reshape(H, W), 4, mode=('nearest', 'wrap'))
    P = MID + U * R[..., None]
    cam, _, _ = cameras()
    turn = np.degrees(cam[:, 0])
    out = np.zeros((H, W, 3))
    tot = np.zeros((H, W, 1))
    for f in (1, 52, 85, 110, 128, 150, 172, 183, 200, 228):
        t = view(f, P)
        d = np.abs((a - turn[f - 1] + 180) % 360 - 180)
        w = (np.clip(1 - d / 60, 0, 1) ** 4 * (t[..., 3] > 200))[..., None]
        out += t[..., :3] * w
        tot += w
    out /= tot + 1e-6
    np.savez_compressed(FACE / 'chart.npz', color=out.astype(np.float32), R=R)
    im = np.clip(out * 1.7, 0, 255).astype(np.uint8)
    for q in range(-180, 180, 20):
        cv2.putText(im, str(q), (int((q + 180) * 4), 12), 0, .4, (0, 255, 255), 1)
        cv2.line(im, (int((q + 180) * 4), 0), (int((q + 180) * 4), H), (90, 90, 0), 1)
    for q in range(-80, 90, 10):
        cv2.putText(im, str(q), (0, int((q + 90) * 4)), 0, .4, (0, 255, 255), 1)
        cv2.line(im, (0, int((q + 90) * 4)), (W, int((q + 90) * 4)), (90, 90, 0), 1)
    cv2.imwrite('/tmp/c/chart.jpg', im)
