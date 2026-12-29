"""see.py: Corra's body drawn from the turn of any of the clip's drawings, beside that drawing. No graphics card needed.

    python3 see.py OUT.jpg [paint] [line] [turns...]        line lays the drawn outline over the bare shape"""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE_ = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE_), str(HERE_.parent / 'head'), str(HERE_.parents[1] / 'rig')]
from body3 import DC, KEYS, PAINTED, YC                      # noqa: E402

B = '/home/user/forge/corra/body/'
TONE = dict(trunk=(150, 156, 160), arm=(168, 172, 178), sleeve=(140, 145, 150), dark=(130, 136, 142), skin=(150, 170, 205), hand=(150, 170, 205))


def cam(V, turn, ax, up=1., yc=YC):
    t = np.radians(turn)
    c, s = np.cos(t), np.sin(t)
    d = V[:, 0] * s + V[:, 2] * c
    k = 1 + d / DC
    return np.stack([ax + (V[:, 0] * c - V[:, 2] * s) * k, yc + (V[:, 1] - yc) * k], 1) * up, d


def render(ps, turn, ax=392., size=(1168, 784), up=1.5, paint=None, back=205.):
    from fill import fill
    import parts as Q
    h, w = int(size[0] * up), int(size[1] * up)
    depth, own, img = np.full((h, w), -1e9), np.full((h, w), -1), np.zeros((h, w, 2))
    for i, p in enumerate(ps):
        P = p['P'].reshape(-1, 3).astype(np.float64)
        uv, d = cam(P, turn, ax, up)
        F = Q.tris(p)
        T = p['uv'] if paint and 'uv' in p else np.zeros((len(P), 2))
        fill(uv[:, 0], uv[:, 1], d, F.astype(np.int64), T.astype(np.float64), h, w, depth, img, own, i)
    out = np.full((h, w, 3), back)
    gx, gy = cv2.Sobel(depth, cv2.CV_64F, 1, 0) / 8 * up, cv2.Sobel(depth, cv2.CV_64F, 0, 1) / 8 * up
    n = 1 / np.sqrt(1 + gx ** 2 + gy ** 2)
    for i, p in enumerate(ps):
        on = own == i
        if paint and 'tex' in p:
            g = img[on].astype(np.float32)
            k = 30000
            if len(g):
                out[on] = np.concatenate([cv2.remap(p['tex'], g[j:j + k, 0][:, None], g[j:j + k, 1][:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0, :3] for j in range(0, len(g), k)])
        else:
            out[on] = np.array(TONE.get(p['cls'], (150, 150, 150))) * np.clip(.35 + .6 * n + .25 * np.clip(gx * n, -1, 1), .2, 1.2)[on][:, None]
    return out, own


if __name__ == '__main__':
    import parts as Q
    out, *rest = sys.argv[1:]
    paint, line = 'paint' in rest, 'line' in rest
    turns = [int(a) for a in rest if a.lstrip('-').isdigit()] or [0, 90, 180, 270]
    ps = list(np.load(B + PAINTED, allow_pickle=True)) if paint else Q.build()
    rows = []
    for t in turns:
        ax = KEYS[t][1] if t in KEYS else 392.
        im, own = render(ps, t, ax, paint=paint)
        im = cv2.resize(im.clip(0, 255).astype(np.uint8), (784, 1168), interpolation=cv2.INTER_AREA)
        if t in KEYS:
            q = cv2.imread(f'{B}fq/{KEYS[t][0]:04d}.png', -1).astype(np.float32)
            al = q[..., 3:] / 255
            if line:
                e = (al[..., 0] > .5).astype(np.uint8)
                im[(e - cv2.erode(e, np.ones((3, 3), np.uint8))) > 0] = (0, 0, 255)
            else:
                im = np.vstack([(q[..., :3] * al + 205 * (1 - al)).astype(np.uint8), im])
        rows.append(im[:, 150:640])
    cv2.imwrite(out, np.hstack(rows))
