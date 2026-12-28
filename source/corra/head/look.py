"""look.py: the sculpt drawn from where any of the clip's drawings was seen, beside that drawing. No graphics card needed.

    python3 look.py OUT.jpg [paint] [frames…]"""
import sys

import cv2
import numba as nb
import numpy as np

from depth import FACE, project
from form import MID, angles, cameras


@nb.njit(fastmath=True)
def fill(X, Y, Z, F, C, h, w, depth, img, own, k0):
    for f in range(len(F)):
        a, b, c = F[f]
        ax, ay, bx, by, cx, cy = X[a], Y[a], X[b], Y[b], X[c], Y[c]
        d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(d) < 1e-9:
            continue
        for y in range(max(int(np.ceil(min(ay, by, cy))), 0), min(int(max(ay, by, cy)), h - 1) + 1):
            for x in range(max(int(np.ceil(min(ax, bx, cx))), 0), min(int(max(ax, bx, cx)), w - 1) + 1):
                v = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / d
                u = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / d
                if u < 0 or v < 0 or u + v > 1:
                    continue
                z = Z[a] * (1 - u - v) + Z[b] * v + Z[c] * u
                if z > depth[y, x]:
                    depth[y, x] = z
                    own[y, x] = k0
                    for j in range(C.shape[1]):
                        img[y, x, j] = C[a, j] * (1 - u - v) + C[b, j] * v + C[c, j] * u


def normals(V, F):
    n = np.zeros_like(V)
    f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for j in range(3):
        np.add.at(n, F[:, j], f)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)


BARE = dict(hair=(118, 120, 124), bun=(118, 120, 124), curls=(105, 107, 112), locks=(118, 120, 124), brow=(110, 112, 116), eye=(235, 235, 232))


def frame(cam):
    """Right, down and ahead as this camera has them."""
    t, n = cam[0], cam[1]
    return np.array([[1, 0, 0], [0, np.cos(n), -np.sin(n)], [0, np.sin(n), np.cos(n)]]) @ np.array([[np.cos(t), 0, -np.sin(t)], [0, 1, 0], [np.sin(t), 0, np.cos(t)]])


def render(parts, cam, dc, yc, size=(780, 784), paint=False, up=2):
    shut = [q for q in parts if q['name'] == 'layer']                # painted lids (rig.py)
    parts = [q for q in parts if q['name'] != 'layer']
    h, w = size[0] * up, size[1] * up
    depth, own = np.full((h, w), -1e9), np.full((h, w), -1)
    img = np.zeros((h, w, 6))
    turn = frame(cam)
    for i, q in enumerate(parts):
        V, F = q['V'], q['F']
        uv = project(cam, V, dc, yc) * up
        z = (V @ turn.T)[:, 2]
        N = (q['N'] if 'N' in q else normals(V, F)) @ turn.T
        extra = q['T'] if paint and 'T' in q else np.zeros((len(V), 3))
        fill(uv[:, 0], uv[:, 1], z, F.astype(np.int64), np.c_[N, extra], h, w, depth, img, own, i)
    out = np.full((h, w, 3), 205.)
    N = img[..., :3] / (np.linalg.norm(img[..., :3], axis=2, keepdims=True) + 1e-9)
    N *= np.sign(N[..., 2:] + 1e-9)
    for i, q in enumerate(parts):
        on = own == i
        if not on.any():
            continue
        if paint:
            if 'tex' in q:
                tex = q['tex']
                p = img[on][:, 3:]
                if q.get('round'):                                   # colored by the direction it lies in
                    a, e, _ = angles(p - MID)
                    p = np.c_[(a + 180) / 360 * tex.shape[1] - .5, (e + 90) / 180 * tex.shape[0] - .5]
                p = p.astype(np.float32)[:, None]
                parts_ = [cv2.remap(tex, p[i:i + 30000, :, 0], p[i:i + 30000, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in range(0, len(p), 30000)]
                out[on] = np.concatenate(parts_)[:, 0]
            else:
                out[on] = img[on][:, 3:]
        else:
            l = N[on] @ (np.array([-.45, -.6, .66]))
            shade = .52 + .48 * np.clip(l, -.3, 1)
            out[on] = np.array(BARE.get(q['name'], (190, 194, 200))) * shade[:, None]
    # her loose hair: only the pieces cut from about this direction
    p = FACE / 'layers.npy'
    global LAYERS
    if LAYERS is None:
        LAYERS = list(np.load(p, allow_pickle=True)) if p.exists() else []
    off = lambda q: abs((np.degrees(cam[0]) - q['look'] + 180) % 360 - 180)
    # she wears the drawing nearest to where she is seen from, and changes to the next one within a few degrees
    def two(have, width):
        a, b = sorted(have, key=off)[:2]
        t = float(np.clip(.5 + (off(b) - off(a)) / width, 0, 1))
        return a, b, t
    coats = [q for q in LAYERS if q.get('side')]
    sides = []
    if coats and paint:                                              # head on (and mirrored from there), and from behind, the paint itself
        a, b, t = two(coats + [dict(look=k) for k in (0., 14., 142., 218., 326., 346.)], 2)
        if 'V' in b and t < 1:
            sides.append(dict(b, show=1. if 'V' in a else 1 - t))
        if 'V' in a:
            sides.append(dict(a, show=t))
    a, b, t = two([q for q in LAYERS if not q.get('side')], 2)
    for q in sides + shut + ([dict(b, show=1 - t)] if t < 1 else []) + [dict(a, show=t)]:
        uv = project(cam, q['V'], dc, yc) * up
        d, o, im = depth.copy(), np.full((h, w), -1), np.zeros((h, w, 3))
        fill(uv[:, 0], uv[:, 1], (q['V'] @ turn.T)[:, 2], q['F'].astype(np.int64), q['T'], h, w, d, im, o, 0)
        on = o == 0
        m = im.astype(np.float32)
        got = cv2.remap(q['tex'], m[..., 0], m[..., 1], cv2.INTER_LINEAR)[on].astype(np.float32)
        a = got[:, 3:] / 255 * q.get('show', 1)
        out[on] = out[on] * (1 - a) + (got[:, :3] if paint else np.full(3, 95.)) * a
    return cv2.resize(np.clip(out, 0, 255).astype(np.uint8), None, fx=1 / up, fy=1 / up, interpolation=cv2.INTER_AREA)


LAYERS = None


def whole(paint):
    """Her head, and the shirt on it."""
    p = FACE / 'shirt.npy'
    return list(np.load(FACE / ('painted.npy' if paint else 'parts.npy'), allow_pickle=True)) + (list(np.load(p, allow_pickle=True)) if p.exists() else [])


VIEWS = [1, 49, 85, 150, 200, 228]


def sheet(parts, frames=VIEWS, paint=False, rows=1040):
    cam, dc, yc = cameras()
    top, low = [], []
    for f in frames:
        im = cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1).astype(np.float32)[:rows]
        k = im[..., 3:] / 255
        top.append((im[..., :3] * k + 205 * (1 - k)).astype(np.uint8))
        low.append(render(parts, cam[f - 1], dc, yc, (rows, 784), paint))
    return np.vstack([np.hstack(top), np.hstack(low)])


if __name__ == '__main__':
    a = sys.argv[2:]
    paint = 'paint' in a
    fr = [int(q) for q in a if q.isdigit()] or VIEWS
    parts = whole(paint)
    s = sheet(parts, fr, paint)
    cv2.imwrite(sys.argv[1], cv2.resize(s, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) if len(fr) > 3 else s)
