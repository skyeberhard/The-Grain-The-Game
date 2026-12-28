"""paint.py: Corra's drawings laid on the sculpt. Writes corra/skin.png and corra/fur.png, two pictures of her head seen from its middle, and painted.npy, the parts with their paint.

The front is the head-on drawing alone. The sides come from the two side drawings, the back from the drawing square behind her, the crown and the bun from the end of the clip.
Each is slid into line with what is there before it is added. Locks drawn across bare skin are painted out: they are real locks now (strands.py)."""
import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter

import depth
from form import BUN, CENTER, FACE, HAIR, HEAD, MID, angles, cameras, reach, step
from sculpt import EYES, face_points, line_at
from sculpt_tools import EARS

W, H = 4096, 2048
TOP = 286
WRAP = ('nearest', 'wrap')


def grid(w=W, h=H):
    e, a = np.meshgrid((np.arange(h, dtype=np.float32) + .5) * 180 / h - 90, (np.arange(w, dtype=np.float32) + .5) * 360 / w - 180, indexing='ij')
    ra, re = np.radians(a), np.radians(e)
    return a, e, np.stack([np.cos(re) * np.sin(ra), np.sin(re), np.cos(re) * np.cos(ra)], -1)


def far(V, form):
    """How far out a part lies in each direction."""
    a, e, U = grid(W // 8, H // 8)
    va, ve, vr = angles(V - MID)
    va, ve, vr = np.r_[va, va + 360, va - 360], np.r_[ve, ve, ve], np.r_[vr, vr, vr]
    k = np.abs(va) < 195
    R = LinearNDInterpolator(np.c_[va[k], ve[k]], vr[k])(np.c_[a.ravel(), e.ravel()]).reshape(a.shape)
    R = np.where(np.isfinite(R), R, reach(U, form).reshape(a.shape))
    return cv2.resize(R.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


class Laid:
    def __init__(self, R):
        self.a, self.e, self.U = grid()
        self.P = MID.astype(np.float32) + self.U * R[..., None]
        s = self.P[::4, ::4]
        du = np.gradient(np.concatenate([s[:, -2:], s, s[:, :2]], 1), axis=1)[:, 2:-2]
        n = np.cross(np.gradient(s, axis=0), du)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        n *= np.sign((n * self.U[::4, ::4]).sum(-1))[..., None]
        self.n = cv2.resize(gaussian_filter(n, (3, 3, 0), mode=('nearest', 'wrap', 'nearest')).astype(np.float32), (W, H))
        self.cam, self.dc, self.yc = cameras()

    def view(self, f):
        im = np.dstack([cv2.imread(str(FACE / f'up/{f:04d}.png')), cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1)[..., 3]])
        c = self.cam[f - 1]
        uv = depth.project(c.astype(np.float32), self.P, self.dc, self.yc).astype(np.float32)
        tex = cv2.remap(im, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        see = np.minimum(self.n[..., 0] * np.sin(c[0]) + self.n[..., 2] * np.cos(c[0]), self.U[..., 0] * np.sin(c[0]) + self.U[..., 2] * np.cos(c[0]) + .15)
        solid = cv2.remap(cv2.erode((im[..., 3] > 250).astype(np.uint8), np.ones((5, 5))), uv[..., 0], uv[..., 1], cv2.INTER_NEAREST)
        return np.clip(tex[..., :3], 0, 255), np.where(solid > 0, see, 0)


def slide(color, have, tex, see, most=60, soft=12):
    """The drawing moved so that its lines meet the lines already there, worked out at a quarter of the size."""
    g = lambda q: cv2.resize(cv2.cvtColor(np.clip(q * 1.8, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    both = cv2.resize(((have > .3) & (see > .3)).astype(np.float32), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fl = np.clip(dis.calc(g(color), g(np.where((see > .2)[..., None], tex, color)), None), -most / 4, most / 4)
    k = gaussian_filter(both, soft, mode=WRAP)
    fl = np.stack([gaussian_filter(fl[..., i] * both, soft, mode=WRAP) / (k + .03) for i in range(2)], -1) * 4
    fl = cv2.resize(fl.astype(np.float32), (W, H))
    i, j = np.mgrid[:H, :W].astype(np.float32)
    return cv2.remap(tex, (j + fl[..., 0]) % W, i + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def even(tex, color, where, s=50):
    """Bring a drawing to the light of what it joins, slowly varying."""
    q = lambda m: cv2.resize(m.astype(np.float32), (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    w = q(where)
    lvl = lambda m: gaussian_filter(q(m.mean(-1)) * w, s, mode=WRAP) / (gaussian_filter(w, s, mode=WRAP) + 1e-3)
    g = np.clip((lvl(color) + 3) / (lvl(tex) + 3), .7, 1.5)
    return np.clip(tex * cv2.resize(g, (W, H))[..., None], 0, 255)


def fur(V):
    L = Laid(far(V, HAIR))
    a, e = L.a, L.e
    color, see = L.view(1)
    have = (see > .2) * 1.
    for way, f in ((1, 85), (-1, 200)):
        tex, s2 = L.view(f)
        tex = slide(color, have, tex, s2)
        on = (have > .3) & (s2 > .3) & (np.abs(a) > 30) & (np.abs(a) < 60) & (e < 0)
        tex = even(tex, color, on & (a * way > 0))
        t = step(38, 48, a * way + 6 * np.sin(np.radians(e) * 9)) * (s2 > .05)
        color = color * (1 - t[..., None]) + tex * t[..., None]
        have = np.maximum(have, (s2 > .15) * (a * way > 0))
    tex, s2 = L.view(150)
    tex = slide(color, have, tex, s2)
    tex = even(tex, color, (have > .3) & (s2 > .3) & (np.abs(a) > 105) & (np.abs(a) < 135) & (e < 30))
    t = (step(116, 128, np.abs(a) + 7 * np.sin(np.radians(e) * 7)) * (s2 > .1))[..., None]
    color = color * (1 - t) + tex * t
    # the crown, from the picture that looks down on it
    im = cv2.imread(str(FACE / f'up/{TOP:04d}.png')).astype(np.float32)
    uv = above(L.P)
    top = cv2.remap(im, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    top = even(top, color, (e > -52) & (e < -38), 40)
    edge = np.interp(np.abs(a), [0, 28, 45, 65, 100, 140, 180], [-54, -53, -50, -46, -42, -30, -26])
    t = step(2, -5, e - edge + 3 * np.sin(np.radians(a) * 7))[..., None]
    color = color * (1 - t) + top * t
    # neck, ears and page that show through at the hem are filled with hair from just above, turned over
    q = cv2.GaussianBlur(color, (0, 0), 4)
    bad = ((q[..., 2] / (q[..., 0] + 8) > 1.22) & (q.mean(-1) > 44)) | (q.mean(-1) > 80) | (e > line_at(a) + 3)
    ear = np.zeros((H, W), np.uint8)
    for sx, (f, line) in EARS.items():
        p = depth.project(L.cam[f - 1].astype(np.float32), L.P, L.dc, L.yc).astype(np.float32)
        m = np.zeros((1168, 784), np.uint8)
        cv2.fillPoly(m, [np.array(line, np.int32)], 1)
        ear |= cv2.remap(m, p[..., 0], p[..., 1], cv2.INTER_NEAREST) * ((a * sx > 40) & (a * sx < 140))
    part = (np.abs(a - 3) < 2.2) & (e < -23) & (e > -60)
    bad = cv2.dilate((bad & ~part | (ear > 0)).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    return fill(color, bad), bad


def fill(color, bad):
    """Over a bad patch goes what lies across its edge, turned over, so that the brushwork carries on into it."""
    from scipy.ndimage import distance_transform_edt
    c, b = color[::2, ::2], bad[::2, ::2]
    pad = W // 8
    wide = lambda q: np.concatenate([q[:, -pad:], q, q[:, :pad]], 1)
    b, c = wide(b), wide(c)
    _, near = distance_transform_edt(b, return_indices=True)
    i, j = np.mgrid[:b.shape[0], :b.shape[1]]
    ni, nj = 2 * near[0] - i, 2 * near[1] - j
    for _ in range(5):
        ni, nj = np.clip(ni, 0, b.shape[0] - 1), np.clip(nj, 0, b.shape[1] - 1)
        still = b[ni, nj]
        ti, tj = near[0][ni, nj], near[1][ni, nj]
        ni, nj = np.where(still, 2 * ti - ni, ni), np.where(still, 2 * tj - nj, nj)
    ni, nj = np.clip(ni, 0, b.shape[0] - 1), np.clip(nj, 0, b.shape[1] - 1)
    got = c[ni, nj]
    miss = b[ni, nj]
    got[miss] = c[near[0], near[1]][miss]
    got = cv2.resize(got[:, pad:-pad].astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    t = cv2.GaussianBlur(bad.astype(np.float32), (0, 0), 3)[..., None]
    return np.clip(color * (1 - t) + got * t, 0, 255)


def above(P):
    """Where a point lands in the picture that looks down on her: her parting, the sides of her head and the bun fix it."""
    lean = np.radians(38)                                            # it looks down and forward from behind
    x, y, z = P[..., 0] - 2, P[..., 1] - 250, P[..., 2] + 60
    down = -z * np.cos(lean) + y * np.sin(lean)
    v = 330 + np.where(down < 0, down * .86, down) * 1.02
    return np.stack([392 - x * .98 - 52 * step(400, 230, v), v], -1).astype(np.float32)


def flesh(V):
    L = Laid(far(V, HEAD))
    a, e = L.a, L.e
    color, see = L.view(1)
    front = color.copy()
    have = (see > .2) * 1.
    red = lambda q: q[..., 2] / (q[..., 0] + 8)
    for way, f in ((1, 85), (-1, 200)):
        tex, s2 = L.view(f)
        tex = slide(color, have, tex, s2, 40, 40)
        ok = lambda q: (red(cv2.GaussianBlur(q, (0, 0), 3)) > 1.25) & (q.mean(-1) > 60)
        tex = even(tex, color, (have > .3) & (s2 > .3) & ok(tex) & ok(color) & (a * way > 20) & (a * way < 55) & (e > 5) & (e < 50), 30)
        t = (step(30, 46, a * way) * (s2 > .05))[..., None]
        color = color * (1 - t) + tex * t
    # what doesn't belong: locks across bare skin, collar, page, ears. Her features are left alone
    q = cv2.GaussianBlur(color, (0, 0), 1.5)
    lum = q.mean(-1)
    dim = gaussian_filter(cv2.resize(lum, (W // 8, H // 8), interpolation=cv2.INTER_AREA), 6)
    Q, _ = face_points()
    qa, qe, _ = angles(Q - MID)
    keep = np.zeros((H, W), np.uint8)
    px = lambda i: np.stack([(qa[i] + 180) / 360 * W, (qe[i] + 90) / 180 * H], -1).astype(np.int32)
    from sculpt import BROWS, MOUTH
    for g, grow in ((EYES[0]['ring'] + EYES[0]['fold'], 75), (EYES[1]['ring'] + EYES[1]['fold'], 75), (BROWS[0], 16), (BROWS[1], 16), ([61, 291, 0, 17, 37, 267, 84, 314], 60), ([168, 1, 2, 98, 327, 129, 358, 49, 279], 45)):
        m = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(px(g)), 1)
        keep |= cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    # freckles are small and round and stay; locks are long and go
    ref = cv2.resize(cv2.medianBlur(cv2.resize(np.clip(lum, 0, 255).astype(np.uint8), (W // 8, H // 8), interpolation=cv2.INTER_AREA), 41), (W, H)).astype(np.float32)
    dk = (lum < np.clip(ref, 78, 130) * .86).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dk, connectivity=8)
    long_ = (np.maximum(st[:, 2], st[:, 3]) > 24)
    long_[0] = False
    dark = (long_[lab] | (dk > 0) & (np.abs(a) > 31) & ((e > 30) | cv2.dilate(long_[lab].astype(np.uint8), np.ones((61, 61), np.uint8)) > 0)) & ~((np.abs(a) < 24) & (e > 8) & (e < 56)) | (lum < 52)
    gray = (red(cv2.GaussianBlur(color, (0, 0), 4)) < 1.2)
    bad = (dark | gray | (np.abs(a) > 118) | (e < -24)) & (keep == 0)
    bad |= (np.abs(a) > 52) & (np.abs(a) < 96) & (e < 41) & (e > -10)          # her ears have paint of their own
    bad |= (e > 62)
    bad = cv2.dilate(bad.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
    bad &= keep == 0
    small = cv2.resize(color, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    good = 1 - cv2.resize(bad.astype(np.float32), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    good = (good > .95).astype(np.float32)
    got, w = np.zeros_like(small), np.zeros(good.shape, np.float32)
    for s in (6, 14, 32, 70, 150):                                   # the tone from round about, near before far
        g = gaussian_filter(good, s, mode=WRAP)
        c = np.stack([gaussian_filter(small[..., k] * good, s, mode=WRAP) for k in range(3)], -1) / (g[..., None] + 1e-6)
        t = np.clip(g * 6, 0, 1) * (1 - w)
        got += c * t[..., None]
        w += t
    got = cv2.resize(got / (w[..., None] + 1e-6), (W, H), interpolation=cv2.INTER_CUBIC)
    rng = np.random.default_rng(1)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.6)
    got = got + (grain / grain.std() * 2.2)[..., None]
    t = cv2.GaussianBlur(bad.astype(np.float32), (0, 0), 5)[..., None]
    t = np.maximum(t, bad[..., None])
    out = color * (1 - t) + got * t
    # under her jaw it is dark, as drawn, and the shadow ends in one clean edge
    x, y = L.P[..., 0], L.P[..., 1]
    jaw = np.array([132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361])
    o = jaw[np.argsort(qa[jaw])]
    line = np.interp(a, np.r_[-74, qa[o], 74], np.r_[qe[o[0]] + 4, qe[o], qe[o[-1]] + 4]) + 1. + 7 * step(22, 50, np.abs(a))          # from the side her jaw is drawn lower than the finder puts it
    low = 694 - .55 * x + 5 * np.sin(x / 8) - 60 * step(40, 70, a) - 120 * step(-30, -60, a)                          # the far side of her throat is lit
    m = ((e > line) & (y < low) & (a > -78 + (y - 560) * .1) & (a < 70)).astype(np.float32)
    t = step(.3, .7, cv2.GaussianBlur(m, (0, 0), 5))[..., None]
    out = out * (1 - t * [.32, .34, .37])
    return np.clip(out, 0, 255), front, bad


def straight(V, f):
    """A part painted straight from the drawing that sees it squarely."""
    cam, dc, yc = cameras()
    im = cv2.imread(str(FACE / f'up/{f:04d}.png')).astype(np.float32)
    return im, np.c_[depth.project(cam[f - 1], V, dc, yc), np.zeros(len(V))]


def main():
    parts = list(np.load(FACE / 'parts.npy', allow_pickle=True))
    get = {q['name']: q for q in parts}
    f, patched = fur(get['hair']['V'])
    s, front, bad = flesh(get['skin']['V'])
    cv2.imwrite(str(FACE / 'fur.png'), f.astype(np.uint8))
    cv2.imwrite(str(FACE / 'skin.png'), s.astype(np.uint8))
    relief(f, patched)
    dress(parts)
    small = lambda q: cv2.resize(np.clip(q * 1.6, 0, 255).astype(np.uint8), (1400, 700), interpolation=cv2.INTER_AREA)
    cv2.imwrite('/tmp/c/maps.jpg', np.vstack([small(f), small(s)]))


def relief(f, patched):
    """The painted strands as height for sculpt.py: light backs up, black lines in."""
    g = cv2.resize(f.mean(-1), (1440, 720), interpolation=cv2.INTER_AREA)
    out = {}
    for name, lo, hi in (('bold', 3.5, 14), ('fine', 1.2, 5)):
        h = gaussian_filter(g, lo, mode=WRAP) - gaussian_filter(g, hi, mode=WRAP)
        out[name] = np.tanh(h / (1.3 * np.sqrt(gaussian_filter(h * h, 30, mode=WRAP)) + .3)).astype(np.float32)
    k = 1 - gaussian_filter(cv2.dilate(cv2.resize(patched.astype(np.float32), (1440, 720), interpolation=cv2.INTER_AREA), np.ones((5, 5))), 4, mode=WRAP)          # nothing stands up where the paint is made up
    np.savez_compressed(FACE / 'relief.npz', **{n: (q * k).astype(np.float32) for n, q in out.items()})


def dress(parts=None):
    parts = list(np.load(FACE / 'parts.npy', allow_pickle=True)) if parts is None else parts
    f, s = (cv2.imread(str(FACE / n)).astype(np.float32) for n in ('fur.png', 'skin.png'))
    hair = np.array([17., 19, 24])
    for q in parts:
        n, V = q['name'], q['V']
        if n in ('skin', 'hair'):
            q['T'], q['tex'], q['round'] = V.copy(), s if n == 'skin' else f, True
        elif n in ('eye', 'lid', 'mouth'):
            q['tex'], q['T'] = straight(V, 1)
            if n != 'eye':
                q['tex'] = q['tex'] * .55
        elif n == 'ear':
            q['tex'], q['T'] = straight(V, EARS[q['side']][0])
        elif n == 'bun':                                             # its coil, from the end of the clip, spread from its middle outward
            d = (V - BUN['mid']) / BUN['size']
            th, ph = np.arccos(np.clip(-d[:, 2] / np.linalg.norm(d, axis=1), -1, 1)), np.arctan2(d[:, 1], -d[:, 0])
            r = 80 * (1 - np.abs(1 - th / np.radians(100)))
            q['tex'] = cv2.imread(str(FACE / 'up/0286.png')).astype(np.float32)
            q['T'] = np.c_[415 + r * np.cos(ph), 765 + r * np.sin(ph), 0 * r]
        elif n == 'curls':                                           # dark at both edges, lighter along the back: a drawn line with a fill
            m = 5
            k = np.arange(len(V)) % m
            q['T'] = np.outer(np.array([.4, 1.7, 1.2, .5, .45])[k], hair)
    np.save(FACE / 'painted.npy', np.array(parts, object), allow_pickle=True)


if __name__ == '__main__':
    import sys
    dress() if 'dress' in sys.argv else main()
