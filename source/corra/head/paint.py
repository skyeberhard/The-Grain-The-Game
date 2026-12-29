"""paint.py: Corra's drawings laid on the sculpt. Writes corra/skin.png and corra/fur.png, two pictures of her head seen from its middle, and painted.npy, the parts with their paint.

The front is the head-on drawing alone. The sides come from the two side drawings, the back from the drawing square behind her, the crown and the bun from the end of the clip.
Each is slid into line with what is there before it is added. Locks drawn across bare skin are painted out: they are real locks now (strands.py)."""
import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter

import depth
from form import BUN, CENTER, FACE, HAIR, HEAD, MID, angles, cameras, reach, step
from sculpt import EYES, bun_shape, face_points, line_at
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
    def __init__(self, R, art=None):
        self.art = art or FACE
        self.a, self.e, self.U = grid()
        self.P = MID.astype(np.float32) + self.U * R[..., None]
        s = self.P[::4, ::4]
        du = np.gradient(np.concatenate([s[:, -2:], s, s[:, :2]], 1), axis=1)[:, 2:-2]
        n = np.cross(np.gradient(s, axis=0), du)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        n *= np.sign((n * self.U[::4, ::4]).sum(-1))[..., None]
        self.n = cv2.resize(gaussian_filter(n, (3, 3, 0), mode=('nearest', 'wrap', 'nearest')).astype(np.float32), (W, H))
        self.cam, self.dc, self.yc = cameras()

    def view(self, f, draw_in=1.):
        im = np.dstack([cv2.imread(str(self.art / f'up/{f:04d}.png')), cv2.imread(str(self.art / f'fq/{f:04d}.png'), -1)[..., 3]])
        c = self.cam[f - 1]
        uv = depth.project(c.astype(np.float32), MID.astype(np.float32) + (self.P - MID.astype(np.float32)) * np.asarray(draw_in, np.float32), self.dc, self.yc).astype(np.float32)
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


def even(tex, color, where, s=50, least=.7):
    """Bring a drawing to the light of what it joins, slowly varying."""
    q = lambda m: cv2.resize(m.astype(np.float32), (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    w = q(where)
    lvl = lambda m: gaussian_filter(q(m.mean(-1)) * w, s, mode=WRAP) / (gaussian_filter(w, s, mode=WRAP) + 1e-3)
    g = np.clip((lvl(color) + 3) / (lvl(tex) + 3), least, 1.5)
    return np.clip(tex * cv2.resize(g, (W, H))[..., None], 0, 255)


def fur(V):
    L = Laid(far(V, HAIR))
    a, e = L.a, L.e
    color, see = L.view(1, (1 - .025 * step(-34, -60, e))[..., None])                          # her outline there is drawn a little inside the sculpt's
    have = (see > .2) * 1.
    for way, f in ((1, 85), (-1, 200)):
        tex, s2 = L.view(f, (.975 - .03 * step(-30, -52, e))[..., None])                                    # drawn in a little, so that the page beyond her outline never shows
        tex = slide(color, have, tex, s2)
        on = (have > .3) & (s2 > .3) & (np.abs(a) > 30) & (np.abs(a) < 60) & (e < 0)
        tex = even(tex, color, on & (a * way > 0))
        t = step(38, 48, a * way + 6 * np.sin(np.radians(e) * 9)) * (s2 > .05)
        color = color * (1 - t[..., None]) + tex * t[..., None]
        have = np.maximum(have, (s2 > .15) * (a * way > 0))
    tex, s2 = L.view(150, .975)
    tex = slide(color, have, tex, s2)
    tex = even(tex, color, (have > .3) & (s2 > .3) & (np.abs(a) > 105) & (np.abs(a) < 135) & (e < 30))
    t = (step(116, 128, np.abs(a) + 7 * np.sin(np.radians(e) * 7)) * (s2 > .1))[..., None]
    color = color * (1 - t) + tex * t
    # the crown, from the picture that looks down on it
    im = cv2.imread(str(depth.OLD / f'up/{TOP:04d}.png')).astype(np.float32)
    uv = above(L.P)
    top = cv2.remap(im, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    top = even(top, color, (e > -66) & (e < -48), 40)
    edge = np.interp(np.abs(a), [0, 26, 36, 48, 65, 100, 140, 180], [-69, -67, -65, -63, -62, -58, -44, -34])
    t = step(2, -5, e - edge + 3 * np.sin(np.radians(a) * 7))[..., None]
    if depth.THIRD:                                                  # no drawing looks down on the new hair: front, sides and back run on up to the crown
        t = t * 0
    color = color * (1 - t) + top * t
    if depth.THIRD:                                                  # round her face the close-up stays, hair and skin together
        old = cv2.imread(str(depth.OLD / 'fur.png')).astype(np.float32)
        old = old * (1 + .4 * step(8, 34, old.mean(-1)) * step(70, 55, old.mean(-1)))[..., None]
        t = (step(56, 44, np.abs(a)) * step(-17, -7, e - line_at(a)))[..., None]
        color = color * (1 - t) + old * t
    # neck, ears and page that show through at the hem are filled with hair from just above, turned over
    q = cv2.GaussianBlur(color, (0, 0), 4)
    bad = ((q[..., 2] / (q[..., 0] + 8) > 1.22) & (q.mean(-1) > 44)) | (q.mean(-1) > 80) | (e > line_at(a) + 3) | ((q[..., 2] / (q[..., 0] + 8) > 1.12) & (q.mean(-1) > 34) & (np.abs(a) < 60) & (e > -30))
    if depth.THIRD:
        bad |= e < np.interp(np.abs(a), [0, 60, 120, 180], [-67, -62, -62, -67])          # the page beyond her crown
    ear = np.zeros((H, W), np.uint8)
    for sx, (f, line) in EARS.items():
        p = depth.project(L.cam[f - 1].astype(np.float32), L.P, L.dc, L.yc).astype(np.float32)
        m = np.zeros((1168, 784), np.uint8)
        cv2.fillPoly(m, [np.array(line, np.int32)], 1)
        ear |= cv2.remap(m, p[..., 0], p[..., 1], cv2.INTER_NEAREST) * ((a * sx > 40) & (a * sx < 140))
    part = (np.abs(a - 3) < 2.2) & (e < -23) & (e > -60) | (np.abs(a) < 56) & (e > -30) & (e < line_at(a) + 9)          # round her face the drawing stays as it is, skin between the locks and all
    bad = cv2.dilate(((bad | (ear > 0)) & ~part).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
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
    u = -x * .98
    v = np.maximum(v, 60 + .5 * v)                                   # and it stays inside her hair there: past its edge is the page
    most = .9 * np.interp(v, [80, 150, 230, 330, 600], [110, 190, 245, 270, 255])
    far_ = np.abs(u) / most
    u = np.sign(u) * most * np.where(far_ > .5, .5 + .5 * np.tanh((far_ - .5) / .5), far_)
    u = u - 52 * step(400, 230, v) * (1 - (u / most) ** 2)           # her parting lies left of the middle there; her outline does not
    return np.stack([392 + u, v], -1).astype(np.float32)


def flesh(V):
    L = Laid(far(V, HEAD), depth.OLD)
    a, e = L.a, L.e
    color, see = L.view(1)
    front = color.copy()
    have = (see > .2) * 1.
    red = lambda q: q[..., 2] / (q[..., 0] + 8)
    for way, f in ((1, 85), (-1, 200)):
        tex, s2 = L.view(f)
        tex = slide(color, have, tex, s2, 40, 40)
        ok = lambda q: (red(cv2.GaussianBlur(q, (0, 0), 3)) > 1.25) & (q.mean(-1) > 60)
        tex = even(tex, color, (have > .3) & (s2 > .3) & ok(tex) & ok(color) & (a * way > 20) & (a * way < 55) & (e > 5) & (e < 50), 30, .94)
        at = 26. if way > 0 else 26 - 6 * step(13, 19, e)                # her right cheek is in shade head on but freckled and lit from the side
        t = (step(at, at + 11, a * way) * (s2 > .05))[..., None]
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
    dark = (long_[lab] | (dk > 0) & (np.abs(a) > 31) & ((e > 36) | cv2.dilate(long_[lab].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)) & ~((np.abs(a) < 24) & (e > 8) & (e < 56)) | (lum < 52)
    gray = (red(cv2.GaussianBlur(color, (0, 0), 4)) < 1.2)
    dk = (lum < np.clip(ref, 78, 130) * .93).astype(np.uint8)          # out on her cheeks only specks stay
    n, lab, st, _ = cv2.connectedComponentsWithStats(dk, connectivity=8)
    big = np.maximum(st[:, 2], st[:, 3]) > 15
    big[0] = False
    dark |= big[lab] & (np.abs(a) > 31)
    dk = (cv2.GaussianBlur(lum, (0, 0), 1.2) < .9 * cv2.GaussianBlur(lum, (0, 0), 13)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dk, connectivity=8)
    speck = (np.maximum(st[:, 2], st[:, 3]) < 22) & (np.maximum(st[:, 2], st[:, 3]) < 1.8 * np.minimum(st[:, 2], st[:, 3])) & (st[:, 4] > 12) & (st[:, 4] < 220)
    speck[0] = False
    speck = cv2.dilate((speck[lab] & (lum > 50)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out_ = (np.abs(a) > 32) & (np.abs(a) < 66) & (keep == 0)
    bad = (dark | gray | (np.abs(a) > 118) | (e < -24)) & (keep == 0)
    bad |= (np.abs(a) > 52) & (np.abs(a) < 96) & (e < 41) & (e > -10)          # her ears have paint of their own
    bad |= (e > 62)
    tip = np.interp(a - np.sign(a) * .25 * (e - line_at(a)), np.arange(-90, 90, .7), np.random.default_rng(4).uniform(0, 1, 258)) ** 1.5 * 9 * step(29, 36, np.abs(a))          # ends in points
    drawn = (np.abs(a) < 66) & (e < line_at(a) + np.interp(np.abs(a), [31, 39], [13, 0]) + tip) & (e > -30)          # the drawn hair runs out over her forehead in strokes; they stay. Further round they are pieces of their own (layers.py)
    bad = np.where((np.abs(a) > 24) & (np.abs(a) < 60) & (e < 40), cv2.dilate(bad.astype(np.uint8), np.ones((7, 7), np.uint8)), cv2.dilate(bad.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))) > 0
    bad &= (keep == 0) & ~drawn
    small = cv2.resize(color, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    good = 1 - cv2.resize((bad | cv2.dilate((drawn & (lum < 95) | (np.abs(a) > 18) & (red(q) < 1.33) & (lum < 105)).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0).astype(np.float32), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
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
    wide = step(28, 34, np.abs(a)) * (keep == 0) * ~drawn             # her cheeks are one clean tone with her freckles on it; where locks were taken off, clouds were left
    t = np.maximum(t, wide[..., None])
    t = np.where((speck & out_ & (e < 34))[..., None], .15, t)
    out = color * (1 - t) + got * t
    # under her jaw it is dark, as drawn, and the shadow ends in one clean edge
    x, y = L.P[..., 0], L.P[..., 1]
    # where her jaw turns under: the finder's marks along it, made one even curve
    line = np.interp(np.arange(0, 181), [0, 12, 24, 36, 50, 74, 180], [47, 47.6, 49.6, 51.6, 53, 51.5, 51.5])
    line = np.interp(np.abs(a), np.arange(0, 181), gaussian_filter(line, 4, mode='nearest'))
    low = 694 - .55 * x + 5 * np.sin(x / 8)                         # the far side of her throat is lit
    deep = 42 * np.clip((54 - np.abs(a)) / 36, 0, 1) ** 1.2                          # it thins to nothing along her jaw before the ear
    m = ((e > line) & (e < line + deep) & (y < low)).astype(np.float32)
    t = (step(.3, .7, cv2.GaussianBlur(m, (0, 0), 5)) * step(44, 22, np.abs(a)))[..., None]
    out = out * (1 - t * [.32, .34, .37] * (1 - .35 * step(14, 40, np.abs(a)))[..., None] * (1 - .5 * step(70, 120, L.P[..., 2]))[..., None])          # lighter under the chin itself, as the side drawings have it
    # her neck is as drawn, from the front and from either side, and goes on so into the open collar
    neck = front
    for way, f in ((1, 85), (-1, 200)):
        side, _ = L.view(f)
        soft = cv2.GaussianBlur(front, (0, 0), 5)
        lock = cv2.GaussianBlur(((soft[..., 2] < 1.25 * soft[..., 0]) | (soft.mean(-1) < 48)).astype(np.float32), (0, 0), 6)
        t = np.maximum(step(62, 80, a * way), step(.05, .4, lock) * step(34, 42, a * way))[..., None]          # hair hanging beside her neck is not on it
        t = t * (1 - step(655, 750, L.P[..., 1]) * step(100, 86, a * way))[..., None]          # where neck meets chest both wear the front drawing
        neck = neck * (1 - t) + side * t
    w, _, fr = HEAD(np.array(720.))
    out_by = np.abs((L.P[..., 0] - 2) / w) ** 2.2 + np.abs((L.P[..., 2] + 45) / (fr + 45)) ** 2.2
    below = step(1.0, 1.05, out_by) * step(26, 8, L.P[..., 1] - 640 + .3 * np.maximum(np.abs(L.P[..., 0]) - 25, 0)) * (L.P[..., 2] > -45)          # the underside of her jaw faces no drawing: one flat shadow
    below = below * step(84, 58, np.abs(a))
    ink = np.interp(np.abs(a), [0, 6, 9, 12, 16, 22, 34, 60], [60, 40, 18, 9, 4.5, 2.4, 1.4, 0]) * step(28, 52, L.P[..., 2])          # black under her chin, as drawn, thinning to a line along the jaw; the rest is shaded skin
    neck = neck * (1 - below[..., None]) + got * (.16 + (.5 + .22 * step(26, 58, np.abs(a))) * step(-.6, .6, e - line - ink))[..., None] * below[..., None]
    inside = (step(676, 700, L.P[..., 1]) * step(82, 92, np.abs(a)))[..., None]          # down inside the collar nothing is drawn
    neck = neck * (1 - inside) + got * .7 * inside
    t = (step(0, 1.5, e - line - 1.5 - 4 * step(20, 40, np.abs(a))) * step(120, 100, np.abs(a)))
    t = t[..., None]
    out = out * (1 - t) + neck * t
    return np.clip(out, 0, 255), front, bad


def straight(V, f):
    """A part painted straight from the drawing that sees it squarely."""
    cam, dc, yc = cameras()
    im = cv2.imread(str(depth.OLD / f'up/{f:04d}.png')).astype(np.float32)
    return im, np.c_[depth.project(cam[f - 1], V, dc, yc), np.zeros(len(V))]


def coil(at):
    """The bun wears the drawings too: from behind the one square behind her, from the sides the two side ones."""
    n, m = 640, 1280
    th, ph = np.meshgrid((np.arange(n) + .5) * np.pi / n, (np.arange(m) + .5) * 2 * np.pi / m, indexing='ij')
    U, V = bun_shape(th, ph)
    P = BUN['mid'] + (V - BUN['mid']) * .88
    cam, dc, yc = cameras()
    look = {}
    for f in (85, 200, 150):
        uv = depth.project(cam[f - 1], P, dc, yc).astype(np.float32)
        look[f] = cv2.remap(cv2.imread(str(FACE / f'up/{f:04d}.png')).astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    side = np.where(U[..., :1] > 0, look[85], look[200])
    t = step(.25, .42, -U[..., 2] + .05 * np.sin(9 * ph) * np.sin(7 * th))[..., None]
    tex = np.clip(side * (1 - t) + look[150] * t, 0, 255)
    dull = cv2.GaussianBlur(tex.astype(np.float32), (0, 0), 3).mean(-1) > (90 if depth.THIRD else 62)          # page or skin at the rim
    tex = np.where(cv2.dilate(dull.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))[..., None] > 0, np.array([12., 13, 16]), tex)
    return tex.astype(np.float32), np.c_[(at[:, 1] / (2 * np.pi) * m - .5).clip(*((0, m - 1) if depth.THIRD else (-1, m))), at[:, 0] / np.pi * n - .5, 0 * at[:, 0]]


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
        elif n == 'bun':
            q['tex'], q['T'] = coil(q['at'])
        elif n == 'locks':                                           # the paint they lie on, inked at both edges
            a, e, _ = angles(V - MID)
            soft = cv2.GaussianBlur(f, (0, 0), 7)
            c = soft[((np.minimum(e, line_at(a) - 5) + 90) / 180 * H).astype(int) % H, ((a + 180) / 360 * W).astype(int) % W]
            c = c * np.clip(23 / (c.mean(1, keepdims=True) + 1), 1, 2.5)
            q['T'] = c * np.array([.4, 1.45, 1.15, .6, .45])[np.arange(len(V)) % 5, None]
    np.save(FACE / 'painted.npy', np.array(parts, object), allow_pickle=True)


if __name__ == '__main__':
    import sys
    dress() if 'dress' in sys.argv else main()
