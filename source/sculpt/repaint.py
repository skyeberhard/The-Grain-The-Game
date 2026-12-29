"""Thomas repainted from his two newer drawings, for looking at beside the last look. The shape, the skeleton and the movement stay as they are; only paint changes, and the front of his hair.

    LOOK=ink python3 try_on.py OUTDIR

His close-up (`Thomas new style front face.jpg`) paints the face, throat, shirt collar and the front of his hair; the full body (`Thomas new style full body.jpg`) paints coat, shirt, trousers and shoes.
Where those drawings can't see, the older paint stays, brought to the same colors.
"""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator, RBFInterpolator
from scipy.ndimage import binary_fill_holes, distance_transform_edt
import paint, sculpt as S

HERE = Path(__file__).parent; REF = HERE.parent.parent / 'reference'; LUM = np.array([.3, .59, .11], np.float32)
N_, W, H = 2048, 4096, 4096                                # the skin's disc is bigger and gives most of itself to the face; the rest of the old sheet moves over
wide = PchipInterpolator([0, .2, .417, .6, 1], [0, .40, .76, .89, 1]); TWIN = (384, 384, 1280); SHEET = (2048, 1280, 860, 766)
near = lambda a, w=9: cv2.GaussianBlur(a.astype(np.float32), (0, 0), w)
draw = lambda name: np.array(Image.open(REF / f'Thomas new style {name}.jpg').convert('RGB')).astype(np.float32)


def moved(t):
    """Where a spot of the old sheet lies on the new one, in pixels."""
    t = np.asarray(t, float); o = t.copy(); v = t - 768; r = np.linalg.norm(v, axis=1); skin = (t[:, 0] < 1536) & (t[:, 1] < 1536); k = wide(np.clip(r / 768, 0, 1)) * 1024 / np.maximum(r, 1e-6); o[skin] = 1024 + v[skin] * k[skin, None]
    side = (t[:, 0] >= 1536) & (t[:, 1] < 1536); o[side] = t[side] + [3456 - 1536, 0]; low = t[:, 1] >= 1536; o[low] = (t[low] - [0, 1536]) * 2 + [0, 2048]; return o


def spread(old):
    """The old sheet, carried over."""
    big = np.zeros((H, W, 3), np.float32); y, x = np.mgrid[0:N_, 0:N_].astype(np.float32); r = np.hypot(x - 1024, y - 1024) / 1024; g = np.linspace(0, 1, 2001); k = np.interp(r, wide(g), g) / np.maximum(r, 1e-6) * .75
    big[:N_, :N_] = cv2.remap(old, 768 + (x - 1024) * k.astype(np.float32), 768 + (y - 1024) * k.astype(np.float32), cv2.INTER_CUBIC); big[:1536, 3456:3968] = old[:1536, 1536:]; big[2048:] = cv2.resize(old[1536:], (4096, 2048), interpolation=cv2.INTER_CUBIC); return np.clip(big, 0, 255)


def fill(a, bad, r=6, f=1):
    s = cv2.resize(np.clip(a, 0, 255).astype(np.uint8), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA); m = cv2.resize(bad.astype(np.uint8), s.shape[1::-1], interpolation=cv2.INTER_NEAREST) if f == 1 else (cv2.resize(bad.astype(np.float32), s.shape[1::-1], interpolation=cv2.INTER_AREA) > .02).astype(np.uint8)
    p = cv2.resize(cv2.inpaint(s, m, r, cv2.INPAINT_TELEA), a.shape[1::-1], interpolation=cv2.INTER_CUBIC).astype(np.float32); k = near(cv2.dilate(bad.astype(np.uint8), np.ones((3, 3))), 1.2)[..., None]; return a * (1 - k) + p * k


def quilt(a, rects, h, w, size=36, lap=12, seed=1, scale=1., grain=0.):
    """More of what the drawing shows somewhere: small pieces of it, picked so their edges agree and cut along the line where they agree best. Used where no new drawing reaches, so the marks are the drawing's and not made up."""
    rng = np.random.default_rng(seed); src = []
    for x0, y0, x1, y1 in rects: c = a[y0:y1, x0:x1]; c = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else c; src += [c, c[:, ::-1]]
    step = size - lap; H_, W_ = h + 2 * size, w + 2 * size; out = np.zeros((H_, W_, 3), np.float32)
    def cut(e):
        c = e.copy()
        for i in range(1, len(c)): p = np.pad(c[i - 1], 1, constant_values=1e18); c[i] += np.minimum(np.minimum(p[:-2], p[1:-1]), p[2:])
        j = int(c[-1].argmin()); path = [j]
        for i in range(len(c) - 2, -1, -1): lo = max(j - 1, 0); j = lo + int(c[i, lo:j + 2].argmin()); path.append(j)
        return np.array(path[::-1])
    for y in range(0, H_ - size + 1, step):
        for x in range(0, W_ - size + 1, step):
            best = None
            for _ in range(50 if not grain else 160):
                c = src[rng.integers(len(src))]; v, u = rng.integers(c.shape[0] - size + 1), rng.integers(c.shape[1] - size + 1); q = c[v:v + size, u:u + size]; e = 0.
                if x: e += ((q[:, :lap] - out[y:y + size, x:x + lap]) ** 2).mean()
                if y: e += ((q[:lap] - out[y:y + lap, x:x + size]) ** 2).mean()
                if grain: l = q @ LUM; e += grain * (np.diff(l, axis=0) ** 2).mean() / (np.diff(l, axis=1) ** 2).mean()          # strands that run up and down
                if best is None or e < best[0]: best = e, q
            q = best[1]; m = np.ones((size, size), np.float32)
            if x: p = cut(((q[:, :lap] - out[y:y + size, x:x + lap]) ** 2).sum(2)); m[:, :lap] *= np.arange(lap)[None] >= p[:, None]
            if y: p = cut(((q[:lap] - out[y:y + lap, x:x + size]) ** 2).sum(2).T); m[:lap] *= (np.arange(lap)[None] >= p[:, None]).T
            m = near(m, .8)[..., None]; out[y:y + size, x:x + size] = out[y:y + size, x:x + size] * (1 - m) + q * m
    return out[size // 2:size // 2 + h, size // 2:size // 2 + w]


def marks(t, soft=14):
    """Only the marks in a piece of drawing: how much darker or lighter each spot is than what lies round it."""
    l = t @ LUM; return l / np.maximum(near(l, soft), 4)


def tiled(m, y, x):
    """A piece repeated by turning it over at its edges, so nothing breaks there."""
    h, w = m.shape[:2]; y, x = np.asarray(y).astype(int) % (2 * h - 2), np.asarray(x).astype(int) % (2 * w - 2); return m[np.where(y < h, y, 2 * h - 2 - y), np.where(x < w, x, 2 * w - 2 - x)]


CHEEK = [(690, 575, 800, 680), (690, 1010, 780, 1190), (560, 1230, 690, 1400), (430, 600, 520, 700)]          # in the close-up: skin with pen strokes on it, sideburn, and worn coat
NECKS = [(455, 900, 520, 1080), (812, 905, 856, 1000)]; CROWN = [(340, 90, 880, 290), (395, 70, 800, 300)]; SKIRT = [(1350, 1250, 1540, 2300), (780, 1300, 940, 2300)]; WOOL = [(985, 830, 1080, 1130), (930, 1270, 1090, 1540), (110, 1350, 300, 1560), (160, 960, 330, 1110), (1130, 1300, 1255, 1560)]


def close():
    """The close-up, taken apart: where his hair is, how solid, the skin with the loose strands lifted off it, and the shirt without what lies next to it."""
    a = draw('front face'); h, w = a.shape[:2]; lum = a @ LUM; warm = a[..., 0] - a[..., 2]; sky = (lum > 150) & (np.abs(warm) < 14); y, x = np.mgrid[0:h, 0:w]; inside = ~(cv2.connectedComponents(sky.astype(np.uint8))[1] == cv2.connectedComponents(sky.astype(np.uint8))[1][5, 5])
    skin = cv2.morphologyEx(((near(warm, 2) > 17) & (y > 230)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))) > 0
    # on his forehead: anything dark and thick enough to be hair that hangs from the mass
    dark = ((lum < 74) & (warm < 26)).astype(np.uint8); thick = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))); n, lab = cv2.connectedComponents(((thick > 0) & (y < 450)).astype(np.uint8)); hang = lab == np.bincount(lab[250:300, 500:700].ravel(), minlength=n)[1:].argmax() + 1
    hang = cv2.dilate(hang.astype(np.uint8), np.ones((5, 5))) * dark > 0; mass = cv2.morphologyEx(hang.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0
    cold = near(warm, 1.1) < np.where(x < 640, 13, 20); ink_ = (lum < 88) & cold; long_ = hang & (cold | (y < 262))          # hair is blue-black; the shading on his temple is as dark, but brown
    for r_ in range(270, 486): long_[r_] |= ink_[r_] & cv2.dilate(long_[r_ - 1].astype(np.uint8)[None], np.ones((1, 3)))[0].astype(bool)          # each strand runs on down to its point. Only downward, or it would run off along the creases of his forehead
    gaps = binary_fill_holes(long_) & ~long_ & (warm < 20) & (y < 330); long_ |= gaps; n_l, l_l, s_l, _ = cv2.connectedComponentsWithStats(long_.astype(np.uint8)); long_ &= (s_l[:, 4] > 60)[l_l]
    tips = ((lum < 80) & (warm < 30) & (cv2.dilate((hang & (y > 300)).astype(np.uint8), np.ones((31, 25))) > 0) & (cv2.dilate(cv2.erode(dark, np.ones((2, 2))), np.ones((5, 5))) > 0)); lift = cv2.dilate(((hang & ~mass | tips) & (y > 255) & (y < 445) & (x > 392) & (x < 785)).astype(np.uint8), np.ones((9, 9))) > 0; low_ = S.step(278, 292, y + 7 * np.sin(x / 5.) + 4 * np.sin(x / 2.3))[..., None]; bare = fill(a, lift, 7) * (1 - low_) + fill(a, lift | (warm < 26) & (y > 262) & (y < 450) & (x > 370) & (x < 800), 7) * low_; bare = np.where(lift[..., None], bare, a);          # skin is filled in from skin alone, so his hair's black doesn't bleed onto the temple
    f = near(lift, 2)[..., None]; bare = bare * (1 - f) + near(bare, 7) * marks(quilt(a, CHEEK[:1] + CHEEK[2:3], 220, 480, 40, 12, 3))[np.clip(y - 240, 0, 219), np.clip(x - 380, 0, 479)][..., None] ** .4 * f
    blue = cv2.erode(((near(a[..., 2] - a[..., 0], 2) > 3) & (y > 830) & (x > 325) & (x < 960)).astype(np.uint8), np.ones((3, 3))) > 0; shirt = fill(a, ~blue & (y > 700), 4, 6)
    return dict(a=a, lum=lum, warm=warm, inside=inside, hang=hang, long=long_, bare=bare, shirt=shirt, blue=blue, h=h, w=w)


def head(out):
    out = Path(out); m = json.loads((out / 'head.json').read_text()); raw = (out / 'head.bin').read_bytes(); n = m['verts']; q = np.frombuffer(raw, '<i2', n * 8).reshape(n, 8).copy(); I = np.frombuffer(raw, '<u2', m['idx'], n * 16).reshape(-1, 3); tail = raw[n * 16 + m['idx'] * 2:]
    old = np.array(Image.open(out / 'head.webp').convert('RGB')).astype(np.float32); t = moved(q[:, 4:6].copy().view('<u2') / 65535. * [2048, 2560]); sheet = spread(old); alpha = np.full((H, W), 255, np.float32)
    parts, _ = S.build(); U = np.concatenate([p['U'] for p in parts]).astype(float); assert len(U) == n; nose = np.cumsum([0] + [len(p['V']) for p in parts]); F = {}
    for i, p in enumerate(parts): F.setdefault(p['name'], []).append(p['F'] + nose[i])
    F = {k: np.concatenate(v) for k, v in F.items()}; NU = np.concatenate([S.unit(S.normals(p['U'], p['F'])) for p in parts])
    s = np.load(HERE / 'close-up.npz'); seen, s = s['seen'][:468], s['cam']; c = close(); a, h, w = c['a'], c['h'], c['w']; Q = S.fuller(np.load(HERE / 'measured.npz')['P'][:468]); px, z, R = paint.camera(s, U)
    # ---- skin
    qq = paint.camera(s, Q)[0]; vis = (S.normals(np.r_[parts[0]['U']], parts[0]['F'])[:468] @ R.T)[:, 2] > .15; fix = RBFInterpolator(qq[vis], (seen - qq)[vis], smoothing=1., kernel='linear'); gy, gx = np.mgrid[0:h:12, 0:w:12]; field = cv2.resize(fix(np.stack([gx.ravel(), gy.ravel()], 1).astype(float)).reshape(*gx.shape, 2).astype(np.float32), (gx.shape[1] * 12, gx.shape[0] * 12))
    hull = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(hull, cv2.convexHull(qq[vis].astype(np.float32)).astype(np.int32), 255); fade = cv2.distanceTransform(255 - hull, cv2.DIST_L2, 5)
    def nudge(p): d = paint.pick(field, p + 5.5); j = np.clip(p, 0, [w - 1, h - 1]).astype(int); return p + d * np.exp(-(fade[j[:, 1], j[:, 0]] / 90) ** 2)[:, None]
    # one color for his skin: the drawing brought to what his face and hands are now
    j = qq[vis].astype(int); j = j[(j[:, 1] > 460) & (j[:, 1] < 760)]; was = moved(paint.disc(Q[vis])[(qq[vis][:, 1] > 460) & (qq[vis][:, 1] < 760)]).astype(int); lit = lambda v: np.mean(v[(v @ LUM > np.percentile(v @ LUM, 35))], 0); gain = lit(near(sheet[:N_, :N_], 5)[was[:, 1], was[:, 0]]) / lit(near(a, 7)[j[:, 1], j[:, 0]]); print('skin gain', gain.round(2))
    tone = lambda v: np.where((v[..., :1] - v[..., 2:]) > 6, 1, S.step(-2, 6, v[..., :1] - v[..., 2:])) * v * (gain - 1) + v
    wrap = lambda f, far: f[np.linalg.norm(t[f] - t[f][:, [1, 2, 0]], axis=2).max(1) < far]; g, Z = paint.raster(t, wrap(np.concatenate([F['skin'], F['lid']]), 420), np.c_[U, NU, U[:, 2] * 0], N_, N_); on = Z > -1e8; X, nn = g[on][:, :3], S.unit(g[on][:, 3:6]) @ R.T; p, zz, _ = paint.camera(s, X); block = np.concatenate([F['skin'], F['ear']]); zb = paint.raster(px / 2, block, z[:, None], w // 2, h // 2)[1]; k = np.clip(p / 2, 0, [w // 2 - 1, h // 2 - 1]).astype(int); hid = zz < zb[k[:, 1], k[:, 0]] - 3.5
    x, y = X[:, 0], X[:, 1]; brow_ = S.step(136, 124, y); keep = S.step(.14 - .20 * brow_, .32 - .22 * brow_, nn[:, 2]) * ~hid * S.step(222, 214, y) * (1 - S.step(166, 158, y) * S.step(41, 43, np.abs(x))); new = tone(paint.pick(c['bare'], nudge(p))); M, P = np.zeros((N_, N_), np.float32), np.zeros((N_, N_, 3), np.float32); M[on] = keep; P[on] = new; M = near(cv2.erode(M, np.ones((3, 3))), 2)[..., None]; base = sheet[:N_, :N_].copy(); yy, xx = np.mgrid[0:N_, 0:N_]; dark_ = S.step(48, 34, near(base @ LUM, 2))[..., None]; strokes = tiled(marks(quilt(a, NECKS, 600, 600, 36, 12, 6)), yy, xx)[..., None]; base = base * np.where((base[..., 0] - base[..., 2])[..., None] > 12, strokes ** .6, 1); base = base * (1 - dark_) + paint.pick(quilt(a, CROWN, 640, 1500, 76, 26, 33, .55, 900.), np.stack([(750 + np.arctan2(xx - 1024., 1024. - yy) * 238 + 10 * np.sin(np.hypot(xx - 1024, yy - 1024) / 60)) % 1499, np.clip(np.hypot(xx - 1024, yy - 1024) - 400, 0, 639)], 2).reshape(-1, 2).astype(np.float32)).reshape(N_, N_, 3) * .72 * dark_          # where the drawing can't see: more of the same beard, and the same strokes on bare skin
    turn = M[:, ::-1] * S.step(700, 800, yy)[..., None] * (xx < 1024)[..., None]; base = base * (1 - turn) + P[:, ::-1] * turn; sheet[:N_, :N_] = base * (1 - M) + P * M          # the drawing sees more of his left sideburn than his right: turned over for the rest of the right
    sheet[:N_, :N_] = level(sheet[:N_, :N_])
    b = sheet[:N_, :N_]; w_ = (S.step(850, 795, yy) * S.step(800, 720, xx))[..., None]; b[:] = b * (1 - w_) + b[:, ::-1].copy() * w_          # his right temple: under the hair that hangs there the drawing shows too little skin, and black bled into it. The left one, turned over
    lips = parts[0]['U'][S.MOUTH]; lips = lips[np.argsort(lips[:, 0])]; seam = np.interp(X[:, 0], lips[:, 0], lips[:, 1]); off = np.abs(X[:, 1] - seam); line = np.full((N_, N_), 9., np.float32); line[on] = np.where((X[:, 0] > lips[0, 0] - .8) & (X[:, 0] < lips[-1, 0] + .8) & (X[:, 2] > 25), off, 9); sheet[:N_, :N_] *= (1 - .85 * S.step(1.0, .5, line))[..., None]          # the line between his lips lies exactly where they part, or a black chip of open mouth shows at the corner
    x0, y0, n_ = TWIN; sheet[:n_, 2048:2048 + n_] = eased(sheet[y0:y0 + n_, x0:x0 + n_], moved(paint.disc(Q)) - [x0, y0])
    # his ears: each has a bigger patch, inked, and wears the drawn ear where it faces us
    strokes = marks(quilt(a, NECKS, 400, 300, 30, 10, 8)); lit = cv2.dilate((((a @ LUM) > 150) & (np.abs(a[..., 0] - a[..., 2]) < 14)).astype(np.uint8), np.ones((7, 7))) > 0; still = a[tuple(distance_transform_edt(lit, return_indices=True)[1])]
    for sx, y1, at, box in ((1, 772, 2912, (905, 465, 968, 662)), (-1, 1156, 3182, (303, 488, 372, 682))):
        cut = sheet[y1:y1 + 185, 3844:3966].copy(); cut = (cut * .5 + (cut @ LUM)[..., None] * .5 * np.array([1.24, .95, .80])) * .92; cut = cv2.resize(cut, (262, 390), interpolation=cv2.INTER_CUBIC); cut = np.clip(cut + .8 * (cut - near(cut, 3)), 0, 255) * strokes[:390, :262, None] ** .5; sheet[1284:1674, at:at + 262] = cut
        i0 = [nose[k] for k, q in enumerate(parts) if q['name'] == 'ear' and sx * q['V'][0, 0] > 0][0]; e = [q for q in parts if q['name'] == 'ear' and sx * q['V'][0, 0] > 0][0]; ids = np.arange(i0, i0 + len(e['V'])); own = (t[ids, 1] >= y1 - 2) & (t[ids, 1] < y1 + 190); t[ids[own]] = (t[ids[own]] - [3844, y1]) * [262 / 122, 390 / 185] + [at, 1284]
        g, Z = paint.raster(t - [at, 1284], e['F'][own[e['F']].all(1)] + i0, np.c_[U, NU, U[:, 2] * 0], 262, 390); on = Z > -1e8; X, nn = g[on][:, :3], S.unit(g[on][:, 3:6]) @ R.T; p = paint.camera(s, X)[0]; lo, hi = px[ids].min(0), px[ids].max(0); p = (p - lo) / (hi - lo) * [box[2] - box[0], box[3] - box[1]] + [box[0], box[1]]; k = S.step(.35, .6, nn[:, 2])[:, None]; b = sheet[1284:1674, at:at + 262]; b[on] = b[on] * (1 - k) + tone(paint.pick(still, p.astype(np.float32))) * k; b[(b.max(2) > 110) & (b[..., 0] - b[..., 2] < 16)] = (24, 23, 25)
    sheet[1390:1440, 3850:3900] = (96, 71, 58)
    sheet[:760, 3456:3968] = cv2.resize(quilt(a, CROWN, 190, 512, 76, 26, 15, .8, 1800.), (512, 760), interpolation=cv2.INTER_CUBIC) * np.interp(np.arange(760), [0, 120, 600, 760], [.8, .95, .9, .7])[:, None, None]          # loose locks: the same strands, long as the locks are
    # ---- throat and shirt collar
    dark = np.array([.62, .60, .62], np.float32)          # the shirt goes by the full body: nearly black
    for name, art in (('shirt', None), ('collar', c['shirt'])):
        g, Z = paint.raster(t, F[name], np.c_[U, NU, U[:, 2]], W, H); on = Z > -1e8; X, nn = g[on][:, :3], S.unit(g[on][:, 3:6]) @ R.T; p = paint.camera(s, X)[0]; flesh = tone(paint.pick(a, p)); cloth = paint.pick(c['shirt'], p) * dark; k = S.step(.4, .6, paint.pick(near(c['blue'], 1.5)[..., None], p)) if art is None else np.ones((len(p), 1)); coat = S.step(300, 335, p[:, 0]) * S.step(985, 950, p[:, 0]) * S.step(1500, 1440, p[:, 1])
        if art is None: rim = np.interp(p[:, 1], [860, 1000, 1180, 1490], [905, 850, 770, 600]); left = np.interp(p[:, 1], [860, 1000, 1180, 1490], [420, 440, 480, 595]); k = np.maximum(k, S.step(-4, 4, np.maximum(p[:, 0] - rim, left - p[:, 0]))[:, None])
        v = flesh * (1 - k) + cloth * k; f = (S.step(.12, .35, np.abs(nn[:, 2])) * coat)[:, None]; sheet[on] = sheet[on] * (1 - f) + v * f
    b = sheet[3000:3760, 2048:3120]; skin_n = ((b[..., 0] - b[..., 2]) > 18) & (np.abs(np.arange(1072) - 535) > 170)[None]; b *= np.where(skin_n[..., None], cv2.resize(marks(quilt(a, NECKS, 400, 540, 36, 12, 9)), (1080, 800))[:760, :1072, None] ** .6, 1)          # the sides of his neck
    # the back of his head gets a patch of its own: on the round sheet it closed to a point there
    cap = np.concatenate([F['cap'], F['hair']]); ring_ = np.linalg.norm(t - [1024, 3072], axis=1); on_mass = (t[:, 0] < 2048) & (t[:, 1] > 2048); behind = ((ring_[cap] > 700) & on_mass[cap] & (U[cap][..., 2] < -20)).all(1); fb = cap[behind]; ids = np.unique(fb); lo, hi = U[ids, :2].min(0), U[ids, :2].max(0); fit = min(536 / (hi - lo)[0], 354 / (hi - lo)[1]); new_t = np.stack([2914 + (U[ids, 0] - lo[0]) * fit, 1688 + (U[ids, 1] - lo[1]) * fit], 1); at_ = np.full(len(t), -1); at_[ids] = len(q) + np.arange(len(ids)); print('nape', len(ids), 'points', lo.round(), hi.round(), 'scale', round(fit, 1), 'folded', float((np.cross(U[fb[:, 1]] - U[fb[:, 0]], U[fb[:, 2]] - U[fb[:, 0]])[:, 2] > 0).mean()))
    I = I.copy(); have = {tuple(sorted(f)) for f in fb.tolist()}; hit = np.array([tuple(sorted(f)) in have for f in I.tolist()]); assert hit.sum() == len(fb); I[hit] = at_[I[hit]]; q = np.r_[q, q[ids]]; patch = np.full(len(t), 0), new_t; pt = np.zeros((len(t), 2)); pt[ids] = new_t; n = len(q); t = np.r_[t, new_t]
    # ---- hair: the mass wears the drawing where it faces us, and dark combed hair in the drawing's own grays behind
    x0, y0, side = 0, 2048, 2048; b = sheet[y0:, :side]; l = (b @ LUM) / 45; b[:] = np.array([13, 13, 15.]) + np.clip(l - .25, 0, 1)[..., None] ** 1.2 * np.array([52, 52, 56.]); cp = wrap(F['cap'], 260); g, Z = paint.raster(t - [x0, y0], cp, np.c_[U, NU, U[:, 2] * 0], side, side); on = Z > -1e8; X, nn = g[on][:, :3], S.unit(g[on][:, 3:6]) @ R.T; p = paint.camera(s, X)[0]
    solid = c['inside'] & (c['warm'] < 20); solid = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0; tress = np.where((c['hang'] | solid)[..., None], a, [16, 16, 20]).astype(np.float32); tress[~c['inside']] = (16, 16, 20)
    high = S.step(102, 88, X[:, 1]); k = (S.step(.26 - .2 * high, .48 - .26 * high, nn[:, 2]) * S.step(170, 150, X[:, 1]))[:, None]; b[on] = b[on] * (1 - k) + paint.pick(tress, p) * k
    # past where the drawing sees, more of the same strands, laid the way his hair is combed: back from the brow, over the crown and down to the collar, and at the sides back over the ear
    full = np.zeros((side, side), np.float32); full[on] = k[:, 0]; at = np.zeros((side, side, 3), np.float32); at[on] = X; miss = distance_transform_edt(~on, return_indices=True)[1]; at = at[tuple(miss)]; packs = [(quilt(a, CROWN, 1100, 1180, 110, 36, seed, .8, 1800.), px_, long_) for seed, px_, long_ in ((31, 5.2, 1.9), (32, 2.6, 2.2))]
    def combed(X):          # `along` grows from the brow back and down, `across` from ear to ear, both in the head's own units
        c_ = X - np.array([0, 154, -16.], np.float32); across = np.arcsin(np.clip(c_[..., 0] / np.linalg.norm(c_, axis=2), -1, 1)) * 66; turn_ = np.arctan2(-c_[..., 1], c_[..., 2]); along = np.where(turn_ < -np.pi / 2, turn_ + 2 * np.pi, turn_) * 66; wave = 1.3 * np.sin(along / 27 + across / 13) + .5 * np.sin(along / 12 - across / 7); got_ = []
        for pack, px_, long_ in packs: m = [590 + (across + wave) * px_, (along + 70) * px_ / long_]; got_.append(cv2.remap(pack, *(np.where(v % (2 * n_ - 2) < n_, v % (2 * n_ - 2), 2 * n_ - 2 - v % (2 * n_ - 2)).astype(np.float32) for v, n_ in zip(m, (1180, 1100))), cv2.INTER_CUBIC))
        deep_ = S.step(100, 175, X[..., 1]) * S.step(10, -20, X[..., 2]); return got_[0] * (np.clip(marks(got_[1], 40), .4, 1.5) ** .55 * (.95 - .3 * deep_))[..., None], across          # strands, gathered into locks of a larger size
    run, across = combed(at); f_ = (1 - S.step(.35, .8, near(full, 3) + .16 * np.sin(across * 1.3) + .1 * np.sin(across * 3.1)))[..., None]; b[:] = b * (1 - f_) + run * f_
    g, Z = paint.raster(pt - [2908, 1680], fb[(fb < nose[[k for k, q_ in enumerate(parts) if q_['name'] == 'cap'][0] + 1]).all(1)], np.c_[U, NU, U[:, 2] * 0], 548, 366); on = Z > -1e8; at = np.zeros((366, 548, 3), np.float32); at[on] = g[on][:, :3]; at = at[tuple(distance_transform_edt(~on, return_indices=True)[1])]; sheet[1680:2046, 2908:3456] = combed(at)[0]
    # what the mass can't hold: the strands on his forehead and the wisps round the edge, cut from the drawing and laid as one thin sheet
    f = 4; hw, hh = w // f + 1, h // f + 1; lay = {}
    for name in ('cap', 'hair', 'skin', 'ear'): lay[name] = paint.raster(px / f, F[name][(U[F[name]][..., 1].max(1) < 175)] if name == 'hair' else F[name], np.c_[NU @ R.T, z], hw, hh)
    face = lay['cap'][0][..., 2]; got = (lay['cap'][1] > -1e8) & (face > .30); skin_ = (lay['skin'][1] > lay['cap'][1] + .1) & (lay['skin'][1] > -1e8); any_ = got | (lay['skin'][1] > -1e8); d, ix = distance_transform_edt(~got, return_indices=True); deep = lay['cap'][1][tuple(ix)] - .30 * d * f / s[3]; deep = np.where(skin_, np.maximum(deep, lay['skin'][1] + 1.6 + 1.6 * S.step(14, 2, d * f / s[3])), deep)
    yy, xx = np.mgrid[0:hh, 0:hw] * f; top = lay['ear'][1] > -1e8; beside = (yy > 440) & ~skin_ | top; deep = np.where(~skin_, np.minimum(deep, 24 - 55 * S.step(300, 460, yy)), deep); deep = np.where(beside, np.minimum(deep, -31), deep); deep = np.where(skin_, deep, near(deep, 2.5)); deep = np.where(got, lay['cap'][1] + .9, deep)
    G = lambda v, i=cv2.INTER_LINEAR: cv2.resize(v.astype(np.float32), (hw * f, hh * f), interpolation=i)[:h, :w]; on_skin, over = G(skin_, 0) > .5, G(cv2.erode(got.astype(np.uint8), np.ones((3, 3))), 0) > .5; Y, X_ = np.mgrid[0:h, 0:w]
    edge = S.step(168, 118, c['lum']); temple = (X_ > 366) & (X_ < 480) & (Y > 282) & (Y < 490); wisp = np.where(on_skin | temple, near(c['long'], .6) * (Y < 488), edge) * (Y < 590 + 80 * np.abs((X_ / 23.) % 1 - .5) + 50 * np.abs((X_ / 9.7 + .3) % 1 - .5)) * (Y < 745) * ((c['warm'] < 9) | (Y < 700)); wisp *= ~(on_skin & (Y > 488)); n_c, lab, st, _ = cv2.connectedComponentsWithStats((np.where(over, 1, wisp) > .4).astype(np.uint8)); wisp[(st[:, 4] < 500)[lab]] = 0; wisp[over] = 0; ear = c['inside'] & ~on_skin & (Y > 450) & (c['warm'] > 6); ink = np.where((c['warm'][..., None] > 12) | (c['lum'][..., None] > 112) & ~c['long'][..., None] | cv2.dilate(ear.astype(np.uint8), np.ones((9, 9)))[..., None] > 0, 0, a); seed = cv2.dilate(ink, np.ones((5, 5))); ink = np.where(ink.max(2, keepdims=True) == 0, np.clip(seed, 13, 40), ink)
    sx, sy, sw, sh = SHEET; u0, v0 = 190, 10; k = sw / 860; to = lambda p: (p - [u0, v0]) * k + [sx, sy]; sheet[sy:sy + sh, sx:sx + sw] = cv2.warpAffine(ink.astype(np.float32), np.float32([[k, 0, -u0 * k], [0, k, -v0 * k]]), (sw, sh), flags=cv2.INTER_CUBIC); wisp = np.clip(cv2.GaussianBlur(wisp.astype(np.float32), (0, 0), .8) * 1.35, 0, 1); w_ = cv2.warpAffine(wisp, np.float32([[k, 0, -u0 * k], [0, k, -v0 * k]]), (sw, sh)); alpha[sy:sy + sh, sx:sx + sw] = 255 * np.where(w_ > .5, np.maximum(.52, .5 + .5 * np.clip(near(distance_transform_edt(w_ > .5).astype(np.float32), .7) / 3.5, 0, 1)), w_)          # the thicker a strand, the more solid: turned away, they thin from the tips
    e = 8; ny, nx = 768 // e + 1, 860 // e; gy, gx = np.mgrid[0:ny, 0:nx]; P = np.stack([gx * e + u0, gy * e + v0], -1).reshape(-1, 2).astype(float); P = np.minimum(P, [w - 2, u0 * 0 + v0 + (sh - 2) / k]); d = paint.pick(deep.astype(np.float32)[..., None], (P / f).astype(np.float32))[:, 0]; qx = (P - s[4:6]) / (s[3] * (1 + d * s[6]))[:, None]; V = np.c_[qx, d] @ R + [0, 150, 0]
    out_ = np.abs(V[:, 0]); V[:, 0] = np.sign(V[:, 0]) * np.where(out_ > 49, 49 + (out_ - 49) * (1 - .62 * S.step(104, 130, V[:, 1])), out_)          # level with his ears the strands lie closer: standing clear of him they hung in the air
    C = np.array([(j * nx + i, j * nx + i + 1, j * nx + nx + i, j * nx + i + 1, j * nx + nx + i + 1, j * nx + nx + i) for j in range(ny - 1) for i in range(nx - 1) if wisp[int(gy[j, i] * e + v0):int(gy[j, i] * e + v0 + e + 1), i * e + u0:i * e + u0 + e + 1].max(initial=0) > .1]).reshape(-1, 3); C = S.outward(V, C, np.array([0, 150, -300.])); C = C[(S.unit(np.cross(V[C[:, 1]] - V[C[:, 0]], V[C[:, 2]] - V[C[:, 0]])) @ R.T)[:, 2] > np.where((lambda q: on_skin[np.clip(q[:, 1], 0, h - 1), np.clip(q[:, 0], 0, w - 1)])(P[C].mean(1).astype(int)) & (P[C].mean(1)[:, 1] < 450), .05, np.where(P[C].mean(1)[:, 1] < 130, .1, .42))]; used = np.unique(C); back = np.full(len(V), -1); back[used] = np.arange(len(used)); C = back[C] + len(q); V = V[used]; tv = to(P[used]); ring = ~on_skin[np.clip(P[used][:, 1], 0, h - 1).astype(int), np.clip(P[used][:, 0], 0, w - 1).astype(int)]; nv = np.where(ring[:, None], S.unit(np.array([[0, -.15, 1.]])), S.unit(V - S.MID)); print('sheet', len(V), 'points')
    last = [i for i, p in enumerate(parts) if p['name'] == 'hair'][0]; Vn = S.closeup(S.flare(S.nape(S.topheavy(V))))
    add = np.zeros((len(V), 8), '<i2'); add[:, :3] = np.round(Vn * 100); add[:, 3] = 300; add[:, 6:] = np.c_[np.round(nv * 127), np.zeros(len(V))].astype('i1').copy().view('<i2'); q = np.r_[q, add]; t = np.r_[t, tv]; q[:, 4:6] = np.round(np.clip(t / [W, H], 0, 1) * 65535).astype('<u2').view('<i2'); I = np.r_[I, C.astype('<u2')]
    if len(tail) % 2: raise SystemExit('odd')
    (out / 'head.bin').write_bytes(q.tobytes() + I.astype('<u2').tobytes() + tail); fx, fy = 2048 / W, 2560 / H
    for e_ in m['eyes']: lo = moved([[e_[4] * 2048, e_[6] * 2560], [e_[5] * 2048, e_[7] * 2560]]) / [W, H]; e_[2:] = [e_[2] * fx, e_[3] * fy, lo[0, 0], lo[1, 0], lo[0, 1], lo[1, 1]]
    m.update(verts=len(q), idx=int(I.size), ease=[TWIN[0] / W, TWIN[1] / H, TWIN[2] / W, TWIN[2] / H, 2048 / W, 0]); (out / 'head.json').write_text(json.dumps(m))
    im = Image.fromarray(np.dstack([np.clip(sheet, 0, 255), alpha]).astype(np.uint8)); im.save(out / 'head.webp', quality=88, method=4, exact=True); im.resize((W // 2, H // 2), Image.LANCZOS).save(out / 'head-half.webp', quality=88, method=4, exact=True)
    s_ = (out / 'app.js').read_text(); old_ = 'void main(){ vec3 c = texture(tex, uv).rgb; vec2 q = uv - sq.xy;'; assert s_.count(old_) == 1; s_ = s_.replace(old_, 'void main(){ vec4 c4 = texture(tex, uv); if (c4.a < .5) discard; vec3 c = c4.rgb; if (made > 2.5 && made < 3.5 && uv.x > .5 && uv.x < .7105 && uv.y > .3125 && uv.y < .4998 && (rest.z < 14. || rest.y < 74.)) { /* the wisps are cut from the front drawing: seen from the side they thin out, or they would stand there like a fence */ if (c4.a < mix(1.01, .5, smoothstep(rest.y < 74. ? .72 : .40, rest.y < 74. ? .94 : .74, dot(normalize(nn), normalize(eye - ww))))) discard; } vec2 q = uv - sq.xy;'); (out / 'app.js').write_text(s_)


def level(a):
    """The drawing's head leans and turns a little, and on an even face that left his beard lower on one side and the light on his chin off its middle. Find the lean and shift that make the two sides of his jaw agree best, and take them out from the mouth down."""
    l = near(np.minimum(a @ LUM, 90), 14); y, x = np.mgrid[0:N_, 0:N_].astype(np.float32); mid = N_ / 2; w = S.step(1475, 1610, y) * S.step(640, 480, np.abs(x - mid)); best = None
    def turned(q, lean, off): c, s_ = np.cos(lean), np.sin(lean); u, v = x - mid, y - 1480.; return cv2.remap(q.astype(np.float32), (x + w * (c * u - s_ * v - u + off)).astype(np.float32), (y + w * (s_ * u + c * v - v)).astype(np.float32), cv2.INTER_CUBIC)
    box = slice(1560, 1800, 4), slice(int(mid) - 440, int(mid) + 440, 4)
    for lean in np.radians(np.arange(-6, 6.1, .5)):
        for off in range(-36, 37, 6): q = turned(l, lean, off)[box]; e = np.abs(q - q[:, ::-1]).mean(); best = min(best or (1e9,), (e, lean, off))
    q = l[box]; print('chin: uneven by', round(float(np.abs(q - q[:, ::-1]).mean()), 2), 'now', round(float(best[0]), 2), 'lean', round(float(np.degrees(best[1])), 1), 'shift', best[2]); return turned(a, *best[1:])


def eased(a, uv):
    """paint.eased, for the bigger face: the drawn frown lifted off."""
    k = 2.6; at = lambda i: uv[i]; a = a.copy(); m = np.zeros(a.shape[:2], np.uint8); cv2.line(m, tuple(map(int, at(291) + (at(430) - at(291)) * .10)), tuple(map(int, at(291) + (at(430) - at(291)) * .95)), 255, int(30 * k)); cv2.ellipse(m, tuple(map(int, (at(8) + at(9)) / 2)), (int(24 * k), int(34 * k)), 0, 0, 360, 255, -1)
    g = a @ LUM; soft = near(cv2.dilate(g, np.ones((41, 41))), 12); m &= ((near(g, 1.2) < soft * .50) * 255).astype(np.uint8); m = cv2.dilate(m, np.ones((7, 7))); b = cv2.inpaint(np.clip(a, 0, 255).astype(np.uint8), m, 8, cv2.INPAINT_TELEA).astype(np.float32); b *= tiled(marks(quilt(draw('front face'), [(590, 835, 715, 912)], 400, 400, 40, 14, 17)), *np.mgrid[0:a.shape[0], 0:a.shape[1]])[..., None]          # his stubble runs on there
    f = near(m > 0, 2)[..., None]; return a * (1 - f) + b * f


# where things are: on his body as it stands in the full-body drawing's own scale, and in the drawing; then from the full body to the close-up
STAND = np.array([(243, 256, 252, 257), (418, 254, 417, 253), (236, 212, 250, 213), (418, 213, 416, 213), (283, 345, 291, 345), (373, 345, 374, 345), (275, 377, 283, 367), (270, 446, 277, 435), (265, 512, 272, 500), (328, 295, 332, 287), (328, 420, 332, 418), (328, 500, 330, 500), (330, 512, 332, 512), (108, 430, 128, 420), (90, 470, 107, 452), (135, 500, 155, 487), (148, 455, 172, 440), (563, 430, 548, 420), (578, 468, 568, 455), (535, 500, 515, 487), (523, 455, 500, 440), (221, 350, 230, 350), (443, 350, 438, 350), (193, 235, 217, 224), (478, 235, 455, 224), (158, 340, 165, 332), (513, 340, 508, 335), (183, 692, 198, 662), (476, 692, 471, 662), (278, 690, 273, 685), (378, 700, 388, 685), (215, 480, 219, 470), (453, 480, 450, 470), (283, 600, 279, 600), (375, 600, 383, 600), (223, 905, 232, 860), (291, 905, 295, 868), (385, 905, 370, 868), (448, 900, 427, 860), (236, 700, 243, 690), (308, 700, 310, 690), (363, 700, 355, 690), (433, 700, 427, 690), (195, 935, 203, 908), (285, 945, 293, 902), (233, 910, 238, 866), (240, 948, 240, 921), (370, 945, 372, 902), (461, 940, 457, 910), (425, 910, 422, 866), (420, 948, 420, 921)]) * 1.728
CLOSE = np.array([(432.6, 370.7, 64, 1208), (494, 386, 256, 1208), (432.6, 432.6, 59, 1390), (452, 478, 123, 1563), (723, 370.7, 1218, 1267), (655.5, 384.4, 968, 1218), (721.5, 432.6, 1155, 1409), (704, 478, 1091, 1563), (513, 392, 339, 1261), (641.5, 392, 909, 1267), (531.5, 355.5, 382, 1101), (624, 355, 863, 1101), (575, 458.5, 600, 1477), (558.5, 428, 528, 1400), (513, 460, 320, 1500), (641, 460, 894, 1500), (455.6, 335.6, 191, 1014), (702, 335.6, 1101, 959), (400, 366.7, 0, 1129), (760, 366, 1264, 1061), (511, 262, 370, 786), (644.5, 262, 968, 737)])


def body(out):
    """His clothes, from the front. The drawing stands exactly as his body does at rest, a little narrower: a few dozen points on both say how one bends to the other."""
    m = json.loads((out / 'forge.json').read_text())['bodies']['thomas']; K = np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)]); raw = (out / 'thomas.bin').read_bytes(); v = np.frombuffer(raw, K, m['verts']); P = v['p'][:, :3] / 16.; c = m['clips']['rest']; r, co = m['grid']; a0, an = m['range']['apronv']; P[a0:a0 + an] = np.frombuffer(raw, '<i2', r * co * 3, c['a']).reshape(-1, 3) / 8.
    old = Image.open(out / 'thomas-skin.webp').convert('RGB'); w, h = old.width * 3 // 2, old.height * 3 // 2; pic = np.array(old.resize((w, h), Image.BICUBIC)).astype(np.float32); uv = v['t'] / 65535. * [w, h]; px = np.stack([576 + P[:, 0] * 1.57, 217 + (P[:, 1] - 148) * 1.57], 1); parts = 'trunk', 'L arm', 'R arm', 'L leg', 'R leg', 'L boot', 'R boot', 'apron', 'collar'
    F = {}; tri = lambda k: np.frombuffer(raw, '<u4', m['range'][k][1], m['verts'] * 24 + m['range'][k][0] * 4).reshape(-1, 3).astype(int)
    for k in parts: f = tri(k); F[k] = f[(f[:, 0] != f[:, 1])]
    N = np.zeros_like(P)
    for k in parts: n = np.cross(P[F[k][:, 1]] - P[F[k][:, 0]], P[F[k][:, 2]] - P[F[k][:, 0]]); [np.add.at(N, F[k][:, j], n) for j in range(3)]
    N = S.unit(N); own = v['n'][:, :3] / 127.; flip = np.sign((N * own).sum(1)); N = np.where(np.abs(own).sum(1, keepdims=True) > .1, own, N); a, b = draw('full body'), draw('front face')
    front = [paint.raster(px / 2, np.concatenate([F[k] for k in parts]), P[:, 2:], 576, 864)[1]][0]
    lum = a @ LUM; sky = (lum > 130) & (np.abs(a[..., 0] - a[..., 2]) < 14); sky = cv2.dilate(sky.astype(np.uint8), np.ones((3, 3))) > 0; far, ix = distance_transform_edt(sky, return_indices=True); real = np.dstack([S.step(9, 5, far), far * 0]).astype(np.float32); a = a[tuple(ix)]; a = np.clip(a + .5 * (a - near(a, 1.3)), 0, 255)
    sb = ((b @ LUM) > 130) & (np.abs(b[..., 0] - b[..., 2]) < 14); sb = cv2.dilate(sb.astype(np.uint8), np.ones((5, 5))) > 0; far, ix = distance_transform_edt(sb, return_indices=True); realb = np.dstack([S.step(26, 14, far), far * 0]).astype(np.float32); b = b[tuple(ix)]
    bend = RBFInterpolator(STAND[:, :2], STAND[:, 2:] - STAND[:, :2], smoothing=20., kernel='thin_plate_spline'); gy, gx = np.mgrid[0:1728:8, 0:1152:8]; field = cv2.resize(bend(np.stack([gx.ravel(), gy.ravel()], 1).astype(float)).reshape(*gx.shape, 2).astype(np.float32), (1152, 1728)); closer = RBFInterpolator(CLOSE[:, :2], CLOSE[:, 2:], smoothing=2., kernel='thin_plate_spline'); gy, gx = np.mgrid[240:500:4, 380:780:4]; near_ = cv2.resize(closer(np.stack([gx.ravel(), gy.ravel()], 1).astype(float)).reshape(*gx.shape, 2).astype(np.float32), (400, 260))
    old_ = pic @ LUM; tan = pic[..., 0] - pic[..., 2]; k = (S.step(1, 5, tan) * S.step(14, 9, tan) * S.step(75, 60, old_) * (np.arange(h) < h * .79)[:, None])[..., None]; pic = pic * (1 - k * (1 - np.array([.88, .83, .78])))          # the coat's sides and back, which the new drawing doesn't show: the old paint, brought to the new brown
    fine = marks(quilt(b, WOOL, 700, 700, 40, 14, 11, .62), 10); up = cv2.resize(a, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC); folds = marks(quilt(up, SKIRT, 1300, 1300, 150, 50, 21), 45)
    for k in ('trunk', 'L arm', 'R arm', 'apron', 'collar'):          # sides, shoulders and back: the older folds, in the worn cloth of the new drawing, with its long creases
        g, Z = paint.raster(uv, F[k], np.c_[P, N, P[:, 2] * 0], w, h); on = Z > -1e8; yy, xx = np.nonzero(on); n = g[on][:, 3:6]; was = pic[on]; l = was @ LUM; hide = (S.step(.75, .45, n[:, 2]) if k == 'trunk' else np.ones(len(l))) * ~((was.max(1) < 22) & (k == 'collar')) * ((was[:, 0] - was[:, 2]) < 25)
        X = g[on][:, :3]; at = (np.stack([yy, xx]) if 'arm' in k or k == 'collar' else np.stack([X[:, 1] * 3.1, 450 + np.arctan2(X[:, 0], -X[:, 2] - 10) * 350]))          # round his body by angle and height, so a crease runs on across the waist
        c_ = np.interp(l, [0, 12, 30, 55, 90], [0, 10, 33, 41, 46])[:, None] * np.array([1.17, .98, .82]) * np.clip(tiled(fine, yy, xx), .4, 1.5)[:, None] ** .45 * (np.clip(tiled(folds, *at), .25, 1.4)[:, None] ** (.62 if k != 'collar' else .3)); pic[on] = was * (1 - hide[:, None]) + c_ * hide[:, None]
    pen = marks(quilt(b, NECKS, 700, 700, 32, 11, 12, .8), 12)
    for k in ('L hand', 'R hand'):
        g, Z = paint.raster(uv, tri(k), np.c_[P, P[:, 2] * 0], w, h); on = Z > -1e8; yy, xx = np.nonzero(on); was = pic[on]; skin = S.step(14, 24, was[:, 0] - was[:, 2]); pic[on] = was * (1 - skin[:, None] * (1 - np.clip(tiled(pen, yy, xx), .3, 1.25)[:, None] ** .7 * .97))
    for k in parts:
        g, Z = paint.raster(uv, F[k], np.c_[P, N, P[:, 2] * 0], w, h); on = Z > -1e8; X, n = g[on][:, :3], S.unit(g[on][:, 3:6]); p = np.stack([576 + X[:, 0] * 1.57, 217 + (X[:, 1] - 148) * 1.57], 1).astype(np.float32); j = np.clip(p / 2, 0, [575, 863]).astype(int); hid = X[:, 2] < front[j[:, 1], j[:, 0]] - (6 if k != 'apron' else 4); q = p + paint.pick(field, p - .0); c_ = paint.pick(a, q); sure = paint.pick(real, q)[:, 0]
        e = (S.step(*((.42, .66) if k == 'collar' else (.34, .6) if 'arm' in k else (.2, .46)), n[:, 2]) if k != 'apron' else S.step(.05, .30, np.abs(n[:, 2])) * (X[:, 2] > 0)) * ~hid
        if k in ('trunk', 'collar', 'L arm', 'R arm'): u = paint.pick(near_, q - [380, 240]); d = paint.pick(b, u); t = S.step(464, 440, q[:, 1]) * S.step(262, 280, q[:, 1]) * S.step(384, 410, q[:, 0]) * S.step(776, 750, q[:, 0]) * S.step(4, 20, u[:, 0]) * S.step(1260, 1244, u[:, 0]); t = t * paint.pick(realb, u)[:, 0]; c_ = c_ * (1 - t[:, None]) + d * t[:, None]
        e = e * np.clip(sure, 0, 1); flesh = S.step(24, 34, c_[:, 0] - c_[:, 2]); blue = S.step(0, 5, c_[:, 2] - c_[:, 0])
        if k in ('L arm', 'R arm', 'apron', 'L leg', 'R leg', 'L boot', 'R boot'): e = e * (1 - flesh)
        if k == 'R leg': old = (pic[on][:, 0] - pic[on][:, 2] > 5) & (n[:, 2] > 0) & (X[:, 0] < -40) & (X[:, 1] < 790); e = np.where(old, np.maximum(e, sure), e)          # the coat's inner edge hangs on this leg: all of it from the new drawing, or half stays the older brown
        if k in ('L leg', 'R leg'): e = e * (1 - S.step(2, 7, c_[:, 0] - c_[:, 2]) * ((X[:, 1] > 772) | (X[:, 0] > -40)))          # above his hem the inner edge of the coat's right front is painted on the leg behind it
        if k == 'apron': e = e * (1 - S.step(3, 8, c_[:, 2] - c_[:, 0]) * (np.abs(X[:, 0]) < 75))
        cloth = c_ * (np.array([1.10, 1.02, 1.0]) * (1 - blue[:, None]) + np.array([.98, .92, .92]) * blue[:, None]); hue = c_ * (np.array([1.12, 1.03, 1.0])); c_ = cloth * (1 - flesh[:, None]) + hue * flesh[:, None]
        M, Q = np.zeros((h, w), np.float32), np.zeros((h, w, 3), np.float32); M[on] = e; Q[on] = c_; M = cv2.GaussianBlur(cv2.erode(M, np.ones((3, 3))), (0, 0), 1.6)[..., None] * on[..., None]; Q = np.where(on[..., None], Q, pic); pic = pic * (1 - M) + Q * M
    Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8)).save(out / 'thomas-skin.webp', quality=90, method=4)


def main(out): head(Path(out)); body(Path(out))
