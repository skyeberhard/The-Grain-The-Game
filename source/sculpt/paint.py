"""Paint the sculpt with Thomas's own drawings, and pack it for the page.

The colors come off five frames of `Thomas turning clip.mp4`: front, half left, half right, and both profiles. Each frame's camera was solved from his face, then every drawing is nudged
so its eyes, nose and mouth land exactly on the sculpted ones. Hair locks, eyes, teeth and the inside of the mouth are painted here.
"""
import numpy as np, cv2, json, sys
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation as Ro
from scipy.interpolate import RBFInterpolator
import sculpt as S

HERE = Path(__file__).parent; ROOT = HERE.parent.parent; D, W, H, C = 1536, 2048, 2560, 1024     # the skin is a disc unrolled from his nose; the strip beside it holds hair locks, eyes, teeth; below sit the hair mass (another disc) and the eased face
EASE = (430, 470, 720)                                  # the square of the skin disc that has an eased twin, with the frown lines taken out
VIEWS = {'248': 1.0, '36': .55, '216': .55, '64': .8, '196': .8}


def camera(s, X):
    R = Ro.from_rotvec(s[:3]).as_matrix(); q = (X - [0, 150, 0]) @ R.T; return q[..., :2] * s[3] * (1 + q[..., 2:] * s[6]) + s[4:6], q[..., 2], R


def disc(P, D=D):
    v = S.unit(P - S.MID); t = np.arccos(np.clip(v[:, 2:], -1, 1)) / np.pi; a = v[:, :2] / (np.linalg.norm(v[:, :2], axis=1, keepdims=True) + 1e-9); return a * t * .985 * D / 2 + D / 2


def raster(uv, F, A, w, h):
    """Fill triangles in picture space with values carried by their corners; nearest wins where z is given last."""
    out = np.zeros((h, w, A.shape[1]), np.float32); Z = np.full((h, w), -1e9, np.float32); T = uv[F]
    for j in range(len(F)):
        p = T[j]; x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int); x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)
        if x1 < x0 or y1 < y0: continue
        d = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
        if abs(d) < 1e-9: continue
        gx = np.arange(x0, x1 + 1)[None] - p[0, 0]; gy = np.arange(y0, y1 + 1)[:, None] - p[0, 1]; u = (gx * (p[2, 1] - p[0, 1]) - gy * (p[2, 0] - p[0, 0])) / d; v = (gy * (p[1, 0] - p[0, 0]) - gx * (p[1, 1] - p[0, 1])) / d
        m = (u > -.02) & (v > -.02) & (u + v < 1.02); a = A[F[j]]; val = a[0] + u[..., None] * (a[1] - a[0]) + v[..., None] * (a[2] - a[0]); zz = val[..., -1]; s = Z[y0:y1 + 1, x0:x1 + 1]; m &= zz > s; s[m] = zz[m]; out[y0:y1 + 1, x0:x1 + 1][m] = val[m]
    return out, Z


def pick(img, px):
    n = len(px); w = 4096; m = np.zeros((-(-n // w) * w, 2), np.float32); m[:n] = px; m = m.reshape(-1, w, 2); return cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_CUBIC).reshape(m.shape[0] * w, -1)[:n]


def frames():
    v = cv2.VideoCapture(str(ROOT / 'reference/Thomas turning clip.mp4')); o = {}
    for k in VIEWS: v.set(1, int(k)); o[k] = v.read()[1][..., ::-1].astype(np.float32)
    return o


def grade(img, face):
    """The clip is much darker than the drawings the page uses now. Bring its skin to the same place."""
    lum = lambda a: a @ np.array([.3, .59, .11]); lo, hi = np.percentile(lum(face), [5, 92]); return np.clip((img - lo * .55) * (168 / (hi - lo * .55)), 0, 255)


def skin_art(P, N, F, Q, parts):
    uv = disc(P); whole = np.linalg.norm(uv[F] - uv[F][:, [1, 2, 0]], axis=2).max(1) < 190; g, Z = raster(uv, F[whole], np.c_[P, N, P[:, 2] * 0], D, D); on = Z > -1e8; X, n = g[on][:, :3], S.unit(g[on][:, 3:6]); cams = np.load(HERE / 'cameras.npz'); seen = np.load(HERE / 'seen.npz'); art = frames(); tot = np.zeros((len(X), 3)); wt = np.zeros(len(X)); QN = S.normals(np.r_[P], F)[:468]
    f = art['248']; p = camera(cams['248'], Q)[0].astype(int); face = f[p[:, 1], p[:, 0]]
    solidV = np.concatenate([q['V'] for q in parts if q['name'] in ('skin', 'ear')]); solidF, n0 = [], 0
    for q in parts:
        if q['name'] in ('skin', 'ear'): solidF.append(q['F'] + n0); n0 += len(q['V'])
    solidF = np.concatenate(solidF)
    for k, pref in VIEWS.items():
        s = cams[k]; img = cv2.GaussianBlur(grade(art[k], face), (0, 0), .6); px, z, R = camera(s, X); q, _, _ = camera(s, Q); vis = (QN @ R.T)[:, 2] > .12; fix = RBFInterpolator(q[vis], (seen[k] - q)[vis], smoothing=2., kernel='linear'); gy, gx = np.mgrid[0:img.shape[0]:12, 0:img.shape[1]:12]; field = cv2.resize(fix(np.stack([gx.ravel(), gy.ravel()], 1).astype(float)).reshape(*gx.shape, 2).astype(np.float32), (gx.shape[1] * 12, gx.shape[0] * 12), interpolation=cv2.INTER_LINEAR)
        d = pick(field, px + 5.5); hull = cv2.convexHull(q[vis].astype(np.float32)); dist = np.zeros(img.shape[:2], np.uint8); cv2.fillConvexPoly(dist, hull.astype(np.int32), 255); fade = cv2.distanceTransform(255 - dist, cv2.DIST_L2, 5); at = np.clip(px, 0, [img.shape[1] - 1, img.shape[0] - 1]).astype(int); px = px + d * np.exp(-(fade[at[:, 1], at[:, 0]] / 45) ** 2)[:, None]
        sv, sz, _ = camera(s, solidV); zb = raster(sv / 2, solidF, sz[:, None], img.shape[1] // 2, img.shape[0] // 2)[1]; ip = np.clip(px / 2, 0, [zb.shape[1] - 1, zb.shape[0] - 1]).astype(int); hid = z < zb[ip[:, 1], ip[:, 0]] - 3.5
        facing = (n @ R.T)[:, 2]; w = np.clip(facing - .12, 0, 1) ** 5 * pref * ~hid; w *= (px[:, 0] > 2) & (px[:, 0] < img.shape[1] - 3) & (px[:, 1] > 2) & (px[:, 1] < img.shape[0] - 3)
        # the coat hides his neck from the side and behind, and only the front drawing shows his throat
        x, y, zz = X.T; low = S.step(0, 9, y - 198 - .85 * np.minimum(zz, 0)); w *= (1 - low) if k != '248' else (1 - S.step(205, 214, y) * np.maximum(S.step(17, 25, np.abs(x)), S.step(228, 238, y))); c = pick(img, px); w = (w + 1e-12) ** 2.2; tot += c * w[:, None]; wt += w
        yield k, w.max()
    out = np.zeros((D, D, 3), np.float32); c = tot / wt[:, None]; none = wt < 1e-3 ** 2.2; x, y, z = X.T
    hair, tan = np.array([37, 34, 38.]), np.array([176, 134, 112.]); nape = S.step(-18, -34, z) * S.step(180, 170, y); c[none] = (tan * .76 * (1 - nape[:, None]) + hair * nape[:, None])[none]
    under = none & (np.abs(x) < 16) & (y > 160) & (y < 184) & (z > 25); c[under] = (52, 32, 28)
    out[on] = c; pos = np.zeros((D, D, 3), np.float32); pos[on] = X
    # the drawn fringe comes off his forehead: real locks hang there now
    hi, lo = out.max(2), out.min(2); dark = (((hi - lo) / np.maximum(hi, 1) < .40) & (hi < 150)) | (hi < 100); brow = pos[..., 1] < 131 - .0 * np.abs(pos[..., 0]); m = (on & dark & brow & (np.abs(pos[..., 0]) < 36) & (pos[..., 2] > 12)).astype(np.uint8); line = np.where(on, S.hairline(pos.reshape(-1, 3)).reshape(D, D), -99); m[(line > -2) & (np.abs(pos[..., 0]) < 40) & (pos[..., 2] > 0)] = 1; m = cv2.dilate(m, np.ones((9, 9))) & (pos[..., 1] < 133) & on; pic = np.clip(out, 0, 255).astype(np.uint8); small = cv2.inpaint(pic, m.astype(np.uint8), 7, cv2.INPAINT_TELEA); m2 = (cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2))[..., None]; pic = (pic * (1 - m2) + cv2.GaussianBlur(small, (0, 0), 5) * m2)
    ph = np.arctan2(pos[..., 0], pos[..., 2] + 8) * 57.3; saw = np.abs((ph / 5.5) % 1 - .5) * 9 + np.abs((ph / 2.3 + .3) % 1 - .5) * 4 - 4; e = S.step(-.5, .5, line + saw)[..., None] * on[..., None]; pic = pic * (1 - e) + hair * e          # a cut edge of points, like the drawing
    for _ in range(14):                                                    # bleed past the seams
        k = cv2.dilate(pic.astype(np.float32), np.ones((3, 3))); g0 = ~on; pic[g0] = k[g0]; on = cv2.dilate(on.astype(np.uint8), np.ones((3, 3))) > 0
    yield 'done', pic


BACK = [72, 84, 97, 110, 125, 140, 155, 170, 183]          # frames where his face is hidden: their cameras are worked out from the outline


def behind(k, img, V):
    """The clip turns steadily from one profile to the other. Take the turn from that, and the place from where hair meets sky."""
    c = np.load(HERE / 'cameras.npz'); a, b = c['64'], c['196']; t = (k - 64) / 132; e0, e1 = (Ro.from_rotvec(q[:3]).as_euler('YXZ') for q in (a, b)); e1 = e1 - [2 * np.pi, 0, 0]; R = Ro.from_euler('YXZ', e0 * (1 - t) + e1 * t); s = np.r_[R.as_rotvec(), a[3:6] * (1 - t) + b[3:6] * t, 0]
    lum = img @ np.array([.3, .59, .11]); sky = cv2.GaussianBlur(lum, (0, 0), 1.2) > 62; rows = np.arange(60, 200, 4); want = np.array([(lambda x: (x[0], x[-1]) if len(x) else (np.nan, np.nan))(np.flatnonzero(~sky[y])) for y in rows], float); best = None
    for dy in range(-30, 31, 2):
        q = camera(s, V)[0] + [0, dy]; i = ((q[:, 1] - rows[0] + 2) // 4).astype(int); ok = (i >= 0) & (i < len(rows)); lo, hi = np.full(len(rows), 1e9), np.full(len(rows), -1e9); np.minimum.at(lo, i[ok], q[ok, 0]); np.maximum.at(hi, i[ok], q[ok, 0]); d = np.r_[want[:, 0] - lo, want[:, 1] - hi]; d = d[np.isfinite(d) & (np.abs(d) < 200)]; dx = np.median(d); err = np.abs(d - dx).mean()
        if best is None or err < best[0]: best = (err, dx, dy)
    s[4] += best[1]; s[5] += best[2]; return s, best


def hair_art(P, F, everything):
    """The drawn hair, laid on the mass of it from all round."""
    N = S.normals(P, F); uv = disc(P, C); whole = np.linalg.norm(uv[F] - uv[F][:, [1, 2, 0]], axis=2).max(1) < 130; g, Z = raster(uv, F[whole], np.c_[P, N, P[:, 2] * 0], C, C); on = Z > -1e8; X, n = g[on][:, :3], S.unit(g[on][:, 3:6]); cams = np.load(HERE / 'cameras.npz'); v = cv2.VideoCapture(str(ROOT / 'reference/Thomas turning clip.mp4')); tot, wt = np.zeros((len(X), 3)), np.zeros(len(X))
    for k in [248, 36, 216, 64, 196] + BACK:
        v.set(1, k); img = v.read()[1][..., ::-1].astype(np.float32)
        if str(k) in cams: s = cams[str(k)]
        else: s, fit = behind(k, img, everything); print('frame', k, 'outline off by', round(float(fit[0]), 1), 'px')
        px, z, R = camera(s, X); f = (n @ R.T)[:, 2]; w = np.clip(f - .15, 0, 1) ** 4 * (px[:, 1] > 3) * (px[:, 0] > 3) * (px[:, 0] < 860); c = pick(img, px); lum = c @ np.array([.3, .59, .11]); sat = (c.max(1) - c.min(1)) / np.maximum(c.max(1), 1)
        w = w * S.step(62, 48, lum) * np.where((c[:, 0] > c[:, 2] + 3) & (lum > 14), 0., 1.) + 1e-14; w = w ** 2.5; tot += c * w[:, None]; wt += w          # neither sky, skin nor coat
    lum = (tot / wt[:, None]) @ np.array([.3, .59, .11]); none = wt < (1e-5) ** 2.5; lo, hi = np.percentile(lum[~none], [10, 97]); t = np.clip((lum - lo) / (hi - lo), 0, 1.15); t = np.where(none, .45, t); t = S.step(.12, .62, t) * .62 + S.step(.62, 1.0, t) * .38; c = np.array([15, 13, 16.]) + t[:, None] * (np.array([70, 66, 73.]) - [15, 13, 16]); out = np.zeros((C, C, 3), np.float32) + [30, 28, 31]; out[on] = c; return out


def eased(pic):
    """The same skin with the drawn frown lifted off: the lines pulling his mouth down and the two between his brows."""
    x0, y0, n = EASE; a = np.clip(pic[y0:y0 + n, x0:x0 + n], 0, 255).astype(np.uint8); Q = np.load(HERE / 'measured.npz')['P'][:468]; uv = disc(Q) - [x0, y0]; at = lambda i: uv[i]; m = np.zeros(a.shape[:2], np.uint8)
    for c, d in ((61, 210), (291, 430)): cv2.line(m, tuple(map(int, at(c) + (at(d) - at(c)) * .10)), tuple(map(int, at(c) + (at(d) - at(c)) * .95)), 255, 30)          # from the corners of the mouth down
    cv2.ellipse(m, tuple(map(int, (at(8) + at(9)) / 2)), (24, 34), 0, 0, 360, 255, -1); g = a.astype(np.float32) @ np.array([.3, .59, .11], np.float32); soft = cv2.GaussianBlur(cv2.dilate(g, np.ones((21, 21))), (0, 0), 6); m &= ((g < soft * .80) * 255).astype(np.uint8); m = cv2.dilate(m, np.ones((5, 5))); return cv2.inpaint(a, m, 6, cv2.INPAINT_TELEA)


def strip():
    """Hair strokes, eye, teeth, mouth: inked by hand rather than taken from a drawing."""
    o = np.zeros((D, W - D, 3), np.float32); o[:] = (37, 34, 38); rng = np.random.default_rng(3); Y = np.linspace(0, 1, 768)[:, None]
    for t in range(8):
        x = (np.arange(64) + .5) / 64; a = np.tile(np.array([37, 34, 38.]), (768, 64, 1)) + rng.normal(0, 2.5); ink = np.array([13, 12, 17.])
        for q in range(rng.integers(2, 4)):                                # a few lit strands, broken up
            cx = rng.uniform(.25, .75); wd = rng.uniform(.05, .11); s0, s1 = sorted(rng.uniform(.05, .9, 2)); on = np.exp(-((x[None] - cx - .06 * np.sin(Y * 4 + q)) / wd) ** 2) * S.step(s0, s0 + .1, Y) * S.step(s1 + .12, s1, Y); a = a + (on > .5)[..., None] * (np.array([84, 80, 88.]) - a) * .8
        for q in range(3): cx = rng.uniform(.15, .85); on = np.abs(x[None] - cx - .05 * np.sin(Y * 3 + q)) < .018; a = np.where(on[..., None], ink, a)
        edge = (np.minimum(x, 1 - x)[None] < .075) | (Y > .97); a = np.where(edge[..., None], ink, a); o[:768, t * 64:t * 64 + 64] = a
    yy, xx = np.mgrid[-1:1:384j, -1:1:384j]; r = np.hypot(xx, yy); e = np.tile(np.array([150, 137, 122.]), (384, 384, 1)); e[r < .335] = (16, 13, 14); e[r < .285] = (92, 98, 92); e[(r < .285) & (yy < -.05)] = (56, 60, 58); e[r < .13] = (12, 10, 12); e[np.hypot(xx + .1, yy + .1) < .045] = (214, 208, 196); e[yy < -.12] *= .55; o[768:1152, :384] = e
    t = np.tile(np.array([196, 182, 154.]), (200, 384, 1)); u = np.linspace(0, 1, 384); t[:, np.abs((u * 9) % 1 - .5) > .455] = (74, 56, 46); t[:26] *= .55; t[-60:] = (110, 58, 52); o[1160:1360, :384] = t; o[1370:1530, :384] = (36, 16, 16); 
    yy, xx = np.mgrid[0:1:96j, 0:1:124j]; cloth = np.tile(np.array([37, 36, 37.]), (96, 124, 1)); cloth[np.abs(xx - .78 - .10 * yy) < .018] = (18, 17, 18); cloth[np.abs(xx - .92 + .12 * yy) < .012] = (18, 17, 18); gap = .50 - .22 * yy; cloth[(yy < .06) | (xx < gap + .05)] = (13, 11, 12); cloth[xx < gap] = (138, 102, 82); o[1436:1532, 388:512] = cloth; return o


def main(out):
    parts, balls = S.build(); Q = np.load(HERE / 'measured.npz')['P'][:468]; sk = parts[0]; NS = S.normals(sk['V'], sk['F']); pic = None
    for k, r in skin_art(sk['V'], NS, sk['F'], Q, parts): pic = r if k == 'done' else pic
    sheet = np.zeros((H, W, 3), np.float32); sheet[:D, :D] = pic; sheet[:D, D:] = strip(); hc = [q for q in parts if q['name'] == 'cap'][0]; sheet[D:D + C, :C] = hair_art(hc['V'], hc['F'], np.concatenate([q['V'] for q in parts if q['name'] in ('skin', 'ear', 'cap')])); sheet[D:D + EASE[2], C:C + EASE[2]] = eased(pic); V, F, M, n = [], [], {k: [] for k in S.SHAPES}, 0
    for p in parts:
        N = S.normals(p['V'], p['F']); name = p['name']; uv = p.get('uv')
        if name == 'skin': t = disc(p['V'])
        elif name == 'ear': t = None
        elif name == 'lid': t = np.tile(disc(sk['V'][p['src']]), (3, 1))
        elif name == 'mouth': t = np.full((len(N), 2), 0.) + [D + 190, 1450]
        elif name[:3] == 'eye': t = np.stack([D + 192 + uv[:, 0] * 192 / .62 * 1., 960 + uv[:, 1] * 192 / .62], 1)
        elif name == 'teeth': t = np.stack([D + 6 + uv[:, 0] * 372, 1164 + (1 - uv[:, 1]) * 190], 1)
        elif name == 'shirt': t = np.stack([D + 392 + 116 * uv[:, 0] , 1440 + 88 * uv[:, 1]], 1)
        elif name == 'cap': t = disc(p['V'], C) + [0, D]
        elif name == 'hair': t = np.stack([D + uv[:, 0] * 512, uv[:, 1] * 766], 1)
        if t is None: t = ear_art(p, sheet, S.unit(N)); 
        kind = 2 if name in ('skin', 'ear', 'lid') else 3 if name in ('hair', 'cap') else 0; V.append(np.c_[p['V'], t / [W, H], N, np.full(len(N), kind)]); F.append(p['F'] + n); n += len(N); [M[k].append(p['D'][k]) for k in M]
    V, F = np.concatenate(V).astype('f4'), np.concatenate(F).astype('u4'); out = Path(out); out.mkdir(exist_ok=True); q = np.zeros((len(V), 8), '<i2'); q[:, :3] = np.round(V[:, :3] * 100); q[:, 3] = V[:, 8]; q[:, 4:6] = np.round(np.clip(V[:, 3:5], 0, 1) * 65535).astype('<u2').view('<i2'); q[:, 6:] = np.c_[np.round(S.unit(V[:, 5:8]) * 127), np.zeros(len(V))].astype('i1').copy().view('<i2'); blob, moves = q.tobytes() + F.astype('<u2').tobytes(), []
    for k in S.SHAPES:                                                      # only the points a move really touches
        d = np.round(np.concatenate(M[k]) * 200); i = np.flatnonzero(np.abs(d).max(1) > 4); moves.append(len(i)); blob += np.c_[i.astype('<u2').view('<i2'), d[i].astype('<i2')].astype('<i2').tobytes()
    (out / 'head.bin').write_bytes(blob)
    at, eyes = 0, []
    for p in parts:
        if p['name'][:3] == 'eye': eyes.append([at, len(p['V']), *map(float, balls[int(p['name'][3])][0])])
        at += len(p['V'])
    json.dump(dict(moves=moves, verts=len(V), idx=int(F.size), shapes=S.SHAPES, eyes=eyes, ease=[EASE[0] / W, EASE[1] / H, EASE[2] / W, EASE[2] / H, C / W, D / H]), open(out / 'head.json', 'w')); im = Image.fromarray(np.clip(sheet, 0, 255).astype(np.uint8)); im.save(out / 'head.webp', quality=88, method=4); im.resize((W // 2, H // 2), Image.LANCZOS).save(out / 'head-half.webp', quality=88, method=4); print(len(V), 'points', F.size // 3, 'triangles')


_ears = {}
def ear_art(p, sheet, N):
    """Each ear gets its own patch, lifted from his left profile, where nothing covers it."""
    sx = 1 if p['V'][:, 0].mean() > 0 else -1; k = '64'; cams = np.load(HERE / 'cameras.npz'); art = _ears.setdefault('f', frames()); q = np.load(HERE / 'measured.npz')['P'][:468]; pf = camera(cams['248'], q)[0].astype(int); img = grade(art[k], art['248'][pf[:, 1], pf[:, 0]]); px = camera(cams[k], p['V'] * [sx, 1, 1])[0]; A = 36; px[8 * A:] = np.tile(px[7 * A:8 * A], (len(px) // A - 8, 1)); lo, hi = px.min(0) - 4, px.max(0) + 4; cut = img[int(lo[1]):int(hi[1]) + 1, int(lo[0]):int(hi[0]) + 1]; h, w = cut.shape[:2]; f = min(122 / w, 370 / h); cut = cv2.resize(cut, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC); x0 = D + 388; y0 = 772 + (0 if sx > 0 else 384); sheet[y0:y0 + cut.shape[0], x0:x0 + cut.shape[1]] = cut; sheet[1400:1430, D + 400:D + 430] = (150, 112, 94); t = (px - np.floor(lo)) * f + [x0, y0]; t[9 * A:] = [D + 415, 1415]; return t


if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else HERE / 'out')
