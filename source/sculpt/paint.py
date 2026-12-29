"""Paint the sculpt with Thomas's own drawings, and pack it for the page.

The colors come off five frames of `Thomas turning clip.mp4`: front, half left, half right, and both profiles. Each frame's camera was solved from his face, then every drawing is nudged
so its eyes, nose and mouth land exactly on the sculpted ones. Hair locks, eyes, teeth and the inside of the mouth are painted here.
"""
import numpy as np, cv2, json, os, sys
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation as Ro
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter1d
import sculpt as S

TONE = os.environ.get('SKIN') != 'bright'          # his face toned to his own hands: Skylar's choice. SKIN=bright gives the paler one before it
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
    solidV = np.concatenate([q['U'] for q in parts if q['name'] in ('skin', 'ear')]); solidF, n0 = [], 0
    for q in parts:
        if q['name'] in ('skin', 'ear'): solidF.append(q['F'] + n0); n0 += len(q['V'])
    solidF = np.concatenate(solidF)
    for k, pref in VIEWS.items():
        s = cams[k]; img = cv2.GaussianBlur(grade(art[k], face), (0, 0), .6); px, z, R = camera(s, X); q, _, _ = camera(s, Q); vis = (QN @ R.T)[:, 2] > .12; fix = RBFInterpolator(q[vis], (seen[k] - q)[vis], smoothing=2., kernel='linear'); gy, gx = np.mgrid[0:img.shape[0]:12, 0:img.shape[1]:12]; field = cv2.resize(fix(np.stack([gx.ravel(), gy.ravel()], 1).astype(float)).reshape(*gx.shape, 2).astype(np.float32), (gx.shape[1] * 12, gx.shape[0] * 12), interpolation=cv2.INTER_LINEAR)
        d = pick(field, px + 5.5); hull = cv2.convexHull(q[vis].astype(np.float32)); dist = np.zeros(img.shape[:2], np.uint8); cv2.fillConvexPoly(dist, hull.astype(np.int32), 255); fade = cv2.distanceTransform(255 - dist, cv2.DIST_L2, 5); at = np.clip(px, 0, [img.shape[1] - 1, img.shape[0] - 1]).astype(int); px = px + d * np.exp(-(fade[at[:, 1], at[:, 0]] / 45) ** 2)[:, None]
        sv, sz, _ = camera(s, solidV); zb = raster(sv / 2, solidF, sz[:, None], img.shape[1] // 2, img.shape[0] // 2)[1]; ip = np.clip(px / 2, 0, [zb.shape[1] - 1, zb.shape[0] - 1]).astype(int); hid = z < zb[ip[:, 1], ip[:, 0]] - 3.5
        facing = (n @ R.T)[:, 2]; w = np.clip(facing - .12, 0, 1) ** 5 * pref * ~hid; w *= (px[:, 0] > 2) & (px[:, 0] < img.shape[1] - 3) & (px[:, 1] > 2) & (px[:, 1] < img.shape[0] - 3)
        # the coat hides his neck from the side and behind, and only the front drawing shows his throat
        x, y, zz = X.T; low = S.step(0, 9, y - 198 - .85 * np.minimum(zz, 0)); w *= (1 - low) if k != '248' else (1 - S.step(205, 214, y) * np.maximum(S.step(17, 25, np.abs(x)), S.step(228, 238, y))); c = pick(img, px); w = (w + 1e-12) ** 2.2
        if k == '248': head_on = c, S.step(.24, .46, facing) * ~hid * S.step(0, 5, y - 129 - 7 * S.step(-16, -24, x)) * S.step(214, 206, y) * (1 - S.step(150, 160, y) * S.step(27, 34, np.abs(x)))          # not out on the cheek's edge, where it would smear seen from the side
        tot += c * w[:, None]; wt += w
        yield k, w.max()
    out = np.zeros((D, D, 3), np.float32); c = tot / wt[:, None]; none = wt < 1e-3 ** 2.2; x, y, z = X.T
    hair, tan = np.array([37, 34, 38.]), np.array([176, 134, 112.]); nape = S.step(-18, -34, z) * S.step(180, 170, y); c[none] = (tan * .76 * (1 - nape[:, None]) + hair * nape[:, None])[none]
    c = np.where((S.step(-24, -32, z) * S.step(196, 188, y) > .5)[:, None], hair * .8, c); fp, fa = front(X); fc = warm(pick(fa, fp.astype(np.float32))); m = S.step(210, 216, y + .25 * np.abs(x)) * S.step(-8, 6, z); c = c * (1 - m[:, None]) + fc * m[:, None]
    side = (S.step(-26, -22, z) * S.step(3, -1, z) * S.step(116, 124, y) * S.step(172, 166, y) * S.step(33, 37, np.abs(x)))[:, None]; c = c * (1 - side) + np.array([16, 15, 20.]) * side          # the sideburn runs up to the ear: no strip of bare skin between them
    under = none & (np.abs(x) < 16) & (y > 160) & (y < 184) & (z > 25); c[under] = (52, 32, 28)
    out[on] = c; pos = np.zeros((D, D, 3), np.float32); pos[on] = X
    pic = flat(brow(np.clip(out, 0, 255), pos, on), pos, on)
    m, c = np.zeros((D, D), np.float32), np.zeros((D, D, 3), np.float32); m[on] = head_on[1]; c[on] = head_on[0]; m = cv2.GaussianBlur(cv2.erode(m, np.ones((5, 5))), (0, 0), 2)[..., None]; pic = pic * (1 - m) + c * m          # head on he is the front drawing itself, untouched: averaged with the other four its brows, nose and folds went soft
    for _ in range(14):                                                    # bleed past the seams
        k = cv2.dilate(pic.astype(np.float32), np.ones((3, 3))); g0 = ~on; pic[g0] = k[g0]; on = cv2.dilate(on.astype(np.uint8), np.ones((3, 3))) > 0
    yield 'done', pic


def flat(pic, pos, on):
    """Flat color with hard edges, and a sideburn that runs unbroken into the beard. The clip's paint has soft falloff in it that the drawings don't: step it, and put the ink lines back on top."""
    x, y, z = np.abs(pos[..., 0]), pos[..., 1], pos[..., 2]; a = np.clip(pic, 0, 255).astype(np.uint8); base = a
    for _ in range(3): base = cv2.bilateralFilter(base, 9, 26, 7)
    base = base.astype(np.float32); lum = base @ np.array([.3, .59, .11], np.float32); l = cv2.GaussianBlur(lum, (0, 0), 1.5) / 30; g = np.floor(l); step_ = (g + S.step(.44, .56, l - g)) * 30; k = (on * S.step(62, 80, lum) * S.step(206, 198, y) * S.step(134, 142, y) * .85)[..., None]; out = pic * (1 - k) + (base * (step_ / np.maximum(lum, 1))[..., None] + (pic - base)) * k
    jaw = np.interp(x, [14, 24, 32, 42], [211, 200, 181, 162]); teeth = 7 * np.abs((x * .42 + y * .13) % 1 - .5) + 4 * np.abs((x * .23 - y * .09 + .3) % 1 - .5) - 2.6; m = on * np.maximum(S.step(-1, 1, y - jaw - teeth) * S.step(13, 22, x), S.step(-.7, .7, x - np.interp(y, [140, 160, 185, 200], [37.5, 37.5, 35, 32]) + 7. * np.abs((y * .21 + x * .10) % 1 - .5) + 4. * np.abs((y * .37 - x * .06 + .4) % 1 - .5) - 2.7) * S.step(134, 144, y) * S.step(206, 196, y)) * S.step(230, 222, y) * S.step(-16, -8, z); thick = cv2.erode(out.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))); m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), .8)[..., None]; thick = thick * .8; out = out * (1 - m) + thick * m
    edge = np.interp(x, [0, 8, 16, 26], [207, 206, 202, 194]) + 2.6 * np.abs((x * .55 + y * .1) % 1 - .5) + 2. * np.abs((x * .31 - y * .07 + .3) % 1 - .5); short = cv2.GaussianBlur((on * S.step(-.6, .6, y - edge) * S.step(228, 220, y) * S.step(-6, 4, z)).astype(np.float32), (0, 0), .8)[..., None]
    return out * (1 - .42 * short * (1 - m))          # the short beard: the drawings carry the sideburn's shadow along the jaw and under the chin


def brow(pic, pos, on):
    """His own drawn hairline stays: the peak and the ragged temple. Only the strands lying across the forehead come off, because real ones hang there now."""
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]; phi = np.degrees(np.arctan2(x, z + 8)); flip = pic[:, ::-1]; yy, xx = np.mgrid[0:D, 0:D]
    m = (S.step(-9, -14, phi) * S.step(134, 126, y + .10 * np.abs(phi)) * S.step(-75, -66, phi) * on)[..., None]; pic = pic * (1 - m) + flip * m          # the sweep covers his right temple in every drawing: use the left one, turned over
    lum = pic.max(2); a = np.abs(phi); saw = np.abs((phi / 3.7) % 1 - .5) * 5 + np.abs((phi / 1.9 + .3) % 1 - .5) * 2.5 - 1.2; line = np.interp(a, [0, 5, 6.5, 12, 18, 24, 30, 36], [117.5, 113, 111, 108.5, 105.5, 102, 99, 97]) + saw * S.step(3, 7, a); zone = on & (a < 37) & (z > 12) & (y < 134); soft = cv2.GaussianBlur(lum.astype(np.float32), (0, 0), 1)
    strand = zone & ((soft < 176) & (y < 131) | (y < line + 3)); strand = cv2.dilate(strand.astype(np.uint8), np.ones((7, 7))) & zone; skin = cv2.inpaint(np.clip(pic, 0, 255).astype(np.uint8), strand, 5, cv2.INPAINT_TELEA).astype(np.float32); s = cv2.GaussianBlur(strand.astype(np.float32), (0, 0), 2)[..., None]; skin = skin * (1 - s) + cv2.GaussianBlur(skin, (0, 0), 5) * s; hair = np.where((lum < 75)[..., None], pic, np.array([22, 21, 26.]))
    e = (S.step(.35, -.35, y - line) * S.step(37, 35, a))[..., None]; clear = (zone * S.step(37, 34, a) * S.step(134, 128, y))[..., None]; pic = pic * (1 - clear) + skin * clear; pic = np.where((zone & (y < line + .4))[..., None], pic * (1 - e) + hair * e, pic)
    shade = on & (phi < -18 - 1.1 * (y - 97)) & (phi > -66) & (y < 124); pic[shade] *= (.66, .62, .62)          # under the sweep
    # behind the beard: bare neck, the same skin as his throat, in one shape from the ear down into the collar. Shaded along the beard, one tendon, and the ragged ends of his hair over it
    back = -11 + .42 * np.clip(y - 172, 0, 40) + 4 * (np.abs((y * .19) % 1 - .5) - .25); neck = on & (z < back) & (y > 158) & ~((np.abs(x) < 20) & (z > -20)); ends = 164 + 11 * np.abs((z * .105 + y * .02) % 1 - .5) + 7 * np.abs((z * .23 - y * .03 + .3) % 1 - .5) - .35 * (z + 30)
    shade = S.step(-.5, .5, z - back + 4 + 3.5 * np.abs((y * .27 + z * .10) % 1 - .5) + 3 * np.abs((y * .11 + .2) % 1 - .5) + 8 * S.step(178, 166, y)); cord = np.abs(z + 33 - .62 * (y - 165)) < np.interp(y, [168, 180, 200, 214], [0, .55, .75, .2]); skin = np.array([128, 103, 90.]) * (1 - .34 * shade)[..., None]; skin = np.where(cord[..., None], skin * .42, skin); pic[neck] = np.where(((z < -52) | (z < -22) & (y < ends))[..., None], np.array([15, 14, 19.]), skin)[neck]
    bare = on & (x < 0) & (y < 121 + 3 * (np.abs((phi / 3.7) % 1 - .5) - .25) + .25 * (phi + 60)) & (phi < -40 - 4 * np.abs((y * .22) % 1 - .5)); pic[bare] = np.minimum(pic[bare], (25, 23, 28))          # from his right a patch of temple showed behind the front lock, with hair all round it
    scrap = on & (np.abs(x) > 30) & (z < -5) & (z > -34) & (y > 118) & (y < 168 + 9 * (np.abs((z * .23) % 1 - .5) - .25)) & ~neck; pic[scrap] = (16, 15, 20)          # the drawn ear, left on the skin beside the modeled one: hair there
    tip = cv2.GaussianBlur(cv2.ellipse(np.zeros((D, D), np.float32), (604, 650), (44, 30), 0, 0, 360, 1, -1), (0, 0), 5)[..., None]; pic = pic * (1 - tip) + pic[:, ::-1] * tip          # the tip of a drawn lock left on his right temple
    smudge = cv2.GaussianBlur(cv2.ellipse(np.zeros((D, D), np.float32), (660, 692), (60, 27), 0, 0, 360, 1, -1), (0, 0), 4)[..., None]; pic = pic * (1 - smudge) + pic[:, ::-1] * smudge          # scraps of drawn locks left over his right brow
    under = cv2.GaussianBlur((on & (x < -3.5) & (x > -22) & (y > 138.5) & (y < 150) & (z > 30)).astype(np.float32), (0, 0), 3)[..., None]; pic = pic * (1 - under) + np.minimum(pic, pic[:, ::-1]) * under          # under the shelf of his right brow the paint was smeared: the left side's solid black
    his = cv2.GaussianBlur((on & (x < -5) & (x > -38) & (y > 128) & (y < 147) & (z > 14)).astype(np.float32), (0, 0), 3)[..., None]; pic = pic * (1 - his) + np.minimum(pic, pic[:, ::-1]) * his          # his right brow faded out half way: as solid as the left, out past the corner of the eye
    b = np.abs(x); low = 143.8 - 4.6 * np.exp(-((b - 18.5) / 9.5) ** 2) + np.interp(b, [6, 12, 20, 26], [4.2, 2.9, 2.2, 1.3] if S.DRAWN else [6.4, 4.6, 3.2, 1.6]); lit = cv2.GaussianBlur((on & (y > low) & (y < 144.9 + .65 * np.clip(16 - b, 0, 9)) & (b > 5.5) & (b < 25) & (z > 24)).astype(np.float32), (0, 0), 1.2)[..., None]
    pic = pic * (1 - lit) + np.maximum(pic, np.array([88, 65, 54.]) * np.interp(b, [6, 10, 17], [.55, .7, 1.] if S.DRAWN else [.35, .5, 1.])[..., None] * (1 - .45 * np.exp(-((y - 143.4 - .12 * np.clip(16 - b, 0, 9)) / .45) ** 2))[..., None]) * lit          # the drawn brow is a black band with shaded skin and a lid crease under it, not black all the way down to the eye
    ink = (on & (np.abs(x) < 6.5) & (y > 152) & (y < 167.5) & (z > 46) & (cv2.GaussianBlur(pic.max(2).astype(np.float32), (0, 0), 1) < 168)).astype(np.uint8); pic = cv2.inpaint(np.clip(pic, 0, 255).astype(np.uint8), cv2.dilate(ink, np.ones((7, 7))), 5, cv2.INPAINT_TELEA).astype(np.float32)          # the profile drawings' outline, caught down the ridge of his nose
    crown = on & (S.hairline(pos.reshape(-1, 3)).reshape(D, D) > 6) & (a < 60) & (y < 104); pic[crown] = np.minimum(pic[crown], (37, 34, 38))
    m = np.zeros((D, D), np.uint8); cv2.circle(m, (757, 859), 10, 1, -1); pic = cv2.inpaint(np.clip(pic, 0, 255).astype(np.uint8), m, 5, cv2.INPAINT_TELEA).astype(np.float32)          # a lit speck inside the nostril
    return pic


_art = {}
def front(P):
    """His full-body drawing, seen straight on: throat and shirt collar. One unit is 1.57 of its pixels; his body stands 4.5 to the right of his head's middle."""
    if not _art: a = np.array(Image.open(ROOT / 'reference/Thomas full body.jpg').convert('RGB')).astype(np.float32); _art['a'] = np.clip(a + .7 * (a - cv2.GaussianBlur(a, (0, 0), 1.2)), 0, 255)
    x, y = P[:, 0] + 4.5 * S.step(212, 245, P[:, 1]), P[:, 1]; return np.stack([576 + x * 1.57, 217 + (y - 148) * 1.57], 1), _art['a']


def warm(c):
    """The full-body drawing is duller than the head drawings: bring its skin and cloth to theirs."""
    c = np.asarray(c, np.float32); s = S.step(12, 34, c[..., :1] - c[..., 2:]); return np.clip(c * (np.array([.92, .90, .92]) * (1 - s) + np.array([1.12, 1.03, 1.0]) * s), 0, 255)


BACK = [73, 88, 98, 113, 123, 138, 153, 168, 183]          # frames where his face is hidden: outline.py lined these up with where hair meets sky


def hair_art(P, F):
    """The drawn hair, laid on the mass of it from all round."""
    N = S.normals(P, F); uv = disc(P, C); whole = np.linalg.norm(uv[F] - uv[F][:, [1, 2, 0]], axis=2).max(1) < 130; g, Z = raster(uv, F[whole], np.c_[P, N, P[:, 2] * 0], C, C); on = Z > -1e8; X, n = g[on][:, :3], S.unit(g[on][:, 3:6]); cams = np.load(HERE / 'cameras.npz'); turn = np.load(HERE / 'spikes.npz'); v = cv2.VideoCapture(str(ROOT / 'reference/Thomas turning clip.mp4')); tot, wt = np.zeros((len(X), 3)), np.zeros(len(X))
    for k in [248, 36, 216, 64, 196] + BACK:
        v.set(1, k); img = v.read()[1][..., ::-1].astype(np.float32)
        if str(k) in cams: s = cams[str(k)]
        else: s = turn['cam'][list(turn['at']).index(k)]
        px, z, R = camera(s, X); f = (n @ R.T)[:, 2]; w = np.clip(f - .15, 0, 1) ** 4 * (px[:, 1] > 3) * (px[:, 0] > 3) * (px[:, 0] < 860); c = pick(img, px); lum = c @ np.array([.3, .59, .11]); sat = (c.max(1) - c.min(1)) / np.maximum(c.max(1), 1)
        w = w * S.step(62, 48, lum) * np.where((c[:, 0] > c[:, 2] + 3) & (lum > 14), 0., 1.) + 1e-14; w = w ** (1.2 + 5 * S.step(-8, -30, X[:, 2])); tot += c * w[:, None]; wt += w          # neither sky, skin nor coat
    lum = (tot / wt[:, None]) @ np.array([.3, .59, .11]); none = wt < (1e-5) ** (1.2 + 5 * S.step(-8, -30, X[:, 2])); lo, hi = np.percentile(lum[~none], [10, 97]); t = np.clip((lum - lo) / (hi - lo), 0, 1.15); t = np.where(none, .45, t); t = t * (1 - S.step(140, 154, X[:, 1]) * S.step(-20, -34, X[:, 2]));          # his coat collar hides the nape in every frame: plain dark hair there, not coat
    # behind, where the drawings averaged to one smooth cap: strands combed out from the crown, black grooves with a dull light between, as drawn
    top = S.unit(np.array([2., 66., -30.]) - S.MID); d = S.unit(X - S.MID); away = np.degrees(np.arccos(np.clip(d @ top, -1, 1))); e1 = S.unit(np.cross(top, [0, 0, 1.])); e2 = np.cross(top, e1); phi = np.degrees(np.arctan2(d @ e2, d @ e1)); rng = np.random.default_rng(4); comb = np.zeros(len(X))
    for n, (at, wide) in enumerate(((12, 26), (38, 30), (66, 30), (94, 34), (122, 34))):
        row = gaussian_filter1d(rng.normal(0, 1, 1440), (8, 3.6, 2.5, 2.6, 3.6)[n], mode='wrap'); row /= row.std(); ends = gaussian_filter1d(rng.normal(0, 1, 1440), 5, mode='wrap'); ends *= 7 / ends.std(); i = (phi + 3. * np.sin(away * .07 + n) + 1. * np.sin(away * .19 + phi * .1)) * 4; q = lambda r: np.interp(i % 1440, np.arange(1440), r); far = away + q(ends); comb += q(row) * S.step(at - wide * .75, at - wide * .45, far) * S.step(at + wide * .75, at + wide * .45, far)
    k = S.step(14, -8, X[:, 2]); t = t * (1 - .75 * k * S.step(-.35, -.75, comb)); t = np.maximum(t, k * .92 * S.step(1.0, 1.35, comb) * S.step(158, 128, X[:, 1]))
    t = S.step(.12, .62, t) * .62 + S.step(.62, 1.0, t) * .38; c = np.array([11, 10, 14.]) + t[:, None] * (np.array([37, 37, 45.]) - [11, 10, 14]); out = np.zeros((C, C, 3), np.float32) + [12, 11, 15]; out[on] = c; return out


def eased(pic):
    """The same skin with the drawn frown lifted off: the lines pulling his mouth down and the two between his brows."""
    x0, y0, n = EASE; a = np.clip(pic[y0:y0 + n, x0:x0 + n], 0, 255).astype(np.uint8); Q = S.fuller(np.load(HERE / 'measured.npz')['P'][:468]); uv = disc(Q) - [x0, y0]; at = lambda i: uv[i]; m = np.zeros(a.shape[:2], np.uint8)
    for c, d in ((291, 430),): cv2.line(m, tuple(map(int, at(c) + (at(d) - at(c)) * .10)), tuple(map(int, at(c) + (at(d) - at(c)) * .95)), 255, 30)          # from the corners of the mouth down
    cv2.ellipse(m, tuple(map(int, (at(8) + at(9)) / 2)), (24, 34), 0, 0, 360, 255, -1); g = a.astype(np.float32) @ np.array([.3, .59, .11], np.float32); soft = cv2.GaussianBlur(cv2.dilate(g, np.ones((21, 21))), (0, 0), 6); m &= ((g < soft * .80) * 255).astype(np.uint8); m = cv2.dilate(m, np.ones((5, 5))); a = cv2.inpaint(a, m, 6, cv2.INPAINT_TELEA).astype(np.float32)
    for b, e in (([46, 53, 52, 65, 55], [33, 246, 161, 160, 159, 158, 157, 173, 133]), ([276, 283, 282, 295, 285], [263, 466, 388, 387, 386, 385, 384, 398, 362])):          # with the brow up the light reaches the lid: skin there, not the drawn shadow
        k = np.linspace(0, 1, 24); q = lambda ids: np.stack([np.interp(k, np.linspace(0, 1, len(ids)), uv[ids][:, j]) for j in (0, 1)], 1); hi, lo = q(b), q(e)
        for t0, t1, c in ((.30, .56, (104, 77, 64)), (.54, .60, (44, 32, 29)), (.60, .82, (84, 62, 53)), (.76, .92, (58, 43, 38))): area = np.zeros(m.shape, np.uint8); cv2.fillPoly(area, [np.r_[hi + (lo - hi) * t0, (hi + (lo - hi) * t1)[::-1]].astype(np.int32)], 1); f = cv2.GaussianBlur(area.astype(np.float32), (0, 0), 1.6)[..., None]; a = a * (1 - f) + np.array(c, np.float32) * f
    return a


def strip():
    """Hair strokes, eye, teeth, mouth: inked by hand rather than taken from a drawing."""
    o = np.zeros((D, W - D, 3), np.float32); o[:] = (37, 34, 38); rng = np.random.default_rng(3); Y = np.linspace(0, 1, 768)[:, None]
    for t in range(8):
        x = (np.arange(64) + .5) / 64; a = np.tile(np.array([20, 20, 26.]), (768, 64, 1)) + rng.normal(0, 2.5); ink = np.array([10, 9, 14.])
        for q in range(1):                                # a few lit strands, broken up
            cx = rng.uniform(.3, .7); wd = rng.uniform(.10, .18); s0, s1 = sorted(rng.uniform(.05, .9, 2)); on = np.exp(-((x[None] - cx - .06 * np.sin(Y * 4 + q)) / wd) ** 2) * S.step(s0, s0 + .1, Y) * S.step(s1 + .12, s1, Y); a = a + (on > .5)[..., None] * (np.array([31, 31, 39.]) - a) * .8
        for q in range(5): cx = rng.uniform(.14, .86); s0 = rng.uniform(-.1, .55); s1 = s0 + rng.uniform(.25, .6); on = np.abs(x[None] - cx - .05 * np.sin(Y * 3 + q)) < .030 * np.sqrt(np.clip((Y - s0) * (s1 - Y), 0, 1)) / (s1 - s0) * 2; a = np.where(on[..., None], ink, a)
        edge = (np.minimum(x, 1 - x)[None] < (.07 + .11 * S.step(.6, 1., Y)) * S.step(.10, .35, Y)) | (Y > .97); a = np.where(edge[..., None], ink, a); o[:768, t * 64:t * 64 + 64] = a if t < 7 else (19, 19, 25)
    yy, xx = np.mgrid[-1:1:384j, -1:1:384j]; r = np.hypot(xx, yy); e = np.tile(np.array([148, 136, 127.]), (384, 384, 1)); e[r < .315] = (16, 13, 14); e[r < .268] = (84, 88, 80); e[(r < .268) & (yy < .02)] = (44, 47, 45); e[r < .12] = (12, 10, 12); e[np.hypot(xx + .1, yy + .03) < .036] = (190, 186, 174); e[yy < -.095] *= .2; o[768:1152, :384] = e
    t = np.tile(np.array([188, 172, 146.]), (200, 384, 1)); u = np.linspace(0, 1, 384); t[:, np.abs((u * 9) % 1 - .5) > .47] = (96, 74, 60); t[-74:-60] = (16, 11, 12);          # one flat band with an ink edge
    t[-60:] = (96, 46, 42); o[1160:1360, :384] = t; o[1370:1530, :384] = (36, 16, 16); 
    o[1371:1379] = (36, 16, 16); return o


def main(out):
    parts, balls = S.build(); Q = S.fuller(np.load(HERE / 'measured.npz')['P'][:468]); sk = parts[0]; NS = S.normals(sk['U'], sk['F']); pic = None
    for k, r in skin_art(sk['U'], NS, sk['F'], Q, parts): pic = r if k == 'done' else pic
    sheet = np.zeros((H, W, 3), np.float32); sheet[:D, :D] = pic; sheet[:D, D:] = strip(); hc = [q for q in parts if q['name'] == 'cap'][0]; sheet[D:D + C, :C] = hair_art(hc['U'], hc['F']); sheet[D:D + EASE[2], C:C + EASE[2]] = eased(pic); V, F, M, n = [], [], {k: [] for k in S.SHAPES}, 0
    for p in parts:
        N = S.normals(p['V'], p['F']); name = p['name']; uv = p.get('uv')
        if name == 'skin': t = disc(p['U'])
        elif name == 'ear': t = None
        elif name == 'lid': t = np.tile(disc(sk['U'][p['src']]), (3, 1))
        elif name == 'mouth': t = np.full((len(N), 2), 0.) + [D + 190, 1450]
        elif name[:3] == 'eye': t = np.stack([D + 192 + uv[:, 0] * 192 / .62 * 1., 960 + uv[:, 1] * 192 / .62], 1)
        elif name == 'teeth': t = np.stack([D + 6 + uv[:, 0] * 372, 1166 + uv[:, 1] * 188], 1)
        elif name in ('shirt', 'collar'): t = throat_art(p, sheet)
        elif name == 'cap': t = disc(p['U'], C) + [0, D]
        elif name == 'hair': t = np.where(uv[:, :1] < -.5, disc(p['U'], C) + [0, D], np.stack([D + uv[:, 0] * 512, uv[:, 1] * 766], 1))
        if t is None: t = ear_art(p, sheet, S.unit(N))
        grown = p.get('root')
        if grown is not None: on_ = grown >= 0; t[on_] = disc(sk['U'][grown[on_]]); N[on_] = S.normals(sk['V'], sk['F'])[grown[on_]]          # a beard hair wears the paint and the light of the skin it grows from

        # hold: how much a point goes with the chest instead of the head
        kind = 2 if name in ('skin', 'ear', 'lid', 'shirt') else 3 if name in ('hair', 'cap') else 4 if name in ('shirt', 'collar') else 0; hold = S.twist(p['V'], name) if name in ('shirt', 'skin') else np.ones(len(N)) if kind == 4 else np.zeros(len(N)); V.append(np.c_[p['V'], t / [W, H], N, kind * 100 + np.round(hold * 90)]); V[-1][on_ if grown is not None else [], 8] = 200; F.append(p['F'] + n); n += len(N); [M[k].append(p['D'][k]) for k in M]
    V, F = np.concatenate(V).astype('f4'), np.concatenate(F).astype('u4'); out = Path(out); out.mkdir(exist_ok=True); q = np.zeros((len(V), 8), '<i2'); q[:, :3] = np.round(V[:, :3] * 100); q[:, 3] = V[:, 8]; q[:, 4:6] = np.round(np.clip(V[:, 3:5], 0, 1) * 65535).astype('<u2').view('<i2'); q[:, 6:] = np.c_[np.round(S.unit(V[:, 5:8]) * 127), np.zeros(len(V))].astype('i1').copy().view('<i2'); blob, moves = q.tobytes() + F.astype('<u2').tobytes(), []
    for k in S.SHAPES:                                                      # only the points a move really touches
        d = np.round(np.concatenate(M[k]) * 200); i = np.flatnonzero(np.abs(d).max(1) > 4); moves.append(len(i)); blob += np.c_[i.astype('<u2').view('<i2'), d[i].astype('<i2')].astype('<i2').tobytes()
    (out / 'head.bin').write_bytes(blob)
    at, eyes = 0, []
    for p in parts:
        if p['name'][:3] == 'eye': eyes.append([at, len(p['V']), p['turn'] * 192 / .62 / W, p['turn'] * 192 / .62 / H, (D + 6) / W, (D + 378) / W, 774 / H, 1146 / H])          # how far the paint slides for a glance, and the box it stays in
        at += len(p['V'])
    json.dump(dict(moves=moves, verts=len(V), idx=int(F.size), solid=int(F.size - parts[-1]['F'].size), shapes=S.SHAPES, eyes=eyes, ease=[EASE[0] / W, EASE[1] / H, EASE[2] / W, EASE[2] / H, C / W, D / H]), open(out / 'head.json', 'w')); b = np.s_[720:750, 655:718]; sheet[b] = cv2.morphologyEx(sheet[b].astype(np.float32), cv2.MORPH_OPEN, np.ones((7, 7)));          # a light hairline in the black of one brow
    if TONE: hue = (sheet.max(2) - sheet.min(2)) / np.maximum(sheet.max(2), 1); k = (S.step(.12, .20, hue) * S.step(45, 95, sheet.max(2)))[..., None]; k[:, D:][:1160] *= (np.indices((1160, W - D))[1] > 386)[..., None]; k[D:D + C, :C] = 0; bx, by, bw, bh = BIB; k[by:by + bh, bx:bx + bw] = 0; k[NECK[1] - 4:, C:] = 0; sheet = sheet * (1 - k) + sheet * np.array([.80, .755, .72]) * k          # skin only: not hair, eyes, teeth or the throat, which already matches
    im = Image.fromarray(np.clip(sheet, 0, 255).astype(np.uint8)); im.save(out / 'head.webp', quality=88, method=4); im.resize((W // 2, H // 2), Image.LANCZOS).save(out / 'head-half.webp', quality=88, method=4); print(len(V), 'points', F.size // 3, 'triangles')


def untied(X, c):
    """The drawing has a necktie. The book gives him a shirt and a collar and no tie, so between his skin and the collar's edge there is only shirt."""
    x, y = np.abs(X[:, 0] + 4.5 * S.step(212, 245, X[:, 1])), X[:, 1]; v = np.interp(y, [196, 238, 246, 263], [40, 20, 16.5, 0]); tie = (y > 236) & (x > v) & (x < np.interp(y, [236, 240, 261], [20, 19.5, 33])); c = c.copy(); c[tie] = (34, 33, 38); c[tie & (x < v + 1.3)] = (12, 11, 14); return c


NECK = (C + 12, D + EASE[2] + 16, 516)                     # and the wider one for the throat itself, with the sides of his neck: left, top, width
BIB = (C + 730, D + 10, 280, 250)                         # where the throat lives on the sheet: left, top, width, height


def throat_art(p, sheet):
    """Neck base and shirt collar, straight from the full-body drawing. What faces away from us takes the cloth at the drawing's edge."""
    x0, y0, w, h = BIB; X = np.stack(np.meshgrid(np.linspace(-56, 48, w), np.linspace(196, 266, h)), -1).reshape(-1, 2)
    if not sheet[y0 + 5, x0 + 5].any():
        px, a = front(np.c_[X, X[:, 0] * 0]); sheet[y0:y0 + h, x0:x0 + w] = untied(X, warm(pick(a, px.astype(np.float32)))).reshape(h, w, 3)
        gx, gy = X[:, 0], X[:, 1]; hang = 222 - .016 * (gx + 3) ** 2 + 5 * np.abs((gx * .31) % 1 - .5) + 3 * np.abs((gx * .53 + .3) % 1 - .5); under = S.step(.6, -.6, gy - hang).reshape(h, w, 1); b = sheet[y0:y0 + h, x0:x0 + w]; b[:] = b * (1 - under) + np.array([7, 5, 6.]) * under          # the shadow under his chin is one round shape with a short ragged edge, as drawn. The skin runs down past both ends of it into his collar
        # the throat has a wider patch of its own: the drawn front in the middle, and past the edge of the drawn skin the sides of his neck, unrolled. No drawing shows them, so they carry on the neck above: the same skin, and the muscle that runs from behind his ear down to the collar bone
        a0, b0, wide = NECK; gx, gy = np.meshgrid(np.linspace(-100, 92, wide), np.linspace(196, 266, h)); at = (gx + 56) / 104 * (w - 1); s = cv2.remap(b, at.astype(np.float32), ((gy - 196) / 70 * (h - 1)).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out = np.maximum(np.interp(gy, [203, 211, 243], [-34, -32, -22.5]) - gx, gx - np.interp(gy, [203, 211, 243], [34, 30, 13])); z = 14 - (np.where(gx > 0, gx - 38, -46 - gx)) / .9; wave = 1.4 * np.sin(gy * .23) + .8 * np.sin(gy * .51 + 1)
        cord = z + 33 - .62 * (gy - 165) + wave * .4; thick = np.interp(gy, [196, 206, 226, 238], [.55, .9, .7, 0]); skin_ = np.array([108, 79, 63.]) * (1 - .22 * S.step(-1, -.2, cord) * S.step(9, 3, cord + wave))[..., None]; skin_ = np.where((np.abs(cord) < thick)[..., None], skin_ * .38, skin_)
        hem = 236 - 11 * S.step(29, 37, np.abs(gx + 4)) + 1.5 * np.sin(gx * .4); cloth = S.step(hem - .8, hem + .8, gy)[..., None]; skin_ = skin_ * (1 - cloth) + np.array([24, 23, 28.]) * cloth; k = S.step(-6, -.5, out)[..., None]; sheet[b0:b0 + h, a0:a0 + wide] = s * (1 - k) + skin_ * k
    V = p['V']; t = np.stack([x0 + (V[:, 0] + 56) / 104 * (w - 1), y0 + (V[:, 1] - 196) / 70 * (h - 1)], 1); back = S.step(14, 2, V[:, 2]); side = np.where(V[:, 0] > 0, 38., -46.); x = np.clip(V[:, 0] * (1 - back) + side * back, -46, 38); t[:, 0] = x0 + (x + 56) / 104 * (w - 1); sheet[y0 + h - 12:y0 + h, x0:x0 + 12] = (30, 29, 34); t[(V[:, 2] < -4) & ((V[:, 1] > 234) | (p['name'] == 'collar'))] = (x0 + 6, y0 + h - 6); 
    if p['name'] == 'shirt': a0, b0, wide = NECK; x = V[:, 0].copy(); side = x > -4; round_ = S.step(16, 8, V[:, 2]); far = np.clip((14 - V[:, 2]) * .9, 0, 53); x = np.where(side, np.minimum(x, 38) * (1 - round_) + (38 + far) * round_, np.maximum(x, -46) * (1 - round_) - (46 + far) * round_); t = np.stack([a0 + (x + 100) / 192 * (wide - 1), t[:, 1] - y0 + b0], 1); t[:, 1] = b0 + (V[:, 1] - 196) / 70 * (h - 1)
    return t          # round the back it is plain dark shirt


_ears = {}
def ear_art(p, sheet, N):
    """Each ear gets its own patch, lifted from his left profile, where nothing covers it."""
    sx = 1 if p['V'][:, 0].mean() > 0 else -1; k = '64'; cams = np.load(HERE / 'cameras.npz'); art = _ears.setdefault('f', frames()); q = np.load(HERE / 'measured.npz')['P'][:468]; pf = camera(cams['248'], q)[0].astype(int); img = grade(art[k], art['248'][pf[:, 1], pf[:, 0]]); px = camera(cams[k], p['U'] * [sx, 1, 1])[0]; A = 36; px[8 * A:] = np.tile(px[7 * A:8 * A], (len(px) // A - 8, 1)); lo, hi = px.min(0) - 4, px.max(0) + 4; cut = img[int(lo[1]):int(hi[1]) + 1, int(lo[0]):int(hi[0]) + 1]; h, w = cut.shape[:2]; f = min(122 / w, 370 / h); cut = cv2.resize(cut, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC); x0 = D + 388; y0 = 772 + (0 if sx > 0 else 384); sheet[y0:y0 + cut.shape[0], x0:x0 + cut.shape[1]] = cut * (.80, .75, .73); sheet[1400:1430, D + 400:D + 430] = (120, 86, 70); t = (px - np.floor(lo)) * f + [x0, y0]; t[9 * A:] = [D + 415, 1415]; return t


if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else HERE / 'out')
