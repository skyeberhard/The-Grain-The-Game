"""people.py who angles out | Thomas and Corra: Grok's drawing on top, modelled coat, skirt, arms and boots wherever his frame cut them off."""
import sys, os; sys.path[:0] = ['/home/user/forge/walk', '/home/user/forge/src']; os.chdir('/home/user/forge'); from body import *; import or_line as L
from scipy.interpolate import PchipInterpolator as PI
K5 = PI(*(lambda a: (a[:, 0], a[:, 1:]))(np.array([(132, 505, 188, 1.42, 180), (138, 505, 182, 1.42, 165), (144, 505, 165, 1.42, 148), (150, 500, 140, 1.42, 130), (156, 500, 125, 1.42, 112), (162, 505, 118, 1.42, 97), (168, 520, 115, 1.40, 84), (192, 540, 112, 1.24, 51), (197, 530, 112, 1.21, 42), (203, 482, 116, 1.15, 30), (210, 470, 138, 1.09, 18), (218, 435, 158, 1.04, 8), (227, 425, 188, 1.04, 1)], float)))
def cut5(f):
    a = cv2.imread(f'up5/{f:04d}.png').astype(np.float32); base = np.median(a[250:500, :60].reshape(-1, 3), 0) 
    d = np.abs(a - base).max(2); light = (a @ np.float32([.11, .59, .3]) > 112) & (a[..., 2] - a[..., 0] < 30) & ((166 < f < 170) | (f == 192)); w = ((d < 26) | light).astype(np.float32); k = lambda x: cv2.GaussianBlur(x, (0, 0), 14); bg = np.dstack([k(a[..., i] * w) for i in range(3)]) / (k(w)[..., None] + 1e-3); bg = np.where(k(w)[..., None] > .01, bg, base); d = np.abs(a - bg).max(2); flat = (cv2.GaussianBlur(d, (0, 0), .7) < 15).astype(np.uint8) | light.astype(np.uint8)
    n, Lb, st, _ = cv2.connectedComponentsWithStats(flat, connectivity=4); H, W = d.shape; ok = np.zeros(n, np.uint8)
    for i in range(1, n): x, y, ww, h, A = st[i]; ok[i] = A > 40 and (A > 900 or y < 640)
    m = ok[Lb]; far = cv2.dilate(m, cv2.getStructuringElement(2, (9, 9))); l = a @ np.float32([.11, .59, .3]); lb = bg @ np.float32([.11, .59, .3]); al = np.ones_like(l); e = far > 0; al[e] = np.clip((lb[e] - 9 - l[e]) / (lb[e] - 9 - 45), 0, 1); al[m > 0] *= np.clip((d[m > 0] - 8) / 12, 0, 1) * (~light[m > 0])
    g = np.clip(a - bg * (1 - al[..., None]), 0, 255) / 255; return np.dstack([np.minimum(g, al[..., None]), al])
def corra_src(a):
    F = np.r_[132:169, 192, 198:228]; f = int(F[np.argmin(np.abs(K5(F)[:, 3] - a))]); x, y, s, _ = K5(f); c = cut5(f); return c[..., :3], c[..., 3], x, y, s
def place(rgbprem, al, x, y, s, S_, W_, H_, TOP, fx, fy, top=0):
    """Drawing onto the canvas, plus a mask that is 1 well inside his frame and 0 beyond it."""
    h, w = al.shape; m = np.ones((h, w), np.float32); r = np.clip(np.arange(w) / fx, 0, 1); ed = lambda c: np.clip(cv2.GaussianBlur((c > .5).astype(np.float32).reshape(-1, 1), (1, 0 or 61), 25)[:, 0] * 3, 0, 1)
    eL, eR = ed(al[:, 2:6].mean(1)), ed(al[:, -6:-2].mean(1)); m *= np.minimum(1 - eL[:, None] * (1 - r[None]), 1 - eR[:, None] * (1 - r[::-1][None])); m *= np.clip((h - 1 - np.arange(h)) / fy, 0, 1)[:, None]
    if top: m *= np.clip(np.arange(h) / top, 0, 1)[:, None]
    m = m * m * (3 - 2 * m); g = .98 / s / S_; M = np.float32([[g, 0, W_ / 2 - x * g], [0, g, (190 / S_ - TOP / S_) - y * g]]); q = cv2.GaussianBlur(np.dstack([rgbprem, al]) * m[..., None], (0, 0), max(.01, .42 / g * .6)); fl = dict(flags=cv2.INTER_LINEAR, borderValue=0); return cv2.warpAffine(q, M, (W_, H_), **fl), cv2.warpAffine(m, M, (W_, H_), **fl)
def thomas():
    b = Body(); b.lat([(300, 130, 120), (360, 190, 135), (430, 310, 165), (560, 350, 245), (800, 352, 268), (1120, 330, 238), (1500, 350, 246), (1930, 392, 270)], 'coat', 0, 30, cz=-46)
    b.cap((284, 505, -10), (352, 830, -5), 96, 84, 'coat', 0, 26).cap((352, 830, -5), (318, 1120, 120), 84, 64, 'coat', 3, 10).cap((-284, 505, -10), (-342, 780, 20), 96, 84, 'coat', 0, 26).cap((-342, 780, 20), (-60, 765, 200), 80, 52, 'coat', 5, 10).ell((10, 726, 216), (46, 38, 44), 'skin', 6)
    b.cap((22, 700, 216), (34, 2255, 330), 18, 13, 'cane', 7)
    for s in (1, -1): b.cap((s * 135, 1750, 0), (s * 140, 2170, 0), 96, 74, 'boot', 8 + s, 20).cap((s * 140, 2212, 0), (s * 155, 2226, 150), 54, 44, 'boot', 8 + s, 34)
    return b
PT = {'coat': ((.052, .062, .062), (.030, .032, .030), (.012, .010, .012)), 'skin': ((.19, .235, .33), (.11, .14, .20), (.06, .08, .12)), 'cane': ((.15, .21, .29), (.09, .13, .18), (.05, .07, .1)), 'boot': ((.055, .065, .085), (.03, .035, .045), (.015, .015, .02))}
def ft(Q, a, K, names):
    y = Q[..., 1]; c = K == names.index('coat'); return (c & (np.sin(a * 11 + np.sin(y * .004) * 1.5) > .90 - .12 * np.clip((y - 900) / 900, 0, 1)) & (y > 900)).astype(int) + (c & (np.sin(a * 11 + 1.2 + np.sin(y * .003)) > .97) & (y > 1200)).astype(int)
def corra():
    b = Body(); z = -75; b.lat([(330, 110, 100), (400, 220, 140), (500, 318, 185), (700, 330, 218), (900, 300, 208), (1070, 268, 190)], 'cloth', 0, 40, cz=z).lat([(1040, 280, 202), (1130, 288, 208)], 'sash', 1, 0, cz=z).lat([(1110, 285, 206), (1300, 335, 262), (1900, 390, 318), (2590, 440, 365)], 'skirt', 2, 0, cz=z)
    for s in (1, -1):
        b.cap((s * 258, 520, z), (s * 312, 855, 0), 96, 78, 'cloth', 0, 40).cap((s * 312, 855, 0), (s * 298, 840, 100), 78, 68, 'cloth', 3 + s, 6).cap((s * 298, 840, 100), (s * 105, 768, 218), 58, 44, 'skin', 6 + s, 0)
        b.cap((s * 130, 2636, z), (s * 140, 2646, 130), 46, 38, 'boot', 17 + s, 0)
    return b
PC = {'cloth': ((.262, .282, .295), (.188, .205, .212), (.105, .112, .115)), 'sash': ((.150, .165, .170), (.105, .115, .12), (.06, .065, .07)), 'skirt': ((.200, .210, .217), (.158, .166, .172), (.085, .09, .092)), 'skin': ((.300, .415, .590), (.200, .285, .420), (.12, .17, .26)), 'boot': ((.10, .13, .19), (.06, .08, .12), (.03, .04, .06)), 'hair': ((.078, .108, .160), (.048, .064, .098), (.028, .034, .052))}
def fc(Q, a, K, names):
    y = Q[..., 1]; k = K == names.index('skirt'); c = K == names.index('cloth'); f = np.sin(a * 13 + np.sin(y * .003 + a) * 1.6); o = (k & (f > .55 - .1 * np.sin(a * 5))).astype(int) + (k & (np.sin(a * 13 + .9 + np.sin(y * .003 + a) * 1.6) > .965)).astype(int); g = np.sin(a * 17 + np.sin(y * .011) * 1.8)
    o += (c & (g > .72 + .2 * np.sin(y * .02 + a * 3))).astype(int); return o
def crown(rgb, al, x, s):
    """Grow the hair up past the top of his frame: the first rows are pulled up into a dome, so the strokes carry on."""
    up = int((max(0, 190 - _y[0] * .98 / s + 46)) / .98 * s) + 4; h, w = al.shape; t = (al[2:12].min(0) > .8).astype(np.uint8).reshape(1, -1); t = cv2.morphologyEx(cv2.morphologyEx(t, cv2.MORPH_CLOSE, np.ones((1, 25), np.uint8)), cv2.MORPH_OPEN, np.ones((1, 71), np.uint8)); n, Lb, st, _ = cv2.connectedComponentsWithStats(t)
    ix = np.where(Lb[0] == 1 + int(np.argmax(st[1:, 4])))[0] if n > 1 else []
    if len(ix) < 60: return rgb, al, 0
    xL, xR = ix[0], ix[-1]; cx = np.clip(x + 12, xL + 60, xR - 60); k = np.arange(up)[:, None] / up; X = np.arange(w)[None].astype(np.float32); rs = np.random.default_rng(int(x) + up); nz = cv2.GaussianBlur(rs.normal(0, 1, (1, w)).astype(np.float32), (0, 0), 9) * .22
    r = np.where(X < cx, (cx - X) / (cx - xL + 5), (X - cx) / (xR + 5 - cx)); wd = (1 - k ** 2) ** .5 * (1 - .10 * k); inside = np.clip((wd + nz * .16 - r) * 90 + .5, 0, 1); src = np.where(X < cx, cx - r / np.maximum(wd, .06) * (cx - xL - 8), cx + r / np.maximum(wd, .06) * (xR - 8 - cx)); src = np.clip(src, xL + 6, xR - 6)
    Yk = 3 + np.minimum(k * up * .55, 60); c = cv2.remap(np.where(al[..., None] > .3, rgb / np.maximum(al[..., None], .3), .05).astype(np.float32), src.astype(np.float32), np.broadcast_to(Yk, src.shape).astype(np.float32), 1); l = c @ np.float32([.11, .59, .3]); sn = cv2.GaussianBlur(rs.normal(0, 1, (up, w)).astype(np.float32), (0, 0), 1.6)[:1] * 2.6 + cv2.GaussianBlur(rs.normal(0, 1, (1, w)).astype(np.float32), (0, 0), 6) * 3.2; st_ = cv2.remap(np.repeat(sn, 2, 0).astype(np.float32), src.astype(np.float32), np.zeros_like(src, np.float32), 1); sk = cv2.GaussianBlur(((l > .19) & (c[..., 2] - c[..., 0] > .10)).astype(np.float32), (0, 0), 3) > .4; st_ = np.where(st_ > .45, 1.35, np.where(st_ < -.35, .42, .85)); hl = (.17 + .05 * (st_ > 1) - .05 * (st_ < .5)) * 62 / max(up, 30) * 1.9; hair = np.float32([.68, .97, 1.46])[None, None] * np.where(sk, .072 * st_, np.clip(l, .02, .125))[..., None]
    fore = sk & (k < hl); edge = sk & (np.abs(k - hl) < 2.2 / up); c = np.where(fore[..., None], c * .86, hair); c = np.where(edge[..., None], .03, c); c = c * (1.12 - .1 * k[..., None])
    ink = np.clip(1 - (wd - r) * 70, 0, 1) * inside; c = c * (1 - ink[..., None] * .8); inside = inside * np.clip((1.0 - r) * 14 + k * 22, 0, 1); o = np.dstack([c * inside[..., None], inside])[::-1].astype(np.float32); return np.vstack([o[..., :3], rgb]), np.vstack([o[..., 3], al]), up
_y = [0]
PPM = 661.
CFG = {'thomas': dict(ppm=1175., W=720, TOP=10., floor=2268., pal=PT, folds=ft, body=thomas), 'corra': dict(ppm=1600., W=600, TOP=-80., floor=2690., pal=PC, folds=fc, body=corra)}
_b = {}
def shoulder(low, al, x, y, s, S_, W_, H_, TOP, who, sl=.42, md=1e9):
    """Beyond his left and right edges the modelled shoulder follows on from the line he drew."""
    h, w = al.shape; g = .98 / s / S_; X = np.arange(W_); Y = np.arange(H_)[:, None]; tx = lambda u: W_ / 2 + (u - x) * g; ty = lambda v: (190 - TOP) / S_ + (v - y) * g; lim = np.full(W_, -1e4)
    for side, col in ((-1, al[:, 3:7].mean(1)), (1, al[:, -7:-3].mean(1))):
        rows = np.where(col > .5)[0]; rows = rows[rows > h * .3]; ex = tx(0 if side < 0 else w - 1); d = (ex - X) * side * -1; out = d > -2
        if len(rows): lim = np.where(out, ty(rows[0]) + sl * np.maximum(d, 0) + .010 * np.maximum(d, 0) ** 2, lim)
        else: lim = np.where(out, ty(h) - 8, lim)
    keep = np.clip(Y - lim[None], 0, 1)[..., None]
    if md < 1e8: over = np.maximum(tx(0) - X, X - tx(w - 1)) > md; keep = keep * np.where(over[None] & (Y < ty(h)), 0, 1)[..., None]
    ln = np.clip(1.6 - np.abs(Y - lim[None] - 1.2), 0, 1)[..., None] * (low[..., 3:] > .5); low = low * keep; low[..., :3] *= 1 - ln * .9
    if who == 'thomas': t = np.clip((Y - ty(h)) / 330, 0, 1)[..., None]; low[..., :3] *= .30 + .70 * t
    return low
def fig(who, a, ss=2):
    c = CFG[who]; S_ = c['ppm'] / PPM; W_ = c['W']; H_ = int((c['floor'] - c['TOP']) / S_) + 2; B = _b.setdefault(who, c['body']()); a = a % 360; flip = False
    if who == 'corra' and a > 180: a = 360 - a; flip = True
    if who == 'thomas': th = a if a >= 30 else a + 360; f = L.at(2, th); q = cv2.imread(f'up2/q/{f:04d}.png', -1).astype(np.float32) / 255; x, y, s, _ = L.P[2](f); rgb, al = q[..., :3], q[..., 3]
    else: rgb, al, x, y, s = corra_src(a)
    rgb = rgb * al[..., None] if who == 'thomas' else rgb; 
    if who == 'corra': _y[0] = y; rgb, al, dy = crown(rgb, al, x, s); y = y + dy
    up, m = place(rgb, al, x, y, s, S_, W_, H_, c['TOP'], 46, 60)
    low = draw(B, a, -S_ * W_ / 2, c['TOP'], W_, H_, S_, ss, ink=3.2 * S_ / 1.6, pal=c['pal'], folds=c['folds'], R=760.); low = shoulder(low, al, x, y, s, S_, W_, H_, c['TOP'], who); o = up + low * (1 - m[..., None]); o[..., 3] = np.clip(o[..., 3], 0, 1); o = np.minimum(o, np.maximum(o[..., 3:], 0)); return o[:, ::-1] if flip else o
if __name__ == '__main__':
    r = []
    for a in (float(x) for x in sys.argv[2].split(',')): c = fig(sys.argv[1], a); r.append(np.float32([.40, .47, .52]) * (1 - c[..., 3:]) + c[..., :3])
    cv2.imwrite(sys.argv[3], cv2.resize((np.hstack(r) * 255).clip(0, 255).astype(np.uint8), None, fx=.45, fy=.45, interpolation=3)); cv2.imwrite(sys.argv[3][:-4] + '_b.png', (r[0] * 255).clip(0, 255).astype(np.uint8))
