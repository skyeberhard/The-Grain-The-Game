"""corra.py: second pass on Corra. Her frame's own cloth is carried on below its bottom edge, the outline is made to meet hers, and the holes in her face are closed."""
import sys; sys.path[:0] = ['/home/user/forge/walk', '/home/user/forge/src']; import people as P; from people import *
SASH = 925.
def body(front=False):
    b = Body(); z = -75; ey, er = (838, 76) if front else (850, 84); b.lat([(330, 110, 100), (400, 220, 140), (500, 318, 185), (700, 326, 218), (830, 290, 206), (950, 252, 188)], 'cloth', 0, 40, cz=z).lat([(SASH, 262, 198), (SASH + 84, 268, 203)], 'sash', 1, 0, cz=z).lat([(SASH + 70, 262, 198), (1150, 322, 252), (1500, 365, 292), (2000, 405, 330), (2600, 440, 362)], 'skirt', 2, 0, cz=z)
    for s in (1, -1):
        b.cap((s * 258, 520, z), (s * 318, ey, -6), 98, er, 'cloth', 0, 30).cap((s * 318, ey, -6), (s * 296, ey - 4, 96), er, 70, 'cloth', 3 + s, 14).cap((s * 296, ey - 4, 96), (s * 105, 772, 216), 58, 44, 'skin', 6 + s, 0)
        b.cap((s * 118, 2640, z), (s * 128, 2648, 150), 44, 36, 'boot', 17 + s, 0)
    return b
def cut(f):
    c = P.cut5(f); al = c[..., 3]
    if f != 192 and not 166 < f < 170: return c
    a = cv2.imread(f'up5/{f:04d}.png').astype(np.float32); hole = (al < .6).astype(np.uint8); n, Lb, st, _ = cv2.connectedComponentsWithStats(hole, connectivity=4); H, W = al.shape          # sunlit skin looked like wall: only what reaches the frame's edge is wall
    keep = np.zeros(n, bool)
    for i in range(1, n): x, y, w, h, A = st[i]; keep[i] = x == 0 or y == 0 or x + w == W or y + h == H
    inside = ~keep[Lb] & (hole > 0); inside = cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; skin = (a[..., 2] - a[..., 0] > 18) | (a @ np.float32([.11, .59, .3]) < 95); fill = inside & skin; al = np.where(fill, 1, al); return np.dstack([np.where(fill[..., None], a / 255, c[..., :3]), al])
F = np.r_[132:169, 192, 198:228]
def tile():
    a = cv2.imread('up5/0140.png').astype(np.float32)[600:950, 190:850] / 255; g = cv2.GaussianBlur(a, (0, 0), 60); a = a * (g.mean((0, 1)) / g); a = np.hstack([a, a[:, ::-1]]); return np.vstack([a, a[::-1]])
T_ = tile()
def cloth(u, v): return cv2.remap(T_, np.mod(u, T_.shape[1] - 1).astype(np.float32), np.mod(v, T_.shape[0] - 1).astype(np.float32), 1)
def crown(rgb, al, x, s, y):
    up = int(max(0, 190 - y * .98 / s + 72) / .98 * s) + 4; h, w = al.shape; t = (al[2:12].min(0) > .8).astype(np.uint8).reshape(1, -1); t = cv2.morphologyEx(cv2.morphologyEx(t, cv2.MORPH_CLOSE, np.ones((1, 25), np.uint8)), cv2.MORPH_OPEN, np.ones((1, 71), np.uint8)); n, Lb, st, _ = cv2.connectedComponentsWithStats(t)
    if n < 2: return rgb, al, 0
    ix = np.where(Lb[0] == 1 + int(np.argmax(st[1:, 4])))[0]; xL, xR = ix[0], ix[-1]; cx = np.clip(x + 12, xL + 60, xR - 60); k = np.arange(up)[:, None] / up; X = np.arange(w)[None].astype(np.float32); rs = np.random.default_rng(5); nz = cv2.GaussianBlur(rs.normal(0, 1, (1, w)).astype(np.float32), (0, 0), 9) * .22
    r = np.where(X < cx, (cx - X) / (cx - xL + 5), (X - cx) / (xR + 5 - cx)); wd = (1 - k ** 2) ** .53; inside = np.clip((wd + nz * .16 - r) * 90 + .5, 0, 1); src = np.where(X < cx, cx - r / np.maximum(wd, .06) * (cx - xL - 8), cx + r / np.maximum(wd, .06) * (xR - 8 - cx)); src = np.clip(src, xL + 6, xR - 6).astype(np.float32)
    get = lambda yy, sx: cv2.remap(np.where(al[..., None] > .3, rgb / np.maximum(al[..., None], .3), .05).astype(np.float32), sx, np.broadcast_to(yy, src.shape).astype(np.float32), 1); c = get(3 + np.minimum(k * up * .55, 60), src); l = c @ np.float32([.11, .59, .3])
    n1 = lambda sig, amp, sd: cv2.remap(np.repeat(cv2.GaussianBlur(np.random.default_rng(sd).normal(0, 1, (1, w)).astype(np.float32), (0, 0), sig), 2, 0) * amp, src + 0 * X, np.zeros_like(src), 1)
    st_ = n1(1.5, 2.6, 1) + n1(6, 3.2, 2); st_ = np.where(st_ > .45, 1.35, np.where(st_ < -.35, .42, .85)); row = rgb[3:9].mean(0) / np.maximum(al[3:9].mean(0), .3)[:, None]; sk = (row @ np.float32([.11, .59, .3]) > .19) & (row[:, 2] - row[:, 0] > .10); sk = cv2.morphologyEx(sk.astype(np.uint8).reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, 61), np.uint8))[0]; si = np.where(sk)[0]
    skinpx = cv2.GaussianBlur(((l > .17) & (c[..., 2] - c[..., 0] > .08)).astype(np.float32), (0, 0), 2) > .35; hair = np.float32([.68, .97, 1.46])[None, None] * np.where(skinpx, .070 * st_, np.clip(l, .02, .125))[..., None]; c = hair
    if len(si) > 30:          # the forehead rounds up under the hair instead of stopping at the frame
        s0, s1 = si[0], si[-1]; sc, sw = (s0 + s1) / 2, (s1 - s0) / 2 + 4; q = np.clip(1 - ((X - sc) / sw) ** 2, 0, 1) ** .5; hl = (q * min(66, sw * .62) + nz * 26 * q) / up; wk = (sk * (row @ np.float32([.11, .59, .3]) > .17)).astype(np.float32)[None]; gb = lambda v: cv2.GaussianBlur(v, (0, 0), 22); tone = np.dstack([gb(row[None, :, i].astype(np.float32) * wk) / (gb(wk) + 1e-3) for i in range(3)]); near = get(2 + np.minimum(k * up * .3, 9), np.broadcast_to(X, src.shape).astype(np.float32)); nl = near @ np.float32([.11, .59, .3]); lock = nl < .15
        sk2 = np.where((lock & (k * up < 60))[..., None], near, tone * (1 - .20 * np.clip(k / np.maximum(hl, 1e-3), 0, 1) ** 3)[..., None]); fore = k < hl; c = np.where(fore[..., None], sk2, c); c = np.where((np.abs(k - hl) < 2.0 / up)[..., None] & (q[..., None] > 0), .035, c)
    ink = np.clip(1 - (wd - r) * 70, 0, 1) * inside; c = c * (1 - ink[..., None] * .8); inside = inside * np.clip((1.0 - r) * 14 + k * 22, 0, 1); o = np.dstack([c * inside[..., None], inside])[::-1].astype(np.float32); return np.vstack([o[..., :3], rgb]), np.vstack([o[..., 3], al]), up
def elbows(rgb, al, x, g, tcx, half):
    """Round off the sleeves her frame sliced flat: the last rows folded under, inside a soft curve with an ink edge."""
    h, w = al.shape; n = 46; row = al[h - 14:h - 4].mean(0) > .5; o = np.zeros((h + n, w, 4), np.float32); X = np.arange(w).astype(np.float32); K = np.arange(n)[:, None]; src = np.dstack([rgb, al])[h - 6 - np.arange(n)]
    for sd in (-1, 1):
        lim = x + (tcx + sd * half) / g; ix = np.where(row & ((X - lim) * sd > 0))[0]
        if len(ix) < 24: continue
        a, b = ix[0], ix[-1]; dp = min(n - 6, .30 * (b - a)); q = np.clip(1 - ((X - (a + b) / 2) / ((b - a) / 2 + 1)) ** 2, 0, 1) ** .5; d = dp * q[None] - K; A = np.clip(d + .5, 0, 1) * (q[None] > 0); ink = np.clip(1.6 - np.abs(d - 1.6) * .6, 0, 1) * (A > 0); c = src[..., :3] / np.maximum(src[..., 3:], .4) * (1 - .30 * K / n)[..., None] * (1 - ink[..., None] * .92); o[h - 40:h - 5, a:b + 1] = np.dstack([rgb, al])[h - 40:h - 5, a:b + 1]; o[h - 5:h - 5 + n] = np.maximum(o[h - 5:h - 5 + n], np.dstack([c * A[..., None], A]))
    return o
B_ = None; C = P.CFG['corra']; W_ = 640
def fig(a, ss=2):
    global B_
    B_ = B_ or (body(True), body()); a = a % 360; flip = a > 180; a = 360 - a if flip else a; f = int(F[np.argmin(np.abs(K5(F)[:, 3] - a))]); x, y, s, _ = K5(f); c = cut(f); rgb, al = c[..., :3], c[..., 3]; H, W = al.shape; g = .98 / s; S_ = C['ppm'] / PPM; TOP = -100.; H_ = int((C['floor'] - TOP) / S_) + 2; yc = 190 + (H - y) * g
    # where her drawn outline leaves the frame at the bottom, in figure units
    b = al[H - 14:H - 4].mean(0) > .5; ix = np.where(b)[0]; eL, eR = (ix[0] - x) * g, (ix[-1] - x) * g; tl, tr = al[int(H * .6):H - 40, 2:6].mean(1) > .5, al[int(H * .6):H - 40, -6:-2].mean(1) > .5
    if tr.any(): eR += min(24, .10 * tr.sum() * g) if a > 128 else 3          # the sleeve was already past the frame's side higher up
    if tl.any(): eL -= min(24, .10 * tl.sum() * g) if a > 128 else 3
    th = math.radians(a); hw = lambda rx, rz: math.hypot(rx * math.cos(th), rz * math.sin(th)); tcx = 75 * math.sin(th); yk = min(yc, 850); r = np.interp(yk, [520, 850], [98, 84]); ax = [s_ * np.interp(yk, [520, 850], [258, 318]) * math.cos(th) - np.interp(yk, [520, 850], [-75, -6]) * math.sin(th) for s_ in (1, -1)]; tw = hw(np.interp(yk, [700, 830, 950], [326, 290, 252]), np.interp(yk, [700, 830, 950], [218, 206, 188]))
    mL, mR = min(tcx - tw, *(q - r for q in ax)), max(tcx + tw, *(q + r for q in ax))
    if 70 < a < 128: k0, b0 = 1., eR - mR
    else: k0 = (eR - eL) / (mR - mL); b0 = eR - k0 * mR
    def warp(ys): t = np.clip((ys - yc) / max(60, SASH + 20 - yc), 0, 1); t = t * t * (3 - 2 * t); t = np.where(ys < yc, 0, t); t = np.where((ys > SASH - 5) & (a < 70), 1, t); return k0 + (1 - k0) * t, b0 * (1 - t)
    im = np.where(al[..., None] > .5, rgb / np.maximum(al[..., None], .5), 0).astype(np.float32); lum = im @ np.float32([.11, .59, .3]); good = ((al > .97) & (im[..., 2] - im[..., 0] < .10) & (lum < .36)).astype(np.uint8); green = (im[..., 1] - im[..., 0] > .05) & (im[..., 1] > im[..., 2] * 1.02); good[green] = 0; good = cv2.erode(good, np.ones((9, 9), np.uint8)); good = cv2.GaussianBlur(good.astype(np.float32), (0, 0), 4)
    def tex(c, Q, ang, K, tone, names, xs, ys):
        px = np.broadcast_to((x + xs / g)[None], K.shape).astype(np.float32); py = np.broadcast_to((y + (ys - 190) / g)[:, None], K.shape).astype(np.float32); px = np.where(px > W - 6, 2 * (W - 6) - px, np.where(px < 6, 12 - px, px)); py = np.where(py > H - 5, 2 * (H - 5) - py, py); w = cv2.remap(good, px, py, 1, borderValue=0); near = cv2.remap(im, px, py, 1, borderValue=0); w = np.clip(w * 1.6 - .5, 0, 1)
        t1 = cloth(px * 1.0 + 77, py + 40); sh = np.float32([1.02, .80, .60])[tone][..., None]; out = c.copy(); cl = K == names.index('cloth'); mix = near * w[..., None] + t1 * sh * (1 - w[..., None]); out[cl] = mix[cl]
        k = K == names.index('skirt'); sy = Q[..., 1]; t2 = cloth(ang * 430 + 26 * np.sin(sy * .0031 + ang), (sy - 900) * .22 + 60 * np.sin(ang * 3)); t3 = cloth(ang * 760 + 300, sy * .5); sk = (t2 * .72 + t3 * .28) * np.float32([.86, .85, .84]); sk = sk * np.float32([1.0, .82, .60])[np.minimum(tone, 2)][..., None]; f = np.sin(ang * 9 + .5 * np.sin(sy * .0026 + ang * 2)); sk = sk * (1 - .30 * np.clip((f - .72) / .10, 0, 1) * np.clip((sy - 960) / 260, .25, 1))[..., None]; out[k] = sk[k]
        q = K == names.index('sash'); sa = cloth(ang * 300, sy * 1.6 + 20) * .58; out[q] = (sa * sh)[q]; return np.clip(out, 0, 1).astype(np.float32)
    rgb2, al2, dy = crown(rgb, al, x, s, y); up, m = place(rgb2, al2, x, y + dy, s, S_, W_, H_, TOP, 16, 26)
    low = draw(B_[0 if a < 70 else 1], a, -S_ * W_ / 2, TOP, W_, H_, S_, ss, ink=2.6 * S_ / 1.6, pal=PC, R=760., warp=warp, tex=tex); low = shoulder(low, al2, x, y + dy, s, S_, W_, H_, TOP, 'corra', 1.0, 3 if a < 128 else 60); o = up + low * (1 - m[..., None])
    if a < 70:
        e = elbows(rgb, al, x, g, tcx, 236); gg = g / S_; e = cv2.warpAffine(cv2.GaussianBlur(e, (0, 0), .6), np.float32([[gg, 0, W_ / 2 - x * gg], [0, gg, (190 - TOP) / S_ - y * gg]]), (W_, H_), flags=cv2.INTER_LINEAR); o = e + o * (1 - e[..., 3:])
    o[..., 3] = np.clip(o[..., 3], 0, 1); o = np.minimum(o, np.maximum(o[..., 3:], 0)); return o[:, ::-1] if flip else o
if __name__ == '__main__':
    r = []
    for a in (float(v) for v in sys.argv[1].split(',')): c = fig(a); r.append(np.float32([.75, .6, .75]) * (1 - c[..., 3:]) + c[..., :3])
    cv2.imwrite(sys.argv[2], (np.hstack(r) * 255).clip(0, 255).astype(np.uint8))
