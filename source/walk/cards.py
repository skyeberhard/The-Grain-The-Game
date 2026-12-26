"""cards.py: the full-body sets as cards. fig(who, angle) -> premultiplied BGRA, floor at the bottom edge, the turning axis in the middle."""
import cv2, numpy as np, math, sys
Lw = np.float32([.11, .59, .3]); PPM = 661.
I = lambda x, *k: float(np.interp(x, *np.array(k, float).T))
WHO = {
 'corra': dict(k=6, ang=[(1, 0), (13, 13), (25, 33), (37, 52), (64, 90), (117, 180), (174, 270), (205, 315), (217, 337), (229, 354), (241, 360)], ax=[(1, 391), (241, 391)], h=1.68, px=1068, size=(520, 1130)),
 'herrin': dict(k=8, ang=[(1, 0), (12, 3), (24, 14), (36, 28), (48, 44), (60, 63), (76, 88), (110, 134), (145, 182), (180, 226), (213, 270), (228, 294), (240, 313), (252, 329), (264, 344), (276, 355), (289, 360)], ax=[(1, 383.5), (145, 377), (289, 383.5)], h=1.83, px=1035, size=(680, 1230)),
 'thomas': dict(k=10, ang=[(1, 0), (13, 4), (25, 17), (37, 32), (49, 48), (61, 66), (76, 88), (100, 122), (138, 180), (180, 235), (207, 270), (217, 282), (229, 299), (241, 316), (253, 332), (265, 348), (277, 357), (289, 360)], ax=[(1, 387), (138, 383), (289, 387)], h=1.91, px=1002, size=(860, 1280)),
}
M = np.load('/home/user/forge/walk/fq/m.npy')
def raw(k, f):
    q = cv2.imread(f'/home/user/forge/walk/fq/{k}_{f:04d}.png', -1).astype(np.float32) / 255
    if k == 8:          # slivers of page left between his forelock and his brow
        l = q[:300, :, :3] @ Lw; m = ((l > .715) & (q[:300, :, 3] > .3)).astype(np.uint8); n, L, st, _ = cv2.connectedComponentsWithStats(m); ok = st[:, 4] > 3; ok[0] = False; g = cv2.dilate(ok[L].astype(np.uint8), np.ones((3, 3), np.uint8)); q[:300, :, 3] = np.where((g > 0) & (l > .60), 0, q[:300, :, 3])
    q[..., :3] *= q[..., 3:]; return q
def frame(w, a): g = np.array(WHO[w]['ang'], float); return int(round(np.interp(a % 360, g[:, 1], g[:, 0])))
def angle(w, f): g = np.array(WHO[w]['ang'], float); return float(np.interp(f, g[:, 0], g[:, 1]))
def over(dst, c, m): m = m[..., None]; return np.dstack([dst[..., :3] * (1 - m) + c * m, np.maximum(dst[..., 3], m[..., 0])])
# --- Corra: Grok pins her hair up from behind only. The tail it draws from the side goes on there too.
TAIL = dict(A=(97, (161, 80), [(150, 62), (176, 62), (190, 100), (212, 160), (216, 230), (205, 330), (150, 330), (134, 235), (124, 165), (142, 110)]), B=(158, (72, 97), [(56, 78), (90, 80), (104, 130), (106, 175), (96, 240), (90, 330), (10, 330), (10, 160), (22, 105)]))
_t = {}
def tail(n):
    if n in _t: return _t[n]
    f, g, P = TAIL[n]; q = raw(6, f); l = q[..., :3] / np.maximum(q[..., 3:], .02) @ Lw; p = np.zeros(q.shape[:2], np.float32); cv2.fillPoly(p, [np.int32([(x + 260, y + 30) for x, y in P])], 1.); hair = np.clip((.345 - l) / .07, 0, 1) * q[..., 3]; hair = np.where(np.mgrid[:q.shape[0], :q.shape[1]][0] < 190, q[..., 3], hair)
    lone = (cv2.GaussianBlur(hair * p, (0, 0), 3) > .34); m = cv2.GaussianBlur(p, (0, 0), 1.2) * hair * np.clip(cv2.GaussianBlur(lone.astype(np.float32), (0, 0), 2) * 1.6, 0, 1)
    yy, xx = np.mgrid[:q.shape[0], :q.shape[1]].astype(np.float32); d = np.hypot((xx - 260 - g[0]) / 66, (yy - 30 - g[1]) / 64); cap = np.clip((1 - d) / .22, 0, 1) * np.clip((.36 - l) / .08, 0, 1) * q[..., 3]; _t[n] = (q[..., :3] / np.maximum(q[..., 3:], .02), m, cap, g); return _t[n]
def corra(q, f):
    if not 98 <= f <= 156: return q
    c, m, cap, g = tail('A' if f <= 126 else 'B'); gx = I(f, (97, 161), (103, 150), (109, 139), (117, 131), (123, 124), (133, 106), (143, 86), (153, 75), (158, 72)); gy = I(f, (97, 80), (117, 82), (133, 85), (150, 95), (158, 97)); A = np.float32([[1, 0, gx - g[0]], [0, 1, gy - g[1]]]); w = lambda v: cv2.warpAffine(v, A, (q.shape[1], q.shape[0]), flags=cv2.INTER_CUBIC, borderValue=0)
    c2 = w(c); mm = np.maximum(w(m), w(cap) * (q[..., 3] > .6)).clip(0, 1); sh = cv2.GaussianBlur(w(m), (0, 0), 3); y = np.mgrid[:q.shape[0], :1][0]; q = q.copy(); q[..., :3] *= 1 - .35 * (np.clip(np.roll(sh, 4, 0), 0, 1) * (y > 185))[..., None] * (1 - mm[..., None]); return over(q, c2, mm)
# --- Herrin: straps over the back of the vest, crossed, down to the tie at his waist
def herrin(q, f):
    a = math.radians(angle('herrin', f)); ca, sa = math.cos(a), math.sin(a); ax = I(f, *WHO['herrin']['ax']); H, W = q.shape[:2]; S = 4; o = np.zeros((H, W, 3), np.float32); cov = np.zeros((H, W), np.float32); im = q[..., :3] / np.maximum(q[..., 3:], .02); l = im @ Lw; vest = ((l < .17) & (im.max(2) - im.min(2) < .055) & (q[..., 3] > .9)).astype(np.uint8); vest = cv2.morphologyEx(cv2.morphologyEx(vest, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); n, L, st, _ = cv2.connectedComponentsWithStats(vest)
    if n < 2 or not 80 < math.degrees(a) < 280: return q
    vest = cv2.GaussianBlur((L == 1 + np.argmax(st[1:, 4])).astype(np.float32), (0, 0), .8); vest[445:] = 0
    for s in (1, -1):
        T = np.linspace(0, 1, 40); X = s * (74 - 116 * T); Y = 176 + 262 * T; b = np.interp(Y, [170, 260, 440], [60, 97, 84]); r = np.interp(Y, [170, 260, 440], [150, 132, 122]); z = np.sqrt(np.clip(1 - (X / r) ** 2, 0, 1)); Z = -b * z; nx, nz = X / r ** 2, Z / b ** 2; vis = nx * sa + nz * ca > .0035; hw = 10.5; tx = 0.42 * s
        px = lambda off: ax + ((X + off) * ca - Z * sa + 0 * off); Lp, Rp = px(-hw), px(hw); pts = [(Lp[i], Y[i] - tx * 0) for i in range(40) if vis[i]] + [(Rp[i], Y[i]) for i in range(39, -1, -1) if vis[i]]
        if len(pts) < 8: continue
        big = np.zeros((H, W, 3), np.float32); mk = np.zeros((H, W), np.float32); P = np.int32(np.array(pts) * 16); cv2.fillPoly(mk, [P], 1., cv2.LINE_AA, 4); k = len(pts) // 2; e = np.zeros((H, W), np.float32)
        sw = float(np.median([abs(Rp[i] - Lp[i]) for i in range(40) if vis[i]])); ks = min(1, sw / 15)
        for E_ in (P[:k], P[k:]): cv2.polylines(e, [E_], False, ks, 2 if sw > 11 else 1, cv2.LINE_AA, 4)
        st2 = np.zeros((H, W), np.float32); mid = lambda u: np.int32((np.array(pts[:k]) * (1 - u) + np.array(pts[k:][::-1]) * u) * 16)
        for u in (.2, .8): cv2.polylines(st2, [mid(u)], False, 1., 1, cv2.LINE_AA, 4)
        yy, xx = np.mgrid[:H, :W].astype(np.float32); tone = 1 + .16 * np.sign(np.sin(yy * .09 + xx * .13 + s) + .5 * np.sin(yy * .21 - xx * .07)); col = np.float32([.115, .150, .205]) * tone[..., None]; col = col * (1 - .35 * st2[..., None]); col = col * (1 - .85 * e[..., None]); mm = np.maximum(mk, e * .9); o = o * (1 - mm[..., None]) + col * mm[..., None]; cov = np.maximum(cov, mm)
    cov *= vest; return np.dstack([q[..., :3] * (1 - cov[..., None]) + o / np.maximum(cov.max() * 0 + 1, 1) * vest[..., None], q[..., 3]])
# --- Thomas: the book gives him a shirt and a collar, no necktie. The shirt beside it is carried across, with a button front.
KN = [(1, 153), (14, 150), (24, 144), (34, 136), (44, 130), (54, 122), (66, 116)]; TP = [(1, 152), (14, 150), (24, 142), (34, 124), (44, 108), (54, 95), (66, 89)]; KN2 = [(222, 189), (226, 188), (236, 184), (246, 177), (256, 169), (266, 162), (278, 156), (289, 153)]; TP2 = [(222, 213), (226, 211), (236, 200), (246, 189), (256, 174), (266, 163), (278, 156), (289, 152)]
def thomas(q, f):
    q = q.copy(); al = np.maximum(q[..., 3:], .004)
    if f <= 66 or f >= 222:
        kx, tx = (I(f, *(KN if f <= 66 else KN2)) + 230, I(f, *(TP if f <= 66 else TP2)) + 230); c = max(.3, math.cos(math.radians(angle('thomas', f)))); src = q.copy(); C = []
        for y in range(272, 486):
            t = (y - 282) / 200; x = kx + (tx - kx) * max(t, 0); h = c * I(y, (272, 13), (285, 14), (292, 11), (300, 12), (390, 19), (455, 21), (472, 13), (486, 3)); C.append((x, y)); X = np.arange(int(x - h - 2), int(x + h + 3)); u = (X - x) / h; g = h * 1.02
            sx = np.where(u < 0, x - h - (X - (x - h)) * .92 - 1, x + h + ((x + h) - X) * .92 + 1); row = src[y][None]; v = cv2.remap(row, sx.astype(np.float32)[None], np.zeros((1, len(X)), np.float32), 1)[0]; w = np.clip((h + 2 - np.abs(X - x)) / 2.5, 0, 1)[:, None]; q[y, X] = q[y, X] * (1 - w) + v * w
        o = q[..., :3]; P = np.array(C, float); e = np.zeros(o.shape[:2], np.float32)
        cv2.polylines(e, [np.int32((P + [5.5 * c, 0]) * 16)], False, 1., 2, cv2.LINE_AA, 4); e2 = np.zeros_like(e); cv2.polylines(e2, [np.int32((P - [5.5 * c, 0]) * 16)], False, 1., 1, cv2.LINE_AA, 4); o *= (1 - .75 * e - .45 * e2).clip(0, 1)[..., None]
        for y in range(292, 480, 37): x = np.interp(y, P[:, 1], P[:, 0]); d = np.zeros_like(e); cv2.ellipse(d, ((float(x), float(y)), (7.4 * c + 1, 8.), 0), 1., -1, cv2.LINE_AA); d1 = np.zeros_like(e); cv2.ellipse(d1, ((float(x), float(y)), (4.4 * c, 5.), 0), 1., -1, cv2.LINE_AA); o[:] = o * (1 - d[..., None] * .8); o += np.float32([.13, .125, .125]) * d1[..., None]
    c = np.clip(q[..., :3] / al, 0, 1); l = c @ Lw; k = np.clip(l, .004, 1) ** .62 / np.clip(l, .004, 1) * .98; k = np.where(l > .3, 1 + (k - 1) * .75, k); skin = np.clip((c[..., 2] - c[..., 0] - .06) / .08, 0, 1); k = k * (1 - skin) + (1 + (k - 1) * .72) * skin; m = c * k[..., None]; cool = np.clip((c[..., 0] - c[..., 2] + .005) / .03, 0, 1)[..., None]; g = (m @ Lw)[..., None]; m = g + (m - g) * (1.15 - .85 * cool); m = m * (1 - .10 * cool); coat = np.clip((.20 - np.abs(l - .13)) / .1, 0, 1) * (1 - skin); m *= 1 + coat[..., None] * (np.float32([.94, 1.0, 1.05]) - 1); return np.dstack([np.clip(m, 0, 1) * q[..., 3:], q[..., 3]])
def fig(w, a):
    c = WHO[w]; f = frame(w, a); q = globals()[w](raw(c['k'], f), f); m = M[(M[:, 0] == c['k'])]; bot = np.convolve(np.r_[m[-9:-1, 3], m[:, 3], m[1:9, 3]], np.ones(9) / 9, 'same')[8:-8][f - 1]; g = c['h'] * PPM / c['px']; W, H = c['size']; ax = I(f, *c['ax']); q = cv2.GaussianBlur(q, (0, 0), .35) if g < 1 else q
    return np.clip(cv2.warpAffine(q, np.float32([[g, 0, W / 2 - ax * g], [0, g, H - 2 - bot * g]]), (W, H), flags=cv2.INTER_CUBIC), 0, 1)
if __name__ == '__main__':
    from look import *; w = sys.argv[1]; box = [int(v) for v in sys.argv[3].split(',')]; G([V(np.dstack([(lambda c: c[..., :3] / np.maximum(c[..., 3:], .004))(c := fig(w, float(a))), c[..., 3]]), box, a, float(sys.argv[4])) for a in sys.argv[2].split(',')], int(sys.argv[5]), sys.argv[6])
