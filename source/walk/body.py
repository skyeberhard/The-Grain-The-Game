"""body.py: the parts Grok's clips cut off (legs, coats, hands), modelled as simple solids and drawn flat with ink lines at any turning angle."""
import numpy as np, cv2, math, numba as nb
CAP, ELL, LAT = 0, 1, 2
class Body:
    """x = their left, y = down, z = forward; everything in the drawing's own pixels."""
    def __init__(s): s.p, s.c, s.y, s.n = [], [], [], 0
    def cap(s, a, b, ra, rb, col, g=0, k=0.): s.p.append([CAP, *a, *b, ra, rb, g, k, 0, 0, 0]); s.c.append(col); return s
    def ell(s, c, r, col, g=0, k=0.): s.p.append([ELL, *c, *r, 0, 0, g, k, 0, 0, 0]); s.c.append(col); return s
    def lat(s, rows, col, g=0, k=0., z0=-1e9, cz=0, th=0.):
        """A cloth tube: rows of (y, half width, half depth). z0 keeps only what is in front of it; th makes it hollow."""
        a = len(s.y); s.y += [list(r) for r in rows]; s.p.append([LAT, a, len(rows), z0, cz, th, 0, 0, 0, g, k, 0, 0, 0]); s.c.append(col); return s
@nb.njit(fastmath=True, cache=True)
def one(q, Y, x, y, z):
    t = q[0]
    if t == 0:
        ax, ay, az = x - q[1], y - q[2], z - q[3]; bx, by, bz = q[4] - q[1], q[5] - q[2], q[6] - q[3]; bb = bx * bx + by * by + bz * bz + 1e-6; h = min(1., max(0., (ax * bx + ay * by + az * bz) / bb))
        return math.sqrt((ax - bx * h) ** 2 + (ay - by * h) ** 2 + (az - bz * h) ** 2) - (q[7] + (q[8] - q[7]) * h)
    if t == 1:
        a, b, c = (x - q[1]) / q[4], (y - q[2]) / q[5], (z - q[3]) / q[6]; k0 = math.sqrt(a * a + b * b + c * c); a /= q[4]; b /= q[5]; c /= q[6]; k1 = math.sqrt(a * a + b * b + c * c) + 1e-9; return k0 * (k0 - 1) / k1
    i0, n = int(q[1]), int(q[2]); y0, y1 = Y[i0, 0], Y[i0 + n - 1, 0]; yy = min(y1, max(y0, y)); i = i0
    while i < i0 + n - 2 and yy > Y[i + 1, 0]: i += 1
    u = (yy - Y[i, 0]) / (Y[i + 1, 0] - Y[i, 0]); u = u * u * (3 - 2 * u) * .5 + u * .5; rx, rz = Y[i, 1] + (Y[i + 1, 1] - Y[i, 1]) * u, Y[i, 2] + (Y[i + 1, 2] - Y[i, 2]) * u; zz = z - q[4]
    a, c = x / rx, zz / rz; k0 = math.sqrt(a * a + c * c) + 1e-9; k1 = math.sqrt(a * a / rx / rx + c * c / rz / rz) + 1e-9; d = k0 * (k0 - 1) / k1 if k0 > .2 else -min(rx, rz) * .8
    if q[5] > 0: d = abs(d + q[5]) - q[5]
    return max(d * .8, max(max(y0 - y, y - y1), q[3] - z))
@nb.njit(fastmath=True, cache=True)
def field(P, Y, x, y, z):
    best = 1e9; bi = -1; g0 = -1.; acc = 1e9; ai = -1
    for i in range(len(P) + 1):
        if i == len(P) or P[i, 9] != g0:
            if acc < best: best = acc; bi = ai
            if i == len(P): break
            g0 = P[i, 9]; acc = 1e9; ai = -1
        k = P[i, 10]; lb = math.sqrt((x - P[i, 14]) ** 2 + (y - P[i, 15]) ** 2 + (z - P[i, 16]) ** 2) - P[i, 17]
        if lb > min(best, acc) + k + 1: continue
        d = one(P[i], Y, x, y, z)
        if acc > 1e8: acc = d; ai = i
        elif k > 0:
            h = max(0., k - abs(acc - d)) / k
            if d < acc: ai = i
            acc = min(acc, d) - h * h * k * .25
        elif d < acc: acc = d; ai = i
    return best, bi
@nb.njit(fastmath=True, cache=True, nogil=True)
def trace(P, Y, th, X0, Y0, s, w, h, R, T0, cs):
    D = np.full((h, w), 1e6, np.float32); I = np.full((h, w), -1, np.int16); N = np.zeros((h, w, 3), np.float32); Q = np.zeros((h, w, 3), np.float32); c, S = math.cos(th), math.sin(th)
    for j in range(h):
        y = Y0 + j * s
        for i in range(w):
            u = X0 + i * s; t = T0[min(j // cs, T0.shape[0] - 1), min(i // cs, T0.shape[1] - 1)]          # screen right = x cos - z sin, toward viewer = x sin + z cos
            if t > R: continue
            for _ in range(70):
                x = u * c - t * S; z = -u * S - t * c; d, k = field(P, Y, x, y, z)
                if d < .35: break
                if d > R * 1.2: k = -1; break
                t += d * .95
                if t > R: k = -1; break
            if k < 0 or t > R or d > 3: continue
            D[j, i] = t; I[j, i] = k; e = 1.2; Q[j, i] = (x, y, z); gx = field(P, Y, x + e, y, z)[0] - field(P, Y, x - e, y, z)[0]; gy = field(P, Y, x, y + e, z)[0] - field(P, Y, x, y - e, z)[0]; gz = field(P, Y, x, y, z + e)[0] - field(P, Y, x, y, z - e)[0]
            l = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9; N[j, i] = ((gx * c - gz * S) / l, gy / l, (gx * S + gz * c) / l)          # screen right, down, toward viewer
    return D, I, N, Q
def bounds(P, Y):
    o = []
    for q in P:
        if q[0] == 0: a, b = q[1:4], q[4:7]; c = (a + b) / 2; r = np.linalg.norm(a - b) / 2 + max(q[7], q[8])
        elif q[0] == 1: c = q[1:4]; r = max(q[4:7])
        else: rr = Y[int(q[1]):int(q[1] + q[2])]; c = np.array([0, (rr[0, 0] + rr[-1, 0]) / 2, q[4]]); r = math.hypot((rr[-1, 0] - rr[0, 0]) / 2, math.hypot(rr[:, 1].max(), rr[:, 2].max()))
        o.append([*c, r])
    return np.hstack([P, np.array(o)])
def draw(B, ang, x0, y0, w, h, s=1., ss=2, ink=3.2, inkc=(.035, .035, .045), pal=None, light=(-.35, -.55, .76), folds=None, R=700., warp=None, tex=None):
    """Returns premultiplied BGRA. (x0, y0) is the top-left in the drawing's pixels, s its pixels per output pixel. pal: name -> (lit, shade, dark) in BGR 0..1."""
    P = np.array(B.p, np.float64); Y = np.array(B.y or [[0, 1, 1]], np.float64); P = bounds(P, Y); st = s / ss; cs = 8; hc, wc = h * ss // cs + 2, w * ss // cs + 2; C = trace(P, Y, math.radians(ang), x0 + st * cs / 2, y0 + st * cs / 2, st * cs, wc, hc, R, np.full((1, 1), -R, np.float32), 10 ** 6)[0]
    T0 = cv2.erode(C, np.ones((5, 5), np.uint8)); T0 = np.where(T0 > R, 2e6, T0 - 20).astype(np.float32); D, I, N, Q = trace(P, Y, math.radians(ang), x0, y0, st, w * ss, h * ss, R, T0, cs)
    if warp is not None:          # slide and stretch each row so the modelled outline meets the drawn one
        ys = y0 + np.arange(h * ss) * st; xs = x0 + np.arange(w * ss) * st; aa, bb = warp(ys); src = np.round(((xs[None] - bb[:, None]) / aa[:, None] - x0) / st).astype(int); ok = (src >= 0) & (src < w * ss); src = np.clip(src, 0, w * ss - 1); r_ = np.arange(h * ss)[:, None]; I, D, N, Q = np.where(ok, I[r_, src], -1), np.where(ok, D[r_, src], 1e6).astype(np.float32), N[r_, src], Q[r_, src]
    m = I >= 0; L = np.array(light) / np.linalg.norm(light); l = N @ L.astype(np.float32); a = np.arctan2(Q[..., 0], Q[..., 2]); jit = .07 * np.sin(Q[..., 1] * .021 + a * 5) + .03 * np.sin(Q[..., 1] * .017 - a * 6); l = l + jit
    names = list(dict.fromkeys(B.c)); ci = np.array([names.index(c) for c in B.c] + [0]); K = ci[I]; T = np.array([pal[n] for n in names], np.float32); tone = (l < .34).astype(int) + (l < -.02).astype(int)
    if folds is not None: tone = np.minimum(2, tone + folds(Q, a, K, names))
    c = T[K, tone]
    if tex is not None: c = tex(c, Q, a, K, tone, names, x0 + np.arange(w * ss) * st, y0 + np.arange(h * ss) * st)
    e = np.zeros(m.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        J = np.roll(I, (-dy, -dx), (0, 1)); DD = np.abs(np.roll(D, (-dy, -dx), (0, 1)) - D); KK = np.roll(K, (-dy, -dx), (0, 1)); nd = (np.roll(N, (-dy, -dx), (0, 1)) * N).sum(2); e |= ((J < 0) != (I < 0)) | (m & (J >= 0) & ((KK != K) | (DD > 9 * st + 6) | (nd < .55)))
    r = ink / s * ss / 2; k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, int(r * 2) | 1),) * 2); e = cv2.dilate(e.astype(np.uint8), k) > 0; e[-3:] &= m[-3:]; e[-3:] = 0; e[:3] = 0; c[e] = inkc; A = (m | e).astype(np.float32); o = np.dstack([c * A[..., None], A]); return cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA)
