"""hand.py: one hand modelled over Grok's own drawing of it (Herrin circle, frame 217): palm, four separate fingers, thumb.
Hand space: x = towards the thumb, y = towards the fingertips, z = out of the back of the hand. Units are the rig's."""
import numpy as np, cv2, numba as nb; from scipy import ndimage as ndi; from skimage import measure; from scipy.interpolate import PchipInterpolator
K_ = 1.09; CX, CY = 37., 14.                     # the drawing is that much nearer than the body's middle; its wrist centre
def g(x, y): return (np.array(x) - CX) / K_, (np.array(y) - CY) / K_
# per finger: x and y of knuckle, middle joint, end joint, tip; thickness there; z of the knuckle
FG = [dict(x=(64.5, 67, 67.5, 68), y=(60, 90, 108, 127), r=(7.6, 7.3, 6.7, 5.7), z=(.5, 1.2, .2, -1.6)), dict(x=(48.5, 49.5, 50, 50), y=(61, 95, 116, 134), r=(7.8, 7.5, 6.9, 5.8), z=(1.4, 2.2, 1., -1.)),
      dict(x=(32.5, 32.3, 33, 34), y=(61, 94, 113, 127), r=(7.4, 7.0, 6.4, 5.4), z=(.8, 1.4, .2, -1.6)), dict(x=(18, 17, 17.7, 19.5), y=(60, 89, 104, 114.5), r=(6.8, 6.2, 5.6, 4.9), z=(-1., -.8, -1.8, -3.2))]
TH = dict(x=(58, 71, 80.5, 85.5), y=(24, 45, 71, 98), r=(10.5, 9.2, 7.9, 6.2), z=(-6, -9.5, -13, -14))
def line(f, n=40):
    x, y = g(f['x'], f['y']); s = np.linspace(0, 3, n); c = lambda v: np.interp(s, range(4), v); r = np.array(f['r']) / K_; C = np.stack([c(x), c(y), c(np.array(f['z']) / K_)], 1); rr = c(r); C[:, :] = ndi.gaussian_filter1d(C, 1.2, axis=0, mode='nearest')
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; mid = L[np.argmin(np.abs(s - 1))]; rr = rr * (1 - .07 * np.exp(-((s - .55) / .3) ** 2) - .07 * np.exp(-((s - 1.55) / .3) ** 2)); keep = L < L[-1] - rr[-1]; return C[keep], rr[keep]
@nb.njit(parallel=True, fastmath=True)
def tube(P, C, R, flat):
    o = np.zeros(len(P), np.float32)
    for i in nb.prange(len(P)):
        b = 1e9
        for j in range(len(C)): b = min(b, ((P[i, 0] - C[j, 0]) ** 2 + (P[i, 1] - C[j, 1]) ** 2 + ((P[i, 2] - C[j, 2]) * flat) ** 2) ** .5 - R[j])
        o[i] = b
    return o
def smin(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k * .25
def make(st=.9):
    X, Y, Z = np.arange(-38, 60, st), np.arange(-22, 118, st), np.arange(-32, 20, st); G = np.stack(np.meshgrid(X, Y, Z, indexing='ij'), -1); P = G.reshape(-1, 3).astype(np.float32); T = lambda C, R, f=1.: tube(P, np.asarray(C, np.float32), np.asarray(R, np.float32), f)
    ln = [line(f) for f in FG]; F = [T(*l) for l in ln]; th = T(*line(TH))
    # palm: a bone from the wrist to each knuckle, the ball of the thumb, the heel of the hand
    pm = None; q = np.linspace(0, 1, 30)[:, None]
    for f, xw in zip(FG, (12, 4.5, -4, -12)):
        x, y = g(f['x'][0], f['y'][0]); a, b = np.array([xw, 6., -.5]), np.array([x, y, f['z'][0] / K_]); d = T(a * (1 - q) + b * q, np.interp(q[:, 0], [0, .6, 1], [10.5, 9.0, f['r'][0] / K_ + .7]), 1.02); pm = d if pm is None else smin(pm, d, 7)
    wr = np.stack([np.linspace(-7.6, 7.6, 19), np.zeros(19), np.zeros(19)], 1); wr = np.concatenate([wr + [0, y, 0] for y in np.arange(-26, 14, 2.)]); d = T(wr, np.full(len(wr), 12.4), .76); pm = smin(pm, d, 8)
    x, y = g([57, 66], [28, 48]); d = T(np.stack([np.linspace(x[0], x[1], 20), np.linspace(y[0], y[1], 20), np.full(20, -7.5)], 1), np.linspace(10, 8.5, 20)); pm = smin(pm, d, 9); x, y = g([21, 18], [28, 50]); d = T(np.stack([np.linspace(x[0], x[1], 20), np.linspace(y[0], y[1], 20), np.full(20, -5.)], 1), np.linspace(9, 8, 20)); pm = smin(pm, d, 9)
    al = pm.copy()
    for d in F: al = np.minimum(al, smin(pm, d, 5.))
    al = np.minimum(al, smin(pm, th, 9.)); vol = ndi.gaussian_filter(al.reshape(G.shape[:3]), .5); v, f, n, _ = measure.marching_cubes(-vol, 0., spacing=(st,) * 3); v += [X[0], Y[0], Z[0]]; tk = 1 - .17 * np.clip((-9 - v[:, 1]) / 11, 0, 1) ** 2; v[:, 0] *= tk; v[:, 2] *= tk; f = f[:, ::-1]
    D = np.stack([tube(v.astype(np.float32), l[0].astype(np.float32), l[1].astype(np.float32), 1.) for l in ln + [line(TH)]], 1); return v.astype(np.float32), f.astype(np.int32), D
sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def weights(v, D):
    """-> hand, fore, finger root/middle/end, thumb/thumb end; and which digit each point belongs to (0 palm, 1-4, 5)."""
    w = np.zeros((len(v), 7), np.float32); own = D.argmin(1); y = v[:, 1]; w[:, 1] = 1 - sm(-14, 4, y); w[:, 0] = 1 - w[:, 1]; dg = np.zeros(len(v), int)
    for i, f in enumerate(FG):
        yy = g(0, f['y'])[1]; k = own == i; a, b, c = sm(yy[0] - 7, yy[0] + 7, y), sm(yy[1] - 5, yy[1] + 5, y), sm(yy[2] - 4, yy[2] + 4, y); w[k, 0] *= (1 - a)[k]; w[k, 2] = (a * (1 - b))[k]; w[k, 3] = (b * (1 - c))[k]; w[k, 4] = (b * c)[k]; dg[k & (y > yy[0] + 6)] = i + 1
    k = own == 4; tx, ty = g(TH['x'], TH['y']); ax = np.array([tx[2] - tx[0], ty[2] - ty[0]]); L = np.linalg.norm(ax); s = ((v[:, 0] - tx[0]) * ax[0] + (v[:, 1] - ty[0]) * ax[1]) / L; s1 = np.hypot(tx[1] - tx[0], ty[1] - ty[0]); near = np.clip(1 - (D[:, 4] - 0) / 9, 0, 1); a = sm(s1 - 16, s1 + 6, s) * near * (D[:, 4] < D[:, :4].min(1) + 1.); b = sm(L - 4, L + 5, s) * (own == 4); w[:, 0] *= 1 - a; w[:, 2:5] *= (1 - a)[:, None]; w[:, 5] = a * (1 - b); w[:, 6] = a * b; dg[(own == 4) & (s > s1 + 6)] = 5; w /= w.sum(1, keepdims=True); return w, dg
UPS = 3; CW, CH = 112, 150
def chart():
    """Back of the hand: Grok's drawing with the ink round it filled in. Palm side: plain skin with drawn creases, mine."""
    a = cv2.imread('/home/user/forge/up8/0217.png')[511 - 10:511 - 10 + CH, 321:321 + CW]; l = a.astype(np.float32) @ np.float32([.114, .587, .299]); r = a[..., 2].astype(int) - a[..., 0]
    k = ndi.binary_fill_holes((l > 58) & (r > 27)); lb, _ = ndi.label(k); m = np.zeros((CH, CW), np.uint8); [cv2.polylines(m, [np.int32(np.stack([f['x'], np.array(f['y']) + 10 - np.array([0, 0, 0, 3])], 1))], False, 255, 7) for f in FG + [TH]]; k = np.isin(lb, np.unique(lb[m > 0])[1:]); k = ndi.binary_fill_holes(k | ((m > 0) & (l > 50))); k = ndi.binary_erosion(np.pad(k, ((3, 0), (0, 0)), mode='edge'), iterations=2)[3:]; k &= ~((l < 84) & (ndi.distance_transform_edt(np.pad(k, ((9, 0), (0, 0)), mode='edge'))[9:] < 4) & (np.mgrid[:CH, :CW][1] > 45)); k[50:62, 70:80] &= l[50:62, 70:80] > 90; hole = ~k; hole[:6] = hole[6]
    big = cv2.resize(a, None, fx=UPS, fy=UPS, interpolation=cv2.INTER_CUBIC); hb = cv2.resize(hole.astype(np.uint8), None, fx=UPS, fy=UPS, interpolation=0); _, lab = ndi.distance_transform_edt(hb, return_indices=True); fil = big[lab[0], lab[1]]; soft = cv2.GaussianBlur(fil, (0, 0), 4); d = ndi.distance_transform_edt(hb)[..., None]; pv = np.median(a[(~hole) & (l > 105)], 0); base = np.float32(pv); t = np.clip(d / 5., 0, 1); back = np.where(d > 0, soft * (1 - t) + base * t, big).astype(np.uint8); p = np.ones((CH * UPS, CW * UPS, 3), np.float32) * base * [.72, .74, .77]; ink = np.zeros((CH * UPS, CW * UPS), np.uint8); sh = ink.copy(); q = lambda pts, i, t: cv2.polylines(i, [np.int32(np.round((np.float32(pts) + [0, 10]) * UPS * 16))], False, 255, t, cv2.LINE_AA, 4)
    def cur(pts, i, t): x = np.float32(pts); s = np.linspace(0, len(x) - 1, 40); q(np.stack([PchipInterpolator(range(len(x)), x[:, k])(s) for k in (0, 1)], 1), i, t)
    cur([(74, 46), (62, 44), (54, 34), (51, 20), (50, 12)], ink, 3); cur([(74, 50), (56, 50), (38, 44), (24, 46)], ink, 3); cur([(12, 54), (28, 57), (42, 55), (54, 60)], ink, 3); cur([(30, 24), (34, 34), (30, 42)], ink, 2); cur([(74, 40), (60, 41), (53, 32), (50, 18)], sh, 20)
    for f in FG:
        for j, k in ((0, 9), (1, 0), (2, 0)): x, y, r_ = f['x'][j], f['y'][j] + k, f['r'][j]; cur([(x - r_ * .8, y - .5), (x, y + 1.2), (x + r_ * .8, y - .5)], ink, 2); 0 and cur([(x - r_ * .7, y + 2.4), (x + r_ * .7, y + 2.6)], ink, 1)
    s = cv2.GaussianBlur(sh, (0, 0), 1.2)[..., None] / 255.; p *= 1 - .16 * s; i_ = cv2.GaussianBlur(ink, (0, 0), .8)[..., None] / 255.; p = p * (1 - .5 * i_); return back, p.clip(0, 255).astype(np.uint8)
def uv(v): return np.stack([(v[:, 0] * K_ + CX) * UPS, (v[:, 1] * K_ + CY + 10) * UPS], 1)
if __name__ == '__main__':
    b, p = chart(); v, f, D = make(); w, dg = weights(v, D); print(len(v), len(f), v.min(0), v.max(0)); q = np.hstack([cv2.resize(cv2.imread('/home/user/forge/up8/0217.png')[501:501 + CH, 321:321 + CW], None, fx=UPS, fy=UPS), b, p]); m = q.copy()
    for t in f[::3]: cv2.polylines(m[:, CW * UPS:], [np.int32(uv(v[t]))], True, (255, 0, 255), 1)
    cv2.imwrite('/tmp/ch.png', np.hstack([q, m[:, CW * UPS:2 * CW * UPS]]))

