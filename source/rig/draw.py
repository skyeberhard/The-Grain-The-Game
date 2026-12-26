"""draw.py: pose the body and paint every pixel from the Grok drawing that saw that spot from the nearest side."""
import sys; sys.path[:0] = ['/home/user/forge/walk']; import numpy as np, cv2, math, numba as nb, cards as K, os; from body3 import J, side, BONES, I, ss, WHO, HERE; import body3 as B3
T, A, F, DC, YC = B3.T, B3.A, B3.F, B3.DC, B3.YC; B = {b: i for i, b in enumerate(BONES)}; CLIP = dict(herrin=8, thomas=10, corra=6)[WHO]; ROWS = dict(herrin=268, thomas=262, corra=350)[WHO]
if WHO == 'herrin': R_ = np.load('/home/user/forge/rig/rig.npz'); V0, FA, WT, PART, O, GS = (R_[k] for k in ('v', 'f', 'w', 'part', 'o', 'gs')); dom = WT.argmax(1); GRP = np.select([PART == 1, PART == 2, PART == 3, np.isin(dom, [B['Larm'], B['Lfore'], B['Lhand']]), np.isin(dom, [B['Rarm'], B['Rfore'], B['Rhand']]), dom == 4], [2, 3, 4, 5, 6, 7], 1).astype(np.int32)
VW = np.arange(0, len(F), 2); W, H = (784, 1168) if WHO == 'corra' else (768, 1152)
@nb.njit(fastmath=True)
def raster(P, D, F, w, h, back):          # P: screen xy per vertex, D: depth to viewer. -> triangle id and barycentrics
    z = np.full((h, w), -1e9, np.float32); t = np.full((h, w), -1, np.int32); b = np.zeros((h, w, 2), np.float32)
    for i in range(len(F)):
        a, c, e = F[i]; x0, y0 = P[a]; x1, y1 = P[c]; x2, y2 = P[e]; q = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if q == 0 or (q > 0) == back and False: continue
        lx, hx = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, w - 1); ly, hy = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, h - 1)
        for y in range(ly, hy + 1):
            for x in range(lx, hx + 1):
                u = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / q; v = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / q
                if u >= -1e-4 and v >= -1e-4 and u + v <= 1.0001:
                    d = D[a] + u * (D[c] - D[a]) + v * (D[e] - D[a])
                    if d > z[y, x]: z[y, x] = d; t[y, x] = i; b[y, x, 0] = u; b[y, x, 1] = v
    return z, t, b
def cam(V, th, ax, yc=YC, dc=DC): t = math.radians(th); c, s = math.cos(t), math.sin(t); d = V[:, 0] * s + V[:, 2] * c; k = 1 + d / dc; return np.stack([ax + (V[:, 0] * c - V[:, 2] * s) * k, yc + (V[:, 1] - yc) * k], 1), d
def drawing(f): return getattr(K, WHO)(K.raw(CLIP, int(f)), int(f))
def keep(q, th):
    """Head and collar fade out into the body's own cloth; only long hair hangs lower."""
    y0, y1 = dict(thomas=(226, 246), corra=(222, 242))[WHO]; y = np.arange(len(q))[:, None]; k = np.clip((y1 - y) / (y1 - y0), 0, 1) * np.ones(q.shape[1])
    if WHO == 'corra': c = cv2.GaussianBlur(q[..., :3], (0, 0), 1.6) / (cv2.GaussianBlur(q[..., 3], (0, 0), 1.6)[..., None] + .02); r, g_, b_ = c[..., 2], c[..., 1], c[..., 0]; hair = np.clip((r / (b_ + .012) - 1.22) / .2, 0, 1) * np.clip((r / (g_ + .008) - 1.05) / .1, 0, 1) * np.clip((.42 - r) / .06, 0, 1); hair = cv2.GaussianBlur(hair.astype(np.float32), (0, 0), 1.); n_, lb, st, _ = cv2.connectedComponentsWithStats((cv2.erode(hair, np.ones((5, 5), np.uint8)) > .4).astype(np.uint8)); big = np.isin(lb, [i for i in range(1, n_) if st[i, 4] > 900]).astype(np.uint8); hair = hair * cv2.GaussianBlur(cv2.dilate(big, np.ones((25, 25), np.uint8)).astype(np.float32), (0, 0), 2) * (abs((th + 180) % 360 - 180) > 50); k = np.maximum(k, hair * np.clip((345 - y) / 20, 0, 1))
    return k[..., None]
def heads():
    """The top of every other drawing: head, hair and whatever stands beside them."""
    p = HERE + 'heads.npz'
    if os.path.exists(p): return np.load(p)['img']
    o = []
    for i in VW: q = drawing(F[i])[:ROWS]; k = keep(q, T[i]) if WHO != 'herrin' else 1.; al = q[..., 3:]; o.append((np.dstack([np.where(al > .3, q[..., :3] / np.maximum(al, .3), 0), al * k]).clip(0, 1) * 255 + .5).astype(np.uint8))
    np.savez(p, img=np.stack(o)); return np.stack(o)
def prep():
    p = '/home/user/forge/rig/views.npz'
    if os.path.exists(p): d = np.load(p); return d['img'], d['dep'], d['grp']
    img, dep, grp = [], [], []
    for i in VW:
        q = K.herrin(K.raw(8, int(F[i])), int(F[i])); al = q[..., 3:]; im = np.where(al > .3, q[..., :3] / np.maximum(al, .3), 0); m = (al[..., 0] > .5).astype(np.uint8); fill = im.astype(np.float32); img.append((np.dstack([fill, al]).clip(0, 1) * 255 + .5).astype(np.uint8)); P, D = cam(V0, T[i], A[i]); z, t, b = raster(P / 2, D, FA, W // 2, H // 2, False); dep.append(z.astype(np.float32)); grp.append(np.where(t >= 0, GRP[FA[np.maximum(t, 0), 0]], 0).astype(np.uint8))
    r = tuple(np.stack(v) for v in (img, dep, grp)); np.savez(p, img=r[0], dep=r[1], grp=r[2]); return r
@nb.njit(parallel=True, fastmath=True)
def paint(t, b, F, V0, GRP, LX, LZ, IMG, DEP, G, TH, AX, DC, YC, tol, cut):
    h, w = t.shape; out = np.zeros((h, w, 4), np.float32); src = np.full((h, w), -1, np.int32); n = len(TH); c, s = np.cos(TH * np.pi / 180), np.sin(TH * np.pi / 180)
    for y in nb.prange(h):
        for x in range(w):
            i = t[y, x]
            if i < 0: continue
            f = F[i]; u, v = b[y, x]; q = 1 - u - v; p = V0[f[0]] * q + V0[f[1]] * u + V0[f[2]] * v; g = GRP[f[0]]; a = math.atan2(LX[f[0]] * q + LX[f[1]] * u + LX[f[2]] * v, LZ[f[0]] * q + LZ[f[1]] * u + LZ[f[2]] * v) * 180 / math.pi % 360
            k0 = 0; bd = 1e9
            for j in range(n):
                e = abs(TH[j] - a); e = min(e, 360 - e)
                if e < bd: bd = e; k0 = j
            done = False
            for st in range(0, 58):
                for sg in (1, -1):
                    if st == 0 and sg < 0: continue
                    j = (k0 + sg * st) % n; dd = p[0] * s[j] + p[2] * c[j]; kk = 1 + dd / DC; uu = AX[j] + (p[0] * c[j] - p[2] * s[j]) * kk; vv = YC + (p[1] - YC) * kk; iu, iv = int(uu), int(vv)
                    if iu < 1 or iv < 1 or iu > 765 or iv > 1149: continue
                    hu, hv = min(int(uu / 2 + .5), 383), min(int(vv / 2 + .5), 575); gg = G[j, hv, hu]
                    if gg != 0 and gg != g and DEP[j, hv, hu] > dd - 2: continue
                    if gg == g and DEP[j, hv, hu] > dd + tol: continue
                    fu, fv = uu - iu, vv - iv; al = 0.; col = np.zeros(3)
                    for (ox, oy, ww) in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)), (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
                        aa = IMG[j, iv + oy, iu + ox, 3] / 255. * ww; al += aa
                        for m in range(3): col[m] += IMG[j, iv + oy, iu + ox, m] / 255. * aa
                    if st == 0 and al < cut: out[y, x, 3] = al; src[y, x] = -2; done = True; break
                    if al < .7 and st > 0: continue
                    for m in range(3): out[y, x, m] = col[m] / max(al, 1e-3)
                    out[y, x, 3] = al; src[y, x] = st; done = True; break
                if done: break
            if not done: src[y, x] = -3; out[y, x, 3] = 1
    return out, src
def rot(ax, d): a = math.radians(d); c, s = math.cos(a), math.sin(a); return np.array({'x': [[1, 0, 0], [0, c, -s], [0, s, c]], 'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]], 'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[ax], float)
def skeleton(p):
    """Joint turns -> a 4x4 per bone. y points down. Swing 'x': positive brings the limb forward."""
    M = {}; g = lambda k: p.get(k, (0, 0, 0)); L = lambda e: rot('x', e[0]) @ rot('y', e[1]) @ rot('z', e[2])
    def put(b, par, j, e): R, t = M[par] if par else (np.eye(3), np.zeros(3)); j = np.array(j, float); R2 = R @ L(e); M[b] = (R2, R @ j + t - R2 @ j)
    put('pelvis', None, J['pelvis'], g('pelvis')); M['pelvis'] = (M['pelvis'][0], M['pelvis'][1] + np.array(p.get('move', (0, 0, 0)), float)); put('spine', 'pelvis', J['waist'], g('spine')); put('chest', 'spine', J['chest'], g('chest')); put('neck', 'chest', J['neck'], g('neck')); put('head', 'neck', J['head'], g('head'))
    for n, s in (('L', 1), ('R', -1)):
        z = lambda k: (g(n + k)[0], g(n + k)[1] * s, g(n + k)[2] * s)
        put(n + 'arm', 'chest', side('sh', s), z('arm')); put(n + 'fore', n + 'arm', side('el', s), z('fore')); put(n + 'hand', n + 'fore', side('wr', s), z('hand')); put(n + 'thigh', 'pelvis', side('hip', s), z('thigh')); put(n + 'shin', n + 'thigh', side('knee', s), z('shin')); put(n + 'foot', n + 'shin', side('ankle', s), z('foot'))
    return M
def skin(M):
    R = np.stack([M[b][0] for b in BONES]); t = np.stack([M[b][1] for b in BONES]); RB = np.einsum('vb,bij->vij', WT, R); V = np.einsum('vij,vj->vi', RB, V0) + WT @ t; return V, RB
def apron(V, RB, M, prev=None):
    """Hang the sheet: a thigh that comes forward pushes it out, nothing pulls it back."""
    n, m = GS; a = slice(O[3], O[4]); P = V[a].reshape(n, m, 3).copy(); Rst = V0[a].reshape(n, m, 3); Rp, tp = M['pelvis']; out = np.zeros((n, m)); push = np.zeros((n, m, 3))
    for s, k in ((1, 'L'), (-1, 'R')):
        hp, kn = side('hip', s), side('knee', s); Rt, tt = M[k + 'thigh']; h0, k0 = Rp @ hp + tp, Rp @ kn + tp; k1 = Rt @ kn + tt; u = np.clip((P[..., 1] - h0[1]) / (k0[1] - h0[1]), 0, 1.15); dz = np.maximum((k1[2] - k0[2]) * u, 0); w = np.exp(-((P[..., 0] - (h0[0] + (k1[0] - h0[0]) * u)) / 88) ** 2); push[..., 2] = np.maximum(push[..., 2], dz * w * np.clip((Rst[..., 2] + 60) / 90, 0, 1))
        side_ = np.clip(Rst[..., 0] * s / 110, 0, 1); push[..., 0] += s * np.abs(dz) * .06 * side_
    from scipy.ndimage import gaussian_filter as gf
    push = np.dstack([gf(push[..., i], (1.5, 5), mode='nearest') for i in range(3)]); P += push; P[..., 1] -= (push[..., 2] ** 2) / 900.; V[a] = P.reshape(-1, 3); return V
def render(pose, th, scale=1., w=900, h=1200, ax=None, base=None, yc=YC, cut=.5, dbg=False, tol=16):
    global IM
    if 'IM' not in globals(): IM = prep()
    M = skeleton(pose); V, RB = skin(M); V = apron(V, RB, M); P, D = cam(V, th, 0.); ax = w / 2 if ax is None else ax; P = P * [scale, scale] + [ax, 0 if base is None else base]
    t = math.radians(th); view = np.array([math.sin(t), 0, math.cos(t)]); loc = np.einsum('vji,j->vi', RB, view); z, tri, b = raster(P, D, FA, w, h, False); im, src = paint(tri, b, FA, V0, GRP, loc[:, 0], loc[:, 2], *IM, T[VW], A[VW], DC, YC, tol, cut); return im, src, z, tri, V
if __name__ == '__main__':
    import time; t0 = time.time(); r = []
    for a in (0, 35, 90, 140, 180, 270): im, src, z, tri, V = render({}, a, w=700, h=1130); bg = np.float32([.75, .62, .7]); al = im[..., 3:]; o = im[..., :3] * al + bg * (1 - al); o = np.where((src == -3)[..., None], np.float32([0, 0, 1]), o); r.append(o[30:1110]); print(a, (src == -3).sum(), (src > 6).mean(), round(time.time() - t0, 1), flush=True)
    cv2.imwrite('/tmp/rest.png', np.hstack(r) * 255)
