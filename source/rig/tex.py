"""tex.py: every part's own flat picture, each spot taken from the drawing that faces it best."""
from parts import *; from draw import raster, cam; import cards as K, sys; from draw import CLIP, W as IW, H as IH; from body3 import WHO, HERE
KEY = [int(np.argmin(np.abs((T - a + 180) % 360 - 180))) for a in range(0, 360, 15)]; TS = 1.42
def views(ps):
    V = np.concatenate([p['P'].reshape(-1, 3) for p in ps]); off = np.cumsum([0] + [p['P'].shape[0] * p['P'].shape[1] for p in ps]); FA = np.concatenate([tris(p) + k for p, k in zip(ps, off)]); IDf = np.concatenate([np.full(len(tris(p)), i) for i, p in enumerate(ps)]); R = []
    for j in KEY:
        f = int(F[j]); q = K.raw(CLIP, f); q = q if WHO == 'corra' else getattr(K, WHO)(q, f); al = q[..., 3]
        if WHO == 'corra' and abs((T[j] + 180) % 360 - 180) > 27: gq = cv2.dilate((cv2.GaussianBlur(((q[..., 1] - q[..., 0] > .06) & (q[..., 2] - q[..., 0] < .15)).astype(np.float32), (0, 0), 3) > .25).astype(np.uint8), np.ones((47, 21), np.uint8)); gq[:230] = 0; gq[380:] = 0; q = q.copy(); q[..., :3] = cv2.inpaint((q[..., :3].clip(0, 1) * 255).astype(np.uint8), gq, 7, cv2.INPAINT_TELEA).astype(np.float32) / 255
        if WHO == 'corra': c_ = cv2.GaussianBlur(q[..., :3], (0, 0), 1.2) / (cv2.GaussianBlur(al, (0, 0), 1.2)[..., None] + .02); hr = ((c_[..., 2] > 1.38 * c_[..., 0]) & (c_[..., 2] > 1.12 * c_[..., 1]) & (c_[..., 2] < .40) & (al > .3)).astype(np.uint8); hr[400:] = 0; hr[:150] = 0; hr = cv2.dilate(cv2.morphologyEx(hr, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), np.ones((11, 11), np.uint8)) * (al > .3).astype(np.uint8); q = q.copy(); q[..., :3] = cv2.inpaint((q[..., :3].clip(0, 1) * 255).astype(np.uint8), hr, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255 if abs((T[j] + 180) % 360 - 180) > 27 else q[..., :3]
        im = np.where(al[..., None] > .3, q[..., :3] / np.maximum(al[..., None], .3), 0).astype(np.float32); w = (al > .9).astype(np.float32); l = im @ K.Lw; bl = cv2.GaussianBlur(l * w, (0, 0), 5) / (cv2.GaussianBlur(w, (0, 0), 5) + 1e-3); inn = cv2.erode((al > .97).astype(np.uint8), np.ones((5, 5), np.uint8)); Pq, D = cam(V, T[j], A[j]); z, t, b = raster(Pq, D, FA, IW, IH, False); R.append((im, bl.astype(np.float32), inn.astype(np.float32), z, np.where(t >= 0, IDf[np.maximum(t, 0)], -1), T[j], A[j], cv2.GaussianBlur(((im[..., 2] - im[..., 0]) > .115).astype(np.float32), (0, 0), 1.2)))
    return R
def up(P, h, w, op):
    if not op: P = np.concatenate([P, P[:, :1]], 1)
    y = np.linspace(0, P.shape[0] - 1, h, dtype=np.float32)[:, None].repeat(w, 1); x = (np.linspace(0, P.shape[1] - 1, w, dtype=np.float32) if op else np.arange(w, dtype=np.float32) / w * (P.shape[1] - 1))[None].repeat(h, 0); return np.dstack([cv2.remap(P[..., i].astype(np.float32), x, y, 1) for i in range(3)])
def bake(p, i, R, names):
    op = p.get('open', False); P = p['P']; L = np.linalg.norm(np.diff(P, axis=0), axis=2).sum(0).mean(); c = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1).max(); h, w = int(L * TS), int(c * TS); Q = up(P, h, w, op); N = up(normals(P, op), h, w, op); N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-6
    cen = P.mean(1).mean(0); sg = np.sign((N * (Q - Q.mean(1, keepdims=True) if not op else Q - np.array([0, 0, -4]) * 1 - Q * [0, 1, 0])).sum(2).mean()); N = N * sg; md = 'nearest' if op else 'wrap'; SC, CO = [], []
    same = {i} | {k for k, n in enumerate(names) if (p['name'] == 'trunk' and n == 'apron') or (p['name'] == 'apron' and n == 'trunk') or (p['cls'] == 'arm' and n == p['name'][0] + ' cuff') or (p['cls'] == 'skin' and n == p['name'][0] + ' hand') or (WHO != 'herrin' and {n[2:] or n, p['name'][2:]} == {'unk', 'arm'})}
    for im, bl, inn, z, t, th, ax, sknn in R:
        q, d = cam(Q.reshape(-1, 3), th, ax); u, v = (q[:, k].reshape(h, w).astype(np.float32) for k in (0, 1)); d = d.reshape(h, w); g = lambda m, f=1: cv2.remap(m, u, v, f); tr = math.radians(th); face = N[..., 0] * math.sin(tr) + N[..., 2] * math.cos(tr); zz_ = g(z.astype(np.float32), 0); tt = g(t.astype(np.float32), 0).astype(int); near = cv2.erode(np.isin(t, list(same)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32); vis = (d > zz_ - 7) & np.isin(tt, list(same))
        if p['name'] == 'trunk': vis |= (tt == names.index('head')) & (WHO == 'herrin') & (d > zz_ - 60) & (Q[..., 1] > np.where(np.abs(Q[..., 0]) < 48, 219, np.where(face > 0, 196, 190)))
        b = g(bl); inside = g(inn) > .5
        if p['cls'] == 'arm': ok = (b > .27) & (np.arange(h)[:, None] > h * .20)
        elif p['cls'] == 'dark': ok = b < .30
        elif p['cls'] == 'trunk': ok = np.where((np.abs(Q[..., 0]) < 78) & (Q[..., 1] < 268), True, b < np.where((np.abs(Q[..., 0]) > 88) & (Q[..., 1] < 432), .17, .28))
        else: ok = np.ones_like(vis)
        if WHO != 'herrin': sk = g(sknn) > .5; ok = sk if p['cls'] == 'skin' else ~sk
        if WHO != 'herrin' and p['name'] == 'trunk': thr = (np.abs(Q[..., 0]) < 50) & (Q[..., 1] < dict(corra=345, thomas=250)[WHO]) & (Q[..., 2] > 0); ok = ok | thr; vis |= thr & (tt == names.index('head')) & (d > zz_ - 60) & (Q[..., 1] > 212)
        if WHO != 'herrin' and p['cls'] == 'arm': ok = ok & ((np.abs(Q[..., 0]) > dict(thomas=108, corra=84)[WHO]) | (Q[..., 1] > 300)) & ((b > dict(thomas=.13, corra=.2)[WHO]) | (np.arange(h)[:, None] > h * .3))
        bonus = {0: .34, 90: .16, 180: .34, 270: .16}.get(int(round(th / 15.) * 15) % 360, 0.) if p['cls'] in ('trunk', 'head') or p['name'] == 'apron' else ({0: .7, 90: .7, 180: .7, 270: .7} if p['cls'] == 'arm' else {0: .2, 90: .3, 180: .2, 270: .3}).get(int(round(th / 15.) * 15) % 360, 0.); s = np.where(vis & ok & inside & (face > .12), face + bonus * (face > .4) + .10 * (g(near) > .5), 0.); SC.append(s.astype(np.float32)); CO.append(g(im))
        if WHO != 'herrin' and p['name'] == 'trunk' and min(abs((th - k + 180) % 360 - 180) for k in (0, 90, 180, 270)) > 6: SC[-1] *= .04
        if WHO != 'herrin' and p['name'] == 'trunk' and min(abs((th - k + 180) % 360 - 180) for k in (90, 270)) < 6: SC[-1] *= np.interp(Q[..., 1], [340, 370], [.45, 1]).astype(np.float32)
    SC = np.stack(SC); has = SC.max(0) > 0; sm = np.stack([ndi.gaussian_filter(s, (7, 7), mode=('nearest', md)) for s in SC]); sm = np.where(SC > 0, sm + .15 * SC, 0); lab = sm.argmax(0); W = np.stack([ndi.gaussian_filter((lab == k).astype(np.float32) * has, 2.2, mode=('nearest', md)) * (SC[k] > 0) for k in range(len(SC))]); tot = W.sum(0); col = np.einsum('khw,khwc->hwc', W, np.stack(CO)) / np.maximum(tot, 1e-4)[..., None]
    hole = tot < .02; h2 = np.concatenate([hole] * 3, 1) if not op else hole; h2 = cv2.dilate(h2.astype(np.uint8), np.ones((9, 9), np.uint8)) if hole.mean() > .02 else h2.astype(np.uint8); x = np.concatenate([col] * 3, 1) if not op else col; x = plain(x, h2 > 0, h, w, p) if p['cls'] == 'arm' and WHO == 'herrin' else mirror(x, h2 > 0); r = (x * 255).clip(0, 255).astype(np.uint8); r = r[:, w:2 * w] if not op else r; return r, hole
def plain(x, hole, h, w, p):
    """The inside of a sleeve, which no drawing shows: its own two flat tones and a few drawn folds."""
    x = x.copy(); n = x.shape[1]; hole = hole | (np.arange(h)[:, None] < h * .20); y20 = int(h * .20) + 12; f = np.zeros_like(x); ok = ~hole
    for i in range(h):
        k = np.where(ok[max(i, y20)])[0]; r = x[max(i, y20)]
        if len(k) < 30: f[i] = f[i - 1]; continue
        e = np.diff(np.r_[0, (~ok[max(i, y20)]).astype(np.int8), 0]); f[i] = r
        for s0, e0 in zip(np.where(e == 1)[0], np.where(e == -1)[0]):
            a = np.median(r[k[(k < s0) & (k > s0 - 26)]], 0) if ((k < s0) & (k > s0 - 26)).any() else None; b = np.median(r[k[(k >= e0) & (k < e0 + 26)]], 0) if ((k >= e0) & (k < e0 + 26)).any() else None; a = b if a is None else a; b = a if b is None else b
            if a is None: a = b = np.median(r[k], 0)
            t = np.clip((np.arange(s0, e0) - s0) / max(1, e0 - s0) * 2.4 - .7, 0, 1)[:, None]; f[i, s0:e0] = a * (1 - t) + b * t
    f = ndi.gaussian_filter1d(f, 5, axis=0); near = np.clip(ndi.distance_transform_edt(ok) / 5., 0, 1)[..., None]; g = ndi.gaussian_filter((~ok).astype(np.float32), 2.5)[..., None]; o = np.where(ok[..., None], x * (1 - g * (1 - near)) + f * g * (1 - near), f); ink = np.zeros((h, n), np.uint8); rg = np.random.default_rng(5)
    for c0 in range(-w, 2 * w, w):
        for j in range(9):
            c, r0 = rg.uniform(0, w), rg.uniform(.02, .34) * h; L_, dx = rg.uniform(34, 80), rg.uniform(-26, 26); u = np.linspace(0, 1, 24); q = np.stack([c0 + w + c + dx * u + 6 * np.sin(u * 3), r0 + L_ * u], 1)
            for a, b, t in zip(q[:-1], q[1:], u): cv2.line(ink, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, 2 if .2 < t < .75 else 1, cv2.LINE_AA)
        rg = np.random.default_rng(5)
    ink = ndi.gaussian_filter(ink.astype(np.float32) / 255, .6) * ndi.gaussian_filter((~ok).astype(np.float32), 3); o = o * (1 - .55 * ink[..., None]); c0, c1 = int(np.interp(206, [-54, -54 + 4 * (p['P'].shape[0] - 1)], [0, h])), int(np.interp(190, [-54, -54 + 4 * (p['P'].shape[0] - 1)], [0, h])); o[c1:c0] = o[2 * c0 - c1 - 1:c0 - 1:-1]; return o
def mirror(x, h):
    """Cloth nobody drew: carry on from the nearest drawn edge, folded back on itself, along the row and then along the column."""
    for ax in (1, 0):
        x = x if ax else x.transpose(1, 0, 2); h = h if ax else h.T; n = h.shape[1]; x = x.copy(); h = h.copy()
        for i in range(len(h)):
            k = np.where(~h[i])[0]
            if len(k) < 24 or len(k) == n: continue
            e = np.diff(np.r_[0, h[i].astype(np.int8), 0]); S_, E_ = np.where(e == 1)[0], np.where(e == -1)[0]
            for s0, e0 in zip(S_, E_):
                if e0 - s0 > (n * .28 if ax else n * .9): 
                    if ax: continue
                q = np.arange(s0, e0); lft = k[k < s0]; rgt = k[k >= e0]; m = lambda z: np.minimum(z % (2 * 40), 79 - z % (2 * 40)); a = x[i, np.clip(s0 - 1 - m(q - s0), 0, n - 1)] if len(lft) else None; b = x[i, np.clip(e0 + m(e0 - 1 - q), 0, n - 1)] if len(rgt) else None; t = np.clip(((q - s0) / max(1, e0 - s0) - .5) * 3 + .5, 0, 1)[:, None]; x[i, q] = a if b is None else b if a is None else a * (1 - t) + b * t
            h[i] = [z and False for z in h[i]] if not ax else np.where([any(s0 <= c < e0 and e0 - s0 <= n * .28 for s0, e0 in zip(S_, E_)) for c in range(n)], False, h[i])
        if ax == 0: x = x.transpose(1, 0, 2); h = h.T
    return x
if __name__ == '__main__':
    ps = build(); names = [p['name'] for p in ps]; R = views(ps); o = {}
    for i, p in enumerate(ps):
        if p['cls'] in ('hand', 'prop', 'cuff') or p['cls'] == 'head' and WHO != 'herrin': continue
        if not p.get('paint', True): continue
        r, m = bake(p, i, R, names); o[p['name']] = r; print(p['name'], r.shape, 'unseen %.2f' % m.mean(), flush=True); cv2.imwrite('/tmp/tx_' + WHO + '_%s.png' % p['name'].replace(' ', '_'), r)
    np.savez(HERE + 'tex.npz', **o)
