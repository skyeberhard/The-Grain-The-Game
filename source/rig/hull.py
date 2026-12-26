"""hull.py: Herrin's solid shape from the outlines of his 289 drawings, refining each drawing's angle as it goes."""
import sys; sys.path.insert(0, '/home/user/forge/walk'); import numpy as np, cv2, cards as K, math
from multiprocessing import Pool
S = 3.; Xs = np.arange(-288, 289, S); Zs = np.arange(-168, 169, S); Ys = np.arange(40, 1104, S); F = np.arange(1, 290, 3)
def sil(f): return cv2.imread(f'/home/user/forge/walk/fq/8_{f:04d}.png', -1)[..., 3].astype(np.float32) / 255
def rows(m): return cv2.remap(m, np.zeros((len(Ys), 1), np.float32) + np.arange(768, dtype=np.float32)[None], np.repeat(Ys[:, None], 768, 1).astype(np.float32), 1)
A = np.stack([rows(sil(f)) for f in F]); AX = np.array([K.I(f, *K.WHO['herrin']['ax']) for f in F]); TH = np.array([K.angle('herrin', f) for f in F])
def vote(TH, AX):
    V = np.zeros((len(Ys), len(Zs), len(Xs)), np.float32); X, Z = np.meshgrid(Xs, Zs)
    for a, th, ax in zip(A, TH, AX):
        t = math.radians(th); u = np.clip(np.round(X * math.cos(t) - Z * math.sin(t) + ax).astype(int), 0, 767); V += np.minimum(a[:, u], 1) > .5
    return V / len(F)
def proj(H, th): # hull silhouette extents for a view, as image on [-300,300]
    t = math.radians(th); X, Z = np.meshgrid(Xs, Zs); u = np.round((X * math.cos(t) - Z * math.sin(t) + 300) / 2).astype(int).ravel(); o = np.zeros((len(Ys), 301), bool); Hf = H.reshape(len(Ys), -1)
    for y in range(0, len(Ys)): o[y, u[Hf[y]]] = 1
    return cv2.morphologyEx(o.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
def score(args):
    i, H, th, ax = args; best = (-1, th, ax); tgt = lambda ax: (cv2.remap(A[i], (np.arange(301, dtype=np.float32)[None] * 2 - 300 + ax).repeat(len(Ys), 0).astype(np.float32), np.arange(len(Ys), dtype=np.float32)[:, None].repeat(301, 1), 1) > .5)
    for d in (-6, -4, -2, 0, 2, 4, 6):
        p = proj(H, th + d) > 0
        for e in (-4, -2, 0, 2, 4):
            t = tgt(ax + e); s = (p & t).sum() / (p | t).sum() - .0004 * abs(d) - .0006 * abs(e)
            if s > best[0]: best = (s, th + d, ax + e)
    return best
if __name__ == '__main__':
    for it in range(4):
        H = vote(TH, AX) > (.80 if it < 2 else .86)
        with Pool(4) as p: r = p.map(score, [(i, H, TH[i], AX[i]) for i in range(len(F))])
        r = np.array(r); print(it, 'iou mean %.3f min %.3f' % (r[:, 0].mean(), r[:, 0].min()), H.sum(), flush=True); T2, X2 = r[:, 1], r[:, 2]
        sm = lambda v: np.convolve(np.pad(v, 3, 'edge'), np.ones(7) / 7, 'valid'); lin = np.linspace(0, 360, len(F)); TH = np.maximum.accumulate(sm(T2 - lin) + lin); TH[0], TH[-1] = 0, 360; AX = sm(X2); AX = AX - (AX - 380) * 0
    np.savez('hull.npz', V=vote(TH, AX), TH=TH, AX=AX, F=F); print(np.round(TH[::8], 1), np.round(AX[::8], 1))
