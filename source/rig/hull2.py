"""hull2.py: the same, with the camera's perspective. Screen: k = 1 + depth/DC, u = ax + x k, v = YC + (Y - YC) k."""
import sys; sys.path.insert(0, '/home/user/forge/walk'); import numpy as np, cv2, cards as K, math, numba as nb
from multiprocessing import Pool
d = np.load('hull.npz'); F = d['F']; TH = d['TH']; AX = d['AX']
SIL = np.stack([cv2.imread(f'/home/user/forge/walk/fq/8_{f:04d}.png', -1)[..., 3] > 127 for f in F])
def grid(S): return np.arange(-288, 289, S).astype(np.float32), np.arange(40, 1112, S).astype(np.float32), np.arange(-168, 169, S).astype(np.float32)
@nb.njit(parallel=True, fastmath=True)
def vote(SIL, TH, AX, DC, YC, Xs, Ys, Zs):
    n = len(TH); V = np.zeros((len(Ys), len(Zs), len(Xs)), np.uint16); c = np.cos(TH * np.pi / 180); s = np.sin(TH * np.pi / 180)
    for iy in nb.prange(len(Ys)):
        for iz in range(len(Zs)):
            for ix in range(len(Xs)):
                x, y, z = Xs[ix], Ys[iy], Zs[iz]; h = 0
                for i in range(n):
                    k = 1 + (x * s[i] + z * c[i]) / DC; u = int(AX[i] + (x * c[i] - z * s[i]) * k + .5); v = int(YC + (y - YC) * k + .5)
                    if 0 <= u < 768 and 0 <= v < 1152 and SIL[i, v, u]: h += 1
                V[iy, iz, ix] = h
    return V
@nb.njit(parallel=True, fastmath=True)
def iou(H, SIL, TH, AX, DC, YC, Xs, Ys, Zs, q):
    n = len(TH); r = np.zeros(n)
    for i in nb.prange(n):
        P = np.zeros((1152 // q + 2, 768 // q + 2), np.bool_); c, s = np.cos(TH[i] * np.pi / 180), np.sin(TH[i] * np.pi / 180)
        for iy in range(len(Ys)):
            for iz in range(len(Zs)):
                for ix in range(len(Xs)):
                    if H[iy, iz, ix]:
                        x, y, z = Xs[ix], Ys[iy], Zs[iz]; k = 1 + (x * s + z * c) / DC; P[int((YC + (y - YC) * k) / q), int((AX[i] + (x * c - z * s) * k) / q)] = True
        a = b = 0
        for v in range(1152 // q):
            for u in range(768 // q):
                t = SIL[i, min(v * q + q // 2, 1151), min(u * q + q // 2, 767)]; p = P[v, u]
                if t and p: a += 1
                if t or p: b += 1
        r[i] = a / b
    return r
if __name__ == '__main__':
    g = grid(5.); T, A = TH.copy(), AX.copy()
    def sc(DC, YC, thr=.86, T=T, A=A): V = vote(SIL, T, A, DC, YC, *g); return iou(V > thr * len(F), SIL, T, A, DC, YC, *g, 5).mean()
    for DC in (2000., 2800., 4000., 8000.): print(DC, [round(sc(DC, YC), 4) for YC in (300., 480., 650.)], flush=True)
