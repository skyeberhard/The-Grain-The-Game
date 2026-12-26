from hull2 import *
g = grid(5.); DC, YC = 2700., 520.; T, A, B = TH.copy(), AX.copy(), np.zeros(len(TH)); n = len(F)
@nb.njit(parallel=True, fastmath=True)
def fit(H, SIL, T, A, DC, YC, Xs, Ys, Zs, q, dt, da):
    n = len(T); R = np.zeros((n, len(dt), len(da))); 
    for i in nb.prange(n):
        for j in range(len(dt)):
            P = np.zeros((1152 // q + 2, 1000 // q + 2), np.bool_); c, s = np.cos((T[i] + dt[j]) * np.pi / 180), np.sin((T[i] + dt[j]) * np.pi / 180)
            for iy in range(len(Ys)):
                for iz in range(len(Zs)):
                    for ix in range(len(Xs)):
                        if H[iy, iz, ix]:
                            x, y, z = Xs[ix], Ys[iy], Zs[iz]; k = 1 + (x * s + z * c) / DC; P[int((YC + (y - YC) * k) / q), int((400 + (x * c - z * s) * k) / q)] = True
            for m in range(len(da)):
                a = b = 0; sh = A[i] + da[m] - 400
                for v in range(1152 // q):
                    for u in range(1000 // q):
                        uu = int(u * q + q // 2 + sh); t = 0 <= uu < 768 and SIL[i, min(v * q + q // 2, 1151), uu]; p = P[v, u]
                        if t and p: a += 1
                        if t or p: b += 1
                R[i, j, m] = a / b
    return R
dt = np.array([-6., -4, -2.5, -1.2, 0, 1.2, 2.5, 4, 6]); da = np.array([-6., -4, -2, 0, 2, 4, 6]); lin = np.linspace(0, 360, n)
def sm(v, k): w = np.ones(k) / k; return np.convolve(np.pad(v, k // 2, 'edge'), w, 'valid')
for it in range(7):
    H = vote(SIL, T, A, DC, YC, *g) > .86 * n; R = fit(H, SIL, T, A, DC, YC, *g, 5, dt, da); j = R.reshape(n, -1).argmax(1); print(it, round(R[:, 4, 3].mean(), 4), round(R.max((1, 2)).mean(), 4), flush=True)
    T2 = T + dt[j // len(da)]; A2 = A + da[j % len(da)]; k = 5 if it < 5 else 3; T = np.maximum.accumulate(sm(T2 - lin, k) + lin); A = sm(A2, k); T = T - T[0]; T = T * 360 / max(T[-1], 1) if abs(T[-1] - 360) < 12 else T
print(np.round(T[::6], 1), np.round(A[::6], 1)); g = grid(3.); V = vote(SIL, T, A, DC, YC, *g); np.savez('h3.npz', V=V, T=T, A=A, F=F, DC=DC, YC=YC)
print(iou(V > .86 * n, SIL, T, A, DC, YC, *g, 3).mean(), iou(V > .92 * n, SIL, T, A, DC, YC, *g, 3).mean())
