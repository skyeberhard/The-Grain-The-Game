"""face_solid.py: carve the shape of his head out of the close-up turning clip, finding each drawing's true angle on the way.

Same idea as rig/hull3.py. Differences: shoulders run off the frame here, so a point outside the frame counts as possible, and only the
rows above LOW, where nothing is cut off, are used to fit the angles. Writes face/solid.npz."""
import cv2
import numba as nb
import numpy as np

ROOT = '/home/user/forge/face/'
FRAMES = np.arange(1, 210, 2)
LOW = 600
# The turn, by eye from nose, ears and beard: frame, angle. Outlines alone can't tell 60 degrees from 120, so the fit may only nudge these.
GUESS = [(1, 0), (13, 3), (17, 11), (21, 19), (25, 27), (29, 35), (33, 43), (41, 57), (49, 72), (57, 85), (61, 91), (69, 106), (77, 122),
         (97, 160), (105, 174), (109, 181), (113, 188), (121, 208), (129, 226), (137, 245), (145, 261), (149, 268), (153, 275), (161, 290),
         (169, 306), (177, 322), (185, 338), (193, 351), (201, 359), (209, 360)]
YC = 460.


def grid(s):
    return np.arange(-310, 311, s).astype(np.float32), np.arange(16, 800, s).astype(np.float32), np.arange(-370, 371, s).astype(np.float32)


@nb.njit(parallel=True, fastmath=True)
def vote(M, T, A, DC, X, Y, Z):
    n, h, w = M.shape
    V = np.zeros((len(Y), len(Z), len(X)), np.uint16)
    c, s = np.cos(np.radians(T)), np.sin(np.radians(T))
    for iy in nb.prange(len(Y)):
        for iz in range(len(Z)):
            for ix in range(len(X)):
                k_ = 0
                for i in range(n):
                    k = 1 + (X[ix] * s[i] + Z[iz] * c[i]) / DC
                    u, v = int(A[i] + (X[ix] * c[i] - Z[iz] * s[i]) * k + .5), int(YC + (Y[iy] - YC) * k + .5)
                    if u < 0 or u >= w or v >= h:
                        k_ += 1
                    elif v >= 0 and M[i, v, u]:
                        k_ += 1
                V[iy, iz, ix] = k_
    return V


@nb.njit(parallel=True, fastmath=True)
def fit(H, M, T, A, DC, X, Y, Z, q, dt, da):
    n = len(T)
    R = np.zeros((n, len(dt), len(da)))
    for i in nb.prange(n):
        for j in range(len(dt)):
            P = np.zeros((LOW // q + 60, 1200 // q), np.bool_)
            t = np.radians(T[i] + dt[j])
            c, s = np.cos(t), np.sin(t)
            for iy in range(len(Y)):
                for iz in range(len(Z)):
                    for ix in range(len(X)):
                        if H[iy, iz, ix]:
                            k = 1 + (X[ix] * s + Z[iz] * c) / DC
                            P[max(int((YC + (Y[iy] - YC) * k) / q), 0), int((600 + (X[ix] * c - Z[iz] * s) * k) / q)] = True
            for m in range(len(da)):
                a = b = 0
                for v in range(LOW // q):
                    for u in range(1200 // q):
                        x = int(u * q + q // 2 + A[i] + da[m] - 600)
                        if x < 0 or x >= 768:
                            continue
                        p, t_ = P[v, u], M[i, v * q + q // 2, x]
                        a += p and t_
                        b += p or t_
                R[i, j, m] = a / b
    return R


def smooth(v, k):
    return np.convolve(np.pad(v, k // 2, 'edge'), np.ones(k) / k, 'valid')


if __name__ == '__main__':
    M = np.stack([cv2.imread(f'{ROOT}fq/{f:04d}.png', -1)[..., 3] > 127 for f in FRAMES])
    M = cv2.morphologyEx(M.astype(np.uint8).transpose(1, 2, 0), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).transpose(2, 0, 1) > 0        # loose strands are not solid
    n = len(FRAMES)
    g0 = np.array(GUESS, float)
    dt, da = np.array([-3., -1.5, 0, 1.5, 3]), np.array([-24., -12, -5, 0, 5, 12, 24])
    g = grid(9.)
    best = None
    for DC in (1500., 2300., 3600.):
        guess = np.interp(FRAMES, g0[:, 0], g0[:, 1])
        T, A = guess.copy(), np.full(n, 384.)
        for it in range(9):
            H = vote(M, T, A, DC, *g) > .88 * n
            R = fit(H, M, T, A, DC, *g, 8, dt, da)
            j = R.reshape(n, -1).argmax(1)
            T = guess + np.clip(smooth(T + dt[j // len(da)], 7) - guess, -7, 7)
            A = smooth(A + da[j % len(da)], 5)
        print(DC, R[:, 2, 3].mean().round(4), T[::8].round(), A[::8].round(), flush=True)
        if best is None or R[:, 2, 3].mean() > best[0]:
            best = (R[:, 2, 3].mean(), DC, T, A)
    _, DC, T, A = best
    T = T - (T[0] + T[-1] - 360) / 2                # nothing in the outlines says where the front is; the first and last drawing do
    V = vote(M, T, A, DC, *grid(4.))
    np.savez(ROOT + 'solid.npz', V=V, T=T, A=A, F=FRAMES, DC=DC, YC=YC)
