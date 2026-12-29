"""fill.py: triangles into a picture, nearest one wins. Used by head/look.py and body/see.py."""
import numba as nb
import numpy as np


@nb.njit(fastmath=True)
def fill(X, Y, Z, F, C, h, w, depth, img, own, k0):
    for f in range(len(F)):
        a, b, c = F[f]
        ax, ay, bx, by, cx, cy = X[a], Y[a], X[b], Y[b], X[c], Y[c]
        d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(d) < 1e-9:
            continue
        for y in range(max(int(np.ceil(min(ay, by, cy))), 0), min(int(max(ay, by, cy)), h - 1) + 1):
            for x in range(max(int(np.ceil(min(ax, bx, cx))), 0), min(int(max(ax, bx, cx)), w - 1) + 1):
                v = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / d
                u = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / d
                if u < 0 or v < 0 or u + v > 1:
                    continue
                z = Z[a] * (1 - u - v) + Z[b] * v + Z[c] * u
                if z > depth[y, x]:
                    depth[y, x] = z
                    own[y, x] = k0
                    for j in range(C.shape[1]):
                        img[y, x, j] = C[a, j] * (1 - u - v) + C[b, j] * v + C[c, j] * u
