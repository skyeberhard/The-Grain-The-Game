"""full.py: Skylar's full-body Grok sets, cut off their flat grey page. up6 = Corra (241), up8 = Herrin (289)."""
import cv2, numpy as np, os
SET = {'corra': (6, 241), 'herrin': (8, 289), 'thomas': (10, 289)}; Lw = np.float32([.11, .59, .3])
def cut(k, f):
    a = cv2.imread(f'/home/user/forge/up{k}/{f:04d}.png').astype(np.float32); H, W = a.shape[:2]
    # the page isn't quite even: fit a gentle slope to the pixels near the frame's edge
    yy, xx = np.mgrid[:H, :W].astype(np.float32); m = np.zeros((H, W), bool); m[:12] = 1; m[-12:] = 1; m[:, :40] = 1; m[:, -40:] = 1
    A = np.stack([np.ones(m.sum()), xx[m] / W, yy[m] / H, (xx[m] / W) ** 2, (yy[m] / H) ** 2], 1); co = [np.linalg.lstsq(A, a[..., i][m], rcond=None)[0] for i in range(3)]
    bg = np.stack([c[0] + c[1] * xx / W + c[2] * yy / H + c[3] * (xx / W) ** 2 + c[4] * (yy / H) ** 2 for c in co], 2).astype(np.float32)
    d = np.abs(cv2.GaussianBlur(a, (0, 0), .7) - bg).max(2); flat = (d < 9).astype(np.uint8); n, L, st, _ = cv2.connectedComponentsWithStats(flat, connectivity=4); B = np.zeros_like(flat); mean = np.bincount(L.ravel(), d.ravel(), n) / np.maximum(st[:, 4], 1)
    for i in range(1, n):
        x, y, w, h, s = st[i]; e = x == 0 or y == 0 or x + w == W or y + h == H
        if (e and s > 60) or (s > 26 and mean[i] < 6): B[L == i] = 1
    # small windows of page between strands
    l0, lb0 = a @ Lw, bg @ Lw; ch0 = np.abs((a - bg) - (l0 - lb0)[..., None] * (bg / lb0[..., None])).max(2); pg = ((lb0 - l0 < (19 if k == 8 else 34)) & (ch0 < 9) & (B == 0)).astype(np.uint8); n, L, st, _ = cv2.connectedComponentsWithStats(pg, connectivity=4); ok = st[:, 4] > (10 if k == 8 else 4); ok[0] = False; B[ok[L]] = 1
    near = cv2.dilate(B, np.ones((5, 5), np.uint8)); l, lb = a @ Lw, bg @ Lw; al = np.where(B > 0, 0, 1.).astype(np.float32); e = (near > 0) & (B == 0); al[e] = np.clip((lb[e] - 5 - l[e]) / 105, 0, 1)
    # page seen through loops of hair: unmix anything close to the page that is still page-coloured
    if k != 8 or 1:
        ch = np.abs((a - bg) - (l - lb)[..., None] * (bg / lb[..., None])).max(2); D = cv2.distanceTransform(1 - B, cv2.DIST_L2, 3); dk = lb - l; lim = 28 if k == 8 else 105; q = (B == 0) & (D < (5 if k == 8 else 11)) & (ch < 12) & (dk < (24 if k == 8 else 80)); al[q] = np.minimum(al[q], np.clip((dk[q] - 5) / lim, 0, 1)); al[B > 0] = 0
    g = np.clip(a / 255 - bg / 255 * (1 - al[..., None]), 0, 1); g[al < .02] = 0; o = np.dstack([np.minimum(g, al[..., None]), al])
    m = (al > .3).astype(np.uint8); n, L, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((3, 3), np.uint8)), connectivity=8); big = 1 + int(np.argmax(st[1:, 4])); return o * (L == big)[..., None]
if __name__ == '__main__':
    import sys; from multiprocessing import Pool
    J = [(k, f) for k, n in SET.values() for f in range(1, n + 1)]
    def go(j):
        p = f'/home/user/forge/walk/fq/{j[0]}_{j[1]:04d}.png'; o = cut(*j); al = o[..., 3]; cv2.imwrite(p, (np.dstack([o[..., :3] / np.maximum(al, .004)[..., None], al]).clip(0, 1) * 255 + .5).astype(np.uint8)); ys, xs = np.where(al > .5); r = [j[0], j[1], ys.min(), ys.max(), xs.min(), xs.max()]
        for t in (.12, .3, .45, .6): i = int(ys.min() + t * (ys.max() - ys.min())); q = np.where(al[i - 6:i + 6].mean(0) > .5)[0]; r += [q.min(), q.max()]
        return r
    os.makedirs('/home/user/forge/walk/fq', exist_ok=True); cv2.setNumThreads(1)
    with Pool(4) as p: R = p.map(go, J)
    np.save('/home/user/forge/walk/fq/m.npy', np.array(R, float))
