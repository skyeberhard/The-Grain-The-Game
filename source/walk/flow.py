"""flow.py part: how each drawing slides toward its neighbour, measured against Grok's own drawing half way between them. RGB rows: (ax, ay) then (bx, by)."""
import sys, cv2, numpy as np, cards as K; from scipy import ndimage as ndi
G, RNG = 8, 40.                # one sample every 8 px, +-40 px
def comp(q): return np.clip((q[..., :3] + .62 * (1 - q[..., 3:])) ** .7 * 255, 0, 255).astype(np.uint8)
D = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); D.setFinestScale(1); D.setPatchSize(12); D.setPatchStride(4); D.setVariationalRefinementAlpha(30.); D.setVariationalRefinementIterations(8)
def flow(m, o, al):
    f = D.calc(cv2.cvtColor(m, cv2.COLOR_BGR2GRAY), cv2.cvtColor(o, cv2.COLOR_BGR2GRAY), None); w = cv2.GaussianBlur((al > .5).astype(np.float32), (0, 0), 1); H, W = al.shape; h, v = H // G + 2, W // G + 2
    # average inside the figure only, then carry outward past its edge
    num = [cv2.GaussianBlur(f[..., i] * w, (0, 0), 5) for i in (0, 1)]; den = cv2.GaussianBlur(w, (0, 0), 5); y, x = np.mgrid[:h, :v].astype(np.float32) * G; r = [cv2.remap(n, x, y, 1) for n in num]; d = cv2.remap(den, x, y, 1); g = np.stack([q / np.maximum(d, 1e-3) for q in r], 2); ok = d > .12; idx = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True); g = g[idx[0], idx[1]]; far = cv2.GaussianBlur(g, (0, 0), 1.5); return np.where(ok[..., None], g, far)
def warp(q, g, k): H, W = q.shape[:2]; y, x = np.mgrid[:H, :W].astype(np.float32); fx = cv2.remap(g[..., 0].astype(np.float32), x / G, y / G, 1); fy = cv2.remap(g[..., 1].astype(np.float32), x / G, y / G, 1); return cv2.remap(q, x + fx * k, y + fy * k, 1)
if __name__ == '__main__':
    st = float(sys.argv[1]); E = []
    for w in ('herrin', 'thomas', 'corra'):
        for a in (0, 24, 60, 90, 120, 180, 216, 300):
            A, M, B = (K.fig(w, a + d).astype(np.float32) for d in (0, st / 2, st)); m = comp(M); fa, fb = flow(m, comp(A), M[..., 3]), flow(m, comp(B), M[..., 3]); wa, wb = warp(A, fa, 1), warp(B, fb, 1); e = lambda p, q: np.abs(p - q)[(M[..., 3] > .1)].mean() * 255; r = (e(A, B), e(A, M), e(wa, M), e(wa, wb), np.abs(fa).max(), np.abs(fb).max()); E.append(r); print(w, a, *['%.1f' % v for v in r], flush=True)
            if w == 'herrin' and a in (24, 90) or w == 'corra' and a == 60: cv2.imwrite(f'/tmp/fl_{w}{a}.png', np.hstack([comp(v) for v in (A, wa, M, wb, B)])[:700])
    print(np.mean(E, 0))
