"""flows.py: the slides for all sixty pairs of each of the three, packed as one lossless sheet a person."""
from flow import *; from multiprocessing import Pool; import json; from PIL import Image
def job(j):
    cv2.setNumThreads(1); w, a = j; A, M, B = (K.fig(w, a + d).astype(np.float32) for d in (0, 3, 6)); m = comp(M); return [(np.clip(flow(m, comp(o), M[..., 3]) / RNG, -1, 1) * 127 + 128 + .5).astype(np.uint8) for o in (A, B)]
if __name__ == '__main__':
    info = {}
    for w in sys.argv[1:]:
        with Pool(4) as p: R = p.map(job, [(w, a) for a in range(0, 360, 6)], chunksize=2)
        h, v = R[0][0].shape[:2]; C = 10; S = np.full((h * 12, v * C, 3), 128, np.uint8)
        for i, (fa, fb) in enumerate(R):
            for k, g in enumerate((fa, fb)): S[(i // C + 6 * k) * h:(i // C + 6 * k) * h + h, (i % C) * v:(i % C) * v + v, :2] = g
        Image.fromarray(S, 'RGB').save(f'site/{w}-slide.webp', lossless=True, quality=90, method=6); json.dump(dict(w=v, h=h, sw=S.shape[1], sh=S.shape[0], g=G, r=RNG), open(f'site/{w}-slide.json', 'w')); print(w, S.shape, flush=True)
