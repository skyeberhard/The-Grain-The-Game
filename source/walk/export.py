"""export.py part of4: every angle of the three as WebP."""
import sys, os; sys.path[:0] = ['/home/user/forge/walk', '/home/user/forge/src']; import cv2, numpy as np
from PIL import Image
import cards as K
k = int(sys.argv[1]); only = sys.argv[2].split(',') if len(sys.argv) > 2 else ['herrin', 'thomas', 'corra']; J = [(w, a) for w in only for a in range(0, 360, 6)][k::4]; O = '/home/user/forge/walk/cards'; os.makedirs(O, exist_ok=True)
for w, a in J:
    c = K.fig(w, float(a)); al = np.clip(c[..., 3], 0, 1); g = np.where(al[..., None] > .004, c[..., :3] / np.maximum(al[..., None], .004), 0); u = (np.clip(np.dstack([g[..., ::-1], al]), 0, 1) * 255 + .5).astype(np.uint8); m = (al > .02).astype(np.uint8); u[..., :3] = np.where(al[..., None] < .02, cv2.dilate(u[..., :3] * m[..., None], np.ones((5, 5), np.uint8)), u[..., :3])
    im = Image.fromarray(u, 'RGBA'); im.save(f'{O}/{w}{a:03d}.webp', quality=80, alpha_quality=80, method=5); print(w, a, im.size, flush=True)
print('done')
