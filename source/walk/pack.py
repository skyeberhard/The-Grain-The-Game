"""pack.py: one trimmed file per drawing, plus one small sheet per person that is always in memory, and a pub folder that holds exactly what the page needs."""
import json, os, shutil, numpy as np, cv2; from PIL import Image; from multiprocessing import Pool
W = '/home/user/forge/walk/'; P = W + 'pub/'; LOW = .30
def one(j):
    w, a = j; im = Image.open(f'{W}cards/{w}{a:03d}.webp').convert('RGBA'); u = np.array(im); al = u[..., 3]; ys, xs = np.where(al > 6); x0, x1, y0, y1 = max(xs.min() - 3, 0), min(xs.max() + 4, u.shape[1]), max(ys.min() - 3, 0), min(ys.max() + 4, u.shape[0]); c = u[y0:y1, x0:x1]; f = f'{w}-{a:03d}.webp'; Image.fromarray(c, 'RGBA').save(P + f, quality=80, alpha_quality=80, method=5)
    pm = c.astype(np.float32); A = pm[..., 3:] / 255; pm[..., :3] *= A; s = cv2.resize(np.dstack([pm[..., :3], A[..., 0]]), (max(1, round(c.shape[1] * LOW)), max(1, round(c.shape[0] * LOW))), interpolation=cv2.INTER_AREA); al = s[..., 3:]; rgb = np.where(al > .02, s[..., :3] / np.maximum(al, .02), 0)
    pad = 8; s = np.pad(np.dstack([rgb, al * 255]), ((pad, pad), (pad, pad), (0, 0))).clip(0, 255).astype(np.uint8); m = (s[..., 3] > 5).astype(np.uint8)          # carry the colours outward so the small sheet has no dark rim
    for _ in range(8): d = cv2.dilate(s[..., :3] * m[..., None], np.ones((3, 3), np.uint8)); s[..., :3] = np.where(m[..., None] > 0, s[..., :3], d); m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    return w, a, f, [int(x0), int(y0), int(x1 - x0), int(y1 - y0)], list(im.size), s
if __name__ == '__main__':
    shutil.rmtree(P, ignore_errors=True); os.makedirs(P); m = json.load(open(W + 'site/forge.json')); m['cards'] = {}; J = [(w, a) for w in ('herrin', 'thomas', 'corra') for a in range(0, 360, 6)]
    with Pool(4) as p: R = p.map(one, J, chunksize=3)
    for w in ('herrin', 'thomas', 'corra'):
        L = [r for r in R if r[0] == w]; TW = 2048; x = y = h = 0; at = []
        for r in L:
            sh = r[5].shape
            if x + sh[1] > TW: x = 0; y += h; h = 0
            at.append((x, y)); x += sh[1]; h = max(h, sh[0])
        S = np.zeros((y + h + (-(y + h)) % 4, TW, 4), np.uint8)
        for r, (x, y) in zip(L, at): S[y:y + r[5].shape[0], x:x + r[5].shape[1]] = r[5]
        f = f'{w}-small.webp'; Image.fromarray(S, 'RGBA').save(P + f, quality=80, alpha_quality=80, method=5, exact=True); print(w, S.shape, max(r[3][2] * r[3][3] for r in L) / 1e6, np.mean([r[3][2] * r[3][3] for r in L]) / 1e6)
        m['cards'][w] = dict(w=L[0][4][0], h=L[0][4][1], step=6, small=f, sw=TW, sh=S.shape[0], files=[r[2] for r in L], box=[r[3] for r in L], slide=dict(json.load(open(f'{W}site/{w}-slide.json')), f=f'{w}-slide.webp'), cell=[[x + 8, y + 8, r[5].shape[1] - 16, r[5].shape[0] - 16] for r, (x, y) in zip(L, at)])
    for f in ('index.html', 'app.js', 'forge.bin', 'shell.webp', 'shell-half.webp', 'things.webp', 'herrin-slide.webp', 'thomas-slide.webp', 'corra-slide.webp'): shutil.copyfile(W + 'site/' + f, P + f)
    m['size'] = {f: os.path.getsize(P + f) for f in os.listdir(P) if f not in ('index.html', 'app.js', 'forge.json')}; json.dump(m, open(P + 'forge.json', 'w'), separators=(',', ':')); print(len(os.listdir(P)), 'files', round(sum(m['size'].values()) / 1e6, 1), 'MB'); print(json.dumps([{'as': f, 'path': P + f} for f in sorted(os.listdir(P))]))
