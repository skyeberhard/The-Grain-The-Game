"""paint.py what srcdir: turns a light bake into flat brushed paint."""
import sys, numpy as np, cv2; W = '/home/user/forge/walk/'
def kuwa(a, r):
    m = cv2.blur(a, (r + 1, r + 1)); g = a @ np.float32([.3, .59, .11]); v = cv2.blur(g * g, (r + 1, r + 1)) - cv2.blur(g, (r + 1, r + 1)) ** 2; q = r // 2 + 1; num = 0; den = 0
    for dy in (-q, q):
        for dx in (-q, q): wt = 1 / (np.roll(v, (dy, dx), (0, 1)) + 2e-5) ** 3; num = num + np.roll(m, (dy, dx), (0, 1)) * wt[..., None]; den = den + wt
    return (num / den[..., None]).astype(np.float32)
def go(what, src, out, half=None):
    a = np.load(f'{W}{src}/{what}.npy').astype(np.float32); al = a[..., 3] > .5; z = a.shape[0]; x = 1 - np.exp(-np.maximum(a[..., :3], 0) * EXP); x = np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055).astype(np.float32)
    f, w = x * al[..., None], al.astype(np.float32); lv = [(f, w)]           # push and pull: fill the gaps between pieces
    while lv[-1][0].shape[0] > 4: f, w = lv[-1]; n = f.shape[0] // 2; f2, w2 = cv2.resize(f, (n, n), interpolation=cv2.INTER_AREA), cv2.resize(w, (n, n), interpolation=cv2.INTER_AREA); k = np.maximum(w2, 1e-6); s = np.minimum(w2 * 4, 1); lv.append((f2 / k[..., None] * s[..., None], s))
    c = lv[-1][0]
    for f, w in lv[-2::-1]: c = cv2.resize(c, f.shape[1::-1], interpolation=cv2.INTER_LINEAR); c = f + c * (1 - w[..., None])
    x = kuwa(kuwa(c, 4), 3) if z >= 2048 else kuwa(c, 2); l = x @ np.float32([.3, .59, .11]); hot = np.clip((x[..., 0] - x[..., 2]) * 2.2 - .25, 0, 1)
    x = l[..., None] + (x - l[..., None]) * (.72 + .34 * hot[..., None]); q = np.floor(l * 10 + .5) / 10; l2 = l * .6 + q * .4; x = x * ((l2 + 1e-3) / (l + 1e-3))[..., None]; x = x * np.float32([.98, .90, .82]) + np.float32([.028, .024, .030]) * (1 - np.clip(l * 3, 0, 1))[..., None]
    rs = np.random.default_rng(3); n = rs.normal(0, 1, l.shape).astype(np.float32); g = lambda s: cv2.GaussianBlur(n, (0, 0), s[0], sigmaY=s[1]) * np.sqrt(s[0] * s[1]) * 3.5; x = x * (1 + .022 * g((1.4, 7)) + .022 * g((7, 1.6)))[..., None]; u = (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)[..., ::-1]
    cv2.imwrite(f'{W}site/{out}.webp', u, [cv2.IMWRITE_WEBP_QUALITY, 82]); print(out, u.shape, float(l[al].mean()))
    if half: cv2.imwrite(f'{W}site/{half}.webp', cv2.resize(u, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_WEBP_QUALITY, 84])
EXP = 2.05
if __name__ == '__main__': go(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
