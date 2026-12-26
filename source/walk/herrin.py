"""Herrin's legs, hands and hammer, placed from measurements of the full-circle clip (axis x 447, cut at y 985, arms 323 px out)."""
import sys, os; sys.path.insert(0, '/home/user/forge/walk'); from body import *
AX, CUT = 447., 984.
def ang(f): return (f - 21) * 360 / 247. - 3.7
def fr(a): return int(round(21 + ((a + 3.7) % 360) * 247 / 360))
def body():
    b = Body(); C = CUT
    b.lat([(C - 190, 226, 200), (C, 222, 196), (C + 60, 206, 172), (C + 150, 150, 128)], 'trou', 0, 40)
    for s in (1, -1):
        b.cap((s * 106, C - 40, 0), (s * 112, C + 440, 4), 118, 84, 'trou', 0, 40).cap((s * 112, C + 440, 4), (s * 120, C + 800, -8), 84, 76, 'trou', 0, 30)
        b.cap((s * 120, C + 800, -8), (s * 122, C + 905, -10), 62, 56, 'boot', 2 + s, 20).cap((s * 122, C + 915, -8), (s * 134, C + 930, 128), 52, 42, 'boot', 2 + s, 34)
        g = 6 + s; b.cap((s * 323, C - 60, 0), (s * 322, C + 34, 6), 44, 36, 'skin', g, 20).ell((s * 319, C + 84, 14), (27, 52, 44), 'skin', g, 24)
        for i, zz in enumerate((-20, 3, 26, 47)):
            if s > 0: b.cap((s * 316, C + 118, zz), (s * 308, C + 168, zz + 8), 14, 13, 'skin', 20 + i, 0).cap((s * 308, C + 168, zz + 8), (s * 290, C + 196, zz + 6), 13, 11, 'skin', 20 + i, 6)
            else: b.cap((s * 322, C + 116, zz), (s * 334, C + 150, zz + 4), 15, 14, 'skin', 20 + i + 10, 0).cap((s * 334, C + 150, zz + 4), (s * 304, C + 172, zz + 4), 14, 13, 'skin', 20 + i + 10, 6)
        b.cap((s * 306, C + 66, 48), (s * (300 if s > 0 else 296), C + 128, 66), 17, 13, 'skin', 40 + s, 0)
    b.lat([(C - 190, 232, 206), (C, 233, 208), (C + 250, 238, 206), (C + 500, 250, 212)], 'apron', 12, 0, z0=44, th=5)
    h = np.array([-316., C + 142, 0]); d = np.array([.0, .20, .98]); d /= np.linalg.norm(d); a, e = h - d * 150, h + d * 262; b.cap(tuple(a), tuple(e), 13, 15, 'ash', 60)
    b.cap(tuple(e + [0, -58, 12]), tuple(e + [0, 66, -13]), 31, 34, 'iron', 61)
    return b
PAL = {'trou': ((.150, .155, .150), (.095, .095, .095), (.060, .060, .062)), 'boot': ((.135, .165, .235), (.085, .105, .150), (.05, .06, .085)), 'skin': ((.400, .560, .800), (.265, .375, .600), (.20, .29, .48)), 'apron': ((.122, .133, .200), (.082, .088, .135), (.058, .062, .095)),
       'ash': ((.36, .52, .66), (.24, .36, .48), (.16, .24, .33)), 'iron': ((.42, .41, .39), (.25, .245, .24), (.14, .14, .145))}
def folds(Q, a, K, names):
    y = Q[..., 1] - CUT; o = np.zeros(K.shape, int); t = K == names.index('trou'); p = K == names.index('apron'); x = Q[..., 0]
    o += t & (np.sin(y * .035 + np.sin(a * 4) * 2 + np.sign(x) * 1.) > .90) & (y > 330) & (y < 560); o += t & (np.sin(y * .05 + a * 3) > .86) & (y > 700)
    w = np.sin(x * .052 + np.sin(y * .006) * 2.4); o += p & (w > .93 - .10 * np.clip(y / 500, 0, 1)) & (y > 30); return np.minimum(o, 1)

BG = 200.
def cut(f):
    """The drawing off its flat grey page, as premultiplied BGRA."""
    a = cv2.imread(f'/home/user/forge/up4/{f:04d}.png').astype(np.float32); d = np.abs(a - a[2:30, 2:30].mean((0, 1))).max(2); flat = (d < 7).astype(np.uint8); n, L, st, _ = cv2.connectedComponentsWithStats(flat, connectivity=4); sd = cv2.blur(d, (5, 5)); H, W = d.shape; bg = np.zeros_like(flat)
    for i in range(1, n):
        x, y, w, h, A = st[i]; edge = x == 0 or y == 0 or x + w == W or y + h == H
        if (edge and A > 60) or (A > 90 and d[L == i].mean() < 4.6): bg[L == i] = 1
    near = cv2.dilate(bg, np.ones((5, 5), np.uint8)); l = a @ np.float32([.11, .59, .3]); al = np.where(bg > 0, 0, 1.).astype(np.float32); e = (near > 0) & (bg == 0); al[e] = np.clip((BG - 6 - l[e]) / 120, 0, 1); inner = cv2.erode(1 - near, np.ones((3, 3), np.uint8)); g = np.maximum(a / 255 - .784 * (1 - al[..., None]), 0) ; g[al < .02] = 0; return np.dstack([np.minimum(g, al[..., None]), al])
S_, W_, H_, TOP = 1.6, 610, 1222, 6.
B_ = None
def fig(a, ss=2):
    global B_
    B_ = B_ or body(); f = fr(a); ax = 447 + 3 * math.sin(math.radians(a)); x0 = -S_ * W_ / 2; y1 = CUT - 48; j = int(round((y1 - TOP) / S_)); low = draw(B_, ang(f), x0, TOP + j * S_, W_, H_ - j, S_, ss, pal=PAL, folds=folds); o = np.zeros((H_, W_, 4), np.float32); o[j:] = low; o[:int((CUT - 13 - TOP) / S_)] = 0
    c = cut(f); c[int(CUT) - 14:int(CUT) + 2] *= np.linspace(1, 0, 16)[:, None, None]; c[int(CUT) + 2:] = 0; M = np.float32([[1 / S_, 0, (-ax - x0) / S_], [0, 1 / S_, -TOP / S_]]); up = cv2.warpAffine(cv2.GaussianBlur(c, (0, 0), .45), M, (W_, H_), flags=cv2.INTER_AREA if 0 else cv2.INTER_LINEAR); return up + o * (1 - up[..., 3:])
if __name__ == '__main__':
    import time; r = []; bgc = np.float32([.25, .33, .42])
    for a in (int(x) for x in sys.argv[1].split(",")):
        t = time.time(); c = fig(a); print(a, round(time.time() - t, 1)); r.append(np.float32(bgc) * (1 - c[..., 3:]) + c[..., :3])
    cv2.imwrite('/tmp/h' + sys.argv[2] + '.png', cv2.resize((np.hstack(r) * 255).clip(0, 255).astype(np.uint8), None, fx=.41, fy=.41, interpolation=3)); cv2.imwrite('/tmp/hb' + sys.argv[2] + '.png', (r[-1] * 255).clip(0, 255).astype(np.uint8))
