"""paint.py: a flat picture for every part of him, each spot taken from the drawing that faces it best, and his 60 head drawings.

The front comes from Skylar's full-body picture, which is half again as sharp as the clip. Everything else is from the two turning
clips. The holes nobody drew (inside the arms, under the apron) are carried on from the nearest drawn edge."""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import parts as Q
from draw import cam, raster

FORGE = Path('/home/user/forge')
SHARP = dict(trunk=1.3, apron=1.42, arm=1.25, sleeve=1.2, neck=1.25, leg=1.1, boot=1.0)        # picture pixels to a unit. The sheet is full
spec = importlib.util.spec_from_file_location('old_tex', Path(__file__).parents[1] / 'rig/tex.py')
old_tex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_tex)                    # for up() and mirror()
MAIN = {'trunk': {0: .5, 90: .30, 180: .5, 270: .30}, 'apron': {0: 2., 90: .2, 270: .2}}
MAIN['neck'] = {0: 1.2, 90: .4, 180: .3, 270: .4}
LIMB = {0: .30, 90: .45, 180: .30, 270: .45}
W, H = 768, 1152


def frames():
    """Each view: picture, how solid it is there, angle, axis, and the map from clip pixels to picture pixels."""
    out = []
    for a in range(0, 360, 15):
        j = int(np.argmin(np.abs((Q.T - a + 180) % 360 - 180)))
        q = cv2.imread(str(FORGE / f'walk/fq/8_{int(Q.F[j]):04d}.png'), -1)
        out.append(dict(rgb=q[..., :3], al=q[..., 3], T=Q.T[j], A=Q.A[j], a=a, k=np.float32([[1, 0, 0], [0, 1, 0]])))
    big = cv2.imread(str(FORGE / 'front.jpg'))
    small = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    g = lambda im: cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    first = cv2.imread(str(FORGE / 'up8/0001.png'))
    _, k = cv2.findTransformECC(g(first), g(small), np.float32([[1, 0, 0], [0, 1, 0]]), cv2.MOTION_AFFINE, (3, 200, 1e-7), None, 5)
    on = out[0]['al'] > 250
    same = cv2.warpAffine(small, k, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    print('front picture against the clip: off by', np.abs(same[on].astype(int) - first[on]).mean().round(1), 'tone', first[on].mean(0) / same[on].mean(0))
    out[0].update(rgb=np.clip(big * (first[on].mean(0) / same[on].mean(0)), 0, 255).astype(np.uint8), k=k * 1.5)
    # the close-up turn, almost four times as sharp: collar, neck, shoulders
    F = Q.FACE
    pick = [k for k, f in enumerate(F['F']) if f >= 15]
    for a in range(0, 360, 15):
        j = min(pick, key=lambda k: abs((F['T'][k] - a + 180) % 360 - 180))
        q = cv2.imread(str(FORGE / f"face/fq/{int(F['F'][j]):04d}.png"), -1)
        out.append(dict(rgb=q[..., :3], al=q[..., 3], T=F['T'][j], A=F['A'][j], a=a, k=np.float32([[1, 0, 0], [0, 1, 0]]), near=True))
    # shirts: the close-ups are lit yellower from in front, so each one's cream is brought to the full-body picture's
    def cream(im, rows):
        c = im[rows].reshape(-1, 3).astype(np.float32)
        hi = c.max(1)
        return c[(hi > 105) & (hi < 235) & (c[:, 1] / np.maximum(hi, 1) > .85) & (hi - c.min(1) > 16) & (c[:, 2] >= c[:, 0])]
    want = np.median(cream(out[0]['rgb'], slice(330, 700)), 0)
    seen = [cream(np.where(v['al'][..., None] > 250, v['rgb'], 0), slice(600, 1140)) for v in out[24:]]
    usual = np.median([np.median(c, 0) for c in seen if len(c) > 3000], 0)            # from behind only a sliver of collar shows
    for v, have in zip(out[24:], seen):
        g = np.clip(want / (np.median(have, 0) if len(have) > 3000 else usual), .7, 1.4)
        c = v['rgb'].astype(np.float32)
        hi = c.max(2)
        a = np.clip((hi - 60) / 40, 0, 1) * np.clip((c[..., 1] / np.maximum(hi, 1) - .83) / .04, 0, 1) * np.clip((c[..., 2] - c[..., 0] - 6) / 10, 0, 1)
        c = c * (1 + a[..., None] * (g - 1))
        c *= 1 - a[..., None] * (1 - np.minimum(1, 138 / np.maximum(c.max(2), 1)))[..., None]         # sunlit patches on the collar, held to firelight
        v['rgb'] = np.clip(c, 0, 255).astype(np.uint8)
    return out


def shot(v, X):
    """Where points land in a view, and how near they are."""
    if 'near' not in v:
        return cam(X, v['T'], v['A'])
    t = np.radians(v['T'])
    c, s = np.cos(t), np.sin(t)
    q = (X - np.array(Q.FACE_AT)) * Q.FACE_SCALE
    d, yc = q[:, 0] * s + q[:, 2] * c, float(Q.FACE['YC'])
    k = 1 + d / float(Q.FACE['DC'])
    return np.stack([v['A'] + (q[:, 0] * c - q[:, 2] * s) * k, yc + (q[:, 1] - yc) * k], 1), X[:, 0] * s + X[:, 2] * c


def gray_hair(rgb, sigma):
    rgb = rgb.astype(np.float32)
    hi, sat = rgb.max(2), rgb.max(2) - rgb.min(2)
    g = cv2.GaussianBlur(((sat < 21) & (hi > 62) & (hi < 215)).astype(np.float32), (0, 0), sigma)
    return cv2.dilate((cv2.morphologyEx((g > .42).astype(np.uint8), cv2.MORPH_OPEN, np.ones((int(sigma * 3),) * 2, np.uint8))), np.ones((int(sigma * 2.4),) * 2, np.uint8)).astype(np.float32)


def scene(ps):
    V = np.concatenate([p['P'].reshape(-1, 3) for p in ps])
    off = np.cumsum([0] + [p['P'].shape[0] * p['P'].shape[1] for p in ps])
    FA = np.concatenate([Q.tris(p) + k for p, k in zip(ps, off)])
    return V, FA, np.concatenate([np.full(len(Q.tris(p)), i) for i, p in enumerate(ps)])


def skinlike(c):
    """1 for bare skin, 0 for cloth. Color only: his shirt is yellower and his leather much darker."""
    c = c.astype(np.float32)
    hi, lo = c.max(-1), c.min(-1)
    return (c[..., 2] - c[..., 0] > 18) & ((hi - lo) / np.maximum(hi, 1) > .32) & (hi > 48) & (c[..., 1] / np.maximum(c[..., 2], 1) < .80)


def three_front(x, three, X, N, views, names, h, w):
    """Collar, throat and straps from the front come from one drawing, the head-on close-up, so nothing in them is pieced together.
    Lower down it is eased onto the full-body picture, bent to meet it."""
    pick = [next(v for v in views if v['a'] == 0 and ('near' in v) == near) for near in (True, False)]
    def sample(v, off=0.):
        q = shot(v, X.reshape(-1, 3))[0].astype(np.float32).reshape(h, w, 2) + off
        k = v['k']
        look = lambda m, f=1: cv2.remap(m, q[..., 0], q[..., 1], f)
        c = cv2.remap(v['rgb'], k[0, 0] * q[..., 0] + k[0, 1] * q[..., 1] + k[0, 2], k[1, 0] * q[..., 0] + k[1, 1] * q[..., 1] + k[1, 2], cv2.INTER_LINEAR)
        return c, look
    v, body = pick
    t = np.radians(v['T'])
    face = N[..., 0] * np.sin(t) + N[..., 2] * np.cos(t)
    y = X[..., 1]
    near, _ = sample(v)
    full, _ = sample(body)
    band = (y > 236) & (y < 300) & (face > .3) & (np.abs(X[..., 0]) < 74)
    off = np.zeros((h, w, 2), np.float32)
    if band.sum() > 2000:
        # how far the two drawings of his open shirt disagree, measured on a flat picture of the band and smoothed
        gx, gy = np.meshgrid(np.arange(-80, 80, .5), np.arange(230, 306, .5))
        d = np.median(X[..., 2][band])
        flat = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, d)], 1)
        got = []
        for u in pick:
            q = shot(u, flat)[0].astype(np.float32).reshape(*gx.shape, 2)
            k = u['k']
            c = cv2.remap(u['rgb'], k[0, 0] * q[..., 0] + k[0, 1] * q[..., 1] + k[0, 2], k[1, 0] * q[..., 0] + k[1, 1] * q[..., 1] + k[1, 2], cv2.INTER_LINEAR)
            got.append(cv2.GaussianBlur(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (0, 0), 1.5))
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(got[1], got[0], None)
        flow = cv2.GaussianBlur(np.stack([cv2.medianBlur(np.ascontiguousarray(flow[..., j]), 5) for j in (0, 1)], -1), (0, 0), 9) * .5
        fx, fy = ((X[..., 0] + 80) * 2).astype(np.float32), ((y - 230) * 2).astype(np.float32)
        bend_ = cv2.remap(flow, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        off = bend_ * np.clip((y - 212) / 40, 0, 1)[..., None].astype(np.float32) * float(Q.FACE_SCALE)
        print('close-up and full-body collar differ by', np.abs(flow).max().round(1), 'units')
        near, _ = sample(v, off)
        both = band & skinlike(near) & skinlike(full)
        if both.sum() > 200:
            gain = np.clip(np.median(full[both], 0) / np.median(near[both], 0), .7, 1.4)
            a = skinlike(near)[..., None] * np.clip((y - 200) / 45, 0, 1)[..., None]
            near = np.clip(near * (1 + cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.2).reshape(h, w, 1) * (gain - 1)), 0, 255)
    _, look = sample(v, off)
    who = look(v['who'].astype(np.float32), 0).astype(int)
    ok = (cv2.dilate(look(v['hair']), np.ones((13, 13), np.uint8)) < .5) & (look(v['inn']) > .5) & ~np.isin(who, [names.index('L arm'), names.index('R arm')]) & (face > .12)
    ok = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(np.float32)
    ok = cv2.GaussianBlur(cv2.erode(ok, np.ones((3, 3), np.uint8)), (0, 0), 1.2)
    ok *= np.clip((66 - np.abs(X[..., 0])) / 8, 0, 1) * np.clip((272 - y) / 18, 0, 1) * np.clip((face - .12) / .12, 0, 1)
    # the tips of his beard are drawn on the chest behind them: a band of shadow goes there instead. Not on the shirt
    hair = cv2.dilate(look(v['hair']), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > .5
    shirt = cv2.blur(((near[..., 1] / np.maximum(near.max(2), 1) > .83) & (near.max(2) > 85)).astype(np.float32), (9, 9)) > .3
    tips = hair & ~(shirt & (np.abs(X[..., 0]) > 20)) & (face > .2) & (np.abs(X[..., 0]) < 42) & (y < 240)
    tips = cv2.GaussianBlur(tips.astype(np.float32), (0, 0), 1.5)
    ok = ok * (1 - tips)
    FRONT[names_key(h, w)] = ok > .5
    TIPS[names_key(h, w)] = tips > .4
    a = three(ok.astype(np.float32))[..., None]
    return x * (1 - a) + three(near.astype(np.float32)) * a


FRONT, TIPS = {}, {}
names_key = lambda h, w: (h, w)


def bake(p, i, views, names):
    op, P = p.get('open', False), p['P']
    sharp = SHARP.get(p['name'], SHARP.get(p['name'][2:], SHARP.get(p['cls'], 1.)))
    h = int(np.linalg.norm(np.diff(P, axis=0), axis=2).sum(0).mean() * sharp)
    w = int(np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1).max() * sharp)
    X = old_tex.up(P, h, w, op)
    N = old_tex.up(Q.normals(P, op), h, w, op)
    N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-6
    mid = X.mean(1, keepdims=True) if not op else np.array([0, 0, -10.]) + X * [0, 1, 0]
    N *= np.sign((N * (X - mid)).sum(2).mean())
    n = p['name']
    kin = {i} | {k for k, m in enumerate(names) if {n, m} == {'trunk', 'apron'}}
    main = MAIN.get(n, LIMB)
    score, color, turn = [], [], []
    for v in views:
        near = 'near' in v
        if near and n not in ('trunk', 'neck', 'L arm', 'R arm'):
            continue
        q, dist = shot(v, X.reshape(-1, 3))
        q, dist = q.astype(np.float32).reshape(h, w, 2), dist.reshape(h, w)
        look = lambda m, f=1: cv2.remap(m, q[..., 0], q[..., 1], f)
        t = np.radians(v['T'])
        face = N[..., 0] * np.sin(t) + N[..., 2] * np.cos(t)
        who = look(v['who'].astype(np.float32), 0).astype(int)
        see = np.isin(who, list(kin)) & (dist > look(v['z'], 0) - 8) & (look(v['inn']) > .5)
        inside = (q[..., 0] > 4) & (q[..., 0] < W - 5) & (q[..., 1] > 4) & (q[..., 1] < H - 8)
        if n == 'neck':                              # the shell his head is drawn on has a neck of its own: go by color there
            see = np.isin(who, [i, names.index('head'), names.index('trunk')]) & (look(v['inn']) > .5)
        see &= inside
        k = v['k']
        c = cv2.remap(v['rgb'], k[0, 0] * q[..., 0] + k[0, 1] * q[..., 1] + k[0, 2], k[1, 0] * q[..., 0] + k[1, 1] * q[..., 1] + k[1, 2], cv2.INTER_LINEAR)
        light = c.max(2)
        if n == 'trunk':                             # a neighbor's sleeve is not his vest; his beard is not his chest
            see &= ~((light > 95) & (np.abs(X[..., 0]) > 80) & (X[..., 1] > 225)) 
            see &= (look(v['hair']) < .5) | (X[..., 1] > 262) | (np.cos(t) < .2)
            see &= ~((light > 66) & (np.abs(X[..., 0]) > 64) & (X[..., 1] > 188) & ((np.cos(t) < .5) | near))
            if near and v['a'] in (0, 15, 345):      # the shell's neck stands in front of his chest here, but the drawing shows skin
                see |= (who == names.index('head')) & (look(v['hair']) < .5) & (X[..., 1] > 186) & inside & (look(v['inn']) > .5)
        elif n == 'neck':
            see &= ((cv2.blur(skinlike(c).astype(np.float32), (5, 5)) > .3) | (light < 45) & (np.cos(t) > .5)) & (look(v['hair']) < .5)
        elif n == 'apron':                           # his drawn hands hang in front of it and are wider than the modelled ones
            see &= (look(v['arms']) < .5) & ((v['a'] == 0) | ~(cv2.blur(skinlike(c).astype(np.float32), (9, 9)) > .3))
            see &= (v['a'] == 0) | (light < 100)     # the rag comes from the front picture only
        elif p['cls'] == 'dark':
            see &= cv2.blur(c.max(2), (9, 9)) < 95
        elif p['cls'] == 'arm':
            bare = p['skin'][np.minimum((np.arange(h) / h * len(p['skin'])).astype(int), len(p['skin']) - 1)][:, None] > .5
            wide = cv2.blur(c, (7, 7))
            see &= np.where(bare, wide[..., 2].astype(int) - wide[..., 0] > 15, wide.max(2) > 60)
        elif p['cls'] == 'sleeve':
            see &= (cv2.blur(c.max(2), (9, 9)) > 60) & (cv2.blur(c[..., 1].astype(np.float32), (9, 9)) / cv2.blur(np.maximum(c[..., 2], 1).astype(np.float32), (9, 9)) > .83)
        s = np.where(see & (face > .14), face + main.get(v['a'], 0) * (face > .32), 0)
        if near:                                     # sharpest at collar height, fading into the full-body drawings lower down
            low = X[..., 1] + 20 * ndi.gaussian_filter(np.random.default_rng(3).standard_normal((h, w)), 11, mode='wrap') * 11 * 1.8        # a wandering edge, not a line across him
            s = s * (np.interp(X[..., 1], [244, 256], [.35, 0]) if np.cos(t) > .8 else np.interp(low, [236, 250], [3.2, 0])) if n == 'trunk' else s * np.interp(low, [266, 286], [3., 0]) if n != 'neck' else s * 3
        if n in ('trunk', 'apron', 'neck') and v['a'] not in main:
            s = s * .05                              # in between, chest and hips turn at different speeds from drawing to drawing
        if near and n != 'neck':                     # the two clips were lit a little differently
            for s2, c2, a2 in zip(score, color, turn):
                both = (s > 0) & (s2 > 0) & (X[..., 1] > 196) & (X[..., 1] < 262)
                if a2 == v['a'] and both.sum() > 300:
                    for this in ((light < 60) & (c2.max(2) < 60),) if n == 'trunk' else (light > 0,):     # black vest and pale shirt each their own
                        k2 = both & this
                        if k2.sum() > 150:
                            part = np.clip((95 - light) / 35, 0, 1) if n == 'trunk' else np.ones_like(light)
                            c = np.clip(c * (1 + part[..., None] * (np.clip(c2[k2].mean(0) / c[k2].mean(0), .7, 1.4) - 1)), 0, 255)
                    break
        score.append(s.astype(np.float32))
        color.append(c)
        turn.append(v['a'])
    S = np.stack(score)
    md = 'nearest' if op else 'wrap'
    soft = np.stack([ndi.gaussian_filter(s, (8, 8), mode=('nearest', md)) for s in S])
    lab = np.where(S > 0, soft + .15 * S, 0).argmax(0)
    has = S.max(0) > 0
    col, tot = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for k in np.unique(lab[has]):
        g = ndi.gaussian_filter(((lab == k) & has).astype(np.float32), 1.6, mode=('nearest', md)) * (S[k] > 0)
        col += g[..., None] * color[k]
        tot += g
    col /= np.maximum(tot, 1e-4)[..., None]
    hole = tot < .02
    three = lambda m: m if op else np.concatenate([m] * 3, 1)
    hole3 = cv2.dilate(three(hole).astype(np.uint8), np.ones((7, 7), np.uint8))
    x = old_tex.mirror(three(col), hole3 > 0)
    still = hole3 > 0 if p['cls'] not in ('dark', 'arm') else np.zeros_like(hole3, bool)
    x = np.where(np.isfinite(x), x, 0).clip(0, 255)
    if still.any():                                  # carried-on cloth: calmer than the drawn part, so repeats don't show
        a = cv2.GaussianBlur(still.astype(np.float32), (0, 0), 3)[..., None]
        x = x * (1 - .55 * a) + cv2.bilateralFilter(x.astype(np.float32), 9, 40, 7) * .55 * a
    if n in ('trunk', 'neck'):
        x = three_front(x, three, X, N, views, names, h, w)
    if n == 'trunk':                                 # sunlit chips on the standing collar: the shirt's own color, no brighter than the rest of it
        hi = x.max(2)
        a = np.clip((hi - 118) / 20, 0, 1) * np.clip((x[..., 1] / np.maximum(hi, 1) - .73) / .03, 0, 1) * three((X[..., 1] < 236).astype(np.float32))
        x = x * (1 - a[..., None]) + np.float32([.70, .85, 1.]) * (118 + .25 * (hi - 118))[..., None] * a[..., None]
    if n in ('trunk', 'neck'):                       # the throat behind his beard, which nobody drew: skin in the beard's shadow, hatched
        f = np.degrees(np.arccos(np.clip((X[..., 2] + 16) / np.hypot(X[..., 0], X[..., 2] + 16), -1, 1)))
        lost = cv2.dilate(hole.astype(np.uint8), np.ones((9, 5), np.uint8)) > 0
        under = three(TIPS[names_key(h, w)] | lost & ~FRONT[names_key(h, w)] & ((f < 62) & (X[..., 1] < 246) if n == 'trunk' else np.ones_like(lost))).astype(np.float32)
        a = cv2.GaussianBlur(under, (0, 0), 2.5)[..., None]
        yy, xx = np.mgrid[:under.shape[0], :under.shape[1]]
        lines = np.clip(np.sin((xx * .9 + yy * .35) * .62 + 1.7 * np.sin(yy * .09 + xx * .02)) * 3 - 1.6, 0, 1)[..., None]
        x = x * (1 - a) + (np.float32([17, 22, 31]) * (1 - .12 * lines)) * a
    x = x.astype(np.uint8)
    return (x if op else x[:, w:2 * w]), hole


def heads():
    """His head from every sixth of a tenth of a turn, cut free of collar and clothes, in body units times ZOOM."""
    F = Q.FACE
    T, A, FR = F['T'], F['A'], F['F']
    shell = next(p for p in Q.parts if p['name'] == 'head')
    rest = [p for p in Q.parts if p['name'] in ('trunk', 'neck', 'L arm', 'R arm')]
    V, FA, ID = scene([shell, *rest])
    V = V.astype(np.float64)
    lens, yc = float(F['DC']) / Q.FACE_SCALE, (float(F['YC']) / Q.FACE_SCALE) + Q.FACE_AT[1]
    cw, ch, y0, zoom = 200, 225, 14, 1.9
    CW, CH = int(cw * zoom), int(ch * zoom)
    sheet, info = np.zeros((6 * CH, 10 * CW, 4), np.uint8), []
    came = []
    pick = [k for k, f in enumerate(FR) if f >= 15]   # his eyes are shut in the first dozen drawings
    for i in range(60):
        k = min(pick, key=lambda k: abs((T[k] - i * 6 + 180) % 360 - 180))
        q = cv2.imread(str(FORGE / f'face/fq/{int(FR[k]):04d}.png'), -1)
        th = np.radians(T[k])
        c, s = np.cos(th), np.sin(th)
        X = (V - Q.FACE_AT) * Q.FACE_SCALE
        d = X[:, 0] * s + X[:, 2] * c
        kk = 1 + d / float(F['DC'])
        clip = np.stack([A[k] + (X[:, 0] * c - X[:, 2] * s) * kk, float(F['YC']) + (X[:, 1] - float(F['YC'])) * kk], 1)
        d2 = V[:, 0] * s + V[:, 2] * c
        k2 = 1 + d2 / lens
        cell = np.stack([(cw / 2 + (V[:, 0] * c - V[:, 2] * s) * k2) * zoom, (yc + (V[:, 1] - yc) * k2 - y0) * zoom], 1)
        near = d > np.percentile(d, 55)
        M = np.linalg.lstsq(np.c_[cell[near], np.ones(near.sum())], clip[near], rcond=None)[0].T
        pic = cv2.warpAffine(np.dstack([q[..., :3] * (q[..., 3:] / 255.), q[..., 3]]).astype(np.uint8), M.astype(np.float32), (CW * 2, CH * 2) if False else (CW, CH),
                             flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
        z, t, _ = raster(cell, d2, FA, CW, CH, False)
        who = np.where(t >= 0, ID[np.maximum(t, 0)], -1)
        cloth = who > 0
        mine = who == 0
        row = np.arange(CH)[:, None] / zoom + y0
        keep = np.where(cloth, 0., 1.) * np.where((who < 0) & (row > 178), 0, 1)
        al = pic[..., 3].astype(np.float32) / 255
        rgb = pic[..., :3] / np.maximum(al, .02)[..., None]
        lum = rgb.mean(2)
        calm = cv2.blur(lum * lum, (5, 5)) - cv2.blur(lum, (5, 5)) ** 2 < 14
        paper = (lum > 168) & (rgb.max(2) - rgb.min(2) < 12) & calm & (al > .5)
        pale = (cv2.dilate(paper.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (lum > 150)
        pale |= (lum > 160) & (ndi.distance_transform_edt(cv2.erode((al > .5).astype(np.uint8) * (1 - pale.astype(np.uint8)), np.ones((2, 2), np.uint8))) < 5)
        pale &= (rgb.max(2) - rgb.min(2) < 16) & (row < 172)      # paper showing between strands of hair
        al = al * (1 - cv2.GaussianBlur(cv2.dilate(pale.astype(np.float32), np.ones((3, 3))), (0, 0), .7).clip(0, 1))
        sat, hi = rgb.max(2) - rgb.min(2), rgb.max(2)
        # along the collar the drawing decides: beard and hair are gray, shirt, strap and vest are not
        band = (cv2.dilate(cloth.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & (row > 150)
        ahead = -(np.arange(CW)[None] / zoom - cw / 2) * s if abs(s) > .35 else np.zeros((1, CW))         # how far out of his chest, in profile
        gray = cv2.GaussianBlur(((sat < 21) & (hi > 62) & (hi < 215)).astype(np.float32), (0, 0), 2.2)
        keep = np.where(band & cloth & (ahead > -4) & (gray > .5) & (cv2.dilate(mine.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0), 1, keep)
        shirt = cv2.GaussianBlur(((rgb[..., 1] / np.maximum(rgb[..., 2], 1) > .84) & (sat > 22) & (hi > 80)).astype(np.float32), (0, 0), 1.5)
        keep = np.where(band & (shirt > .45), 0, keep)
        keep = cv2.GaussianBlur(cv2.morphologyEx(keep.astype(np.float32), cv2.MORPH_OPEN, np.ones((5, 5))), (0, 0), 1.3)
        low = row > 160
        flap = cv2.morphologyEx((keep > .5).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        keep = np.where(row > 176, keep * cv2.GaussianBlur(cv2.dilate(flap, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1), keep)
        dark = cv2.GaussianBlur((hi < 30).astype(np.float32), (0, 0), 3) > .8                       # corners of vest at the side of his neck
        side_ = np.abs(np.arange(CW)[None] / zoom - cw / 2) > 34 * abs(c) + 22 * abs(s) + 10
        keep = np.where(low & (cv2.dilate((dark & side_).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (hi < 55), 0, keep)
        # what the collar hid or the tests above took off his neck: bare neck in shadow, down to where the body's own collar starts
        side_on = abs(s) > .85
        if side_on:                              # in profile the shell's throat reaches past his shirt: only beard belongs out there
            keep = np.where((row > 198) & (ahead > 14) & (ahead < 38) | (row > 207) & (ahead > 14) | (row > 161) & (ahead < -30), 0, keep)      # his beard ends at 198, his hair at 157
        # his neck is part of the body: the drawn one fades into it below the ears
        bare = cv2.GaussianBlur((skinlike(rgb[..., ::1]) | (hi < 40)).astype(np.float32), (0, 0), 2)
        bare = np.where(gray > .35, 0, np.clip(bare * 1.6, 0, 1))
        beard = cv2.morphologyEx(((gray > .4) | (hi < 62) & (sat < 15)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        beard = cv2.dilate(cv2.morphologyEx(beard, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), np.ones((5, 5), np.uint8)) > 0
        if side_on:
            beard |= (ahead > 14) & (row < 198) | (ahead > 38) & (row < 207)
        if c > .3:                               # from in front the body carries his neck and collar: only beard goes below his jaw here
            fur = cv2.morphologyEx((gray > .4).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            n_, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(fur, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8)))
            if n_ > 1:
                beard = cv2.dilate(np.isin(lab, 1 + np.where(st[1:, 4] > 2500)[0]).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        stay = np.clip((186 - row) / 12, 0, 1)
        keep = keep * np.where(beard & (row < 214) & (~side_on | (ahead > 6) | (row < 186)), 1, stay + (1 - stay) * (1 - bare) * (row < 192) * (c <= .3))
        n_, lab, st, _ = cv2.connectedComponentsWithStats((al * keep > .3).astype(np.uint8))
        big = lab == 1 + int(np.argmax(st[1:, 4]))
        al = al * keep * np.where(low, cv2.dilate(big.astype(np.uint8), np.ones((3, 3), np.uint8)), 1)
        solid = cv2.erode((al > .97).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0        # colors at the edge come from inside it, so no paper shows
        lab = ndi.distance_transform_edt(~solid, return_distances=False, return_indices=True)
        out = np.where(solid[..., None], rgb, rgb[lab[0], lab[1]])
        out = np.dstack([out[..., ::-1], al * 255]).clip(0, 255).round().astype(np.uint8)
        out[:, :1, 3] = out[:, -1:, 3] = out[-1:, :, 3] = 0
        r, cc = divmod(i, 10)
        sheet[r * CH:(r + 1) * CH, cc * CW:(cc + 1) * CW] = out
        info.append([round(float(T[k]) % 360, 3), cw / 2])
        came.append([int(FR[k]), M.round(5).tolist()])               # which drawing, and how to get from the cell back to it
    meta = dict(heads=info, cell=[CW, CH], sheet=[10 * CW, 6 * CH], pane=[0, y0, zoom, 10], lens=[lens, yc], came=came)
    return sheet, meta


if __name__ == '__main__':
    ps = Q.build()
    names = [p['name'] for p in ps]
    what = sys.argv[1:] or ['body', 'heads']
    if 'body' in what:
        views = frames()
        V, FA, ID = scene(ps)
        KEEP = ~np.isin(ID, [i for i, p in enumerate(ps) if p['cls'] == 'prop'])
        for v in views:
            P, D = shot(v, V)
            z, t, _ = raster(P, D, FA[KEEP], W, H, False)
            v['z'], v['who'] = z.astype(np.float32), np.where(t >= 0, ID[KEEP][np.maximum(t, 0)], -1)
            v['arms'] = cv2.dilate(np.isin(v['who'], [i for i, n in enumerate(names) if 'hand' in n or 'arm' in n]).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(np.float32)
            v['hair'] = gray_hair(v['rgb'] if v['rgb'].shape[1] == W else cv2.warpAffine(v['rgb'], v['k'], (W, H), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP), 2.2 if 'near' in v else 1.1)
            v['inn'] = cv2.erode((v['al'] > 247).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        out, unseen = {'head': np.zeros((16, 16, 3), np.uint8)}, {}
        for i, p in enumerate(ps):
            if p['cls'] in ('hand', 'prop', 'head'):
                continue
            out[p['name']], hole = bake(p, i, views, names)
            unseen[p['name']] = hole
            print(p['name'], out[p['name']].shape, 'unseen %.2f' % hole.mean(), flush=True)
        np.savez(Q.HERE + 'tex.npz', **out)
        np.savez(Q.HERE + 'unseen.npz', **unseen)              # finish.py draws plain cloth there
    if 'heads' in what:
        sheet, meta = heads()
        cv2.imwrite(str(FORGE / 'heads.png'), cv2.cvtColor(sheet, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        (FORGE / 'heads.json').write_text(json.dumps(meta))
