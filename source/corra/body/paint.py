"""paint.py: a flat picture for every part of her body, each spot taken from whichever of the four drawings faces it.

The front is Skylar's full-body picture (half again as sharp as the clip); left, back and right are drawings 64, 118 and 169 of the clip.
What an arm or a hand covers is carried on from the same cloth above or below it. Writes body/painted.npy."""
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

from see import B, cam, render
import parts as Q
import hands
from body3 import CLEAN, CLIP, FRONT, KEYS, PAINTED, SECOND, SIDE2, THIRD, TRY, drop, side, to_head

FINE = 2.                                           # picture pixels to a unit


def views(ps):
    out = []
    boots = [i for i, p in enumerate(ps) if p['name'][2:] == 'boot']
    for t, (f, ax) in KEYS.items():
        q = cv2.imread(B + 'front.png' if t == 0 else f'{B}fq/{f:04d}.png', -1)
        k = np.linalg.inv(np.vstack([FRONT, [0, 0, 1]]))[:2] if t == 0 else np.array([[1., 0, 0], [0, 1, 0]])
        new = SECOND and (t != 180 or THIRD)                      # no new drawing of her back: the first one, on the new shape
        if new:
            q, k = cv2.imread(B + ('new-front.png' if t == 0 else 'new-side.png'), -1), SIDE2.get(t, k)
            if THIRD and t in CLIP:
                q = cv2.imread(f'{B}../turn2/fq/{CLIP[t][0]:04d}.png', -1)
            elif THIRD and t == 0:
                q = cv2.imread(B + '../turn2/front.png', -1)
        rgb, al = q[..., :3].astype(np.float32), q[..., 3]
        # colors at her edge come from inside it, so no page shows
        lo, hi = rgb.min(2), rgb.max(2)
        page = cv2.morphologyEx(((lo > 112) & (hi - lo < 14)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))      # paper left between strands of hair, arm and side
        ground = (hi - lo < 13) & (np.arange(len(rgb))[:, None] > (1085 * k[1, 1] + k[1, 2] if new else 1085 if t else 1085 * 1.47 + 6))        # the shadow under her boots, which are brown
        # but a boot's own dark leather is as gray as the ground
        on = np.isin(render(ps, t, ax, up=1.)[1], boots).astype(np.uint8)
        on = cv2.warpAffine(cv2.erode(on, np.ones((7, 7), np.uint8)), k, rgb.shape[1::-1], flags=cv2.INTER_NEAREST) > 0
        ground &= ~on
        if new and t == 0:                             # her undershirt is as pale as the page
            page[380:520, 530:625] = 0
        page = cv2.dilate(np.maximum(page, cv2.morphologyEx(ground.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))), np.ones((7, 7), np.uint8)) > 0
        solid = (cv2.erode((al > 250).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~page
        at = ndi.distance_transform_edt(~solid, return_distances=False, return_indices=True)
        out.append(dict(turn=t, ax=ax, k=k, rgb=rgb[at[0], at[1]], al=al, solid=solid.astype(np.float32), deep=cv2.erode(solid.astype(np.uint8), np.ones((25, 25) if t == 0 or new else (17, 17), np.uint8)).astype(np.float32), new=new))
    if not SECOND:
        locks(out)
    # the clip was lit a touch differently: bring its cloth to the picture's
    tone = lambda v: np.median(v['rgb'][(v['solid'] > 0) & (np.ptp(v['rgb'], axis=2) < 24) & (v['rgb'].max(2) > 55)], 0)
    want = tone(out[0])
    for v in out[1:]:
        g = want / tone(v)
        print(v['turn'], 'cloth brought over by', g.round(2))
        v['rgb'] = np.clip(v['rgb'] * g, 0, 255)
    return out


def locks(out):
    """A lock of hair lies on her collar in the first front picture. The head brings its own."""
    f = out[0]['rgb']
    m = np.zeros(f.shape[:2], np.uint8)
    for line in ([(48, 50), (50, 62), (58, 78), (60, 92), (52, 102), (58, 112), (60, 128), (54, 145), (48, 155), (50, 168), (58, 174)],
                 [(62, 45), (52, 62), (49, 85), (50, 98), (58, 108), (62, 125), (60, 140), (50, 150)]):
        cv2.polylines(m, [np.array(line) + [440, 270]], False, 1, 12)
    # the same place on her other shoulder, turned over so that the two edges of the collar meet
    a, x = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)[..., None], np.arange(f.shape[1])
    low = np.clip((np.arange(f.shape[0]) - 388) / 12, 0, 1)[:, None, None]          # lower down the badge is in the way there: the cloth beside it instead
    turned, beside = f[:, np.clip(2 * (440 + 141) - x, 0, f.shape[1] - 1)], f[:, np.clip(x + 26, 0, f.shape[1] - 1)]
    out[0]['rgb'] = f * (1 - a) + (turned * (1 - low) + beside * low) * a
    # a thin strand is left beside her neck on both sides now: brown on gray cloth
    f = out[0]['rgb'].clip(0, 255).astype(np.uint8)
    y, x = np.mgrid[:f.shape[0], :f.shape[1]]
    x, y = np.abs(x * FRONT[0, 0] + FRONT[0, 2] - KEYS[0][1]), y * FRONT[1, 1] + FRONT[1, 2]
    d = cv2.GaussianBlur(f.astype(np.float32), (0, 0), 1)
    m = (d[..., 2] - d[..., 0] > 9) & (x > 35) & (x < 72) & (y > 190) & (y < 240)
    out[0]['rgb'] = cv2.inpaint(f, cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)), 5, cv2.INPAINT_TELEA).astype(np.float32)


def grid(p):
    """The part's surface as a picture of points, and which way each one faces."""
    P = p['P'].astype(np.float32)
    op = p.get('open', False)
    N = Q.normals(P, op)
    mid = P.mean(1, keepdims=True)
    N = N * np.sign((N * (P - mid)).sum(2).mean())
    if not op:
        P, N = np.concatenate([P, P[:, :1]], 1), np.concatenate([N, N[:, :1]], 1)
    down = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1))]
    across = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2).max(0))]
    h, w = int(down[-1] * FINE) + 2, int(across[-1] * FINE) + 2
    y, x = np.interp(np.linspace(0, down[-1], h), down, np.arange(len(down))), np.interp(np.linspace(0, across[-1], w), across, np.arange(len(across)))
    X, Y = np.meshgrid(x.astype(np.float32), y.astype(np.float32))
    up = lambda a: np.dstack([cv2.remap(a[..., j].astype(np.float32), X, Y, cv2.INTER_LINEAR) for j in range(3)])
    n, m = p['P'].shape[:2]
    u = np.interp(np.arange(m), np.arange(len(across)), across) / across[-1] * (w - 1)
    v = down / down[-1] * (h - 1)
    uv = np.stack(np.broadcast_arrays(u[None], v[:, None]), 2).reshape(-1, 2)
    G = up(N)
    return up(P), G / (np.linalg.norm(G, axis=2, keepdims=True) + 1e-6), uv


def close_up(f):
    """One drawing of the close-up clip, and where body points fall in it. Used for the skin at her throat, so it runs on from the neck, and for
    her back between the shoulders comes from the close-up clip, where her hair is up: in the full-body clip a tail of hair hangs over it."""
    from depth import project
    c = np.load('/home/user/forge/corra/cameras.npz')
    q = cv2.imread(f'/home/user/forge/corra/up/{f:04d}.png').astype(np.float32)
    k = c['cam'][f - 1].copy()
    if f == 1:
        k[1] -= np.radians(2.8)                         # as in head/form.py
    return q, lambda X: project(k, to_head(X), float(c['dc']), float(c['yc']))


SKIN = lambda c: (c[..., 2] - c[..., 0] > 22) & (c[..., 2] > 70)


def bake(p, i, vs, names, spare=None):
    X, N, uv = grid(p)
    h, w = X.shape[:2]
    n, cls = p['name'], p['cls']
    kin = [i] + [k for k, m in enumerate(names) if {n, m} == {'trunk', 'apron'}]
    S, C = [], []
    for v in vs:
        t = np.radians(v['turn'])
        face = N[..., 0] * np.sin(t) + N[..., 2] * np.cos(t)
        q, d = cam(X.reshape(-1, 3).astype(np.float64), v['turn'], v['ax'])
        k = v['k']
        look = lambda m, a, f=cv2.INTER_LINEAR: cv2.remap(m, a[:, 0].reshape(h, w).astype(np.float32), a[:, 1].reshape(h, w).astype(np.float32), f, borderMode=cv2.BORDER_REPLICATE)
        if v['new']:                                  # drawn flat: heights as they are. Her arms hang a little further back than in the first set, and nearer her side below the elbow
            limb_ = cls in ('arm', 'sleeve', 'skin')
            y_ = drop(X[..., 1].ravel().astype(float), limb_)
            x_ = q[:, 0] + (16 * np.sign(180 - v['turn']) if limb_ and v['turn'] else 0)
            if cls == 'skin' and v['turn'] == 0:
                x_ = x_ - np.sign(X[..., 0].ravel()) * np.interp(y_, [476, 489, 530, 557], [9, 9, 4, 1])
            if n == 'apron':                          # the drawn hem lies on hers, wherever either is
                own_ = drop(np.broadcast_to(X[-3:-2, :, 1], (h, w)).ravel().astype(float))
                goal = np.interp(np.abs(X[..., 0].ravel()), [0, 68, 100, 119, 143], [854, 849, 840, 829, 816]) if v['turn'] in (0, 180) else np.interp(X[..., 2].ravel(), [-122, -101, -44, 17, 84, 103, 124], [822, 839, 853, 858, 851, 843, 824])
                y_ = np.where(y_ > 680, 680 + (y_ - 680) * (goal - 2.5 - 680) / (own_ - 680), y_)
            at = np.c_[x_, y_] @ k[:, :2].T + k[:, 2]
        else:
            at = q @ k[:, :2].T + k[:, 2]
        c = look(v['rgb'], at, cv2.INTER_CUBIC).clip(0, 255)
        who = look(v['own'].astype(np.float32), q * v['up'], cv2.INTER_NEAREST).astype(int)
        see = np.isin(who, kin) & (look(v['solid'], at) > .5)
        soft = cv2.blur(SKIN(c).astype(np.float32), (9, 9)) > .35
        if cls in ('trunk', 'dark', 'arm', 'sleeve') and n[2:] != 'boot':
            throat = (n == 'trunk') & (np.abs(X[..., 0]) < 46) & (X[..., 1] < 325) & (v['turn'] == 0)
            see &= ~soft | throat
        if cls == 'skin':
            see &= (np.arange(h)[:, None] > 98 * FINE) & (cv2.blur(SKIN(c).astype(np.float32), (5, 5)) > .5)
        if SECOND and v['turn'] in (90, 270) and n in ('belt', 'apron'):      # knot and sash come from the front alone, or they show twice
            see &= X[..., 2] < 38
        if cls == 'arm' or n == 'trunk':                 # the inked outline of her shoulders would lie on top of them
            see &= (look(v['deep'], at) > .5) | (X[..., 1] > 275) | (np.abs(X[..., 0]) < 58)
        if n == 'trunk' and v['turn'] in (90, 270):
            see &= ~((np.abs(X[..., 0]) > 60) & (X[..., 1] < 440))      # that is her sleeve
        if n == 'trunk' and v['turn'] == 180 and not THIRD:         # her tail of hair hangs there in the clip; it is a bun now
            b, at_b = close_up(150)
            a = np.clip((326 - X[..., 1]) / 24, 0, 1) * np.clip((62 - np.abs(X[..., 0])) / 10, 0, 1) * (face > .1)
            z = at_b(X.reshape(-1, 3).astype(np.float64))
            b = look(b, z, cv2.INTER_AREA)
            m = (np.abs(X[..., 0]) < 60) & (X[..., 1] > 245) & (X[..., 1] < 320) & (face > .4)
            b = np.clip(b * np.median(c[see & ~hairy(c) & (face > .4)], 0) / np.median(b[m & ~hairy(b)], 0), 0, 255)
            see = np.where(a > 0, ~hairy(b) & (face > .1), see & ~hairy(c))
            c = c * (1 - a[..., None]) + b * a[..., None]
        if n == 'trunk' and v['turn'] == 0:
            b, at_b = close_up(1)
            b = look(b, at_b(X.reshape(-1, 3).astype(np.float64)), cv2.INTER_AREA)
            low_ = Q.neckline(X[..., 0]) - 3 if SECOND else 330          # skin down to her undershirt
            m = (np.abs(X[..., 0]) < 44) & (X[..., 1] < np.minimum(320, low_)) & (cv2.blur((SKIN(c) & SKIN(b)).astype(np.float32), (5, 5)) > .9)
            v['skin'] = np.median(b[m], 0) / np.median(c[m], 0)
            a = cv2.GaussianBlur((m & (X[..., 1] < 285)).astype(np.float32), (0, 0), 1.5)[..., None]
            bare = cv2.GaussianBlur((SKIN(c) & (np.abs(X[..., 0]) < 44) & (X[..., 1] < low_)).astype(np.float32), (0, 0), 1)[..., None]
            c = c * (1 + bare * (v['skin'] - 1))
            if SECOND:                                # the whole neck is that drawing's now (throat.py)
                np.save(B + CLEAN.replace('front', 'tone'), v['skin'])
                a = a * 0
            c = c * (1 - a) + b * a
        least = .64 if n == 'apron' else .3 if n == 'trunk' else .36 if n[2:] == 'boot' else .42 if cls == 'skin' else .12
        more = .12 if v['turn'] in (0, 180) else 0
        if n[2:] == 'boot':                           # the laces come from the front picture alone, or they show twice
            least, more = {0: (.24, 2), 180: (.62, .5)}.get(v['turn'], (.12, 0))
            least = np.maximum(least, np.interp(X[..., 1], [1055, 1092], [0, .55]))
        if SECOND and v['turn'] == 0 and n == 'apron':
            least = np.where(X[..., 2] > 34, .25, least)
        S.append(np.where(see & (face > least), face + more, 0).astype(np.float32))
        C.append(c)
    S = np.stack(S)
    md = 'nearest' if p.get('open') and not p.get('round') else 'wrap'
    soft = np.stack([ndi.gaussian_filter(s, (6, 6), mode=('nearest', md)) for s in S])
    lab = np.where(S > 0, soft + .2 * S, 0).argmax(0)
    has = S.max(0) > 0
    col, tot = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for k in range(len(vs)):
        g = ndi.gaussian_filter(((lab == k) & has).astype(np.float32), 8 if n[2:] == 'boot' else 5 if cls == 'skin' else 1.5, mode=('nearest', md)) * (S[k] > 0)
        col += g[..., None] * C[k]
        tot += g
    col /= np.maximum(tot, 1e-4)[..., None]
    hole = cv2.dilate((tot < .02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if cls in ('arm', 'sleeve', 'skin') or n[2:] in ('leg', 'boot'):
        col, hole = other_side(col, hole, X)
    if n == 'belt':
        col, hole = sideways(col, hole, hole & False)
    if n == 'trunk':
        low = X[..., 1] > 424                           # behind the belt
        side = hole & ~low
        col, hole = under_arms(col if THIRD else tidy_back(col, X, spare), hole, low, X, spare)
    if n == 'trunk':                                    # inside the opening the cloth turns in, away from the light
        c0, c1, c2, c3 = p['keep']
        at = uv.reshape(*p['P'].shape[:2], 2)
        low = int(at[p['open_to'], 0, 1])
        for edge, skin in ((c0, c1), (c3, c2)):          # the same cloth in shade, and one hard-edged darker band where it goes in behind her
            a, b = sorted((at[0, edge, 0], at[0, skin, 0]))
            a, b = int(np.ceil(a)) + 1, int(b)
            t = np.abs(np.arange(a, b) - at[0, edge, 0]) / abs(at[0, skin, 0] - at[0, edge, 0])
            y, x = np.mgrid[:low, :b - a]
            m = col[:low, a - 14:a] if edge < skin else col[:low, b:b + 14]          # the drawn edge of the cloth has caught a line of skin
            if SECOND:                                   # and of her pale undershirt
                dull = np.median(m)
                pale = cv2.dilate((m.mean(-1) > max(1.6 * dull, 98)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                m[...] = np.where(pale[..., None], dull * .4, m)
            m[...] = np.where((m[..., 2] - m[..., 0] > (24 if SECOND else 9))[..., None], m.mean(-1, keepdims=True) * [.97, .98, 1.02] * .75, m)
            q = spare[np.abs((y + 40) % (2 * spare.shape[0] - 2) - spare.shape[0] + 1), 12 + x % (spare.shape[1] - 12)].astype(np.float32)[..., :3]
            band = t[None] + .05 * np.sin(y / 23.) + .03 * np.sin(y / 9. + 1)
            col[:low, a:b], hole[:low, a:b] = q * np.where(band > .7, .4, .64)[..., None], False
        if SECOND:                                       # beside the edge of the dress the drawing has the lit rim of the cloth: in the dress's shadow instead
            a, b = (int(v) for v in sorted((at[0, c1, 0], at[0, c2, 0])))
            x, y = X[:low, a - 1:b + 2, 0], X[:low, a - 1:b + 2, 1]
            k = np.clip((2.05 - np.minimum(I_(y, Q.OPEN['L']) - x, x + I_(y, Q.OPEN['R']))) / .5, 0, 1)[..., None]
            col[:low, a - 1:b + 2] = col[:low, a - 1:b + 2] * (1 - k) + np.array([24., 24, 27]) * k
        if TRY['shift'] and not SECOND:              # the second drawing has one
            a, b = sorted((at[0, c1, 0], at[0, c2, 0]))
            linen(col, hole, X, low, int(a), int(np.ceil(b)) + 1)
    if n[2:] == 'boot':
        k = 60
        m = np.concatenate([hole[:, -k:], hole, hole[:, :k]], 1).astype(np.uint8)
        q = np.concatenate([col[:, -k:], col, col[:, :k]], 1).clip(0, 255).astype(np.uint8)
        col, hole = cv2.inpaint(q, m, 7, cv2.INPAINT_TELEA)[:, k:-k].astype(np.float32), hole & False
    col = carry(col, hole, n)
    if SECOND and n == 'apron':                          # below the drawn hem lies the dark behind it: there the cloth just above goes on
        k = int((20 if THIRD else 9) * FINE)
        lum = cv2.blur(col.mean(-1), (3, 3))
        dark = cv2.dilate((lum[-k:] < .62 * np.median(lum[-3 * k:-k])).astype(np.uint8), np.ones((3, 9), np.uint8)) > 0
        col[-k:] = np.where(dark[..., None], col[-2 * k:-k][::-1], col[-k:])
        col[-3:] *= .45                                  # its inked edge
    if cls == 'arm' or n == 'trunk':
        col = calm(col, X, n)
    if cls == 'sleeve':                                 # the underside of the roll, in the dark
        k = int(17 * FINE)
        col[-k:] = np.median(col.reshape(-1, 3), 0) * np.linspace(.66, .3, k)[:, None, None]
        col[-k - 2:-k + 1] *= .4
    if cls == 'skin':                                   # the cuff's shadow, one hard edge
        d = np.arange(h)[:, None] / FINE - 59.5 - 2.2 * np.sin(np.linspace(0, 6.283, w) * 2 + 1)[None]
        col = col * np.where(d < 0, .52, np.where(d < 4.5, .74, 1))[..., None]
        col = col * vs[0]['skin']
    if n[2:] == 'boot':                                 # the rim: the leather below it, turned up
        col[:22] = col[44:22:-1] * .9
    if n[2:] == 'boot':                                 # the sole: nearly black, a welt, and a tread cut into its edge
        leather = np.median(col[(X[..., 1] > 1020) & (X[..., 1] < 1100)], 0)
        sole = X[..., 1] > 1106.5
        k = np.where((X[..., 1] > 1115) & (np.sin(np.hypot(X[..., 0], 0) * .9 + X[..., 2] * .75) > (.8 if SECOND else .55)), .42 if SECOND else .30, .74 if SECOND else .56)
        k = np.where((X[..., 1] < 1108.5), .16, k)
        col = np.where(sole[..., None], leather * k[..., None], col)
    return col, uv, hole



def linen(col, hole, X, low, a, b):
    """Her undershirt in the opening of the dress: plain undyed cloth, a stitched edge, small gathers. In no drawing and not in the book: a guess."""
    s = np.s_[:low, a:b]
    x, y = X[s][..., 0], X[s][..., 1]
    d = y - Q.neckline(x)                               # units below its edge
    rng = np.random.default_rng(4)
    weave = ndi.gaussian_filter(rng.normal(size=d.shape), (5, .6)) + ndi.gaussian_filter(rng.normal(size=d.shape), (.6, 5))
    c = np.array([112, 121, 131.]) * (1 + .045 * weave / weave.std())[..., None]
    for g in np.arange(-31, 32, 5.6):                    # gathers run down from the band, each its own length
        g, long_ = g + rng.uniform(-2, 2), rng.uniform(8, 34)
        w = .62 * np.clip(1 - (d - 6) / long_, 0, 1) * (d > 6)
        line = np.clip(w + .35 - np.abs(x - g * (1 - .004 * d) - .8 * np.sin(d / 7 + g)), 0, .5) * 2 * (w > 0)
        c *= (1 - .36 * line)[..., None]
        c *= 1 - .10 * ((x - g > 0) & (x - g < 1.7) & (d > 6) & (d < 6 + long_ * .7))[..., None]
    c *= np.where(np.abs(d - 5.6) < .5, .5, np.where(d < 5.6, 1.06, 1))[..., None]
    c *= np.where((np.abs(d - 3.9) < .4) & (np.sin(x * 2.4) > -.1), .72, 1)[..., None]
    edge = np.minimum(I_(y, Q.OPEN['L']) - x, x + I_(y, Q.OPEN['R']))                       # the dress throws one hard shadow on it
    c *= np.where(edge < 3.2 + .8 * np.sin(y / 5), .58, 1)[..., None]
    c = np.where((d < .9)[..., None], 26, c)            # inked edge, and its shadow on her skin above
    on = d > 0
    col[s] = np.where(on[..., None], c, col[s] * np.where(d > -1.6, .62, 1)[..., None])
    hole[s] &= ~on


def I_(y, k):
    return np.interp(y, *np.array(k, float).T)


def calm(col, X, n):
    """On top of her shoulders no drawing looks straight down: ink there is stretched into swirls. The thick ones go, the weave stays."""
    lum = cv2.GaussianBlur(col.mean(-1), (0, 0), 2)
    at = (X[..., 1] < 312) & ((np.abs(X[..., 0]) > 62) if n == 'trunk' else True)
    if not at.any():
        return col
    mid = np.median(lum[at])
    far = np.clip((312 - X[..., 1]) / 22, 0, 1) * (np.clip((np.abs(X[..., 0]) - 62) / 8, 0, 1) if n == 'trunk' else 1)
    base = cv2.GaussianBlur(col, (0, 0), 22)
    k = np.where(lum < mid, .12, .3) if n != 'trunk' else np.where(lum < mid, .25, .5)[..., None]           # dark strokes to a quarter of their strength
    k = cv2.GaussianBlur(k.astype(np.float32), (0, 0), 2)[..., None]
    want = np.median(col[at], 0) * .6 + base * .4
    return col + far[..., None] * ((want + (col - want) * k) - col)


def hairy(c):
    """Brown hair on gray cloth."""
    d = cv2.GaussianBlur(c[..., 2] - c[..., 0], (0, 0), 1.2)
    return cv2.dilate((d > 11).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0


def other_side(c, hole, X):
    """The inner side of an arm, leg or boot is never drawn: it takes the outer side's paint, turned over left to right."""
    h, w = hole.shape
    mid = (X.min(1, keepdims=True) + X.max(1, keepdims=True)) / 2
    a = np.unwrap(np.arctan2((X - mid)[..., 2], (X - mid)[..., 0])[h // 3])
    want = (np.pi - a - a.min()) % (2 * np.pi) + a.min()
    k = np.argsort(a)
    col = np.interp(want, a[k], np.arange(w)[k]).round().astype(int).clip(0, w - 1)
    ok = hole & ~hole[:, col]
    return np.where(ok[..., None], c[:, col], c), hole & ~ok


def tidy_back(c, X, spare):
    """The clip leaves ends of her hair on her back. The head brings its own."""
    c = c.copy()
    h, w = c.shape[:2]
    v, u = np.mgrid[:h, :w]
    mid = np.argmin(np.abs(np.degrees(np.arctan2(X[..., 2] + 2, X[..., 0]))[h // 2] + 90))
    a = np.zeros((h, w), np.float32)
    for x, y, rx, ry in ((mid, 308, 40, 44), (mid + 196, 355, 12, 12)):                    # what is left of the tail; a speck
        a = np.maximum(a, np.clip((1.25 - np.hypot((u - x) / rx, (v - y) / ry)) / .5, 0, 1))
    top = np.clip((114 - v) / 6, 0, 1) * np.clip((200 - np.abs(u - mid)) / 24, 0, 1)      # what hangs over her collar, down to its drawn edge: the head has a real one
    a = np.maximum(a, top.astype(np.float32))
    new = np.zeros_like(c)
    lo, hi = max(mid - 210, 0), min(mid + 210, w)
    new[:, lo:hi] = spare[:h, :hi - lo]
    c = c * (1 - a[..., None]) + new * a[..., None]
    box = np.s_[60:300, mid - 190:mid + 190]
    dark = (cv2.GaussianBlur(c[box].mean(-1), (0, 0), 1) < 39).astype(np.uint8)
    dark[52:74] = 0                                    # the collar's edge
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    lock = np.isin(lab, [i for i in range(1, n) if st[i, 3] > 34 and st[i, 4] > 120]).astype(np.uint8)
    c[box] = cv2.inpaint(c[box].clip(0, 255).astype(np.uint8), cv2.dilate(lock, np.ones((5, 5), np.uint8)), 5, cv2.INPAINT_TELEA)
    return c


def under_arms(c, hole, low, X, spare):
    """Her sides, which her arms hide in every drawing: whole cloth from the back of her skirt. Mirrored folds made a pattern."""
    h, w = hole.shape
    c, hole = c.copy(), hole.copy()
    rows = (X[..., 1].mean(1) > 262) & (X[..., 1].mean(1) < 424)
    ang = np.degrees(np.arctan2(X[..., 2] + 2, X[..., 0]))[h // 2]                         # 0 her left, 90 ahead, -90 behind
    share = hole[rows].mean(0)
    for at in (0, 180):
        mid = int(np.argmin(np.abs((ang - at + 180) % 360 - 180)))
        roll = lambda a: np.roll(a, w // 2 - mid, axis=1)
        s = np.roll(share, w // 2 - mid)
        a = b = w // 2
        while s[a] > .12 and a > 20:
            a -= 1
        while s[b] > .12 and b < w - 20:
            b += 1
        src = roll(c)
        gone = roll(hole)
        x = np.arange(w)
        new, bad = np.zeros_like(src), np.ones_like(gone)
        lo, hi = max(a - 40, 0), min(b + 40, w)
        new[:, lo:hi], bad[:, lo:hi] = spare[:h, :hi - lo], False
        k = np.clip(np.minimum(x - a + 16, b + 16 - x) / 16, 0, 1)[None] * ~bad * ~low.any(1)[:, None]
        k = np.where(gone, ~bad, k * (x > a - 16) * (x < b + 16))
        k = np.where((x > a - 16) & (x < b + 16), k, 0)[..., None]
        out, g2 = src * (1 - k) + new * k, gone & ~(k[..., 0] > 0)
        c, hole = np.roll(out, mid - w // 2, axis=1), np.roll(g2, mid - w // 2, axis=1)
    side = hole & ~low                                                                      # what is still missing up at her shoulders
    c2, left = sideways(c, side | low, (X[..., 2] > 0) & (X[..., 0] > 18))
    return np.where((side & ~left)[..., None], c2, c), hole & ~(side & ~left)


def sideways(c, hole, skip):
    """Her sides under the arms: front and back cloth turned over at the edge of what is seen."""
    h, w = hole.shape
    out, left = c.copy(), hole.copy()
    for y in range(h):
        g = np.where(~hole[y])[0]
        if len(g) < w // 6:
            continue
        g3 = np.concatenate([g - w, g, g + w])
        x = np.where(hole[y])[0]
        j = np.searchsorted(g3, x)
        a, b = g3[j - 1], g3[np.minimum(j, len(g3) - 1)]
        near, other = np.where(x - a <= b - x, a, b), np.where(x - a <= b - x, b, a)
        src, src2 = (2 * near - x) % w, (2 * other - x) % w
        src = np.where(hole[y, src] | skip[y, src], src2, src)
        ok = ~hole[y, src] & ~skip[y, src]
        out[y, x[ok]], left[y, x[ok]] = c[y, src[ok]], False
    return out, left


def carry(c, hole, n):
    """Fill what no drawing shows. Cloth hangs, so a gap takes the same column from below it (or above), turned over like a mirror so no line jumps."""
    c = c.copy()
    h, w = hole.shape
    small = hole.mean(0) < 1
    r = np.arange(h)
    for x in np.where(small & hole.any(0))[0]:
        bad = hole[:, x]
        lab, m = ndi.label(bad)
        for j in range(1, m + 1):
            a, b = np.where(lab == j)[0][[0, -1]]
            under, over = h - 1 - b, a
            k = r[a:b + 1]
            src = 2 * b + 1 - k if (under >= over) else 2 * a - 1 - k
            last = h - 1 - (40 if n == 'apron' else 0)     # not the stitched hem
            lo, hi = (b + 1, max(last, b + 1)) if under >= over else (0, a - 1)
            span = max(hi - lo, 1)
            src = lo + np.abs((src - lo + span) % (2 * span) - span) if n != 'x' else src
            src = np.clip(src, lo, hi)
            good = ~bad[src]
            c[k[good], x] = c[src[good], x]
            hole[k[good], x] = False
    if hole.any():
        at = ndi.distance_transform_edt(np.concatenate([hole] * 3, 1), return_distances=False, return_indices=True)[:, :, w:2 * w]
        c = np.where(hole[..., None], np.concatenate([c] * 3, 1)[at[0], at[1]], c)
    return c


def stocking(t):
    """The drawn hem lies over the top of her stockings, with its shadow and a sliver of what is behind her. Above that line they get the clean knit from below it, turned over so the ribs run on."""
    top, low = 730, 900                                # rows of the clean knit
    y = np.arange(top + 20)
    k = (top - y) % (2 * (low - top))
    t = t.astype(float)
    knit = t[top + np.where(k < low - top, k, 2 * (low - top) - 1 - k)]
    a = np.clip((y - top) / 20, 0, 1)[:, None, None]
    t[:top + 20] = knit * (1 - a) + t[:top + 20] * a
    return t


def main():
    ps = Q.build()
    names = [p['name'] for p in ps]
    vs = views(ps)
    np.save(B + CLEAN, vs[0]['rgb'].astype(np.uint8))
    for v in vs:
        _, v['own'] = render(ps, v['turn'], v['ax'])
        v['up'] = 1.5
        # a hand in front of her dress is wider in the drawings than the modelled one
        arms = np.isin(v['own'], [i for i, n in enumerate(names) if n[2:] in ('hand', 'fore', 'cuff', 'arm')])
        near = cv2.dilate(arms.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
        near |= cv2.dilate(np.isin(v['own'], [i for i, n in enumerate(names) if n[2:] == 'hand']).astype(np.uint8), np.ones((39, 39), np.uint8)) > 0
        body = np.isin(v['own'], [i for i, n in enumerate(names) if n in ('trunk', 'apron', 'belt')])
        if v['turn'] in (90, 270):                     # and drops a shadow on the skirt
            near |= cv2.dilate(np.isin(v['own'], [i for i, n in enumerate(names) if n[2:] in ('hand', 'fore')]).astype(np.uint8), np.ones((81, 111 if SECOND else 45), np.uint8), anchor=(55 if SECOND else 22, 74)) > 0
        v['own'] = np.where(near & body, -1, v['own'])
        # stay off the ink line between one piece and the next
        o = np.where(body & (v['own'] >= 0), 0, v['own']).astype(np.float32)
        edge = cv2.dilate(o, np.ones((7, 7))) != cv2.erode(o, np.ones((7, 7)))
        v['own'] = np.where(edge, -1, v['own'])
    seen, skins = [], {}
    order = sorted(range(len(ps)), key=lambda i: (names[i] != 'apron', names[i] != 'trunk'))          # the skirt first: the bodice borrows cloth from it
    spare = None
    for i in order:
        p = ps[i]
        if p['cls'] == 'hand':
            arm_ = np.median(np.concatenate([q['tex'][170:].reshape(-1, 3) for q in ps if q['name'][2:] == 'fore' and 'tex' in q]), 0)
            skins = skins or dict(zip('LR', hands.skins(arm_)))
            hands.wear(p, skins[p['name'][0]])
            continue
        p['tex'], p['uv'], hole = bake(p, i, vs, names, spare)
        if p['name'] == 'apron':
            spare = p['tex'][110:, 1030:]
        if p['name'][2:] == 'leg':
            p['tex'] = stocking(p['tex'])
        p['tex'] = p['tex'].clip(0, 255).astype(np.uint8)
        seen.append(f"{p['name']} {p['tex'].shape[1]}x{p['tex'].shape[0]}")
    for p in ps:                                       # the seam twice, once for each end of the picture
        if p['cls'] != 'hand' and not p.get('open'):
            a, b, c = p['P'].shape
            wide = p['tex'].shape[1] - 1
            uv = p['uv'].reshape(a, b, 2)
            p['uv'] = np.concatenate([uv, np.stack([np.full((a, 1), wide), uv[:, :1, 1]], 2)], 1).reshape(-1, 2)
            W = p['W'].reshape(a, b, -1)
            p['P'], p['W'] = np.concatenate([p['P'], p['P'][:, :1]], 1), np.concatenate([W, W[:, :1]], 1).reshape(a * (b + 1), -1)
            p['open'] = p['round'] = True
    print(', '.join(seen))
    if SECOND:
        for p in ps:
            P = p['P'] = p['P'].copy()
            P[..., 1] += drop(side('wr', 1)[1], True) - side('wr', 1)[1] if p['cls'] == 'hand' else drop(P[..., 1], p['cls'] in ('arm', 'sleeve', 'skin')) - P[..., 1]
    np.save(B + PAINTED, np.array(ps, dtype=object), allow_pickle=True)


if __name__ == '__main__':
    main()
