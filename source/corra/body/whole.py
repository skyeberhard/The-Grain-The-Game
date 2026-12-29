"""whole.py OUT.jpg [turns...] [zoom=…] [top=…] [tall=…]: head and body together, seen from any side. No graphics card needed."""
import sys

import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from see import B, cam
import parts as Q
from body3 import CLEAN, CLIP, DC, FRONT, LIFT, SECOND, SIDE2, THIRD, KEYS, PAINTED, YC, drop, to_head
import bust
import look

K = .259
PIVOT, NOD = np.array([0., 700., -80.]), 4.7        # head on she is drawn looking down this much, from the sides level


def held(V, name=''):
    """How much of her stays with her chest when her head moves: nothing above the jaw, all of it down at the collar. Neck and throat twist in between, as one."""
    if name == 'shirt':
        return np.ones(len(V))
    if name not in ('skin', 'throat', 'side'):
        return np.zeros(len(V))
    return np.interp(V[:, 1], [650, 765], [0, 1]) * np.interp(V[:, 2], [72, 98], [1, 0])


def nod(V, deg, name=''):
    """Her head tipped forward; her neck follows it less and less down to the collar."""
    k = np.radians(deg) * (1 - held(V, name))
    V = V - np.outer(1 - held(V, name), [0, LIFT / K, 0])          # a longer neck: it stretches between collar and jaw
    y, z = V[:, 1] - PIVOT[1], V[:, 2] - PIVOT[2]
    return np.stack([V[:, 0], PIVOT[1] + y * np.cos(k) + z * np.sin(k), PIVOT[2] - y * np.sin(k) + z * np.cos(k)], 1)


def collars(trunk):
    """The two flaps of her collar, laid on the shoulders of the body. In front they wear what the dress wears there, so nothing shows from head on."""
    sheet, ks, t = bust.collar()
    P0 = sheet * K + [0, 23.7, -5.4]
    P0[..., 0] -= bust.CENTER * K
    j = np.arange(bust.NT)
    wide = 1 + .045 * np.interp(j, [12, 32], [1, 0]) * np.linspace(1.2, 0, len(P0))[:, None]          # behind, a touch wider than traced, up to where her hanging hair is cut
    P0[..., 0] *= wide
    P0[..., 2] = (P0[..., 2] + 25) * wide - 25
    P0[..., 1] -= 1.5 * np.interp(j, [12, 32], [1, 0])
    P0[..., 1] = drop(P0[..., 1])
    G = trunk['P'].astype(float)
    N = Q.normals(G)
    N *= np.sign((N * (G - G.mean(1, keepdims=True))).sum())
    on = np.zeros(G.shape[:2], bool)
    on[G[:, 0, 1] < 300] = True
    on[:, trunk['keep'][0]:trunk['keep'][3] + 1] = False
    tree, N = cKDTree(G[on]), N[on]
    front = np.load(B + CLEAN).astype(np.float32)
    out = []
    for sx in (-1, 1):
        P = P0 * [sx, 1, 1]
        if SECOND:
            out += flap(lay(P, sx, tree, N), sx, front)
            continue
        for _ in range(6):                               # out of the cloth it lies on
            d, i = tree.query(P[3:], k=4)
            n = N[i].mean(2)
            n /= np.linalg.norm(n, axis=2, keepdims=True)
            deep = ((P[3:, :, None] - tree.data[i]) * n[:, :, None]).sum(3).mean(2)
            push = ndi.gaussian_filter(np.maximum(np.linspace(2.4, 1.3, 16)[:, None] - deep, 0) * (np.arange(bust.NT) > 1), (1.5, 3), mode='nearest')
            P[3:] += n * push[..., None]
        P[3:, 0, 0] = 0
        W = to_head(P) + [bust.CENTER, 0, 0]
        got = bust.sheet_paint(W, ks, t, sx)
        q = got[1]
        F = q['F']
        near = F[:, 0] % bust.NT >= 43
        uv, _ = cam(P[3:].reshape(-1, 3), 0, KEYS[0][1])
        if SECOND:
            uv[:, 1] = P[3:].reshape(-1, 3)[:, 1]        # as in paint.py
        k = np.linalg.inv(np.vstack([FRONT, [0, 0, 1]]))[:2]
        got.append(dict(q, F=F[near], T=np.c_[uv @ k[:, :2].T + k[:, 2], 0 * uv[:, 0]], tex=front))
        q['F'] = F[~near]
        inside = got[2]                                  # the dark inside, only behind: in front the dress has its own
        inside['T'] = np.repeat(inside['T'].mean(1, keepdims=True) * 1.15, 3, 1) * [.97, .98, 1.03]
        inside['F'] = inside['F'][(inside['F'] % bust.NT).max(1) < 30]
        out += got
    return out


# her collar in the second front drawing, from where it comes over her shoulder to its point: the fold beside her neck, and the outer edge. Her left, her right
FOLD = {1: [(35.5, 207), (35.8, 214), (34, 224), (31.2, 235.3)], -1: [(35.5, 207), (35.5, 214), (33.5, 224), (30.5, 236.5)]}
EDGE = {1: [(56.5, 217), (57.8, 222), (59.8, 231), (62.4, 242.2)], -1: [(56.5, 217), (58.3, 223), (60.8, 233), (64.1, 245.2)]}
FROM = .45                                          # the share of the way round, from the middle of her back, where that drawing takes over


def lay(P, sx, tree, N):
    """One flap brought onto the lines of the second front drawing, and lying on the dress at an even height."""
    P, t = P.copy(), np.linspace(0, 1, bust.NT)
    ss = lambda a, b, v: (lambda q: q * q * (3 - 2 * q))(np.clip((v - a) / (b - a), 0, 1))
    s, w = np.clip((t - FROM) / (1 - FROM), 0, 1), ss(FROM - .05, FROM + .25, t)[:, None]
    fold, edge = (bust.run(q[sx], s) * [sx, 1] for q in (FOLD, EDGE))
    k = np.linspace(0, 1, 16)[:, None, None]
    was = P[3].copy()
    P[3:, :, :2] += (fold * (1 - k) + edge * k - P[3:, :, :2]) * w
    P[:3, :, :2] += (P[3] - was)[None, :, :2]
    for _ in range(8):
        d, i = tree.query(P[3:], k=4)
        n = N[i].mean(2)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        deep = ((P[3:, :, None] - tree.data[i]) * n[:, :, None]).sum(3).mean(2)
        off = np.linspace(2.4, 1.7, 16)[:, None] * np.interp(t, [.75, 1], [1, .15]) - deep
        off = np.where(off > 0, off, .5 * off * w[:, 0] * np.linspace(0, 1, 16)[:, None])          # out of the cloth, and down onto it in front
        P[3:] += n * (ndi.gaussian_filter(off * (t > .02), (1.5, 2.5), mode='nearest'))[..., None]
        P[3:, :, :2] += (fold * (1 - k) + edge * k - P[3:, :, :2]) * w * .7
    flat = np.interp(t, [.75, 1], [1, .15])              # flush with the dress where the opening begins
    for _ in range(10):                                  # last of all out of the cloth, whatever that does to the lines
        d, i = tree.query(P[3:], k=4)
        n = N[i].mean(2)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        deep = ((P[3:, :, None] - tree.data[i]) * n[:, :, None]).sum(3).mean(2)
        P[3:] += n * (ndi.gaussian_filter(np.maximum(np.linspace(2.4, 1.7, 16)[:, None] * flat - deep, 0) * (t > .02), (1, 2), mode='nearest'))[..., None]
    P[3:, 0, 0] = 0
    P[2, :, 2] = np.minimum(P[2, :, 2], P[3, :, 2])
    return P


TONE = {}


def flap(P, sx, front):
    """One picture for the whole flap, so there is no join in it: the front drawing as far as it shows the collar, the same cloth carried on round to the back, inked along its edge."""
    h, w = 150, 900
    G = cv2.resize(P[3:].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    k = np.linalg.inv(np.vstack([FRONT, [0, 0, 1]]))[:2]
    x, _ = cam(G.reshape(-1, 3).astype(float), 0, KEYS[0][1])
    uv = (np.c_[x[:, 0], G[..., 1].ravel()] @ k[:, :2].T + k[:, 2]).reshape(h, w, 2).astype(np.float32)
    c = cv2.remap(front, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    lo, hi = int(.66 * w), int(.90 * w)
    j = np.arange(w)
    far = lo + (j - lo) % (2 * (hi - lo))
    far = np.where(far > hi, 2 * hi - far, far)
    a = np.clip((j / w - .56) / .12, 0, 1)[None, :, None]
    c = c * a + c[:, far] * (1 - a)
    if THIRD:                                            # behind, the collar as the clip shows it from there, with the wisps of hair over it closed up
        b = cv2.imread(f'{B}../turn2/raw/{CLIP[180][0]:04d}.png')
        b = cv2.resize(cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8)), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC).astype(np.float32)
        x, _ = cam(G.reshape(-1, 3).astype(float), 180, KEYS[180][1])
        uv = (np.c_[x[:, 0], G[..., 1].ravel()] @ SIDE2[180][:, :2].T + SIDE2[180][:, 2]).reshape(h, w, 2).astype(np.float32) * 3 + 1
        uv[..., 1] = np.minimum(uv[..., 1], uv[int(.86 * h), :, 1][None])          # above the line where it ends
        b = cv2.remap(b, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        at = np.clip((.30 - j / w) / .06, 0, 1)[None, :, None]
        TONE.setdefault('back', np.median(c[:, far[:300]].reshape(-1, 3), 0) / np.median(b[:, :200].reshape(-1, 3), 0))          # one for both flaps
        b = b * TONE['back']
        c = c * (1 - at) + b * at
    wide = np.linalg.norm(np.diff(G, axis=0), axis=2).sum(0) / h            # units to a row
    y = (h - 1 - np.arange(h))[:, None] * wide[None]
    dull = np.median(c.reshape(-1, 3), 0)
    ink = np.clip(1.5 - y, 0, 1) * (1 - a[..., 0])        # in front the drawing has its own line
    ink = np.maximum(ink, .75 * np.clip(1.2 - np.arange(h)[:, None] * wide[None], 0, 1))[..., None]
    c = c * (1 - ink) + dull * .22 * ink
    W = to_head(P) + [bust.CENTER, 0, 0]
    i = np.arange(16 * bust.NT).reshape(16, bust.NT)
    F = np.stack([np.stack([i[:-1, :-1], i[1:, :-1], i[:-1, 1:]], -1), np.stack([i[:-1, 1:], i[1:, :-1], i[1:, 1:]], -1)], 2).reshape(-1, 3)
    u, v = np.meshgrid(np.linspace(0, w - 1, bust.NT), np.linspace(0, h - 1, 16))
    i = np.arange(4 * bust.NT).reshape(4, bust.NT)[:, :31]
    F2 = np.r_[np.c_[i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[:-1, 1:].ravel()], np.c_[i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()]]
    return [dict(name='shirt', V=W[3:].reshape(-1, 3), F=F, T=np.c_[u.ravel(), v.ravel(), 0 * u.ravel()], tex=c.clip(0, 255).astype(np.uint8)),
            dict(name='shirt', V=W[:4].reshape(-1, 3), F=F2, T=np.tile([31., 30, 31], (4 * bust.NT, 1)))]


def everything():
    """The sculpted head with its neck and collar, and the painted body moved into the head's units."""
    head = [q for q in look.whole(True) if q['name'] != 'shirt'] 
    painted = list(np.load(B + PAINTED, allow_pickle=True))
    head += collars(next(p for p in painted if p['name'] == 'trunk'))
    if SECOND:
        import throat
        throat.wear(head, drop, FRONT, np.load(B + CLEAN), np.load(B + CLEAN.replace('front', 'tone')))
    for q in head:
        if q['name'] == 'throat':                        # down to the chest in front, only to the collar round the sides and back
            c = q['V'][q['F']].mean(1)
            a = np.degrees(np.arctan2(np.abs(c[:, 0]), c[:, 2] + 60))
            q['F'] = q['F'][c[:, 1] < np.interp(a, [0, 25, 50, 70, 90, 125, 180], [790, 782, 772, 748, 716, 690, 690])]
    body = []
    for p in painted:
        V = to_head(p['P'].reshape(-1, 3).astype(np.float64))
        body.append(dict(name='body ' + p['name'], V=V, F=Q.tris(p), T=np.c_[p['uv'], np.zeros(len(V))], tex=p['tex'], N=np.zeros_like(V) + [0, 0, 1.]))
    return head + body


def shot(ps, turn, zoom=1., top=0., tall=1168, wide=500, up=2, mid=0.):
    """zoom: picture pixels to a body unit. top: the body height at the picture's upper edge."""
    yc = (YC - 23.7) / K
    eye = np.array([np.radians(turn), 0., wide / 2 - mid * zoom, (YC - top) * zoom - yc, K * zoom])
    d = NOD * max(np.cos(np.radians(turn)), 0)
    if look.LAYERS is None:
        look.LAYERS = list(np.load(look.FACE / 'layers.npy', allow_pickle=True))
    flat = look.LAYERS
    look.LAYERS = [dict(q, V=nod(q['V'], d, 'side' if q.get('side') else '')) for q in flat]
    ps = [q if q['name'].startswith('body') or q['name'] == 'shirt' else dict(q, V=nod(q['V'], d, q['name'])) for q in ps]
    out = look.render(ps, eye, DC / K, yc, size=(int(tall), int(wide)), paint=True, up=up)
    look.LAYERS = flat
    return out


if __name__ == '__main__':
    out, *rest = sys.argv[1:]
    opt = dict(a.split('=') for a in rest if '=' in a)
    turns = [float(a) for a in rest if '=' not in a] or [0, 90, 180, 270]
    ps = everything()
    cv2.imwrite(out, np.hstack([shot(ps, t, **{k: float(v) if k in ('zoom', 'top', 'mid') else int(v) for k, v in opt.items()}) for t in turns]))
