"""whole.py OUT.jpg [turns...] [zoom=…] [top=…] [tall=…]: head and body together, seen from any side. No graphics card needed."""
import sys

import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from see import B, cam
import parts as Q
from body3 import CLEAN, DC, FRONT, SECOND, KEYS, PAINTED, YC, drop, to_head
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


def everything():
    """The sculpted head with its neck and collar, and the painted body moved into the head's units."""
    head = [q for q in look.whole(True) if q['name'] != 'shirt'] 
    painted = list(np.load(B + PAINTED, allow_pickle=True))
    head += collars(next(p for p in painted if p['name'] == 'trunk'))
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
