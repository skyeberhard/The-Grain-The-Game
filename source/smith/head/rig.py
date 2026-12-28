"""rig.py: how Herrin's sculpted head moves. For every part, how far each point goes for each move at full strength -> face/rig.npy. Run after sculpt.py.

The open mouth is Skylar's drawing (reference/Herrin new style open mouth.jpg): his lower lip drops about 120 there and the tip of his beard only about 65. One hinge in front of his ears, turned 23 degrees, gives both, so the jaw is a real joint and his beard hangs from it. His teeth, tongue and the inside of his mouth are laid out with the jaw open, on that drawing, and closed from there.
Made up: how far his brows, eyelids and the corners of his mouth go. No drawing shows those."""
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

import sculpt
from paint import FACE
from sculpt import BROWS, CENTER, EYES, LOW, MOUTH, UP, outward, seen, step

REF = Path(__file__).parents[3] / 'reference'
SHAPES = ['jaw', 'blink', 'browUp', 'browDown', 'smile', 'frown', 'wide', 'snarl']
HINGE, OPEN = np.array([CENTER, 412., 2.]), 23.
K = 4.6                                                              # Thomas's head is measured in units this much bigger


def swing(P, w, deg=OPEN):
    """Turn points about the jaw's hinge. Full strength is right; less is a straight line there, close enough at this angle."""
    q, t = P - HINGE, np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    to = np.stack([q[:, 0], q[:, 1] * c + q[:, 2] * s, q[:, 2] * c - q[:, 1] * s], 1) + HINGE
    return (to - P) * np.asarray(w)[:, None]


# the edge of his open mouth, traced on the drawing: left corner, over the top, right corner, back along the bottom
GAPE = np.array([(486, 890), (485, 845), (494, 812), (514, 788), (548, 778), (583, 774), (620, 777), (654, 787), (678, 810), (690, 845), (692, 888), (688, 935), (676, 968), (654, 994), (624, 1007), (590, 1010), (554, 1006), (524, 993), (501, 967), (489, 932)], float)
GAPE = (GAPE / 1.5 - [5.6, 4.5]) / [.984, .988]                      # laid over the front drawing, which it fits to 98%


def lay_over():
    """The open drawing laid over the front one -> face/open.png"""
    a = cv2.imread(str(FACE / 'up/0001.png'))
    b = cv2.resize(cv2.imread(str(REF / 'Herrin new style open mouth.jpg')), (768, 1152), interpolation=cv2.INTER_AREA)
    W = np.array([[.98412, .00029, 5.62], [.00058, .98822, 4.465]], np.float32)          # found by matching his brow, eyes and nose
    cv2.imwrite(str(FACE / 'open.png'), cv2.warpAffine(b, W, a.shape[1::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP))


def lips_to(Q):
    """Where the edge of his lips goes when he shouts."""
    w = np.r_[.45, np.zeros(9), .45, [.72, .9, .98, 1, 1, 1, .98, .9, .72]]
    P = Q[MOUTH] + swing(Q[MOUTH], w)
    for _ in range(12):
        P[:, :2] += GAPE - seen(1, P)
    return P


def part(P, Q, base, wide, upper=None):
    """Everything round his mouth gives way to the opening: what is near a point of his lips goes with it."""
    lip = Q[MOUTH]
    more = lips_to(Q) - lip - base(lip)
    d = np.linalg.norm((P[:, None, :2] - lip[None, :, :2]), axis=2)
    # shut, his lips lie on one line: what is above it follows the upper, what is below the lower
    above = P[:, 1] < np.interp(P[:, 0], *lip[:11, :2].T) if upper is None else np.full(len(P), upper)
    side = np.arange(20)
    d = d + 400 * np.where(above[:, None], (side > 10)[None], ((side > 0) & (side < 10))[None])
    k = 1 / (d + 3) ** 2.5
    return (k @ more) / k.sum(1, keepdims=True) * np.exp(-(np.maximum(d.min(1) - 6, 0) / wide) ** 2)[:, None] * step(60, 130, P[:, 2])[:, None]


def jaw_weight(P):
    """None above the line from the hinge to his lips, all of it below. Close to his lips the change is sharp, on his cheeks it is spread out."""
    x = np.abs(P[:, 0] - CENTER)
    a = np.degrees(np.arctan2(P[:, 1] - HINGE[1], np.maximum(P[:, 2] - HINGE[2], 1)))
    lip = np.degrees(np.arctan2(526 - HINGE[1], np.interp(x, [0, 60, 120, 180], [264, 248, 190, 110])))
    soft = np.interp(x, [0, 34, 60, 110, 170], [1., 3, 9, 16, 22])
    return step(lip - soft, lip + soft, a) * step(-60, 40, P[:, 2])


def moves(P, Q, face):
    """Moves for points P. Q: the measured face; face: P is that face itself, lids and lips included."""
    D = {k: np.zeros_like(P) for k in SHAPES}
    front = step(60, 130, P[:, 2])

    def near(ids, sx, sy=None):
        d = ((P[:, None, 0] - Q[ids][None, :, 0]) / sx) ** 2 + ((P[:, None, 1] - Q[ids][None, :, 1]) / (sy or sx)) ** 2
        return np.exp(-d.min(1)) * front
    w = jaw_weight(P)
    D['jaw'] = swing(P, w)
    D['jaw'] += part(P, Q, lambda q: swing(q, jaw_weight(q)), 44)
    if face:
        D['jaw'][MOUTH] = lips_to(Q) - Q[MOUTH]
    lid = np.zeros(len(P))
    if face:
        for e in EYES:
            lid[e['ring']], lid[e['fold']] = 1, .45
    top = Q[EYES[0]['ring'], 1].mean()
    for ids in BROWS:
        sx = np.sign((Q[ids, 0] - CENTER).mean())
        w = near(ids, 40, 34) * (1 - lid) * step(top, top - 18, P[:, 1])
        inner = np.exp(-((P[:, 0] - CENTER - sx * 32) / 32) ** 2)
        D['browUp'] += w[:, None] * [0, -17, 2]
        D['browDown'] += w[:, None] * [0, 7, 3] + (w * inner)[:, None] * [-sx * 9, 9, 4]
    for c, cheek, sx, k in ((61, 202, -1, .55), (291, 422, 1, 1.)):          # his smile is a half one
        w = near([c, cheek], 48, 42)
        D['smile'] += k * w[:, None] * [sx * 11, -17, -5]
        D['frown'] += near([c], 46, 42)[:, None] * [sx * 2, 16, -2]
        D['wide'] += near([c], 46, 42)[:, None] * [sx * 18, 0, -8]
        D['snarl'] += near([129 if sx < 0 else 358], 36, 40)[:, None] * [sx * 4, -11, 3]
    D['snarl'] += near(UP, 24, 18)[:, None] * [0, -6, 2] * (1 - jaw_weight(P))[:, None]
    if face:
        for e in EYES:
            r = e['ring']
            for i, (a, c) in enumerate(zip(r[1:8], r[:8:-1])):
                meet = .16 * Q[a] + .84 * Q[c]
                bow = 7 * np.sin(np.pi * (i + 1) / 8)                 # over the ball, not through it
                for n in (a, c):
                    D['blink'][n] = meet + [0, 0, bow] - Q[n]
                D['blink'][e['fold'][i]] = (meet - Q[a]) * .4 + [0, 0, bow * .6]
                D['smile'][c] += .16 * (Q[a] - Q[c])
                D['browDown'][a] += .12 * (Q[c] - Q[a])                # hard eyes narrow
    return D


def row(half, deep, y, tall, z, n=26):
    """One bent row of teeth."""
    t = np.linspace(-1.25, 1.25, n + 1)
    x, back = half * np.sin(t) / np.sin(1.25), deep * (1 - np.cos(t)) / (1 - np.cos(1.25))
    V = np.concatenate([np.stack([CENTER + 3 + x, np.full(n + 1, y + dy), z - back + dz], 1) for dy, dz in ((-tall, -3), (0, 0), (tall, -3))])
    F = np.array([q for r in range(2) for i in range(n) for q in ((r * (n + 1) + i, r * (n + 1) + i + 1, (r + 1) * (n + 1) + i), (r * (n + 1) + i + 1, (r + 1) * (n + 1) + i + 1, (r + 1) * (n + 1) + i))])
    return V, outward(V, F, np.array([CENTER, y, z - deep - 60]))


def tongue(n=14, k=22):
    V, th, ph = [], np.linspace(0, np.pi / 2, n), np.arange(k) * 2 * np.pi / k
    for a in th:
        for b in ph:
            V.append([CENTER + 3 + 44 * np.sin(a) * np.cos(b), 556 - 20 * np.cos(a) + 5 * np.cos(2 * b) * np.sin(a), 176 + 62 * np.sin(a) * np.sin(b)])
    V = np.array(V)
    F = np.array([q for i in range(n - 1) for j in range(k) for q in ((i * k + j, i * k + (j + 1) % k, i * k + k + j), (i * k + (j + 1) % k, i * k + k + (j + 1) % k, i * k + k + j))])
    return V, outward(V, F, np.array([CENTER, 616, 176]))


def main():
    lay_over()
    parts = list(np.load(FACE / 'parts.npy', allow_pickle=True))
    parts = [p for p in parts if p['name'] not in ('teeth', 'tongue', 'cave')]
    m = sculpt.Map()
    skin, F, Q, S, rims = sculpt.bare(m)
    n = S.shape[0]
    DQ, DS = moves(Q, Q, True), moves(skin, Q, False)
    D = {k: DS[k].copy() for k in SHAPES}
    for k in SHAPES:
        D[k][:n] = S @ DQ[k]
    parts[0]['D'] = D
    tree = cKDTree(skin)
    along = lambda V, k=1: (lambda d, i: {s: (D[s][i] * (1 / (d + .5) / (1 / (d + .5)).sum(1, keepdims=True))[..., None]).sum(1) for s in SHAPES})(*tree.query(V, range(1, k + 1)))
    eyes = 0
    for p in parts[1:]:
        V = p['V']
        if p['name'] in ('lid', 'mouth'):                            # these hang from a rim of the skin, ring by ring
            rim = rims[0] if p['name'] == 'mouth' else rims[1 + eyes]
            eyes += p['name'] == 'lid'
            p['D'] = {s: np.tile(D[s][rim], (len(V) // len(rim), 1)) for s in SHAPES}
        elif p['name'] == 'brow':
            p['D'] = along(V, 6)
        elif p['name'] in ('beard', 'moustache'):
            p['D'] = moves(V, Q, False)
            if p['name'] == 'moustache':                             # it hangs from his upper lip; only its long ends go some way with his jaw
                go = .35 * jaw_weight(V)
                p['D']['jaw'] = swing(V, go) + part(V, Q[:], lambda q: swing(q, .35 * jaw_weight(q)), 60, True)
                # whatever would still hang across the opening is pushed out past its edge
                to = V + p['D']['jaw']
                mid = lips_to(Q).mean(0)
                q = (to - mid)[:, :2] / [68, 72]
                far = np.linalg.norm(q, axis=1)
                out = np.where(far < 1.25, 1 + .2 * far, far)
                p['D']['jaw'][:, :2] += (q / (far[:, None] + 1e-6) * (out - far)[:, None]) * [68, 72]
        else:
            p['D'] = {s: np.zeros_like(V) for s in SHAPES}
    # his beard was one sheet right across his lips: cut it there
    for p in parts:
        if p['name'] in ('beard', 'moustache'):
            V, T = p['V'], p['F']
            W = V + p['D']['jaw']
            long = lambda P: np.linalg.norm(P[T] - P[T][:, [1, 2, 0]], axis=2).max(1)
            c = V[T].mean(1)
            p['F'] = T[~((long(W) > 2.2 * long(V) + 3) & (np.abs(c[:, 0] - CENTER) < 90) & (c[:, 1] < 580)) & ~((p['name'] == 'beard') & (np.abs(c[:, 0] - CENTER) < 58) & (c[:, 1] < 556))]
    # with his mouth wide open the paint round it is the open drawing's own. ease: how much of it each point takes
    for p in parts:
        if p['name'] in ('skin', 'beard', 'moustache'):
            W = p['V'] + p['D']['jaw']
            nz = np.zeros_like(W)
            f = np.cross(W[p['F'][:, 1]] - W[p['F'][:, 0]], W[p['F'][:, 2]] - W[p['F'][:, 0]])
            for j in range(3):
                np.add.at(nz, p['F'][:, j], f)
            nz = nz[:, 2] / (np.linalg.norm(nz, axis=1) + 1e-9)
            p['at2'] = seen(1, W)
            far = np.hypot((p['at2'][:, 0] - 392) / 150, (p['at2'][:, 1] - 610) / np.where(p['at2'][:, 1] < 610, 150, 200))
            p['ease'] = step(1.1, .8, far) * step(60, 140, W[:, 2]) * (step(.1, .4, nz) if p['name'] != 'skin' else step(-.1, .2, nz))
    # the inside of his mouth, laid out open
    lay = []
    V, T = row(56, 58, 533, 13, 244)
    lay.append(('teeth', V, T, 0))
    V, T = row(54, 52, 562, 12, 240)
    lay.append(('teeth', V, T, 1))
    V, T = tongue()
    lay.append(('tongue', V, T, 1))
    for name, V, T, w in lay:
        d = swing(V, np.full(len(V), w * 1.))
        parts.append(dict(name=name, V=V, F=T, frame='open', at=seen(1, V + d), D={s: d if s == 'jaw' else np.zeros_like(V) for s in SHAPES}))
    # behind them it is dark: a bag that starts from the inner edge of his lips, so there is no way past it from any side
    lipped = next(p for p in parts if p['name'] == 'mouth')
    n = len(rims[0])
    edge, go = lipped['V'][-n:], lipped['D']['jaw'][-n:]
    mid = edge.mean(0)
    V, G = [], []
    for wide, back in ((1, 0), (1.12, 14), (1.16, 40), (1.1, 80), (.8, 115), (.4, 135), (.02, 140)):
        V.append(mid + (edge - mid) * [wide, wide, 1] - [0, 0, back])
        G.append(go.mean(0) + (go - go.mean(0)) * wide)
    T = np.array([q for k in range(len(V) - 1) for i in range(n) for q in ((k * n + i, k * n + (i + 1) % n, k * n + n + i), (k * n + (i + 1) % n, k * n + n + (i + 1) % n, k * n + n + i))])
    V, G = np.concatenate(V), np.concatenate(G)
    parts.append(dict(name='cave', V=V, F=T, D={s: G if s == 'jaw' else np.zeros_like(V) for s in SHAPES}))
    np.save(FACE / 'rig.npy', np.array(parts, object), allow_pickle=True)


if __name__ == '__main__':
    main()
