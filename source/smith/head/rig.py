"""rig.py: how Herrin's sculpted head moves. For every part, how far each point goes for each move at full strength -> face/rig.npy. Run after sculpt.py and fringe.py.

The open mouth is Skylar's drawing (reference/Herrin new style open mouth.jpg): his lower lip drops about 120 there and the tip of his beard only about 65. One hinge in front of his ears, turned 23 degrees, gives both, so the jaw is a real joint and his beard hangs from it. His teeth, tongue and the inside of his mouth are laid out with the jaw open, on that drawing, and closed from there.
Made up: how far his brows, eyelids and the corners of his mouth go. No drawing shows those."""
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

import sculpt
from paint import FACE
from sculpt import BROWS, CENTER, EYES, LOW, MOUTH, UP, outward, seen, step, unit

REF = Path(__file__).parents[3] / 'reference'
SHAPES = ['jaw', 'blink', 'browUp', 'browDown', 'smile', 'frown', 'wide', 'snarl']
HINGE, OPEN, SLIDE = np.array([CENTER, 412., 2.]), 23., 34.          # a jaw this wide open also slides forward: in the turned drawing his lower lip is hardly further back than the upper


def swing(P, w, deg=OPEN):
    """Turn points about the jaw's hinge. Full strength is right; less is a straight line there, close enough at this angle."""
    q, t = P - HINGE, np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    to = np.stack([q[:, 0], q[:, 1] * c + q[:, 2] * s, q[:, 2] * c - q[:, 1] * s + SLIDE], 1) + HINGE
    return (to - P) * np.asarray(w)[:, None]


def shut(P):
    """Where something that is at P with his jaw wide open rests when it is shut."""
    q, t = P - HINGE - [0, 0, SLIDE], np.radians(OPEN)
    c, s = np.cos(t), np.sin(t)
    return np.stack([q[:, 0], q[:, 1] * c - q[:, 2] * s, q[:, 2] * c + q[:, 1] * s], 1) + HINGE


def off_drawing(px, z):
    """What the open drawing shows at px, seen level with his lips and set straight back to depth z. (That drawing looks at him a touch from one side; followed into his mouth along its own line of sight, everything ended up off his middle.)"""
    P = np.c_[px[:, 0] - 380., px[:, 1] - 6., np.full(len(px), 250.)]
    for _ in range(12):
        P[:, :2] += px - seen(1, P)
    P[:, 2] = z
    return P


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


def grid(a, b, base=0):
    i = np.arange(a * b).reshape(a, b) + base
    return np.concatenate([np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, :-1]], -1).reshape(-1, 3), np.stack([i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 3)])


# the biting edge of each row and the line of its gums on the open drawing, middle of the row outward to his right; and how far behind the middle tooth each spot lies
ROWS = dict(upper=dict(x=[388, 366, 351, 340, 332, 327], edge=[547, 547, 545, 548, 548, 547], gum=[523, 524, 526, 530, 535, 538], back=[0, 3, 11, 26, 46, 68], z=259),
            lower=dict(x=[388, 370, 355, 344, 337, 333], edge=[643, 643, 638, 627, 612, 597], gum=[659, 658, 652, 641, 625, 609], back=[0, 4, 14, 32, 54, 80], z=224))


def teeth(which, n=17):
    """One curved row, laid out on the open drawing: the drawing gives across and down, the depth is a guess checked against the turned one. Front, biting edge, the inner side, and the gums that hold them.
    Returns points with his jaw open, triangles, their places on the drawing, and a tone for the gums (-1: painted)."""
    r = ROWS[which]
    t, u = np.linspace(0, 5, n), np.arange(6)
    f = lambda k: PchipInterpolator(u, r[k])(t)
    half = [f(k) for k in ('x', 'edge', 'gum', 'back')]
    x, edge, gum, back = (np.r_[(776 - v[1:][::-1]) if i == 0 else v[1:][::-1], v] for i, v in enumerate(half))
    x = x[::-1] if x[0] < x[-1] else x                                # from his left to his right
    way = 1 if which == 'upper' else -1
    out = np.gradient(np.c_[x, -back], axis=0)
    out = np.c_[out[:, 1], -out[:, 0]] / np.linalg.norm(out, axis=1, keepdims=True)
    out *= np.sign(out[len(out) // 2, 1])                             # away from the middle of his mouth
    lines, at, tone = [], [], []
    mid = (edge + gum) / 2
    for y, o, paint, shade in ((gum - way * 16, -4, None, .52), (gum - way * 1, -1, None, .30), (gum, 0, gum, -1), (mid, 2.5, mid, -1), (edge, 0, edge - way * 1.5, -1), (edge - way * 1, -9, edge - way * 4, -1), (gum, -13, None, .5)):
        px = np.c_[x + out[:, 0] * o, y]
        lines.append(off_drawing(px, r['z'] - back + out[:, 1] * o))
        at.append(np.c_[x, y if paint is None else paint])
        tone.append(np.full(len(x), shade, float))
    P = np.concatenate(lines)
    F = grid(len(lines), len(x))
    c = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    face = F[len(F) // 4]
    F = F if np.cross(P[face[1]] - P[face[0]], P[face[2]] - P[face[0]])[2] > 0 else F[:, ::-1]
    return P, F, np.concatenate(at), np.concatenate(tone)


def tongue(rows=16, cols=19):
    """It lies on the floor of his mouth from just behind the lower teeth back to his throat, a groove down the middle, as both open drawings show it."""
    b, a = np.meshgrid(np.linspace(0, 1, rows), np.linspace(-1, 1, cols), indexing='ij')
    wide = np.interp(b, [0, .12, .35, .7, .9, 1], [10, 30, 42, 45, 42, 34])
    x = 388.5 + a * wide
    y = 641 - 66 * b - 3 * (1 - a * a) * (b < .9) + 9 * np.exp(-(a / .22) ** 2) * step(.75, 1, b) + 26 * np.abs(a) ** 5 * step(.6, 1, b)
    z = 204 - 118 * b ** 1.15 + 12 * (1 - a * a) - 7 * np.exp(-(a / .2) ** 2) * b - 14 * a ** 4
    px = np.stack([x, y], -1).reshape(-1, 2)
    P = off_drawing(px, z.ravel())
    down = P.reshape(rows, cols, 3)[[0, -1]] + [0, 34, -10]           # its own thickness, front and back, down to the floor
    P = np.concatenate([down[0], P, down[1]])
    px = np.concatenate([px[:cols], px, px[-cols:]])
    F = grid(rows + 2, cols)
    k = F[len(F) // 3]
    F = F if np.cross(P[k[1]] - P[k[0]], P[k[2]] - P[k[0]])[2] > 0 else F[:, ::-1]
    return P, F, px, np.r_[np.full(cols, .6), np.full(rows * cols, -1.), np.full(cols, .8)]


def main():
    lay_over()
    parts = list(np.load(FACE / 'parts.npy', allow_pickle=True))
    parts = [p for p in parts if p['name'] not in ('teeth', 'tongue', 'cave', 'fringe')]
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
                flat = step(34, 78, np.abs(V[:, 0] - CENTER))[:, None] * unit(V - [CENTER, 520, 60]) * [1, 0, 1]          # its ends lie closer to his cheeks, or the far one stands off his face like a flap
                p['D']['jaw'] = swing(V, go) + part(V, Q[:], lambda q: swing(q, .35 * jaw_weight(q)), 60, True) - 3 * flat
                # whatever would still hang across the opening is pushed out past its edge
                to = V + p['D']['jaw']
                mid = lips_to(Q).mean(0)
                q = (to - mid)[:, :2] / [68, 72]
                far = np.linalg.norm(q, axis=1)
                out = np.where(far < 1.25, 1 + .2 * far, far)
                p['D']['jaw'][:, :2] += (q / (far[:, None] + 1e-6) * (out - far)[:, None]) * [68, 72]
        else:
            p['D'] = {s: np.zeros_like(V) for s in SHAPES}
    # the loose curls and beard hairs cut from the drawings go wherever the fur under them goes
    loose = np.load(FACE / 'fringe.npz')
    under = [p for p in parts if p['name'] in ('beard', 'hair')]
    i = cKDTree(np.concatenate([p['V'] for p in under])).query(loose['V'])[1]
    parts.append(dict(name='fringe', V=loose['V'], F=loose['F'], at=loose['at'], N=loose['N'], D={s: np.concatenate([p['D'][s] for p in under])[i] for s in SHAPES}))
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
    # the inside of his mouth, laid out open. The lower row and the tongue ride on his jaw
    for name, (P, T, px, tone), low in (('teeth', teeth('upper'), False), ('teeth', teeth('lower'), True), ('tongue', tongue(), True)):
        P = P + ([3, 7, 0] if low else [3, 0, 0])                     # down against his lip, as drawn
        V = shut(P) - [0, 0, 36] if low else P                       # shut, they draw back behind his lip, or they came through it
        parts.append(dict(name=name, V=V, F=T, frame='open', at=px, tone=tone, D={s: P - V if s == 'jaw' else np.zeros_like(V) for s in SHAPES}))
    # round them his cheeks: a bag that starts from the inner edge of his lips, so there is no way past it from any side. Flesh at the lips, then dark, as in both open drawings
    lipped = next(p for p in parts if p['name'] == 'mouth')
    n = len(rims[0])
    lipped['tone'] = np.repeat(np.linspace(.2, .72, len(lipped['V']) // n), n)
    edge, go = lipped['V'][-n:], lipped['D']['jaw'][-n:]
    mid = edge.mean(0)
    V, G, tone = [], [], []
    for wide, back, shade in ((1, 0, .72), (1.06, 8, .8), (1.12, 20, .9), (1.1, 80, 1), (.8, 115, 1), (.4, 135, 1), (.02, 140, 1)):
        tone.append(np.full(n, shade))
        V.append(mid + (edge - mid) * [wide, wide, 1] - [0, 0, back])
        G.append(go.mean(0) + (go - go.mean(0)) * wide)
    T = np.array([q for k in range(len(V) - 1) for i in range(n) for q in ((k * n + i, k * n + (i + 1) % n, k * n + n + i), (k * n + (i + 1) % n, k * n + n + (i + 1) % n, k * n + n + i))])
    V, G = np.concatenate(V), np.concatenate(G)
    parts.append(dict(name='cave', V=V, F=T, tone=np.concatenate(tone), D={s: G if s == 'jaw' else np.zeros_like(V) for s in SHAPES}))
    np.save(FACE / 'rig.npy', np.array(parts, object), allow_pickle=True)


if __name__ == '__main__':
    main()
