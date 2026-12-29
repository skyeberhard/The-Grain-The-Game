"""body.py PAGE_COPY: Corra's painted body (../body/) packed the way the page reads a person -> corra.bin, corra-skin.webp, and her entry in forge.json."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'body'), str(HERE.parent / 'head')]
from see import B as WORK
import body3 as Z
import parts as Q
import hands as HM

VERTEX = np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)])
BONES, B = Q.BONES, Q.B
ID = {'trunk': 200, 'belt': 200, 'apron': 201, 'L leg': 202, 'R leg': 203, 'L boot': 204, 'R boot': 205, 'L arm': 206, 'R arm': 207, 'L cuff': 208, 'R cuff': 209, 'L fore': 206, 'R fore': 207, 'L hand': 206, 'R hand': 207}
NET = (31, 73)                                       # her dress, rows and columns: every second row and third column of it is a string of the page's net
FLOOR = 1123.
SCALE = .8                                           # of the painted sheets


def thin(p):
    """Every other row and column is plenty at arm's length."""
    P, W, uv = p['P'], p['W'].reshape(*p['P'].shape[:2], -1), p['uv'].reshape(*p['P'].shape[:2], 2)
    n, m = P.shape[:2]
    closed = not p.get('open')
    N = Q.normals(P, not closed)
    out = P - P.mean(1, keepdims=True)
    N *= np.sign((N * out).sum(2).mean())
    if closed:
        P, W, N = (np.concatenate([a, a[:, :1]], 1) for a in (P, W, N))
        seam = uv[:, :1].copy()
        seam[..., 0] = p['tex'].shape[1] - 1
        uv = np.concatenate([uv, seam], 1)
    if p['name'] == 'apron':
        r, c = np.linspace(0, n - 1, NET[0]), np.arange(0, m, 2)
        assert len(c) == NET[1]
        lo = np.minimum(r.astype(int), n - 2)
        k = (r - lo)[:, None, None]
        P, W, N, uv = (a[lo][:, c] * (1 - k) + a[lo + 1][:, c] * k for a in (P, W, N, uv))
    else:
        step = 1 if n < 14 else 2
        r = np.unique(np.r_[0, 1, np.arange(0, n, step), n - 2, n - 1])
        c = np.unique(np.r_[np.arange(0, P.shape[1], 2), P.shape[1] - 1, p.get('keep', [])]).astype(int)
        P, W, N, uv = (a[np.ix_(r, c)] for a in (P, W, N, uv))
    a, b = P.shape[:2]
    q = np.arange(a * b).reshape(a, b)
    F = np.concatenate([np.stack([q[:-1, :-1], q[1:, :-1], q[:-1, 1:]], -1).reshape(-1, 3), np.stack([q[:-1, 1:], q[1:, :-1], q[1:, 1:]], -1).reshape(-1, 3)])
    return P.reshape(-1, 3), N.reshape(-1, 3), W.reshape(a * b, -1), uv.reshape(-1, 2), F, np.full(a * b, ID[p['name']])


def hand(p):
    """A quarter of the triangles. The two sides of the picture are found again from which way each triangle faces."""
    import fast_simplification as fs
    from scipy.spatial import cKDTree
    q, f, w, dg = Q.MESH
    V, F = fs.simplify(q.astype(np.float32), f.astype(np.int32), .74)
    near = cKDTree(q).query(V, k=4)
    k = 1 / (near[0] + .05)
    k /= k.sum(1, keepdims=True)
    W0 = (w[near[1]] * k[..., None]).sum(1)
    d0 = dg[near[1][:, 0]]
    s = p['name'][0]
    h = Q.HAND[s]
    G = HM.gathered(V, W0)
    P = h['wr'] + [0, Z.drop(Z.side('wr', 1)[1], True) - Z.side('wr', 1)[1], 0] + G[:, :1] * h['W'] + G[:, 1:2] * h['t'] + G[:, 2:] * h['U']
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n *= np.sign((n * (P[F].mean(1) - P.mean(0))).sum())
    N = np.zeros_like(P)
    for j in range(3):
        np.add.at(N, F[:, j], n)
    palm = n @ h['U'] < 0
    u, inv = np.unique(np.stack([F.ravel(), np.repeat(palm, 3)], 1), axis=0, return_inverse=True)
    wide = p['tex'].shape[1] // 2
    uv = np.clip(HM.to_crop(V[:, :2]) * HM.UP - .5, 0, [wide - 1, p['tex'].shape[0] - 1])[u[:, 0]] + np.stack([u[:, 1] * wide, 0 * u[:, 1]], 1)
    W = np.zeros((len(u), len(BONES)))
    for i, b in enumerate(('hand', 'fore', 'fingers', 'mids', 'tips', 'thumb', 'thumbtip')):
        W[:, B[s + b]] = W0[u[:, 0], i]
    g = d0[u[:, 0]]
    return P[u[:, 0]], N[u[:, 0]], W, uv, inv.reshape(-1, 3), np.where(g > 0, (210 if s == 'L' else 215) + g - 1, ID[p['name']])


def sheet(ps):
    """All the painted parts on one sheet."""
    wide, x, y, tall, at, put = 2048, 0, 0, 0, {}, []
    for p in sorted(ps, key=lambda p: -p['tex'].shape[0]):
        t = p['tex']
        k = 1. if p['cls'] == 'hand' else SCALE
        t = cv2.resize(t, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k != 1 else t
        k = np.array(t.shape[1::-1]) / p['tex'].shape[1::-1]
        t = cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_REPLICATE)
        h, w = t.shape[:2]
        if x + w > wide:
            x, y, tall = 0, y + tall, 0
        put.append((x, y, t))
        at[p['name']] = np.array([x + 4, y + 4]), k
        x, tall = x + w, max(tall, h)
    out = np.zeros((y + tall, wide, 3), np.uint8)
    for x, y, t in put:
        out[y:y + t.shape[0], x:x + t.shape[1]] = t
    return out, at


def slim(P, name):
    """Her thighs, always under the dress, made slimmer so the cloth clears them as she walks. Full size again by the knee."""
    k = 1 if name[0] == 'L' else -1
    a, b = np.array(Z.side('hip', k), float), np.array(Z.side('knee', k), float)
    t = (P[:, 1] - a[1]) / (b[1] - a[1])
    mid = a + t[:, None] * (b - a)
    s = np.interp(t, [0, .75, 1.15], [.62, .62, 1])[:, None]
    return mid + (P - mid) * [1, 0, 1] * s + (P - mid) * [0, 1, 0]


# ---- how she stands: each bone turned about its joint, on top of the bone before it
UP = dict(spine='pelvis', chest='spine', neck='chest', head='neck')
for s in 'LR':
    UP.update({s + 'blade': 'chest', s + 'arm': 'chest', s + 'elbow': s + 'arm', s + 'fore': s + 'arm', s + 'hand': s + 'fore', s + 'fingers': s + 'hand', s + 'mids': s + 'fingers', s + 'tips': s + 'mids', s + 'thumb': s + 'hand', s + 'thumbtip': s + 'thumb',
               s + 'thigh': 'pelvis', s + 'kneecap': s + 'thigh', s + 'shin': s + 'thigh', s + 'foot': s + 'shin'})
ORDER = ['pelvis', 'spine', 'chest', 'neck', 'head'] + [s + b for s in 'LR' for b in ('blade', 'arm', 'elbow', 'fore', 'hand', 'fingers', 'mids', 'tips', 'thumb', 'thumbtip', 'thigh', 'kneecap', 'shin', 'foot')]


def joints():
    at = dict(spine=Z.MID['waist'], chest=Z.MID['chest'], neck=Z.MID['neck'], head=Z.MID['head'])
    for s, k in (('L', 1), ('R', -1)):
        h = Q.HAND[s]
        at.update({s + 'arm': Z.side('sh', k), s + 'blade': Z.side('sh', k), s + 'elbow': Z.side('el', k), s + 'fore': Z.side('el', k), s + 'hand': Z.side('wr', k), s + 'thigh': Z.side('hip', k), s + 'kneecap': Z.side('knee', k), s + 'shin': Z.side('knee', k), s + 'foot': Z.side('ankle', k),
                   s + 'thumb': h['wr'] + h['t'] * 0 + (h['th'][0] - h['wr']), s + 'thumbtip': h['th'][1]})
        at.update({s + b: j for b, j in zip(('fingers', 'mids', 'tips'), h['k'])})
    at = {k: np.array(v, float) for k, v in at.items()}
    for k, v in at.items():                          # to the heights of the drawings in use
        hand = k[1:] in ('hand', 'fingers', 'mids', 'tips', 'thumb', 'thumbtip')
        v[1] += Z.drop(Z.side('wr', 1)[1], True) - Z.side('wr', 1)[1] if hand else Z.drop(v[1], k[1:] in ('arm', 'blade', 'elbow', 'fore')) - v[1]
    return at


def about(ax, deg):
    x, y, z = np.array(ax, float) / np.linalg.norm(ax)
    a = np.radians(deg)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def stand(at, turns):
    M = {'pelvis': (np.eye(3), np.zeros(3))}
    for b in ORDER[1:]:
        R0, t0 = M[UP[b]]
        r = np.eye(3)
        for ax, deg in turns.get(b, ()):
            r = about(ax, deg) @ r
        R = R0 @ r
        M[b] = R, R0 @ at[b] + t0 - R @ at[b]
    return np.stack([np.c_[M[b][0], M[b][1]] for b in BONES])


def breathing(at, n=24):
    """At rest: arms a little in from the drawing, elbows soft, fingers closed up and curled the way hands hang, the palms to her thighs and a little back. All of it by eye."""
    X, Y, ZZ = np.eye(3)
    out = []
    for i in range(n):
        a = 2 * np.pi * i / n
        s, c = np.sin(a), np.cos(a)
        t = dict(spine=[(X, .4 * s), (Y, .8 * c)], chest=[(X, -.9 * s), (Y, .6 * c)], neck=[(X, .3 * s), (Y, 1.2 * s)], head=[(X, .5 * s), (Y, 2.5 * np.sin(a + .8))])
        for k, sx in (('L', 1), ('R', -1)):
            near = 2. if Z.SECOND else 3.            # the second drawings have them nearer already
            if Z.TRY['stance']:                      # feet nearer each other than drawn, the soles still flat
                t.update({k + 'thigh': [(ZZ, sx * near), (X, -1.2 * sx)], k + 'foot': [(X, 1.2 * sx), (ZZ, -sx * near), (Y, sx * 3)]})
            h = Q.HAND[k]
            curl = h['W'] * (1 if np.cross(h['W'], h['t']) @ h['U'] < 0 else -1)          # tips toward the palm
            inn = sx                                                 # about z, positive swings a hanging arm toward her left
            t.update({k + 'arm': [(ZZ, inn * 2.5), (X, -.5 * s)], k + 'fore': [(ZZ, inn * 3), (X, -7 - .6 * s)], k + 'elbow': [(ZZ, inn * 1.5), (X, -3.5 - .3 * s)], k + 'blade': [(ZZ, inn * 1.2)],
                      k + 'hand': [(h['t'], -inn * 22), (ZZ, inn * 3)], k + 'fingers': [(curl, 24)], k + 'mids': [(curl, 32)], k + 'tips': [(curl, 20)], k + 'thumb': [(curl, 14)], k + 'thumbtip': [(curl, 14)]})
        out.append(stand(at, t))
    return np.stack(out)


# how she moves (../../sculpt/motion.js, with move.py's numbers): a lighter, quicker step than Herrin's. By eye, all of it
JOINTS = dict(net=3, thick=[43, 34], palm=[158, 632, 50], wide=30, boot=[92, 30, .95], turn=1, arm=13,
              feel=dict(top=1.02, start=1.5, stop=1.7, spin=2.1, yaw=7, list=4.6, sway=16, bob=9, sink=9, chest=8, lean=.5, coat=[15, 1.6, 1.2]), step=.80, spin=1.55)


def main(out):
    out = Path(out)
    Q.build()
    ps = list(np.load(WORK + Z.PAINTED, allow_pickle=True))
    art, at = sheet(ps)
    V, F, rng, n, k = [], [], {}, 0, 0
    order = [p for p in ps if p['name'] != 'apron'] + [p for p in ps if p['name'] == 'apron']
    for p in order:
        P, N, W, uv, f, ids = hand(p) if p['cls'] == 'hand' else thin(p)
        if p['name'][2:] == 'leg':
            P = slim(P, p['name'])
        W = np.pad(W, ((0, 0), (0, len(BONES) - W.shape[1])))
        v = np.zeros(len(P), VERTEX)
        v['p'][:, :3] = np.round(P * 16)
        v['p'][:, 3] = ids
        o, s = at[p['name']]
        v['t'] = np.round((uv * s + o + .5 * s) / art.shape[1::-1] * 65535).clip(0, 65535)
        v['n'][:, :3] = np.round(N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9) * 127)
        j = np.argsort(-W, 1)[:, :4]
        w = np.take_along_axis(W, j, 1)
        w = np.round(w / w.sum(1, keepdims=True) * 255).astype(int)
        w[:, 0] += 255 - w.sum(1)
        v['b'], v['w'] = j, w
        if p['name'] == 'apron':
            rng['body'], rng['apronv'], cloth = [0, k], [n, len(P)], np.round(P * 8).astype('<i2')
        rng[p['name']] = [k, int(f.size)]
        V.append(v)
        F.append((f + n).astype('<u4'))
        n, k = n + len(P), k + f.size
    rng.update(hammer=[k, 0], head=[k, 0])
    J = joints()
    if Z.TRY['stance']:
        JOINTS['rest'] = 17                          # how far her hips settle over one leg when she stands
    clip = breathing(J).astype('<f4')
    blob = np.concatenate(V).tobytes() + np.concatenate(F).tobytes()
    a = np.repeat(cloth[None], len(clip), 0).tobytes()
    a += b'\0' * (-len(a) % 4)
    book = json.loads((out / 'forge.json').read_text())
    m = book['bodies']['corra']
    m.update(verts=n, idx=int(k), range=rng, bones=len(BONES), head=BONES.index('head'), grid=list(NET), floor=FLOOR, ppm=float(Z.PPM), wrap=2, skirt=1e4,
             clips=dict(rest=dict(n=len(clip), b=len(blob), a=len(blob) + clip.nbytes)), joints=dict(names=BONES, at={b: np.round(q, 2).tolist() for b, q in J.items()}, **JOINTS))
    raw = blob + clip.tobytes() + a
    (out / m['bin']).write_bytes(raw)
    cv2.imwrite(str(out / m['skin']), art, [cv2.IMWRITE_WEBP_QUALITY, 90])
    for f in ('bin', 'skin'):
        book['size'][m[f]] = (out / m[f]).stat().st_size
    (out / 'forge.json').write_text(json.dumps(book, separators=(',', ':')))
    print(f'body: {n} points, {k // 3} triangles, sheet {art.shape[1]}x{art.shape[0]}, {len(raw) // 1024} KB + {book["size"][m["skin"]] // 1024} KB')


if __name__ == '__main__':
    main(sys.argv[1])
