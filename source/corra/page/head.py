"""head.py PAGE_COPY: Corra's sculpted head as the page reads it -> her.bin, her.json and three sheets: her.webp (skin, hair, eyes, collar), her-loose.webp (hanging hair), her-side.webp (the drawings her face wears from the side).

What keeps it light:
- triangles nobody can see from any side are left out, and hair, neck and hanging hair are thinned;
- skin and hair are colored by direction from the middle of her head, worked out in the shader, so there are no seams to split points on;
- the drawings she wears from the side are thrown onto the head itself, like a slide, from where each was drawn. They were 475,000 triangles as pieces of their own."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'body'), str(HERE.parent / 'head')]
from whole import everything, held
import look
from look import normals
from fill import fill
from form import MID, angles, cameras
import rig
from sculpt import BROWS, EYES, face_points
from depth import project
from body3 import LIFT, SECOND, THIRD
import fast_simplification as fs

W, H = 2048, 1024                                    # a map by direction: skin above, hair under it
SHAPES = rig.SHAPES
AIM = dict(hair=7000, bun=4000, locks=17000, throat=3500)      # triangles after thinning
LOOSE, LOOSE_T, SIDE = .5, 420, .75                  # how large the hanging hair is painted, its triangles a piece, and how large the side drawings are
KIND = dict(eye=0, mouth=0, lid=1, skin=2, ear=3, throat=4, shirt=5, locks=6, hair=7, bun=6)


def view(a):
    turn, tilt, V, T = a
    p, q = np.radians(turn), np.radians(tilt)
    R = np.array([[1, 0, 0], [0, np.cos(q), -np.sin(q)], [0, np.sin(q), np.cos(q)]]) @ np.array([[np.cos(p), 0, -np.sin(p)], [0, 1, 0], [np.sin(p), 0, np.cos(p)]])
    X = (V - [0, 420, 0]) @ R.T
    n = 900
    depth, own, img = np.full((n, n), -1e9), np.full((n, n), -1), np.zeros((n, n, 1))
    fill(X[:, 0] + n / 2, X[:, 1] + n / 2, X[:, 2], T, np.arange(len(V))[:, None] * 0., n, n, depth, img, own, 0)
    ids = np.full((n, n), -1)
    # which triangle: the one whose middle lies nearest the seen depth
    c = X[T].mean(1)
    size = np.abs(X[T] - c[:, None]).max(1)
    u, v = np.clip((c[:, :2] + n / 2).round().astype(int), 0, n - 1).T
    return depth[v, u] - c[:, 2] < 3 + size[:, 2]


def seen(V, T):
    with Pool(4) as pool:
        on = np.any(pool.map(view, [(t, e, V, T) for e in (-35, 0, 25) for t in range(0, 360, 20)]), 0)
    for _ in range(2):
        p = np.zeros(len(V), bool)
        p[T[on]] = True
        on |= p[T].sum(1) > 1
    return on


def only(F, *more):
    k, inv = np.unique(F, return_inverse=True)
    return inv.reshape(-1, 3), *(a[k] for a in more)


def fewer(V, F, n, *more):
    """Thinned to n triangles. What each point carries is taken from the points it lay among."""
    if len(F) <= n:
        return V, F, *more
    v, f = fs.simplify(V.astype(np.float32), F.astype(np.int32), 1 - n / len(F))
    from scipy.spatial import cKDTree
    d, i = cKDTree(V).query(v, k=6)
    out = []
    for a in more:                                   # a flat fit through the neighbours, so pictures don't smear
        k = 1 / (d + .3)
        A = V[i] - v[:, None]
        w = k[..., None]
        a0 = (a[i] * w).sum(1) / w.sum(1)
        m = (A * w).sum(1) / w.sum(1)
        X, Y = A - m[:, None], a[i] - a0[:, None]
        G = np.einsum('nki,nkj,nk->nij', X, X, k) + np.eye(3) * .05 * np.einsum('nki,nki,nk->n', X, X, k)[:, None, None]
        B = np.einsum('nki,nkj,nk->nij', X, Y, k)
        out.append(a0 - np.einsum('ni,nij->nj', m, np.linalg.solve(G, B)))
    return v.astype(float), f, *out


class Sheet:
    """Pictures side by side in rows."""
    def __init__(self, wide, top=0):
        self.wide, self.x, self.y, self.tall, self.put = wide, 0, top, 0, []

    def add(self, img, pad=4):
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        h, w = img.shape[:2]
        if self.x + w > self.wide:
            self.x, self.y, self.tall = 0, self.y + self.tall, 0
        at = np.array([self.x + pad, self.y + pad])
        self.put.append((self.x, self.y, img))
        self.x, self.tall = self.x + w, max(self.tall, h)
        return at

    def image(self):
        out = np.zeros((self.y + self.tall, self.wide, 4), np.uint8)
        for x, y, i in self.put:
            out[y:y + len(i), x:x + i.shape[1]] = i
        return out


def fur_map(parts):
    """The outermost hair in every direction."""
    fur = cv2.imread(str(look.FACE / 'fur.png'))
    out = cv2.resize(fur, (W, H), interpolation=cv2.INTER_AREA).astype(float)
    depth, own, img = np.full((H, W), -1e9), np.full((H, W), -1), np.zeros((H, W, 3))
    for i, q in enumerate(parts):
        a, e, _ = angles(q['V'] - MID)
        r = np.linalg.norm(q['V'] - MID, axis=1)
        if 'tex' in q and not q.get('round'):
            t = q['T'].astype(np.float32)
            c = cv2.remap(q['tex'][..., :3], t[:, None, 0], t[:, None, 1], cv2.INTER_LINEAR)[:, 0]
        else:
            c = np.full((len(a), 3), -1.) if q.get('round') else q['T']
        u, v = (a + 180) / 360 * W, (e + 90) / 180 * H
        F = q['F']
        wrap = np.ptp(u[F], axis=1) > W / 2
        over = np.where(u < W / 2, u + W, u)                          # triangles behind her head run over the edge of the map: once on each side
        for x, f in ((u, F[~wrap]), (over, F[wrap]), (over - W, F[wrap])):
            if len(f):
                fill(x, v, r, f.astype(np.int64), c.astype(float), H, W, depth, img, own, i)
    k = (own >= 0) & (img[..., 0] >= 0)
    out[k] = img[k]
    return out.clip(0, 255).astype(np.uint8)


def brown(img, at=None, wide=0, every=False):
    """Her hair in the lighter brown of the second drawings: the strokes that catch light half again as bright, the ink as it is. Not her skin, eyes or brows (at: where those lie)."""
    if not SECOND:
        return img
    c = img[..., :3].astype(np.float32)
    s = cv2.GaussianBlur(c, (0, 0), 3)
    lum, red = s.mean(-1), (s[..., 2] - s[..., 0]) / (s.mean(-1) + 4)
    st = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    w = np.ones(lum.shape, np.float32) if every else st(66, 48, lum) * st(.40, .30, red)
    if at is not None:
        m = np.zeros(lum.shape, np.uint8)
        for p in at:
            cv2.fillConvexPoly(m, cv2.convexHull(np.int32(np.round(p))), 1)
        w = w * (1 - cv2.GaussianBlur(cv2.dilate(m, np.ones((wide, wide), np.uint8)).astype(np.float32), (0, 0), wide / 5))
    c *= 1 + (.46 * w * st(6, 32, c.mean(-1)))[..., None]
    return np.dstack([c.clip(0, 255), img[..., 3:]]).astype(img.dtype) if img.shape[-1] == 4 else c.clip(0, 255).astype(img.dtype)


def main(out):
    out = Path(out)
    cam, dc, yc = cameras()
    parts = [q for q in everything() if not q['name'].startswith('body')]
    Q = face_points()[0]
    hair = [q for q in parts if q['name'] in ('hair', 'bun', 'locks')]
    marks = [Q[list(i)] for i in (EYES[0]['ring'], EYES[1]['ring'], BROWS[0], BROWS[1])]
    spots = [np.stack([(a + 180) / 360 * W, (e + 90) / 180 * H], 1) for a, e, _ in (angles(p - MID) for p in marks)]
    top = np.concatenate([brown(cv2.resize(next(q['tex'] for q in parts if q['name'] == 'skin').astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA), spots, 25), fur_map(hair) if THIRD else brown(fur_map(hair))])
    sheet = Sheet(W, 2 * H)
    # ---- the head itself: only what can be seen
    solid = [q for q in parts if q['name'] != 'layer']
    first = np.cumsum([0] + [len(q['V']) for q in solid])
    on = seen(np.concatenate([q['V'] for q in solid]).astype(float), np.concatenate([q['F'] + n for q, n in zip(solid, first)]).astype(np.int64))
    cut = np.cumsum([0] + [len(q['F']) for q in solid])
    rows, faces, moves, n = [], [], [], 0

    def put(name, V, F, T, N, kind, D=None):
        nonlocal n
        hold = held(V, name)
        rows.append(np.c_[V, hold, T, N, np.full(len(V), kind)])
        faces.append(F + n)
        moves.append(D if D is not None else {k: np.zeros_like(V) for k in SHAPES})
        n += len(V)
    for i, q in enumerate(solid):
        name, F, V, T = q['name'], q['F'], q['V'].astype(float), q['T'].astype(float)[:, :2]
        if name in ('hair', 'bun', 'locks', 'throat', 'skin'):
            F = F[on[cut[i]:cut[i + 1]]]
        F, V, T, C = only(F, V, T, q['T'].astype(float))
        if name in AIM:
            V, F, T = fewer(V, F, AIM[name], T)
        if name == 'shirt' and 'tex' not in q:                       # one plain color
            at = sheet.add(np.dstack([np.full((4, 4, 3), np.median(C, 0).clip(0, 255), np.uint8), np.full((4, 4), 255, np.uint8)]))
            T = np.tile(at + 2., (len(V), 1))
        elif name not in ('hair', 'bun', 'locks', 'skin'):
            lo, hi = np.floor(T.min(0)).astype(int) - 3, np.ceil(T.max(0)).astype(int) + 4
            lo = np.maximum(lo, 0)
            img = q['tex'][lo[1]:hi[1], lo[0]:hi[0], :3]
            T = T - lo + .5 + sheet.add(np.dstack([img, np.full(img.shape[:2], 255, np.uint8)]))
        else:
            T = np.zeros((len(V), 2))
        D = rig.moves(V, Q) if name in ('skin', 'mouth', 'lid') else None
        put(name, V, F, T, normals(V, F), KIND[name], D)
        print(f"{name:7} {len(q['F']):7} -> {len(F)} triangles")
    count = [sum(f.size for f in faces)]
    # her drawn shut lids, two small pieces lying on the skin
    skin = next(q for q in solid if q['name'] == 'skin')
    for q in rig.painted_lids([skin], [dict(blink=rig.moves(skin['V'], Q)['blink'])]):
        t = q['T'][:, :2]
        a = cv2.remap(q['tex'][..., 3], t.astype(np.float32)[:, None, 0], t.astype(np.float32)[:, None, 1], cv2.INTER_LINEAR)[:, 0]
        F, V, T, D = only(q['F'][(cv2.dilate(a, np.ones(1)).ravel()[q['F']] > 0).any(1)], q['V'], t, q['D'])
        lo, hi = np.floor(T.min(0)).astype(int) - 2, np.ceil(T.max(0)).astype(int) + 3
        T = T - lo + .5 + sheet.add(q['tex'][lo[1]:hi[1], lo[0]:hi[0]])
        put('lids', V, F, T, normals(V, F), 8, dict({k: np.zeros_like(V) for k in SHAPES}, blink=D))
        count.append(F.size)
    R, F = np.concatenate(rows), np.concatenate(faces)
    art = sheet.image()
    art[:2 * H, :, :3], art[:2 * H, :, 3] = top, 255
    # ---- the hanging hair, one piece for every nine degrees
    layers = list(np.load(look.FACE / 'layers.npy', allow_pickle=True))
    pics, L, LF, looks, nl = Sheet(2048), [], [], [], 0
    for q in layers:
        if q.get('side'):
            continue
        a = q['tex'][..., 3] > 4
        y, x = np.where(a)
        lo, hi = np.array([x.min(), y.min()]) // 2 * 2, np.array([x.max(), y.max()]) + 1
        img = q['tex'][lo[1]:hi[1], lo[0]:hi[0]].astype(np.float32)
        k = img[..., 3:] / 255
        size = np.ceil(np.array(img.shape[1::-1]) * LOOSE).astype(int)
        small = cv2.resize(np.dstack([img[..., :3] * k, k * 255]), tuple(size), interpolation=cv2.INTER_AREA)
        near = cv2.GaussianBlur(np.dstack([img[..., :3] * k, k]), (0, 0), 6)                     # color goes on past the strand's edge, or it is rimmed in black
        near = cv2.resize(near[..., :3] / (near[..., 3:] + 1e-3), tuple(size), interpolation=cv2.INTER_AREA)
        w = small[..., 3:] / 255
        rgb = np.where(w > .02, small[..., :3] / np.maximum(w, .02), near)
        rgb = rgb if THIRD else brown(rgb.astype(np.float32), every=True)
        at = pics.add(np.dstack([rgb, np.minimum(small[..., 3] * 1.15, 255)]).clip(0, 255).astype(np.uint8), 2)
        V, f, T = fewer(q['V'].astype(float), q['F'], LOOSE_T, q['T'][:, :2].astype(float))
        T = np.clip(T, lo, hi - 1)
        L.append(np.c_[V, (T - lo + .5) * size / (hi - lo) + at])
        LF.append(f + nl)
        looks.append([round(q['look'] % 360, 2), int(sum(f_.size for f_ in LF[:-1])), int(f.size)])
        nl += len(V)
    loose = pics.image()
    L, LF = np.concatenate(L), np.concatenate(LF)
    # ---- the drawings she wears from the side
    pics, coats = Sheet(2048), []
    turn = np.degrees(cam[:231, 0]) % 360
    for q in layers:
        if not q.get('side'):
            continue
        c = cam[int(np.argmin(np.abs(turn - q['look'])))]
        y, x = np.where(q['tex'][..., 3] > 4)
        lo, hi = np.array([x.min(), y.min()]), np.array([x.max(), y.max()]) + 1
        img = q['tex'][lo[1]:hi[1], lo[0]:hi[0]]
        size = np.ceil(np.array(img.shape[1::-1]) * SIDE).astype(int)
        img = brown(img, [project(c, p, dc, yc)[:, :2] - lo for p in marks], 25)
        at = pics.add(cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA), 3)
        coats.append(dict(look=round(q['look'], 2), cam=[float(v) for v in c], lo=lo.tolist(), size=(hi - lo).tolist(), at=at.tolist(), to=size.tolist()))
    side = pics.image()
    # ---- written down
    assert len(R) < 65536 and nl < 65536, (len(R), nl)
    q = np.zeros((len(R), 8), '<i2')
    q[:, :3] = np.round(R[:, :3] * 25)
    q[:, 3] = np.round(R[:, 3] * 1000)
    q[:, 4:6] = np.round(R[:, 4:6] / art.shape[1::-1] * 65535).clip(0, 65535).astype('<u2').view('<i2')
    nn = R[:, 6:9] / (np.linalg.norm(R[:, 6:9], axis=1, keepdims=True) + 1e-9)
    q[:, 6:8] = np.c_[np.round(nn * 127), R[:, 9]].astype('i1').copy().view('<i2')
    even = lambda b: b + b'\0' * (-len(b) % 4)
    blob, hit = q.tobytes() + even(F.astype('<u2').tobytes()), []
    for s in SHAPES:
        d = np.round(np.concatenate([m[s] for m in moves]) * 200)
        i = np.flatnonzero(np.abs(d).max(1) > 8)
        hit.append(len(i))
        blob += np.c_[i.astype('<u2').view('<i2'), d[i].astype('<i2')].astype('<i2').tobytes()
    g = np.zeros((nl, 6), '<i2')
    g[:, :3] = np.round(L[:, :3] * 25)
    g[:, 4:6] = np.round(L[:, 3:] / loose.shape[1::-1] * 65535).clip(0, 65535).astype('<u2').view('<i2')
    blob += g.tobytes() + even(LF.astype('<u2').tobytes())
    (out / 'her.bin').write_bytes(blob)
    json.dump(dict(lift=LIFT, verts=len(R), idx=int(F.size), solid=int(count[0]), shapes=SHAPES, moves=hit, loose=nl, looseIdx=int(LF.size), looks=looks, coats=coats, side=list(side.shape[1::-1]), dc=float(dc), yc=float(yc), mid=[float(v) for v in MID], map=[W / art.shape[1], H / art.shape[0]]), open(out / 'her.json', 'w'))
    for name, img, ql in (('her', art, 90), ('her-loose', loose, 86), ('her-side', side, 88)):
        cv2.imwrite(str(out / f'{name}.webp'), img, [cv2.IMWRITE_WEBP_QUALITY, ql])
        if name != 'her-side':
            cv2.imwrite(str(out / f'{name}-half.webp'), cv2.resize(img, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_WEBP_QUALITY, ql])
    print(f'head: {len(R)} points, {count[0] // 3} triangles, {LF.size // 3 // len(looks)} more for the hanging hair seen at a time; sheets ' + ', '.join(f'{i.shape[1]}x{i.shape[0]}' for i in (art, loose, side)))
    print(', '.join(f'{f.name} {f.stat().st_size // 1024} KB' for f in sorted(out.glob('her*')) if f.name.startswith(('her.', 'her-'))))


if __name__ == '__main__':
    main(sys.argv[1])
