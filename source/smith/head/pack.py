"""pack.py PAGE_COPY: Herrin's moving head as the page reads it -> bust.bin, bust.json, bust.webp, bust-half.webp. Run after rig.py.

The paint is one sheet: his skin and his hair as two maps by direction from the middle of his head, and under them a strip with round pictures of the crown, the underside of his beard and his neck (a flat map pinches there), his ears and Skylar's open mouth.
Triangles nobody can see from any side, with his mouth shut or open, are left out: more than half of them lie under other hair."""
import json
import sys
from pathlib import Path

import cv2
import numba
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

import skin
from lapel import lapels
from paint import FACE
from rig import SHAPES
from sculpt import CENTER, EARS, normals, seen, step

SCALE, AT = 3.85, np.array([-5., 12., 15.])                         # the head's units to the body's
W, H, PAD = 2048, 1024, 64                                           # one map, and how far it runs on past its own seam
CAP, EDGE, SIZE = 38., 50., 452                                      # a round picture reaches this many degrees from the pole; triangles above EDGE use it
FUR = ('hair', 'beard', 'moustache', 'hem', 'fringe')


def angles(d):
    r = np.linalg.norm(d, axis=1)
    return np.degrees(np.arctan2(d[:, 0], d[:, 2])), np.degrees(np.arcsin(np.clip(d[:, 1] / r, -1, 1)))


def flat(a, e):
    return np.stack([(a / 360 + .5) * W, (e / 180 + .5) * H], 1)


def cap(d, sign):
    """Where a direction falls in the round picture about one pole."""
    q = np.degrees(np.arccos(np.clip(sign * d[:, 1] / np.linalg.norm(d, axis=1), -1, 1)))
    s = d[:, [0, 2]] / (np.linalg.norm(d[:, [0, 2]], axis=1, keepdims=True) + 1e-9)
    return SIZE / 2 + s * (q / CAP * (SIZE / 2 - 4))[:, None]


def round_picture(img, sign):
    y, x = np.indices((SIZE, SIZE)) + .5
    x, y = x - SIZE / 2, y - SIZE / 2
    q = np.hypot(x, y) / (SIZE / 2 - 4) * CAP
    e = sign * (90 - q)
    p = flat(np.degrees(np.arctan2(x, y)).ravel(), e.ravel()).reshape(SIZE, SIZE, 2).astype(np.float32) - .5
    return cv2.remap(img, p[..., 0], np.clip(p[..., 1], 0, H - 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


@numba.njit(cache=True)
def mark(uv, z, T, buf, ids):
    h, w = buf.shape
    for q in range(len(T)):
        a, b, c = T[q]
        x0, y0, x1, y1, x2, y2 = uv[a, 0], uv[a, 1], uv[b, 0], uv[b, 1], uv[c, 0], uv[c, 1]
        ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(ar) < 1e-7:
            continue
        for y in range(max(0, int(min(y0, y1, y2))), min(h - 1, int(max(y0, y1, y2)) + 1) + 1):
            for x in range(max(0, int(min(x0, x1, x2))), min(w - 1, int(max(x0, x1, x2)) + 1) + 1):
                v = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / ar
                u = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / ar
                if v < -.01 or u < -.01 or u + v > 1.01:
                    continue
                d = (1 - u - v) * z[a] + v * z[b] + u * z[c]
                if d > buf[y, x]:
                    buf[y, x] = d
                    ids[y, x] = q


def in_sight(states, T, near=3, px=2.6):
    """Which triangles can be seen from anywhere round him, in any of these states."""
    keep = np.zeros(len(T), bool)
    for V in states:
        for tilt in (-40, -14, 6, 30):
            for turn in range(0, 360, 15):
                a, b = np.radians(turn), np.radians(tilt)
                R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
                R = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ R
                P = (V - [0, 110, 0]) @ R.T
                buf, ids = np.full((560, 560), -1e9), np.full((560, 560), -1)
                mark(P[:, :2] * px + 280, P[:, 2], T, buf, ids)
                keep[np.unique(ids[ids >= 0])] = True
    for _ in range(near):                                             # and their neighbours, so no gap opens between two viewpoints
        on = np.zeros(T.max() + 1, bool)
        on[T[keep]] = True
        keep |= on[T].sum(1) > 1
    return keep


WRAP, TALL, FROM, PER = 1024, 270, 122., 3.                          # his neck unrolled: pixels round, pixels down, the height it starts at, pixels to a unit


def jaw_line(a):
    """The height where his jaw ends and his neck begins, by how far round from the front."""
    return np.interp(np.abs(a), [0, 40, 70, 100], [172, 160, 134, 128])


def round_neck(V):
    z0 = np.interp(V[:, 1], [138, 170, 190], [-10, -15, -16])
    return np.degrees(np.arctan2(V[:, 0], V[:, 2] - z0)), z0


def neck_paint(page, bald, V):
    """The skin that comes down over his neck wears the neck's own paint, from the body's sheet, and goes over into the paint of his face higher up."""
    m = json.loads((page / 'herrin.json').read_text())
    raw = (page / m['bin']).read_bytes()
    v = np.frombuffer(raw, np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)]), m['verts'])
    s, n = m['range']['neck']
    k = np.unique(np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4))
    art = cv2.imread(str(page / m['skin']))
    P, t = v['p'][k, :3] / 16., v['t'][k] / 65535. * art.shape[1::-1]
    a, y = np.meshgrid(((np.arange(WRAP) + .5) / WRAP - .5) * 360, FROM + (np.arange(TALL) + .5) / PER)
    at = (LinearNDInterpolator, NearestNDInterpolator)
    pa = round_neck(P)[0]
    q = np.stack([a.ravel(), np.maximum(y.ravel(), 141)], 1)
    got, rest = (f(np.stack([pa, P[:, 1]], 1), t)(q) for f in at)
    uv = np.where(np.isfinite(got), got, rest).reshape(TALL, WRAP, 2).astype(np.float32)
    body = cv2.remap(art, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR).astype(np.float32)
    # the same place on his face's map
    va, z0 = round_neck(V)
    r = np.hypot(V[:, 0], V[:, 2] - z0)
    low = V[:, 1] > FROM - 12
    far = NearestNDInterpolator(np.stack([va[low], V[low, 1]], 1), r[low])(a, y)
    X = np.stack([far * np.sin(np.radians(a)), y, np.interp(y, [138, 170, 190], [-10, -15, -16]) + far * np.cos(np.radians(a))], -1).reshape(-1, 3)
    f = flat(*angles((X - AT) * SCALE - skin.MID)).reshape(TALL, WRAP, 2).astype(np.float32) - .5
    face = cv2.remap(bald, f[..., 0], f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32)
    k = step(1, 13, y - jaw_line(a))[..., None]
    return np.clip(face * (1 - k) + body * k, 0, 255).astype(np.uint8)


def onto_neck(V):
    """The neck is the body's own (parts.py neck()): one surface from inside his jaw down to his chest. His sculpted skin comes down over its top edge, lies on it, and goes in under it further down."""
    y = V[:, 1]
    z0 = np.interp(y, [138, 170, 190], [-10, -15, -16])
    x, z = V[:, 0], V[:, 2] - z0
    r = np.hypot(x, z) + 1e-9
    f = np.degrees(np.arccos(np.clip(z / r, -1, 1)))
    front, side, back = (np.interp(y, *k) for k in (([138, 160, 186, 205, 214], [24, 33, 41.5, 48, 51]), ([138, 165, 190, 214], [42, 45, 47, 52]), ([138, 155, 180, 214], [42, 44, 48, 54])))
    neck = front + (side - front) * step(20, 84, f) + (back - side) * step(96, 160, f)
    top = jaw_line(f)
    want = neck + np.interp(y - top, [0, 12, 22, 34], [2, .8, .3, -4])
    k = step(-14, 1, y - top)
    k = np.where(r > want, k, k * step(24, 40, np.hypot(x, z)))
    out = V.copy()
    out[:, 0] = x * (1 + (want / r - 1) * k)
    out[:, 2] = z0 + z * (1 + (want / r - 1) * k)
    return out


SIDE = {1: (40, 165, 270, 400), -1: (450, 165, 270, 400)}               # the part of each side drawing that shows his face: left, top, width, height
SPARE = {1: (0, 610), -1: (W - 270, 610)}                               # and where it goes on the skin's map: the back of his head, which his hair covers


def from_side(V, N):
    """Seen from the side his face wears that side's drawing (the front drawing alone can't show how his brow hangs over the eye). Where each point falls on it, and how much of it the point takes."""
    at, much = np.zeros((len(V), 2)), np.zeros(len(V))
    for sx, (l, t, w, h) in SIDE.items():
        q = seen(EARS[sx][0], V) - [l, t]
        a = np.degrees(np.arctan2(sx * (V[:, 0] - CENTER), V[:, 2]))
        edge = np.minimum(np.minimum(q[:, 0], w - q[:, 0]), np.minimum(q[:, 1], h - q[:, 1]))
        k = step(2, 10, edge) * step(-.25, .1, N[:, 0] * sx) * step(74, 62, a) * (sx * (V[:, 0] - CENTER) > -14)
        k *= 1 - step(490, 502, V[:, 1]) * step(80, 66, np.abs(V[:, 0] - CENTER))          # his lips keep the front drawing
        at = np.where((k > much)[:, None], np.clip(q, 1, [w - 1, h - 1]) + SPARE[sx], at)
        much = np.maximum(much, k)
    return at, much


def main(out):
    parts = list(np.load(FACE / 'rig.npy', allow_pickle=True))
    parts.sort(key=lambda p: p['name'] in ('hair', 'hem'))               # what never moves comes last, so the page can leave it alone
    fur, bald, wide = (cv2.imread(str(FACE / f)) for f in ('fur.png', 'skin.png', 'open.png'))
    # ---- the sheet
    x = 0
    room = np.zeros((SIZE, W + PAD, 3), np.uint8)
    spot = {}

    def place(name, img):
        nonlocal x
        h, w = img.shape[:2]
        assert x + w <= W + PAD and h <= SIZE, name
        room[:h, x:x + w] = img
        spot[name] = np.array([x, 2 * H])
        x += w
    place('top', round_picture(fur, -1))
    place('beard', round_picture(fur, 1))
    place('neck', round_picture(bald, 1))
    box, balls, front = {}, {}, cv2.imread(str(FACE / 'up/0001.png'))
    for i, p in enumerate(parts):
        if p['name'] == 'ear':
            a, b = np.floor(p['at'].min(0)).astype(int) - 4, np.ceil(p['at'].max(0)).astype(int) + 5
            box[i] = a
            place(i, cv2.imread(str(FACE / f"up/{p['frame']:04d}.png"))[a[1]:b[1], a[0]:b[0]])
        if p['name'] == 'eye':                                       # what shows between his lids, carried on past them on every side, so his eyes can turn
            p['at'] = seen(1, p['V'])
            lid = parts[i - 1]['V']
            rim = seen(1, lid[:len(lid) // 3])
            a = np.floor(rim.min(0)).astype(int) - 34
            box[i], img = a, front[a[1]:a[1] + 90, a[0]:int(rim[:, 0].max()) + 34]
            open_ = cv2.fillPoly(np.zeros(img.shape[:2], np.uint8), [np.round(rim - a).astype(np.int32)], 1)
            open_ = cv2.erode(open_, np.ones((3, 5), np.uint8))
            near = distance_transform_edt(open_ == 0, return_indices=True, return_distances=False)
            balls[i] = img[near[0], near[1]]
    a = np.array([392 - 176, 610 - 172])
    box['open'] = a
    place('open', wide[a[1]:a[1] + SIZE, a[0]:a[0] + 352])
    parts[0]['V'] = (onto_neck(parts[0]['V'] / SCALE + AT) - AT) * SCALE
    cut_ = np.load(FACE / 'collar.npz')
    V, F, at, cloth = lapels(Path(out), cut_['M'], float(cut_['tone']))
    parts.append(dict(name='lapel', V=(V - AT) * SCALE, F=F, at=at, D={s: np.zeros_like(V) for s in SHAPES}))
    spot['lapel'] = np.array([280, 700])                              # behind his ear, under the hair, like the side drawings
    curls = cv2.imread(str(FACE / 'hem.png'), -1)
    ends = np.zeros((len(curls), W + PAD, 4), np.uint8)
    ends[:, :curls.shape[1]] = curls
    loose = cv2.imread(str(FACE / 'fringe.png'), -1)
    ends = np.concatenate([ends, np.pad(loose, ((0, 0), (0, W + PAD - loose.shape[1]), (0, 0)))])
    held = bald.copy()
    bald[700:700 + len(cloth), 280:280 + cloth.shape[1]] = cloth
    for sx, (l, t, w, h) in SIDE.items():
        side, solid = (cv2.imread(str(FACE / f'{d}/{EARS[sx][0]:04d}.png'), -1)[t:t + h, l:l + w] for d in ('up', 'fq'))
        soft = cv2.GaussianBlur(side[..., :3], (0, 0), 1.5).astype(int)
        flesh_ = (soft[..., 2] - soft[..., 0] > 30) & (soft[..., 2] > 95)
        bare = (solid[..., 3] < 250) | ((soft.min(-1) > 170) & (np.ptp(soft, axis=-1) < 14))
        rim_ = [cv2.dilate(bare.astype(np.uint8), np.ones((k, k))) > 0 for k in (13, 27)]
        near = distance_transform_edt(rim_[0] | (rim_[1] & ~flesh_), return_indices=True, return_distances=False)          # past his outline, and in place of it, the skin beside it: the page inks its own outline
        bald[SPARE[sx][1]:SPARE[sx][1] + h, SPARE[sx][0]:SPARE[sx][0] + w] = side[near[0], near[1], :3]
    spot['hem'] = np.array([0, 2 * H + SIZE + TALL])
    last = np.zeros((TALL, W + PAD, 3), np.uint8)
    last[:, :WRAP + PAD] = np.pad(neck_paint(Path(out), held, parts[0]['V'] / SCALE + AT), ((0, 0), (0, PAD), (0, 0)), 'wrap')
    last[:, WRAP + PAD:] = (24, 20, 21)                              # and a dark spot, for the underside of his beard
    for n, (i, img) in enumerate(balls.items()):
        spot[i] = np.array([WRAP + PAD + 400 + 200 * n, 2 * H + SIZE])
        last[:len(img), spot[i][0]:spot[i][0] + img.shape[1]] = img
    for x_ in range(256):                                             # lip, inner cheek, throat: what the inside of his mouth is painted with
        last[200:260, WRAP + PAD + 400 + x_] = [np.interp(x_ / 255, [0, .3, .5, .53, .68, .71, 1], c) for c in ((60, 40, 30, 20, 18, 15, 15), (74, 50, 36, 23, 20, 11, 11), (108, 74, 56, 36, 32, 14, 14))]
    flesh = lambda t: np.c_[WRAP + PAD + 402 + 250 * np.clip(t, 0, 1), np.full(len(t), 2 * H + SIZE + 230.)]
    spot['round'] = np.array([0, 2 * H + SIZE])
    run = lambda img: np.concatenate([img, img[:, :PAD]], 1)
    sheet = np.concatenate([np.dstack([q, np.full(q.shape[:2], 255, np.uint8)]) for q in (run(bald), run(fur), room, last)] + [ends])
    tall, broad = sheet.shape[:2]
    # ---- what can be seen
    Vs = np.concatenate([p['V'] for p in parts]) / SCALE + AT
    jaw = np.concatenate([p['D']['jaw'] for p in parts]) / SCALE
    first = np.cumsum([0] + [len(p['V']) for p in parts])
    T = np.concatenate([p['F'] + n for p, n in zip(parts, first)]).astype(np.int64)
    keep = in_sight([Vs, Vs + .35 * jaw, Vs + jaw], T)
    always = np.concatenate([np.full(len(p['F']), p['name'] in ('eye', 'hem', 'fringe', 'lid', 'teeth', 'tongue', 'cave', 'mouth', 'lapel')) for p in parts])
    keep |= always
    cut = np.cumsum([0] + [len(p['F']) for p in parts])
    # ---- points
    rows, faces, moves, eyes, sides, n = [], [], {k: [] for k in SHAPES}, [], [], 0
    for i, p in enumerate(parts):
        name, F = p['name'], p['F'][keep[cut[i]:cut[i + 1]]]
        V, d = p['V'], p.get('wear', p['V']) - skin.MID
        N = p['N'] if 'N' in p and name in FUR else normals(V, p['F'])
        kind = 4 if name == 'fringe' else 3 if name in FUR + ('brow',) else 2 if name in ('skin', 'ear', 'lid') else 0
        hold = 1 - step(188, 146, V[:, 1] / SCALE + AT[1]) if name == 'skin' else np.full(len(V), 1. * (name == 'lapel'))          # as the neck itself does
        if name in ('cave', 'mouth'):
            chart, uv = np.zeros(len(F), int), [flesh(p['tone'])]
        elif name == 'hem':
            chart, uv = np.zeros(len(F), int), [np.clip(p['at'], 1, np.array(curls.shape[1::-1]) - 1) + spot['hem']]
        elif name == 'lapel':
            chart, uv = np.zeros(len(F), int), [p['at'] + spot['lapel']]
        elif name == 'fringe':
            chart, uv = np.zeros(len(F), int), [p['at'] + spot['hem'] + [0, len(curls)]]
        elif 'at' in p:
            chart, uv = np.zeros(len(F), int), [p['at'] - box.get(i, box['open']) + spot.get(i, spot['open'])]
            if 'tone' in p:                                           # gums, and the sides of his tongue
                uv.append(flesh(p['tone']))
                chart = (p['tone'][F] >= 0).any(1) * 1
        else:
            a, e = angles(d)
            q = flat(a, e) + [0, H if name in FUR else 0]
            body = V / SCALE + AT
            na = round_neck(body)[0]
            wrap = np.stack([(na / 360 + .5) * WRAP, (body[:, 1] - FROM) * PER], 1) + spot['round']
            up = spot['top'] if name in FUR else spot['neck']
            uv = [q, q + [W, 0], cap(d, -1) + up, cap(d, 1) + spot['beard' if name in FUR else 'neck'], wrap, wrap + [WRAP, 0], np.tile(spot['round'] + [WRAP + PAD + 200, 100], (len(V), 1))]
            fe, fa = e[F], a[F]
            chart = np.where((np.ptp(fa, axis=1) > 180), 1, 0)
            chart = np.where(fe.max(1) > EDGE + 4, 3, chart)
            if name in FUR:
                chart = np.where(fe.min(1) < -EDGE - 4, 2, chart)
            if name == 'skin':
                on = (body[:, 1] - jaw_line(na))[F].min(1) > -4
                chart = np.where(on, np.where(np.ptp(na[F], axis=1) > 180, 5, 4), chart)
            if name == 'beard':
                fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
                chart = np.where((fn[:, 2] < -.2 * np.linalg.norm(fn, axis=1)) & (np.abs(fn[:, 0]) < .3 * np.linalg.norm(fn, axis=1)) & (body[F][..., 1].mean(1) > 160), 6, chart)
                # behind his jaw the closed underside is one long stretch of a few hairs: shadow there too
                long = lambda X: np.max([np.linalg.norm(X[F[:, i]] - X[F[:, i - 1]], axis=1) for i in range(3)], 0)
                pull = long(V) / np.maximum(long(q), .5)
                chart = np.where((pull > 1.6 * np.median(pull)) & (chart < 2) & (body[F][..., 1].mean(1) > 145) & (fn[:, 2] < .3 * np.linalg.norm(fn, axis=1)), 6, chart)
        # a point is written once for every picture it is used in
        c = np.repeat(chart[:, None], 3, 1)
        if len(uv) > 1:
            c = np.where((c == 1) & (a[F] > 0), 0, c) if 'at' not in p else c
            c = np.where((c == 5) & (na[F] > 0), 4, c) if 'at' not in p else c
        key, back = np.unique(np.stack([c.ravel(), F.ravel()], 1), axis=0, return_inverse=True)
        k, j = key[:, 0], key[:, 1]
        t = np.stack(uv)[k, j]
        t2, soft = np.zeros((len(j), 2)), np.zeros(len(j))
        if 'at2' in p:
            inside = p['at2'] - box['open'] + spot['open']
            ok = ((p['at2'] > box['open'] + 2) & (p['at2'] < box['open'] + [350, SIZE - 2])).all(1)
            t2, soft = np.where(ok[:, None], inside, 0)[j], (p['ease'] * ok)[j]
        if name == 'eye':
            eyes.append([n, len(j)])
        if name in ('skin', 'brow', 'lid', 'eye'):
            q, much = from_side(V, N if name in ('skin', 'brow') else np.tile([np.sign(V[:, 0].mean() - CENTER), 0, 0], (len(V), 1)))
            sides.append(np.c_[q[j] / [broad, tall], much[j]])
        else:
            sides.append(np.zeros((len(j), 3)))
        rows.append(np.c_[V[j] / SCALE + AT, kind * 100 + np.round(hold[j] * 90), t / [broad, tall], N[j], np.round(soft * 127), t2 / [broad, tall], np.full(len(j), 'N' in p and name in FUR)])
        faces.append(back.reshape(-1, 3) + n)
        n += len(j)
        for s in SHAPES:
            moves[s].append(p['D'][s][j] / SCALE)
    R, F = np.concatenate(rows), np.concatenate(faces)
    assert len(R) < 65536, len(R)
    q = np.zeros((len(R), 10), '<i2')
    q[:, :3] = np.round(R[:, :3] * 100)
    q[:, 3] = R[:, 3]
    q[:, 4:6] = np.round(R[:, 4:6] * 65535).astype('<u2').view('<i2')
    nn = R[:, 6:9] / (np.linalg.norm(R[:, 6:9], axis=1, keepdims=True) + 1e-9)
    q[:, 6:8] = np.c_[np.round(nn * 127), R[:, 9]].astype('i1').copy().view('<i2')
    q[:, 8:10] = np.round(R[:, 10:12] * 65535).astype('<u2').view('<i2')
    blob, count = q.tobytes() + F.astype('<u2').tobytes(), []
    blob += b'\0' * (len(blob) % 4)
    for s in SHAPES:                                                  # only the points a move really touches
        d = np.round(np.concatenate(moves[s]) * 200)
        i = np.flatnonzero(np.abs(d).max(1) > 4)
        count.append(len(i))
        blob += np.c_[i.astype('<u2').view('<i2'), d[i].astype('<i2')].astype('<i2').tobytes()
    sides = np.concatenate(sides)
    sides = sides[:np.flatnonzero(sides[:, 2])[-1] + 1]
    blob += np.round(np.c_[sides, np.zeros(len(sides))] * 65535).astype('<u2').tobytes()
    out = Path(out)
    (out / 'bust.bin').write_bytes(blob)
    fixed = np.flatnonzero(np.diff(np.r_[0, R[:, 12], 0]))            # hair keeps the soft light it was given
    json.dump(dict(verts=len(R), idx=int(F.size), shapes=SHAPES, moves=count, side=len(sides), eyes=eyes, glance=[11 / broad, 4 / tall], soft=[[int(a), int(b)] for a, b in fixed.reshape(-1, 2)]), open(out / 'bust.json', 'w'))
    cv2.imwrite(str(out / 'bust.webp'), sheet, [cv2.IMWRITE_WEBP_QUALITY, 90])
    cv2.imwrite(str(out / 'bust-half.webp'), cv2.resize(sheet, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_WEBP_QUALITY, 88])
    print(f'{len(R)} points, {len(F)} triangles of {len(T)}; sheet {broad}x{tall}; ' + ', '.join(f"{f.name} {f.stat().st_size // 1024} KB" for f in sorted(out.glob('bust*'))))


if __name__ == '__main__':
    main(sys.argv[1])
