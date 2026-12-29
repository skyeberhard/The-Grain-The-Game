"""rig.py: how Corra's face moves -> corra/rig.npy, for every part how far each point goes for each move at full strength. Run after sculpt.py.
rig.py OUT.mp4 STILLS.jpg also shows it, head on and turned.

The blink is drawn: she shuts her eyes in drawings 40 to 44 of the close-up clip (42 is shut). Brows and smile are made up, and kept small. Her lips stay shut: no drawing shows her mouth open yet."""
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from depth import project
from form import CENTER, FACE, cameras, step
import look
from look import render, whole
from sculpt import BROWS, EYES, face_points

SHAPES = ['blink', 'browUp', 'worry', 'browDown', 'smile']
CREASE, LASH = 19., 6.                                               # how far above the edge of her lid its fold lies, and how thick the inked lashes are


def moves(P, Q):
    D = {k: np.zeros_like(P) for k in SHAPES}
    x, y = P[:, 0], P[:, 1]
    front = step(110, 160, P[:, 2])
    near = lambda c, sx, sy: np.exp(-((x - c[0]) / sx) ** 2 - ((y - c[1]) / sy) ** 2) * front
    lids = np.zeros(len(P))
    for e in EYES:
        r = e['ring']
        up, low = Q[[r[0], *r[1:8], r[8]]], Q[[r[0], *r[:8:-1], r[8]]]
        up, low = (q[np.argsort(q[:, 0])] for q in (up, low))
        if up[:, 1].mean() > low[:, 1].mean():
            up, low = low, up
        yu, yl = np.interp(x, up[:, 0], up[:, 1]), np.interp(x, low[:, 0], low[:, 1])
        zu, zl = np.interp(x, up[:, 0], up[:, 2]), np.interp(x, low[:, 0], low[:, 2])
        wide = (x >= up[0, 0]) & (x <= up[-1, 0])
        gap = np.maximum(yl - yu, 0) * wide
        over = yu - y                                                # how far above the edge of the upper lid
        mid = (yu + yl) / 2
        t = np.clip((x - up[0, 0]) / np.ptp(up[:, 0]), 0, 1)
        upper = np.where(y < mid, step(CREASE, LASH, over), 0) * front
        lower = np.where(y >= mid, step(16, 0, y - yl), 0) * front
        D['blink'][:, 1] += upper * gap * .92 - lower * gap * .1
        D['blink'][:, 2] += upper * wide * ((zl - zu) * .86 + 9 * np.sin(np.pi * t) * (gap > 0)) + lower * wide * 4 * np.sin(np.pi * t)
        lids = np.maximum(lids, np.where(wide, step(CREASE, LASH, np.abs(y - np.clip(y, yu, yl))), 0))
        D['smile'][:, 1] -= .2 * lower * gap
        D['browDown'][:, 1] += .13 * upper * gap
        D['browUp'][:, 1] -= .06 * upper * gap
    for ids in BROWS:
        B = Q[ids]
        sx = np.sign(B[:, 0].mean() - CENTER)
        w = np.max([near(b, 30, 24) for b in B], 0) * (1 - lids)
        inner = step(75, 15, sx * (x - CENTER))
        D['browUp'] += (w * (.45 + .55 * step(100, 60, sx * (x - CENTER))))[:, None] * [0, -11, 1]
        D['worry'] += (w * (inner - .15))[:, None] * [0, -13, 1] + (w * inner)[:, None] * [-sx * 3, 0, 1]
        D['browDown'] += w[:, None] * [0, 5, 1] + (w * inner)[:, None] * [-sx * 6, 5, 2]
    for c, cheek in ((61, 202), (291, 422)):
        sx = np.sign(Q[c, 0] - CENTER)
        a, b = near(Q[c], 22, 24), near(Q[c] + [sx * 24, -48, 0], 40, 36)
        D['smile'] += a[:, None] * [sx * 7, -10, -2] + b[:, None] * [sx * 1, -5, 3]
    return D


SHUT = 42


def painted_lids(parts, R):
    """Both lids as drawing 42 has them, shut: pieces lying on the skin that come in as the lids come down. Her right eye is turned away there, so it wears the left one, mirrored."""
    Q = face_points()[0]
    cam, dc, yc = cameras()
    skin, D = parts[0], R[0]['blink']
    V = skin['V'] + D
    mids = [(Q[e['ring']].min(0) + Q[e['ring']].max(0)) / 2 for e in EYES]
    wide = [np.ptp(Q[e['ring'], 0]) for e in EYES]
    main = int(np.argmax([m[0] for m in mids]))                      # her left
    art = cv2.imread(str(FACE.parent / f'fq/{SHUT:04d}.png' if FACE.name == 'third' else FACE / f'fq/{SHUT:04d}.png'), -1)
    i, j = np.mgrid[:art.shape[0], :art.shape[1]].astype(float)
    c = project(cam[SHUT - 1], mids[main][None], dc, yc)[0]
    d = np.hypot((j - c[0] - 12) / (.86 * wide[main]), (i - c[1]) / 32)
    # the drawing has a soft shine on her lid; flat skin instead, the ink stays
    flat = art[..., :3].astype(np.float32)
    lit = flat.mean(-1, keepdims=True)
    tone = np.median(flat[(d < .6) & (lit[..., 0] > 70)], 0)
    flat = np.where(lit > .8 * tone.mean(), tone * .97, flat)
    tex = np.dstack([flat, 255 * step(1, .74, d)]).astype(np.uint8)
    out = []
    for k, m in enumerate(mids):
        P = V if k == main else (V - m) * [-wide[main] / wide[k], 1, 1] + mids[main]
        near = np.abs((V - m) / [1.3 * wide[k], 46, 200]).max(1) < 1
        F = skin['F'][near[skin['F']].all(1)]
        out.append(dict(name='layer', V=skin['V'] + [0, 0, 2.5], D=D, F=F, T=np.c_[project(cam[SHUT - 1], P, dc, yc), 0 * P[:, 0]], tex=tex))
    return out


def rig(parts):
    Q = face_points()[0]
    return [moves(q['V'], Q) if q['name'] in ('skin', 'mouth', 'lid') else None for q in parts]


def pose(parts, R, lids, w):
    out = []
    for q, D in zip(parts, R + [None] * len(parts)):
        if D is not None:
            q = dict(q, V=q['V'] + sum(k * D[n] for n, k in w.items() if k))
        out.append(q)
    b = w.get('blink', 0)
    return out + [dict(q, V=q['V'] + b * q['D'], show=float(step(.5, .9, b))) for q in lids if b > .5]


FPS = 16
KEYS = {'blink': [(0, 0), (12, 0), (14, 1), (15, 1), (18, 0), (52, 0), (54, 1), (55, 1), (58, 0), (84, 0), (86, 1), (89, 0)],
        'worry': [(0, 0), (20, 0), (25, 1), (36, 1), (42, 0)], 'browDown': [(0, 0), (44, 0), (48, 1), (60, 1), (66, 0)],
        'smile': [(0, 0), (66, 0), (74, 1), (94, 1), (102, 0)], 'browUp': [(0, 0), (70, 0), (76, .45), (92, .45), (100, 0)]}
STILLS = {'as she is': {}, 'blink': dict(blink=1), 'worried': dict(worry=1), 'brows up': dict(browUp=1), 'frown': dict(browDown=1), 'small smile': dict(smile=1)}
TMP = Path('/tmp/corra-face')


def shot(w, up=2):
    global KEPT
    cv2.setNumThreads(1)
    if 'KEPT' not in globals():
        p = whole(True)
        KEPT = p, *np.load(FACE / 'rig.npy', allow_pickle=True)
        look.LAYERS = list(np.load(FACE / 'layers.npy', allow_pickle=True))
    cam, dc, yc = cameras()
    p = pose(*KEPT[:3], w)
    look.LAYERS = [q for q in look.LAYERS if not q.get('side')] + [dict(q, V=q['V'] + sum(k * D[n] for n, k in w.items() if k)) for q, D in KEPT[3]]          # what she wears from the side goes along
    a, b = (render(p, cam[f - 1], dc, yc, (820, 784), True, up) for f in (1, 85))
    return np.hstack([a[170:690, 130:650], b[170:690, 60:580]])


def frame(k):
    w = {n: float(np.interp(k, *np.array(v, float).T)) for n, v in KEYS.items()}
    cv2.imwrite(str(TMP / f'{k:03d}.png'), shot({n: v * v * (3 - 2 * v) for n, v in w.items()}))


def still(name):
    im = shot(STILLS[name])
    cv2.putText(im, name, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, .9, (235, 235, 235), 2, cv2.LINE_AA)
    return im


if __name__ == '__main__':
    parts = np.load(FACE / 'parts.npy', allow_pickle=True)
    R = rig(parts)
    both = np.empty(3, object)
    sides = [q for q in np.load(FACE / 'layers.npy', allow_pickle=True) if q.get('side')]
    both[:] = R, painted_lids(parts, R), [(q, moves(q['V'], face_points()[0])) for q in sides]
    np.save(FACE / 'rig.npy', both, allow_pickle=True)
    TMP.mkdir(exist_ok=True)
    with Pool(4) as pool:
        if len(sys.argv) > 2:
            s = pool.map(still, STILLS, chunksize=1)
            cv2.imwrite(sys.argv[2], np.vstack([np.hstack(s[i:i + 2]) for i in (0, 2, 4)]), [1, 90])
        if len(sys.argv) > 1 and sys.argv[1] != '-':
            pool.map(frame, range(104), chunksize=4)
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-stream_loop', '1', '-framerate', str(FPS), '-i', str(TMP / '%03d.png'), '-c:v', 'libx264', '-crf', '22', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', sys.argv[1]], check=True)
