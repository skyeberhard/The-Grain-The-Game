"""fringe.py: the loose curls and ragged beard edge that stand clear of his outline, cut straight from the drawings -> face/fringe.npz and fringe.png. Run after sculpt.py (second pass), before rig.py.

The sculpted mass is smooth at its edge; drawn hair isn't. For six directions round him, what the drawing shows between the sculpted outline and its own is cut out and stood up on the spot where that outline runs. Each set shows only from about its own direction (bust.js); from anywhere else it would be a line down his head."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from pack import mark
from paint import FACE
from sculpt import MID, project

LOOKS = range(0, 180, 30)                                            # directions, in degrees round him
IN, OUT, ROWS = 10, 44, 5                                            # pixels of drawing kept inside and outside the sculpted outline; points across
HAIR = ('hair', 'hem', 'beard', 'moustache')
LOW = 500.                                                           # hair below this is the hanging hem, which has its own curls


def main():
    parts = list(np.load(FACE / 'parts.npy', allow_pickle=True))
    c = np.load(FACE / 'cameras.npz')
    cam, dc, yc = c['cam'], float(c['dc']), float(c['yc'])
    turn = np.degrees(cam[:, 0])
    first = np.cumsum([0] + [len(p['V']) for p in parts])
    V = np.concatenate([p['V'] for p in parts])
    T = np.concatenate([p['F'] + n for p, n in zip(parts, first)]).astype(np.int64)
    furry = np.concatenate([np.full(len(p['F']), p['name'] in HAIR) for p in parts])
    bearded = np.concatenate([np.full(len(p['F']), p['name'] in ('beard', 'moustache')) for p in parts])
    P, F, at, ahead, strips, n = [], [], [], [], [], 0
    for look in LOOKS:
        f = int(np.argmin(np.abs((turn - look + 180) % 360 - 180))) + 1
        cm = cam[f - 1]
        see = lambda p: project(cm, p, dc, yc)
        art = cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1)
        h, w = art.shape[:2]
        z = V[:, 0] * np.sin(cm[0]) + V[:, 2] * np.cos(cm[0])
        buf, ids = np.full((h, w), -1e9), np.full((h, w), -1)
        mark(see(V), z, T, buf, ids)
        solid = cv2.morphologyEx((ids >= 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))          # its own few hooks don't count
        line = max(cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
        if cv2.contourArea(line.astype(np.float32), True) < 0:
            line = line[::-1]
        line = gaussian_filter1d(line, 7, axis=0, mode='wrap')[::1]
        d = np.gradient(line, axis=0)
        way = np.stack([d[:, 1], -d[:, 0]], 1) / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
        way = gaussian_filter1d(way, 6, axis=0, mode='wrap')
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        if solid[tuple(np.clip((line + 6 * way).astype(int)[:, ::-1], 0, [h - 1, w - 1]).T)].mean() > .5:
            way = -way
        # which stretch of the outline is hair, which beard
        q = np.clip((line - 5 * way).round().astype(int), 0, [w - 1, h - 1])
        tri = ids[q[:, 1], q[:, 0]]
        fur, chin = (tri >= 0) & furry[tri], (tri >= 0) & bearded[tri]
        far = np.clip((line + 30 * way).round().astype(int), 0, [w - 1, h - 1])          # where his beard lies on his chest the drawing doesn't say which is which
        ok = fur & (chin & (line[:, 1] > 540) & (art[far[:, 1], far[:, 0], 3] < 128) | ~chin & (line[:, 1] < LOW - 60))
        ok = gaussian_filter1d(ok.astype(float), 8, mode='wrap') > .6
        # as far toward the viewer as the hair it grows from
        i = np.flatnonzero(tri >= 0)
        deep = gaussian_filter1d(np.interp(np.arange(len(line)), i, buf[q[i, 1], q[i, 0]]), 12, mode='wrap')
        # the paper round him is gray and light; collar and skin are brown
        img = art[..., :3].astype(int)
        gray = cv2.GaussianBlur(art[..., :3], (0, 0), .8).astype(int)
        hairy = (art[..., 3] > 128) & (gray[..., 2] - gray[..., 0] < 26) & ~((art[..., :3].min(-1) > 172) & (np.ptp(img, axis=-1) < 16))
        k = np.flatnonzero(ok)
        cuts = np.flatnonzero(np.diff(k) > 1)
        for run in np.split(k, cuts + 1):
            if len(run) < 60:
                continue
            for run in np.array_split(run, -(-len(run) // 1000)):
                s = np.r_[run, run[-1]]
                o = np.arange(-IN, OUT)
                px = (line[s][None] + way[s][None] * o[:, None, None]).astype(np.float32)
                tex = cv2.remap(art[..., :3], px[..., 0], px[..., 1], cv2.INTER_CUBIC)
                a = cv2.remap((hairy * 255).astype(np.uint8), px[..., 0], px[..., 1], cv2.INTER_LINEAR)
                a[-2:] = 0
                end = np.minimum(np.arange(len(s)), np.arange(len(s))[::-1])          # let it die away at both ends instead of stopping dead
                a[o[:, None] > -4 + (OUT + 4) * np.minimum(end / 45, 1)[None]] = 0
                # only what hangs together with his hair
                lab = cv2.connectedComponents((a > 110).astype(np.uint8))[1]
                a = np.where(np.isin(lab, np.unique(lab[IN - 2][lab[IN - 2] > 0])), a, 0).astype(np.uint8)
                # up to its ink: the edge is dark, never the paper's gray
                near = cv2.erode((a > 200).astype(np.uint8), np.ones((2, 2)))
                tex = np.where((a < 200)[..., None], np.minimum(tex, 40), tex)
                j = np.unique(np.r_[np.arange(0, len(s), 9), len(s) - 1])
                r = np.linspace(0, len(o) - 1, ROWS)
                g = line[s[j]][:, None] + way[s[j]][:, None] * (r[None, :, None] - IN)
                X = stand(g.reshape(-1, 2), cm, see, np.repeat(deep[s[j]], ROWS))
                i = np.arange(len(j) * ROWS).reshape(len(j), ROWS) + n
                P.append(X)
                F += [np.stack([i[:-1, :-1], i[1:, :-1], i[:-1, 1:]], -1).reshape(-1, 3), np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)]
                at.append(np.stack(np.broadcast_arrays(j[:, None], r[None] + sum(map(len, strips))), -1).reshape(-1, 2))
                ahead.append(np.tile([np.sin(cm[0]), 0, np.cos(cm[0])], (len(X), 1)))
                n += len(X)
                strips.append(np.pad(np.dstack([tex, a]), ((0, 0), (0, 1010 - len(s)), (0, 0))))
    # two strips side by side
    if len(strips) % 2:
        strips.append(np.zeros_like(strips[0]))
    tall = len(strips[0])
    sheet = np.concatenate([np.concatenate(strips[i:i + 2], 1) for i in range(0, len(strips), 2)])
    uv = []
    for i, q in enumerate(at):
        q = q.astype(float) - [0, i * tall]
        uv.append(q + [i % 2 * 1010, i // 2 * tall])
    cv2.imwrite(str(FACE / 'fringe.png'), sheet.astype(np.uint8))
    np.savez(FACE / 'fringe.npz', V=np.concatenate(P), F=np.concatenate(F), at=np.concatenate(uv), N=np.concatenate(ahead))
    print(len(strips), 'strips', sheet.shape, n, 'points')


def stand(px, cm, see, deep):
    """Points where the drawing shows them at px, this deep along its line of sight."""
    side, ahead = np.array([np.cos(cm[0]), 0, -np.sin(cm[0])]), np.array([np.sin(cm[0]), 0, np.cos(cm[0])])
    at = np.array([0., MID[1], 0.]) + deep[:, None] * ahead
    u = np.zeros((len(px), 2))
    f = lambda u: see(at + u[:, :1] * side + u[:, 1:] * [0, 1, 0])
    for _ in range(12):
        e = px - f(u)
        a, b = f(u + [1, 0]) - f(u), f(u + [0, 1]) - f(u)
        D = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        u += np.stack([(e[:, 0] * b[:, 1] - e[:, 1] * b[:, 0]) / D, (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / D], 1)
    return at + u[:, :1] * side + u[:, 1:] * [0, 1, 0]


if __name__ == '__main__':
    main()
