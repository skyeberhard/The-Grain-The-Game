"""face_points.py MODELS: his face in 3D, for blinking and expressions. Writes face/points.npz.

A face finder marks 478 points on the head-on drawing. They are followed through the close-up clip, both ways round to past his profile,
and one set of 3D points is solved that explains every drawing. The finder alone reads his moustache as his mouth from the side.
MODELS holds face_landmarker.task and canonical_face_model.obj (both Google's, Apache 2.0); needs `pip install mediapipe`."""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / 'sculpt'))
import measure                                                      # noqa: E402  Thomas's: only its face finder is used

FACE = Path('/home/user/forge/face')
RIGHT, LEFT = range(1, 73), range(209, 137, -1)                     # frames from head on to past each profile


def frame(f):
    return cv2.imread(str(FACE / f'up/{f:04d}.png'))[..., :3]


def marks(find, f):
    im, got = frame(f)[..., ::-1], []
    for gain in (1., 1.4, 1.8):
        for pad in (0, 150):
            p = find(np.pad(np.clip(im * gain, 0, 255).astype(np.uint8), ((pad, pad), (pad, pad), (0, 0)), constant_values=205))
            if p is not None:
                got.append(p - pad)
    return np.median(got, 0).astype(np.float32)


def follow(start, frames):
    """Each point from drawing to drawing. A point that doesn't come back to where it was when followed backward is dropped from there on."""
    out, was, cur, ok = {}, None, start.reshape(-1, 1, 2), np.ones(len(start), bool)
    kw = dict(winSize=(31, 31), maxLevel=3)
    for f in frames:
        im = cv2.cvtColor(frame(f), cv2.COLOR_BGR2GRAY)
        if was is not None:
            new = cv2.calcOpticalFlowPyrLK(was, im, cur, None, **kw)[0]
            back = cv2.calcOpticalFlowPyrLK(im, was, new, None, **kw)[0]
            ok &= np.linalg.norm(back - cur, axis=2)[:, 0] < 1.5
            cur = new
        was = im
        out[f] = np.where(ok[:, None], cur[:, 0], np.nan)
    return out


def see(P, t, a, dc, yc):
    k = 1 + (P[:, 0] * np.sin(t) + P[:, 2] * np.cos(t)) / dc
    return np.stack([a + (P[:, 0] * np.cos(t) - P[:, 2] * np.sin(t)) * k, yc + (P[:, 1] - yc) * k], 1)


def solve(tracks, turn, mid, dc, yc):
    n = 478
    P = np.zeros((n, 3))
    P[:, 2] = 200
    shift = {f: np.zeros(2) for f in tracks}
    trust = {f: np.isfinite(q[:, 0]).astype(float) for f, q in tracks.items()}
    for it in range(40):
        A, b = np.zeros((n, 3, 3)), np.zeros((n, 3))
        for f, q in tracks.items():
            t, w, q = turn[f], trust[f], np.nan_to_num(q)
            k = 1 + (P[:, 0] * np.sin(t) + P[:, 2] * np.cos(t)) / dc
            r = np.array([np.cos(t), 0, -np.sin(t)])
            A += w[:, None, None] * np.outer(r, r)
            b += (w * (q[:, 0] - mid[f] - shift[f][0]) / k)[:, None] * r
            A[:, 1, 1] += w
            b[:, 1] += w * (yc + (q[:, 1] - shift[f][1] - yc) / k)
        P = np.linalg.solve(A + 1e-3 * np.eye(3), b[..., None])[..., 0]
        off = []
        for f, q in tracks.items():
            e = q - see(P, turn[f], mid[f], dc, yc)
            seen = np.isfinite(e[:, 0])
            shift[f] = .6 * np.median(e[seen], 0)
            d = np.linalg.norm(e - shift[f], axis=1)
            trust[f] = np.where(seen, 1 / (1 + (np.nan_to_num(d) / np.interp(it, [0, 25], [30, 5])) ** 2), 0)
            off.append(np.median(d[seen]))
    print(len(tracks), 'drawings; the middling point is off by', np.round(np.mean(off), 1), 'of 768 px, at worst', np.round(np.max(off), 1))
    return P


def main(models):
    find = measure.finder(Path(models))
    s = np.load(FACE / 'solid.npz')
    fr = s['F'].astype(float)
    turn = {f: np.radians((np.interp(f, fr, np.unwrap(np.radians(s['T'])) * 180 / np.pi) + 180) % 360 - 180) for f in range(1, 210)}
    mid = {f: np.interp(f, fr, s['A']) for f in range(1, 210)}
    a, b = follow(marks(find, 1), RIGHT), follow(marks(find, 209), LEFT)
    tracks = {**a, **b}
    P = solve({f: q for f, q in tracks.items() if f % 2}, turn, mid, float(s['DC']), float(s['YC']))
    F = np.array([[int(v.split('/')[0]) - 1 for v in ln.split()[1:]] for ln in open(Path(models) / 'canonical_face_model.obj') if ln.startswith('f ')])
    np.savez_compressed(FACE / 'points.npz', P=P, F=F, frames=np.array(list(tracks)), at=np.array([tracks[f] for f in tracks]),
                        turn=np.array([turn[f] for f in tracks]), mid=np.array([mid[f] for f in tracks]))


if __name__ == '__main__':
    main(sys.argv[1])
