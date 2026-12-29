"""third.py: the second full-body clip (reference/Corra second style full body circle.mp4) brought to where the close-up clip's cameras would see it, so that the hair can be painted and cut from it with the same scripts. Run with LOOK=third.

Writes corra/third/: up/ and fq/ are the new clip's drawings, enlarged about four times, under the numbers of the close-up's; the rest is copied. Her face is still painted from the close-up."""
import shutil
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

import depth
from depth import FACE, OLD, project
from form import cameras

CLIP = OLD / 'turn2'
# which way she faces in the new clip: narrowest feet at both sides, even shoulders from behind
TURN = PchipInterpolator([0, 90, 180, 270, 360], [1, 66, 121, 172, 241])
MIDDLE = PchipInterpolator([0, 90, 180, 270, 360], [387, 388, 391, 388, 387])


def crisp(q, k=4):
    """Enlarged with its ink kept sharp."""
    b = cv2.resize(q.astype(np.float32), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    b = cv2.GaussianBlur(b, (0, 0), 1.5)                             # the steps of the small picture smoothed out of its lines first
    b = b + .8 * (b - cv2.GaussianBlur(b, (0, 0), 4.5))
    return b.clip(0, 255)


def lift(y):
    """How much higher her head sits in the new clip (body3.LIFT), in the head's units."""
    return 7 / .259


def one(f):
    cv2.setNumThreads(1)
    cam, dc, yc = cameras()
    c = cam[f - 1]
    turn = np.degrees(c[0]) % 360
    g = int(round(float(TURN(turn))))
    m = np.load(CLIP / 'm.npy')[g - 1]
    s = 1100 / (m[2] - m[1])
    # points on her head, seen by the close-up's camera and in the new drawing
    rng = np.random.default_rng(1)
    U = rng.normal(size=(400, 3))
    P = np.array([4, 380, -40]) + U / np.linalg.norm(U, axis=1, keepdims=True) * 190
    a = project(c, P, dc, yc)
    t = np.radians(turn)
    X = P * .259 + [0, 23.7, -5.4]
    n = np.radians(4.7) * max(np.cos(t), 0)
    y, z = X[:, 1] - 205, X[:, 2] + 26
    X[:, 1], X[:, 2] = 205 + y * np.cos(n) + z * np.sin(n) - 7, -26 - y * np.sin(n) + z * np.cos(n)
    q = np.c_[float(MIDDLE(turn)) + (X[:, 0] * np.cos(t) - X[:, 2] * np.sin(t)) / s, m[1] + (X[:, 1] - 23.7) / s]
    M = np.linalg.lstsq(np.c_[a, np.ones(len(a))], q, rcond=None)[0].T          # close-up pixel to clip pixel
    im = cv2.imread(str(CLIP / f'raw/{g:04d}.png'))[:330]
    al = cv2.imread(str(CLIP / f'fq/{g:04d}.png'), -1)[:330, :, 3]
    k = 4
    M4 = np.vstack([M[:2] * k + [[0, 0, .5 * k - .5]], [0, 0, 1]])
    warp = lambda p: cv2.warpAffine(p, M4[:2], (784, 1168), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    up = warp(crisp(im))
    fq = warp(cv2.resize(al, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC).astype(np.float32))
    fq = np.clip((fq - 60) * 1.6, 0, 255)
    cv2.imwrite(str(FACE / f'up/{f:04d}.png'), up.clip(0, 255).astype(np.uint8))
    cv2.imwrite(str(FACE / f'fq/{f:04d}.png'), np.dstack([up, fq]).clip(0, 255).astype(np.uint8))
    return f, turn, g


if __name__ == '__main__':
    assert depth.THIRD, 'run with LOOK=third'
    for d in ('up', 'fq'):
        (FACE / d).mkdir(parents=True, exist_ok=True)
    for n in ('cameras.npz', 'face.npz', 'marks.npz', 'ties.npz', 'profile.npz', 'bust.npz', 'shirt.npy', 'skin.npz', 'solid.npz', 'rig.npy'):
        shutil.copy(OLD / n, FACE / n)
    cv2.setNumThreads(1)
    with Pool(4) as p:
        r = p.map(one, range(1, 232), chunksize=8)
    print(r[::23])
