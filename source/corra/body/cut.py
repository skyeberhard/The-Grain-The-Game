"""cut.py: Corra cut off the plain gray page of her full-body clip and her full-body picture, with Herrin's cutter (source/smith/cut.py)."""
import importlib.util
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

_s = importlib.util.spec_from_file_location('smith_cut', Path(__file__).resolve().parents[2] / 'smith/cut.py')
smith = importlib.util.module_from_spec(_s)
_s.loader.exec_module(smith)
B = '/home/user/forge/corra/body/'


def one(f):
    cv2.setNumThreads(1)
    if f == 0:
        cv2.imwrite(B + 'front.png', smith.cut(cv2.imread(B + 'front.jpg'), 1728))
    else:
        cv2.imwrite(f'{B}fq/{f:04d}.png', smith.cut(cv2.imread(f'{B}up/{f:04d}.png'), 1168))


def second():
    """Skylar's two drawings of 29 December."""
    for name, to in (('Corra second style full body', 'new-front'), ('Corra second style side', 'new-side')):
        cv2.imwrite(f'{B}{to}.png', smith.cut(cv2.imread(str(Path(__file__).resolve().parents[3] / f'reference/{name}.jpg')), 1728))


D = B + '../turn2/'


def clip(i):
    """A drawing of the second full-body clip cut out, and where in it are her top, bottom, head, skirt and feet."""
    cv2.setNumThreads(1)
    q = smith.cut(cv2.imread(f'{D}raw/{i:04d}.png'), 1168)
    cv2.imwrite(f'{D}fq/{i:04d}.png', q)
    a = q[..., 3] > 128
    y = np.where(a.any(1))[0]
    h = y[-1] - y[0]
    wide = lambda u, v: (lambda s: (s.min(), s.max()))(np.where(a[int(y[0] + u * h):int(y[0] + v * h)].any(0))[0])
    return i, y[0], y[-1], *wide(0, .07), *wide(.7, .74), *wide(.9, 1)


def third():
    cv2.imwrite(D + 'front.png', smith.cut(cv2.imread(D + 'front.jpg'), 1728))
    with Pool(4) as p:
        np.save(D + 'm.npy', np.array(p.map(clip, range(1, 242))))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    third()
    second()
    with Pool(4) as p:
        p.map(one, range(242), chunksize=8)
