"""cut.py: Corra cut off the plain gray page of her full-body clip and her full-body picture, with Herrin's cutter (source/smith/cut.py)."""
import importlib.util
from multiprocessing import Pool
from pathlib import Path

import cv2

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


if __name__ == '__main__':
    second()
    with Pool(4) as p:
        p.map(one, range(242), chunksize=8)
