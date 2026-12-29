"""cut.py: Corra cut off the plain gray page of her close-up clip, with Herrin's cutter (source/smith/cut.py)."""
import importlib.util
from multiprocessing import Pool
from pathlib import Path

import cv2

_s = importlib.util.spec_from_file_location('smith_cut', Path(__file__).resolve().parents[2] / 'smith/cut.py')
smith = importlib.util.module_from_spec(_s)
_s.loader.exec_module(smith)
R = '/home/user/forge/corra/'


def one(f):
    cv2.setNumThreads(1)
    cv2.imwrite(f'{R}fq/{f:04d}.png', smith.cut(cv2.imread(f'{R}up/{f:04d}.png'), 700))


if __name__ == '__main__':
    with Pool(4) as p:
        p.map(one, range(1, 232), chunksize=8)
