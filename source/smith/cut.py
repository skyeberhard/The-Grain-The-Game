"""cut.py KIND: cut Herrin off the plain gray page of his turning clips. KIND is body or face.

Reads /home/user/forge/up8 or face/up, writes walk/fq/8_NNNN.png or face/fq/NNNN.png with a soft edge."""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('/home/user/forge')
GRAY = np.float32([.11, .59, .30])


def cut(a, low):
    """a: the frame. low: rows below this touch the frame's sides, so they say nothing about the page."""
    a = a.astype(np.float32)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    edge = np.zeros((h, w), bool)
    edge[:10] = edge[:low, :36] = edge[:low, -36:] = True
    terms = lambda m: np.stack([np.ones(m.sum()), xx[m] / w, yy[m] / h, (xx[m] / w) ** 2, (yy[m] / h) ** 2], 1)
    page = np.stack([(terms(np.ones((h, w), bool)) @ np.linalg.lstsq(terms(edge), a[..., i][edge], rcond=None)[0]).reshape(h, w) for i in range(3)], 2).astype(np.float32)
    away = np.abs(cv2.GaussianBlur(a, (0, 0), .7) - page).max(2)
    n, lab, st, _ = cv2.connectedComponentsWithStats((away < 11).astype(np.uint8), connectivity=4)
    touch = (st[:, 0] == 0) | (st[:, 1] == 0) | (st[:, 0] + st[:, 2] == w)
    mean = np.bincount(lab.ravel(), away.ravel(), n) / np.maximum(st[:, 4], 1)
    ok = (touch & (st[:, 4] > 60)) | ((st[:, 4] > 22) & (mean < 6.5))               # the page, and loops of it between strands
    ok[0] = False
    page_ = ok[lab]
    near = cv2.dilate(page_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    dark = page @ GRAY - a @ GRAY
    al = np.where(page_, 0, 1.).astype(np.float32)
    rim = near & ~page_
    al[rim] = np.clip((dark[rim] - 5) / 95, 0, 1)
    rgb = np.clip((a - page * (1 - al[..., None])) / np.maximum(al, .05)[..., None], 0, 255)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((al > .3).astype(np.uint8), np.ones((3, 3), np.uint8)))
    al *= lab == 1 + int(np.argmax(st[1:, 4]))
    return np.dstack([rgb, al * 255]).round().astype(np.uint8)


def one(job):
    src, dst, low = job
    cv2.imwrite(str(dst), cut(cv2.imread(str(src)), low))


if __name__ == '__main__':
    face = sys.argv[1] == 'face'
    src = sorted((ROOT / ('face/up' if face else 'up8')).glob('*.png'))
    dst = [ROOT / 'face/fq' / p.name if face else ROOT / 'walk/fq' / f'8_{p.name}' for p in src]
    dst[0].parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with Pool(4) as pool:
        pool.map(one, [(a, b, 480 if face else 1152) for a, b in zip(src, dst)], chunksize=8)
