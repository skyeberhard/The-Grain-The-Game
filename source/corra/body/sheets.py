"""sheets.py FOLDER: the pictures and clips for showing. body.jpg (drawn over built, four sides), corners.jpg, close.jpg, turning.mp4."""
import os
import subprocess
import sys
from multiprocessing import Pool

import cv2
import numpy as np

from whole import B, everything, shot
from body3 import KEYS

PS = None


def one(job):
    global PS
    cv2.setNumThreads(1)
    if PS is None:
        PS = everything()
    turn, opt = job
    return shot(PS, turn, **opt)


def drawn(t):
    f, ax = KEYS[t]
    q = cv2.imread(f'{B}fq/{f:04d}.png', -1).astype(np.float32)
    a = q[..., 3:] / 255
    im = q[..., :3] * a + 205 * (1 - a)
    x = int(round(ax)) - 230
    return im[:, x:x + 460]


if __name__ == '__main__':
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    whole = dict(wide=460, tall=1168)
    near = dict(zoom=3, top=20, tall=960, wide=760)
    turn = dict(zoom=.92, top=10, tall=1040, wide=560, up=1)
    N = 90
    jobs = [(t, whole) for t in (0, 90, 180, 270, 38, 128, 228, 304)] + [(t, near) for t in (0, 34, 86, 180, 270, 304)] + [(360 * i / N, turn) for i in range(N)]
    with Pool(4) as p:
        got = p.map(one, jobs, chunksize=2)
    save = lambda n, im: cv2.imwrite(f'{out}/{n}', im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    save('body.jpg', np.vstack([np.hstack([drawn(t) for t in (0, 90, 180, 270)]), np.hstack(got[:4])]))
    save('corners.jpg', np.hstack(got[4:8]))
    save('close.jpg', np.vstack([np.hstack(got[8:11]), np.hstack(got[11:14])]))
    f = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '560x1040', '-r', '18', '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '17', f'{out}/turning.mp4'], stdin=subprocess.PIPE)
    for im in got[14:]:
        f.stdin.write(im.astype(np.uint8).tobytes())
    f.stdin.close()
    f.wait()
