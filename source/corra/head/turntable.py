"""turntable.py OUT.mp4: the bare sculpt and the painted one, turning side by side."""
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from form import FACE, cameras
from look import render

N, TMP = 96, Path('/tmp/corra-turn')


def one(k):
    cv2.setNumThreads(1)
    cam, dc, yc = cameras()
    c = np.array([2 * np.pi * k / N, .02, 392., 10., .98])
    bare, done = (np.load(FACE / n, allow_pickle=True) for n in ('parts.npy', 'painted.npy'))
    a, b = render(bare, c, dc, yc, (800, 784)), render(done, c, dc, yc, (800, 784), True)
    cv2.imwrite(str(TMP / f'{k:03d}.png'), np.hstack([a, b]))


if __name__ == '__main__':
    TMP.mkdir(exist_ok=True)
    one(0)
    with Pool(4) as p:
        p.map(one, range(1, N), chunksize=6)
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-stream_loop', '1', '-framerate', '16', '-i', str(TMP / '%03d.png'), '-c:v', 'libx264', '-crf', '27', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', sys.argv[1]], check=True)
