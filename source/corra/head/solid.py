"""solid.py: which way each drawing of Corra's close-up clip faces, and a rough solid of her head. Writes corra/solid.npz.

The carving is Herrin's (source/smith/face_solid.py). Only drawings 1 to 231 are used: after that Grok shuts her eyes, tips her head and jumps to the crown."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'smith'))
import face_solid as fs                                             # noqa: E402

ROOT = '/home/user/forge/corra/'
LAST = 231
FRAMES = np.arange(1, LAST + 1, 3)
# The turn, by eye: head on at 1, left profile at 84, square from behind at 150 (as much ear on each side), right profile at 200
GUESS = [(1, 0), (13, 2), (22, 4), (28, 6), (34, 10), (37, 14), (40, 18), (43, 22), (46, 27), (49, 32), (52, 38), (55, 44), (58, 49), (62, 56), (66, 63), (70, 69), (75, 77),
         (80, 84), (85, 90), (90, 97), (95, 106), (100, 116), (105, 127), (110, 137), (115, 146), (120, 154), (125, 161), (130, 167), (138, 173), (150, 180), (160, 187), (165, 194),
         (170, 204), (175, 216), (180, 229), (185, 241), (190, 252), (195, 262), (200, 269), (205, 275), (210, 281), (216, 290), (222, 301), (226, 309), (231, 322)]

if __name__ == '__main__':
    M = np.stack([cv2.imread(f'{ROOT}fq/{f:04d}.png', -1)[..., 3] > 127 for f in FRAMES])
    M = cv2.morphologyEx(M.astype(np.uint8).transpose(1, 2, 0), cv2.MORPH_OPEN, np.ones((13, 13), np.uint8)).transpose(2, 0, 1) > 0        # her loose curls are not solid
    n, g0, best = len(FRAMES), np.array(GUESS, float), None
    dt, da, g = np.array([-3., -1.5, 0, 1.5, 3]), np.array([-24., -12, -5, 0, 5, 12, 24]), fs.grid(9.)
    for DC in (1500., 2300., 3600.):
        guess = np.interp(FRAMES, g0[:, 0], g0[:, 1])
        T, A = guess.copy(), np.full(n, 392.)
        for it in range(8):
            H = fs.vote(M, T, A, DC, *g) > .88 * n
            R = fs.fit(H, M, T, A, DC, *g, 8, dt, da)
            j = R.reshape(n, -1).argmax(1)
            T = guess + np.clip(fs.smooth(T + dt[j // len(da)], 7) - guess, -5, 5)
            A = fs.smooth(A + da[j % len(da)], 5)
        print(DC, R[:, 2, 3].mean().round(4), T[::6].round(), A[::6].round(), flush=True)
        if best is None or R[:, 2, 3].mean() > best[0]:
            best = (R[:, 2, 3].mean(), DC, T, A)
    _, DC, T, A = best
    T = T - T[0]
    np.savez(ROOT + 'solid.npz', V=fs.vote(M, T, A, DC, *fs.grid(4.)), T=T, A=A, F=FRAMES, DC=DC, YC=fs.YC)
