"""over.py OUT.jpg: her outline from the side, the sculpt's (red) on both side drawings, close up."""
import sys

import cv2
import numpy as np

from form import FACE, cameras
from look import render

cam, dc, yc = cameras()
parts = [q for q in np.load(FACE / 'parts.npy', allow_pickle=True) if q['name'] in ('skin', 'eye', 'lid')]
out = []
for f, x0 in ((85, 90), (200, 470)):
    im = cv2.imread(str(FACE / f'up/{f:04d}.png'))[180:680, x0:x0 + 260]
    im = cv2.resize(np.clip(im * 1.5, 0, 255).astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    r = render(parts, cam[f - 1], dc, yc)[180:680, x0:x0 + 260]
    r = cv2.resize(r, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    m = (np.abs(r.astype(int) - 205).max(2) > 3).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, c, -1, (0, 0, 255), 2)
    out += [im, r]
cv2.imwrite(sys.argv[1], cv2.resize(np.hstack(out), None, fx=.66, fy=.66, interpolation=cv2.INTER_AREA))
