"""sheets.py FOLDER: the pictures shown to Skylar. Top row drawn, bottom row built."""
import sys

import cv2
import numpy as np

from form import FACE
from look import sheet

for name, src, paint in (('bare-head', 'parts.npy', False), ('painted-head', 'painted.npy', True)):
    s = sheet(np.load(FACE / src, allow_pickle=True), [1, 49, 85, 150, 200], paint, 760)
    cv2.imwrite(f'{sys.argv[1]}/{name}.jpg', cv2.resize(s, None, fx=.72, fy=.72, interpolation=cv2.INTER_AREA), [1, 90])
