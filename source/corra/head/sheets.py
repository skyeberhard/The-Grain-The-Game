"""sheets.py FOLDER: the pictures shown to Skylar. Top row drawn, bottom row built."""
import sys

import cv2
import numpy as np

from look import sheet, whole

for name, paint in (('bare-head', False), ('painted-head', True)):
    s = sheet(whole(paint), [1, 49, 85, 150, 200], paint, 1040)
    cv2.imwrite(f'{sys.argv[1]}/{name}.jpg', cv2.resize(s, None, fx=.72, fy=.72, interpolation=cv2.INTER_AREA), [1, 90])
