"""body3.py: Corra's measurements and where her joints sit. Stands in for rig/body3.py, so the scripts in rig/ can run on her.

Units are pixels of the full-body turn. y runs down, z out of her chest, x to her left. Everything was read off four drawings of that
clip: 1 (front), 64 (her left side), 118 (back) and 169 (her right side). Where two of them show the same thing they agree within 5."""
import os

import numpy as np

# Round 10's three tries. Leave one or more out with WITHOUT=shift,shape,stance in front of the commands that build her
TRY = {k: k not in os.environ.get('WITHOUT', '').split(',') for k in ('shift', 'shape', 'stance')}
# LOOK=second builds her from Skylar's two drawings of 29 December (front and left side) instead. Everything is still measured on the first set's
# heights; `drop` then moves each height to where the second set has it: collar and belt a little higher, shorter boots
# LOOK=third is the same, with her back, her right side, hair and bun from the turning clip that came with them (head/third.py)
THIRD = os.environ.get('LOOK') == 'third'
SECOND = os.environ.get('LOOK') == 'second' or THIRD
LIFT = 7. if THIRD else 0.                           # how much longer her neck is
PAINTED, CLEAN = ('third-painted.npy', 'third-front.npy') if THIRD else ('second-painted.npy', 'second-front.npy') if SECOND else ('painted.npy', 'front_clean.npy')
DROP = [(170, 170), (205, 202), (240, 231), (252, 242), (313, 311), (425, 411), (450, 434), (520, 508), (860, 856), (1002, 984), (1060, 1053), (1124, 1124)]
DROP_ARM = [(170, 170), (240, 231), (270, 262), (420, 412), (480, 474), (574, 558), (668, 659), (700, 690)]


def drop(y, arm=False):
    return np.interp(y, *np.array(DROP_ARM if arm else DROP, float).T) if SECOND else y


WHO, HERE = 'corra', '/home/user/forge/rig/corra/'
TALL = 1100.                                        # crown to sole
PPM = TALL / 1.68                                   # guessed: 5 ft 6, as the first Corra
DC, YC = 2700., 560.                                # the camera of the clip
KEYS = {0: (1, 391.), 90: (64, 392.), 180: (118, 391.5), 270: (169, 400.)}         # turn: drawing, and where her middle falls in it
# front.jpg to clip pixels, from 376 matching points
FRONT = np.array([[.68021, 0, .130], [0, .68049, -4.081]])
if SECOND:                                           # the new front; the new side and, turned over, the same for her right
    FRONT = np.array([[.6975, 0, 391 - 577 * .6975], [0, .6975, 23.7 - 95 * .6975]])
SIDE2 = {90: np.array([[1 / .6757, 0, 585 - 392 / .6757], [0, 1 / .6757, 62 - 23.7 / .6757]]), 270: np.array([[-1 / .6757, 0, 585 + 400 / .6757], [0, 1 / .6757, 62 - 23.7 / .6757]])}
CLIP = {180: (121, 65, 1137, 391.), 270: (172, 65, 1131, 388.)}          # the clip's drawing of a side, her crown and soles in it, and where her middle falls
if THIRD:
    for t_, (f_, top_, low_, mid_) in CLIP.items():
        k_ = (low_ - top_) / 1100
        SIDE2[t_] = np.array([[k_, 0, mid_ - KEYS[t_][1] * k_], [0, k_, top_ - 23.7 * k_]])


def ss(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def I(v, *k):
    return np.interp(v, *np.array(k, float).T)


MID = dict(pelvis=(0, 500, -4), waist=(0, 440, 2), chest=(0, 345, -8), neck=(0, 226, -26), head=(0, 188, -14))
LEFT = dict(sh=(97, 262, -24), el=(119, 424, -20), wr=(150, 574, 36), tip=(166, 668, 62), hip=(52, 520, -10), knee=(64, 800, -14), ankle=(65, 1040, -30), toe=(88, 1108, 72))
RIGHT = dict(sh=(-94, 262, -22), el=(-114, 424, -16), wr=(-150, 578, 28), tip=(-166, 676, 50), hip=(-52, 520, -10), knee=(-62, 800, -14), ankle=(-59, 1040, -30), toe=(-82, 1108, 72))
J = {**LEFT, **MID}


def side(j, s):
    return np.array((LEFT if s > 0 else RIGHT)[j], float)


def along(v, j, d0, d1, w):
    """0 to 1 across the plane at joint j that halves the bend."""
    n = np.array(d0, float) / np.linalg.norm(d0) + np.array(d1, float) / np.linalg.norm(d1)
    n /= np.linalg.norm(n)
    return ss(-w, w, (v - np.array(j)) @ n)


BONES = ['pelvis', 'spine', 'chest', 'neck', 'head'] + [s + b for s in 'LR' for b in ('arm', 'fore', 'hand', 'thigh', 'shin', 'foot')]


def to_head(X):
    """Body units to the close-up's, from 62 points of her face matched between the two pictures and the depth of her nose."""
    return (X - [0, 23.7, -5.4]) / .259
