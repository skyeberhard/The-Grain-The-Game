"""body3.py: the new Herrin's outline solid and where his joints sit. Stands in for rig/body3.py, so the rest of rig/ runs on him unchanged.

Units are pixels of the turning clip. y runs down, z runs out of his chest, x to his left."""
import numpy as np
from scipy import ndimage as ndi

WHO, HERE = 'herrin', '/home/user/forge/rig/herrin/'
PPM = 1105 / 1.83                                   # he stands 6 ft, as before
d = np.load(HERE + 'h3.npz')
V, T, A, F, DC, YC = d['V'].astype(np.float32) / len(d['F']), d['T'], d['A'], d['F'], float(d['DC']), float(d['YC'])
S = 3.
X, Y, Z = np.arange(-288, 289, S), np.arange(10, 1150, S), np.arange(-168, 169, S)
yy, zz, xx = np.meshgrid(Y, Z, X, indexing='ij')


def ss(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def I(v, *k):
    return np.interp(v, *np.array(k, float).T)


def solid(level):
    """How far inside the solid each cell is, about -1 to 1. A cell counts when this share of the drawings agree on it."""
    h = V - level
    lab, n = ndi.label(h > 0)
    big = 1 + np.argmax(ndi.sum(h > 0, lab, range(1, n + 1)))
    return np.clip(np.where(lab == big, h, -.1 * (h > 0) + np.minimum(h, 0)), -.12, .12) / .12


H = solid(.875)

# Joints read off the drawings, his left side then his right: he stands with the left foot and left hand a little further forward.
MID = dict(pelvis=(0, 540, -12), waist=(0, 455, -14), chest=(0, 345, -16), neck=(0, 205, -18), head=(0, 168, -8))
LEFT = dict(sh=(116, 246, -50), el=(172, 424, -48), wr=(198, 556, 6), tip=(192, 660, 26),
            hip=(66, 575, -14), knee=(108, 815, -14), ankle=(127, 1052, -36), toe=(150, 1096, 70))
RIGHT = dict(sh=(-116, 246, -56), el=(-172, 424, -64), wr=(-196, 556, -8), tip=(-190, 660, 6),
             hip=(-66, 575, -20), knee=(-108, 815, -32), ankle=(-126, 1052, -62), toe=(-150, 1096, 44))
J = {**LEFT, **MID}


def side(j, s):
    return np.array((LEFT if s > 0 else RIGHT)[j], float)


def along(v, j, d0, d1, w):
    """0 to 1 across the plane at joint j that halves the bend."""
    n = np.array(d0, float) / np.linalg.norm(d0) + np.array(d1, float) / np.linalg.norm(d1)
    n /= np.linalg.norm(n)
    return ss(-w, w, (v - np.array(j)) @ n)


BONES = ['pelvis', 'spine', 'chest', 'neck', 'head'] + [s + b for s in 'LR' for b in ('arm', 'fore', 'hand', 'thigh', 'shin', 'foot')]
