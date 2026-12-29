"""form.py: Corra's measurements, read off the drawings, and the plain volumes they give. Units are the close-up clip's pixels: x to the viewer's right, y down, z toward the viewer."""
import sys
from pathlib import Path

import numpy as np

import depth
import shell                                                         # noqa: F401  sets the middle of her head for the borrowed scripts

sys.path.append(str(Path(__file__).resolve().parents[2] / 'smith/head'))
FACE, MID, NA, NE, rays, angles = shell.FACE, shell.MID, shell.NA, shell.NE, shell.rays, shell.angles
CENTER = 3.
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

# her outline in the two side drawings, 85 and 200. Moved into line they agree to about 3; the left one is drawn 12 higher
LEFT = np.array([(187, 215), (177, 240), (170, 265), (164, 290), (160, 315), (160, 330), (163, 348), (166, 362), (166, 375), (160, 392), (148, 408), (135, 425), (122, 440), (117, 453), (118, 463), (126, 473), (138, 479), (146, 482), (152, 490), (152, 502), (146, 510), (145, 518), (152, 526), (163, 531), (155, 538), (154, 547), (158, 557), (168, 567), (172, 576), (169, 588), (167, 600), (169, 612), (178, 624), (190, 631)], float)
RIGHT = np.array([(657, 350), (654, 372), (655, 388), (662, 405), (674, 425), (690, 443), (702, 457), (706, 467), (700, 481), (685, 491), (672, 498), (669, 508), (672, 518), (677, 527), (672, 538), (656, 545), (666, 553), (668, 563), (664, 572), (652, 580), (649, 590), (652, 605), (652, 620), (645, 635), (632, 643)], float)


def cameras():
    """The solved cameras, with the side views moved so that her ear and nose lie equally deep from both sides (they came out 27 apart)."""
    c = np.load(FACE / 'cameras.npz')
    cam = c['cam'].copy()
    f = np.arange(1, len(cam) + 1)
    cam[:, 2] += 13 * np.abs(np.sin(cam[:, 0]))
    cam[:, 3] += np.interp(f, [40, 85, 125], [0, -8, 0])
    cam[:, 1] -= np.radians(2.8) * np.interp(f, [30, 60], [1, 0])          # head on she looks down a little: nose, brow and mouth sit 11 to 18 lower than from the side, her chin does not
    return cam, float(c['dc']), float(c['yc'])


def ridge():
    """Forehead to chin down the middle of her face: height, depth."""
    cam, dc, yc = cameras()
    y = np.arange(215, 641.)
    a, b = cam[84], cam[199]
    zl, yl = (a[2] - LEFT[:, 0]) / a[4], LEFT[:, 1] + np.interp(LEFT[:, 1], [330, 368, 453, 633], [10, 10, 14, 12])
    zr, yr = (RIGHT[:, 0] - b[2]) / b[4], RIGHT[:, 1]
    l, r = np.interp(y, yl, zl), np.interp(y, yr, zr)
    k = step(345, 365, y) * .5
    z = l * (1 - k) + r * k
    z -= 4 * np.exp(-((y - 468) / 16) ** 2)                          # the tip of her nose came out this much longer than either drawing
    seam = np.abs(y - 541) < 15                                      # her lips are shut: the drawn line between them is ink, not a gap
    z = np.where(seam, np.maximum(z, np.interp(y, y[~seam], z[~seam]) - 5), z)
    at = y + np.interp(y, [215, 340, 378, 467, 498, 545, 580, 640], [0, 7, 8, 1, 0, 0, -2, 0])          # what is left of that difference
    return at, z


def table(rows):
    r = np.array(rows, float).T
    return lambda y: [np.interp(y, r[0], q) for q in r[1:]]


# height, half width, back, front of her hair as one mass, without the bun; and of the bare head under it
HAIR = table([(40, 4, -40, 0), (44, 40, -76, 34), (52, 70, -106, 66), (65, 106, -138, 100), (90, 146, -172, 142), (115, 174, -196, 168), (140, 194, -212, 188), (165, 210, -230, 208), (190, 222, -248, 226), (215, 234, -260, 238), (240, 243, -270, 246), (265, 251, -278, 252), (290, 256, -280, 256),
              (315, 259, -278, 258), (340, 257, -270, 256), (365, 251, -258, 250), (400, 238, -240, 240), (450, 214, -212, 220), (500, 186, -188, 200), (540, 160, -170, 180), (575, 136, -156, 160), (620, 120, -146, 140)])
HEAD = table([(66, 4, -36, 4), (72, 50, -84, 44), (84, 82, -114, 82), (100, 112, -142, 112), (140, 150, -180, 150), (180, 178, -212, 190), (220, 194, -232, 214), (260, 202, -244, 226), (300, 203, -246, 230), (340, 196, -238, 230), (380, 184, -222, 225), (430, 173, -198, 215), (480, 164, -172, 205), (530, 148, -150, 190), (570, 126, -140, 186), (600, 114, -136, 204), (622, 106, -134, 208), (632, 103, -134, 196), (641, 101, -134, 104), (656, 100, -136, 82), (700, 103, -146, 56), (760, 116, -160, 34), (800, 130, -172, 22)])
BUN = dict(mid=np.array([0., 448., -243.]), size=np.array([102., 108., 97.]))


NEW = [(28, 4, -30, 0), (34, 38, -56, 30), (42, 62, -80, 56), (52, 80, -98, 88), (65, 104, -116, 118), (90, 138, -134, 154), (115, 160, -160, 188), (140, 177, -184, 212), (165, 191, -203, 230), (190, 203, -214, 242), (215, 211, -229, 250), (240, 219, -245, 256), (265, 225, -253, 259), (290, 231, -254, 260),
       (315, 235, -250, 260), (340, 236, -243, 256), (365, 234, -234, 250), (400, 226, -222, 240), (450, 208, -205, 220), (500, 182, -185, 200), (540, 157, -166, 180), (575, 134, -152, 160), (620, 118, -143, 140)]
if depth.THIRD:                                                      # the second full-body clip: hair drawn back smooth, a fuller bun, low and in the middle
    HAIR = table(NEW)
    BUN = dict(mid=np.array([0., 424., -252.]), size=np.array([124., 118., 98.]))


def fits(P, form, power=2.2, mid=-30.):
    y = P[..., 1]
    w, b, f = form(y)
    z = P[..., 2]
    c = np.minimum(mid, f - 1)
    deep = np.where(z < c, c - b, f - c)
    lo = (28 if depth.THIRD else 40) if form is HAIR else 66
    if form is HEAD:                                                 # her jaw narrows to the chin
        power = power - .6 * step(570, 610, y) * step(652, 640, y)
        if depth.THIRD:                                              # behind her jaw it is her neck already, as narrow as the clip has it from behind
            w = w * (1 - .19 * step(0, -70, z) * step(520, 585, y) * step(705, 650, y))
    return (np.abs((P[..., 0] - 2) / np.maximum(w, 1)) ** power + np.abs((z - c) / np.maximum(deep, 1)) ** power < 1) & (y > lo)


def reach(U, form, power=2.2, far=460):
    """How far out a volume goes in each direction from the middle of her head."""
    q = np.arange(20, far, 2.)
    U = U.reshape(-1, 3)
    out = np.zeros(len(U))
    for i in range(0, len(U), 20000):
        ins = fits(MID + U[i:i + 20000, None] * q[:, None], form, power)
        gone = ~ins
        first = np.where(gone.any(1), gone.argmax(1), len(q) - 1)
        out[i:i + 20000] = q[first]
    if form is HAIR and not depth.THIRD:                                                 # the drawn mass, without the loose hairs over it, lies lower on top than the table read off her outline; not so over her forehead
        a, e = np.abs(np.degrees(np.arctan2(U[:, 0], U[:, 2]))), np.degrees(np.arcsin(np.clip(U[:, 1], -1, 1)))
        brow = step(62, 25, a) * step(-68, -54, e)
        out = out - 20 * step(-8, -36, e) * (1 - .85 * brow)
    return out
