"""sculpt_tools.py: the parts of Herrin's sculpt (source/smith/head/sculpt.py) that are the same for anyone, with Corra's ears."""
import importlib.util
from pathlib import Path

import numpy as np

import depth
from form import FACE, HEAD, MID, cameras, fits, step, unit

_s = importlib.util.spec_from_file_location('smith_sculpt', Path(__file__).resolve().parents[2] / 'smith/head/sculpt.py')
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
OVAL, MOUTH, EYES, BROWS = _m.OVAL, _m.MOUTH, _m.EYES, _m.BROWS
loop, normals, outward, average, sphere_points, inside, tuck, ball, join, clump = _m.loop, _m.normals, _m.outward, _m.average, _m.sphere_points, _m.inside, _m.tuck, _m.ball, lambda p: _m.join(p)[:2], _m.clump          # his join now says too where each point takes its paint from

EAR = dict(z=-8, y=425)
# the drawing that sees each ear squarely, and its outline there
EARS = {1: (85, [(398, 470), (404, 476), (412, 478), (422, 475), (434, 468), (447, 459), (459, 447), (469, 433), (477, 417), (481, 400), (481, 384), (477, 370), (469, 358), (456, 349), (442, 346), (430, 350), (420, 360), (413, 374), (408, 392), (402, 412), (398, 432), (397, 452)]),
        -1: (200, [(438, 484), (437, 493), (429, 500), (418, 500), (406, 494), (394, 483), (382, 468), (371, 451), (363, 433), (359, 414), (361, 398), (369, 383), (381, 373), (395, 368), (408, 371), (420, 380), (429, 394), (435, 410), (440, 430), (441, 450), (440, 468)])}


def ear(sx):
    """A bowl with a rolled rim, standing off the head at the back; the lobe hangs. Its outline is the drawn one."""
    A = 40
    ring = [0, .18, .36, .50, .62, .74, .84, .92, 1., 1.03, .95, .76]
    out = np.array([-3.5, -3.2, -1.5, 3.8, 6.6, 4.0, 4.2, 7.6, 7.2, 4.4, 1.0, -6.0]) * 2.2
    th = np.arange(A) * 2 * np.pi / A
    c, s = np.cos(th), np.sin(th)
    frame, line = EARS[sx]
    cam, dc, yc = cameras()
    look = lambda p: depth.project(cam[frame - 1], p, dc, yc)
    q = np.array(line, float)
    o = np.array([sx * 185., EAR['y'], EAR['z']])
    at = look(np.array([o, o + [0, 0, 10], o + [0, 10, 0]]))
    q = (q - at[0]) @ np.linalg.inv((at[1:] - at[0]) / 10)
    mid = (q.min(0) + q.max(0)) / 2
    q -= mid
    cz, cy = EAR['z'] + mid[0], EAR['y'] + mid[1]
    turn = np.arctan2(q[:, 1], q[:, 0])
    k = np.argsort(turn)
    far = np.interp(np.where(th > np.pi, th - 2 * np.pi, th), turn[k], np.hypot(*q.T)[k], period=2 * np.pi)
    V = []
    for k, r in enumerate(ring):
        z, y = r * far * c, r * far * s
        front = step(-.1, .9, c)
        d = out[k] * (1 - .8 * front) + (r * 34 * np.clip(-c, 0, 1) ** .8 if k < 10 else 0) + 2
        V.append(np.stack([d, cy + y, cz + z], 1))
    V = np.concatenate(V)
    # it stands on the flat that best fits the side of her head there
    yy, zz = np.mgrid[cy - 50:cy + 51:10, cz - 35:cz + 36:10]
    x = np.arange(80, 230.)
    P = np.stack(np.broadcast_arrays(x[None, None] * sx, yy[..., None], zz[..., None]), -1)
    w = np.where(fits(P, HEAD, 2.1), x, 0).max(-1)
    fit = np.linalg.lstsq(np.c_[np.ones(yy.size), yy.ravel(), zz.ravel()], w.ravel(), rcond=None)[0]
    V[:, 0] = sx * (np.c_[np.ones(len(V)), V[:, 1:]] @ fit - 4 + V[:, 0] * .5)
    F = np.array([t for k in range(len(ring) - 1) for i in range(A) for t in ((k * A + i, k * A + (i + 1) % A, k * A + A + i), (k * A + (i + 1) % A, k * A + A + (i + 1) % A, k * A + A + i))])
    return V, F if sx > 0 else F[:, ::-1]


def sink(V, ears):
    """Press the side of her head in behind each ear, so that it can't come through the bowl."""
    V = V.copy()
    for sx, E in zip((-1, 1), ears):
        c = E[:, 1:].min(0) / 2 + E[:, 1:].max(0) / 2
        o = E[8 * 40:9 * 40, 1:] - c
        th, k = np.arctan2(o[:, 0], o[:, 1]), np.hypot(*o.T)
        i = np.argsort(th)
        q = V[:, 1:] - c
        far = np.interp(np.arctan2(q[:, 0], q[:, 1]), th[i], k[i], period=2 * np.pi)
        t = step(.98, .8, np.hypot(*q.T) / far) * (V[:, 0] * sx > 90)
        V[:, 0] -= sx * 30 * t
    return V
