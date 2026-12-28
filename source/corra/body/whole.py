"""whole.py OUT.jpg [turns...] [zoom=…] [top=…] [tall=…]: head and body together, seen from any side. No graphics card needed."""
import sys

import numpy as np
import cv2

from see import B                                    # noqa: F401  sets the path
import parts as Q
from body3 import DC, YC, to_head
import look

K = .259
PIVOT, NOD = np.array([0., 700., -80.]), 4.7        # head on she is drawn looking down this much, from the sides level


def nod(V, deg):
    """Her head tipped forward; the throat follows it less and less down to the collar."""
    k = np.radians(deg) * np.interp(V[:, 1], [690, 840], [1, 0])
    y, z = V[:, 1] - PIVOT[1], V[:, 2] - PIVOT[2]
    return np.stack([V[:, 0], PIVOT[1] + y * np.cos(k) + z * np.sin(k), PIVOT[2] - y * np.sin(k) + z * np.cos(k)], 1)


def everything():
    """The sculpted head with its neck and collar, and the painted body moved into the head's units."""
    head = [q for q in look.whole(True) if not (q['name'] == 'shirt' and len(q['F']) > 5000)]
    for q in head:
        if q['name'] == 'throat':                        # down to the chest in front, only to the collar round the sides and back
            c = q['V'][q['F']].mean(1)
            a = np.degrees(np.arctan2(np.abs(c[:, 0]), c[:, 2] + 60))
            q['F'] = q['F'][c[:, 1] < np.interp(a, [0, 25, 50, 90, 125, 180], [800, 790, 765, 712, 690, 690])]
    body = []
    for p in np.load(B + 'painted.npy', allow_pickle=True):
        V = to_head(p['P'].reshape(-1, 3).astype(np.float64))
        body.append(dict(name='body ' + p['name'], V=V, F=Q.tris(p), T=np.c_[p['uv'], np.zeros(len(V))], tex=p['tex'], N=np.zeros_like(V) + [0, 0, 1.]))
    return head + body


def shot(ps, turn, zoom=1., top=0., tall=1168, wide=500, up=2, mid=0.):
    """zoom: picture pixels to a body unit. top: the body height at the picture's upper edge."""
    yc = (YC - 23.7) / K
    cam = np.array([np.radians(turn), 0., wide / 2 - mid * zoom, (YC - top) * zoom - yc, K * zoom])
    d = NOD * max(np.cos(np.radians(turn)), 0)
    if look.LAYERS is None:
        look.LAYERS = list(np.load(look.FACE / 'layers.npy', allow_pickle=True))
    flat = look.LAYERS
    look.LAYERS = [dict(q, V=nod(q['V'], d)) for q in flat]
    ps = [q if q['name'].startswith('body') or q['name'] == 'shirt' else dict(q, V=nod(q['V'], d)) for q in ps]
    out = look.render(ps, cam, DC / K, yc, size=(int(tall), int(wide)), paint=True, up=up)
    look.LAYERS = flat
    return out


if __name__ == '__main__':
    out, *rest = sys.argv[1:]
    opt = dict(a.split('=') for a in rest if '=' in a)
    turns = [float(a) for a in rest if '=' not in a] or [0, 90, 180, 270]
    ps = everything()
    cv2.imwrite(out, np.hstack([shot(ps, t, **{k: float(v) if k in ('zoom', 'top', 'mid') else int(v) for k, v in opt.items()}) for t in turns]))
