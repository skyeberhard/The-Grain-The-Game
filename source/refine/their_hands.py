"""Thomas's and Corra's own hands. The peeled bodies all shared Herrin's: Corra had an old smith's hairy knuckles.
Thomas: "wide as a shovel blade, with the nails rimmed black" [ch01]; the short little finger is cut in thomas.py.
Corra: small and clean, short nails, and the burn she keeps getting off the stove latch [ch04]. Which finger is a guess.

Same chart as herrin_hands.py. Each right hand gets its own copy of the skin in an empty part of the sheet."""
import numpy as np

from herrin_hands import BACK, FINGERS, PALM, finger_backs, grime, on, palm_side, scars, thicken, thumb_back
from ink import INK, lay, line, shape

TILE = dict(thomas=(1105, 1506, 640, 440), corra=(1258, 732, 640, 440))
OWN = dict(thomas=(1180, 2115), corra=(40, 2100))                    # where the right hand's copy goes
EARTH = np.float32([44, 34, 26])


def move(body, skin, who, right):
    x, y, w, h = TILE[who]
    ox, oy = OWN[who]
    h = min(h, skin.shape[0] - oy)
    skin[oy:oy + h, ox:ox + w] = right[:h]
    body.uv[body.verts('R hand')] += [ox - x, oy - y]


def thomas(body, skin):
    x, y, w, h = TILE['thomas']
    left = skin[y:y + h, x:x + w].copy()
    tone = np.float32([150, 116, 98]), np.float32([106, 82, 70])
    dirty = dict(base=(138, 116, 98), light=(160, 138, 118), edge=1.)
    lay(left, np.ones(left.shape[:2], np.float32) * (np.arange(w) < PALM[0] - 6), tone[0], .35)
    finger_backs(left, tone, 1., dirty)
    right = left.copy()
    for img, seed, much in ((left, 31, .30), (right, 41, .40)):
        thumb_back(img, False, tone, 1., dirty)
        for fx, fy, r in FINGERS:                                      # grave dirt packed under the free edge
            lay(img, line(img.shape[:2], on(BACK, [(fx[3] - r[3] * .8, fy[3] - 1.4), (fx[3], fy[3] + .4), (fx[3] + r[3] * .8, fy[3] - 1.4)]), 5.5), [16, 13, 12], .95)
        palm_side(img, .75)
        grime(img, BACK, seed, much, EARTH)
        grime(img, PALM, seed + 5, much + .08, EARTH)
        scars(img, seed + 9, 5, ((16, 68), (8, 58)), BACK)
    skin[y:y + h, x:x + w] = left
    thicken(body, 'L', .20, .08, TILE['thomas'])
    thicken(body, 'R', .20, .08, TILE['thomas'])
    return right


def corra(body, skin):
    x, y, w, h = TILE['corra']
    left = skin[y:y + h, x:x + w].copy()
    size = left.shape[:2]
    flesh, shade = np.float32([178, 136, 111]), np.float32([146, 108, 88])
    back = (np.arange(w)[None] < PALM[0] - 6) * np.ones(size, np.float32)
    lay(left, back, flesh)                                              # his hair, veins and stepped shadows go
    lay(left, 1 - back, [160, 118, 96], .55)
    at = lambda pts: on(BACK, pts)
    lay(left, shape(size, at([(-2, -12), (10, -12), (13, 10), (11, 34), (13, 58), (-2, 62)])), shade)
    finger_backs(left, (flesh, shade), .38, dict(base=(204, 160, 142), light=(224, 188, 170), edge=.55))
    thumb_back(left, False, (flesh, shade), .38, dict(base=(204, 160, 142), light=(224, 188, 170), edge=.55))
    for fx in (28, 40, 52):                                             # tendons, barely there
        lay(left, line(size, at([(fx, 50), ((fx - 42) * .8 + 42, 34), ((fx - 42) * .62 + 42, 20)]), 1.8), shade, .75)
    for fx, fy, r in FINGERS:
        lay(left, line(size, at([(fx[0] - r[0] * .5, 58), (fx[0], 60), (fx[0] + r[0] * .5, 58)]), 1.8), INK, .35)
    right = left.copy()
    fx, fy, r = FINGERS[0]
    t = np.linspace(0, 2 * np.pi, 24)
    spot = lambda a, b: on(BACK, np.array([fx[2] + .6, fy[2] - 7.5]) + np.stack([np.cos(t) * a + .5 * np.sin(2 * t), np.sin(t) * b], 1))
    lay(right, shape(size, spot(4.9, 5.6)), [186, 96, 78], .9)
    lay(right, shape(size, spot(3.3, 3.9)), [222, 150, 128])
    lay(right, shape(size, spot(1.5, 2.0) - [2, 2]), [240, 196, 176])
    skin[y:y + h, x:x + w] = left
    thicken(body, 'L', -.17, -.05, TILE['corra'])
    thicken(body, 'R', -.17, -.05, TILE['corra'])
    return right
