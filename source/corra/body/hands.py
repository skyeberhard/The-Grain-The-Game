"""hands.py: the skin of her hands, bent from the drawn ones onto the chart of rig/hand.py. Palm: her right hand in the full-body picture.
Back: her left hand in drawing 64. The burn on the tip of her right forefinger, which "she'd burned again" on the stove latch [ch04], is painted on.

The points were read off by eye: both edges of every finger at the web, the two joints, and the tip."""
import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

import hand as HM

B = '/home/user/forge/corra/body/'
UP = 4                                               # chart pixels to a unit
SIZE = (150, 112)
# the same order on the drawings as on the chart: forefinger, middle, ring, little; edge nearer the thumb first
PALM = dict(web=[((143, 335), (183, 345)), ((187, 347), (235, 350)), ((240, 350), (285, 345)), ((292, 335), (333, 315))],
            one=[((122, 400), (167, 412)), ((178, 428), (222, 428)), ((244, 415), (288, 415)), ((304, 376), (344, 362))],
            two=[((103, 460), (148, 472)), ((175, 493), (214, 493)), ((250, 472), (287, 472)), ((318, 415), (353, 405))],
            tip=[(112, 530), (193, 568), (267, 541), (346, 468)],
            thumb=[((108, 165), (143, 228)), ((74, 235), (106, 262)), ((45, 285), (82, 300))], end=(40, 318), wrist=((190, 82), (336, 96)), arm=((203, 20), (350, 20)), edge=(341, 200))
BACK = dict(web=[((560, 262), (612, 290)), ((618, 290), (662, 292)), ((668, 290), (712, 292)), ((720, 290), (755, 285))],
            one=[((545, 370), (592, 378)), ((598, 400), (640, 405)), ((655, 380), (697, 388)), ((712, 350), (748, 352))],
            two=[((532, 440), (570, 446)), ((588, 455), (622, 462)), ((640, 440), (675, 446)), ((703, 398), (730, 405))],
            tip=[(543, 480), (596, 515), (645, 495), (709, 435)],
            thumb=[((560, 165), (572, 228)), ((524, 224), (562, 250)), ((500, 272), (536, 290))], end=(489, 320), wrist=((637, 60), (784, 60)), arm=((660, 10), (800, 10)), edge=(774, 200))


def pairs(k):
    """Chart points and drawn points."""
    a, b = [], []
    for i, f in enumerate(HM.FG):
        x, y, r = f['x'], f['y'], f['r']
        for name, xx, yy, rr in (('web', x[0], y[0] + 13, r[0] + .4), ('one', x[1], y[1], r[1]), ('two', x[2], y[2], r[2])):
            a += [(xx + rr, yy), (xx - rr, yy)]
            b += list(k[name][i])
        c, d = np.array((x[3], y[3]), float), np.array(k['tip'][i], float)
        a.append(c)
        b.append(d)
        up_ = np.mean(k['two'][i], 0) - d
        w = (np.array(k['two'][i][0], float) - k['two'][i][1]) / 2
        a += [c + (r[3] * .8, -6), c + (-r[3] * .8, -6)]
        b += [d + up_ * .3 + w * .85, d + up_ * .3 - w * .85]
    x, y, r = HM.TH['x'], HM.TH['y'], HM.TH['r']
    for j, (p, q) in enumerate(k['thumb']):
        t = np.array([x[min(j + 1, 3)] - x[j], y[min(j + 1, 3)] - y[j]], float)
        t /= np.linalg.norm(t)
        n = np.array([t[1], -t[0]]) * r[j]
        c = np.array([x[j], y[j]]) + (t * 6 if j == 0 else 0)
        a += [c + n, c - n]
        b += [p, q]
    a.append((x[3], y[3]))
    b.append(k['end'])
    a += [(52, 6), (22, 6), (52, -10), (22, -10), (10, 40)]
    b += [*k['wrist'], *k['arm'], k['edge']]
    a, b = np.array(a, float), np.array(b, float)
    n = len(a)
    thumb = np.r_[36:43, n - 5:n]                    # on the chart thumb and forefinger nearly touch, on the drawing they don't: each bends by itself
    return a, b, np.r_[0:38, n - 5:n], thumb


def bend(img, k, zoom, x0):
    """The drawn hand on the chart. zoom and x0 undo the enlargement the points were read from."""
    a, b, most, thumb = pairs(k)
    b = (b - [x0, 0]) / zoom
    v, u = np.mgrid[:SIZE[0] * UP, :SIZE[1] * UP]
    p = np.stack([u.ravel() / UP, v.ravel() / UP - 10], 1)
    q = RBFInterpolator(a[most], b[most], kernel='thin_plate_spline', smoothing=.5)(p)
    far = lambda f: np.min([np.linalg.norm(p - (np.array([f['x'][j], f['y'][j]]) * (1 - t) + np.array([f['x'][j + 1], f['y'][j + 1]]) * t), axis=1) for j in range(3) for t in np.linspace(0, 1, 12)], 0)
    own = (far(HM.TH) < far(HM.FG[0])) & (p[:, 1] > 26) & (p[:, 0] > 50)
    q[own] = RBFInterpolator(a[thumb], b[thumb], kernel='thin_plate_spline', smoothing=.5)(p[own])
    q = q.astype(np.float32).reshape(*u.shape, 2)
    # colors from inside the hand only, so no ink outline and no dress
    c = img.astype(np.float32)
    s = c[..., 2] - c[..., 0]
    skin = ((s > 17) & (c[..., 2] > (66 if zoom < 4 else 78))).astype(np.uint8)
    if zoom < 4:
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    big = cv2.resize(skin * 255, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    skin = cv2.resize(cv2.erode((big > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) * 255, skin.shape[::-1], interpolation=cv2.INTER_AREA) / 255
    out = cv2.remap(c, q[..., 0], q[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    ok = cv2.remap(skin.astype(np.float32), q[..., 0], q[..., 1], cv2.INTER_LINEAR) > .6
    ok = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    from scipy import ndimage as ndi
    at = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    plain = np.median(out[ok & (out[..., 2] > 90)], 0)
    fill = cv2.GaussianBlur(out[at[0], at[1]], (0, 0), 6) * .25 + plain * .75
    soft = cv2.GaussianBlur(cv2.erode(ok.astype(np.float32), np.ones((5, 5))), (0, 0), 2)[..., None]
    return (out * soft + fill * (1 - soft)).clip(0, 255)


def skins(arm=None):
    """One picture for each hand: back on the left, palm on the right."""
    front = cv2.imread(B + 'front.jpg')[820:1010, 270:400]
    side = cv2.imread(B + 'up/0064.png')[560:690, 290:380]
    palm = bend(front, PALM, 600 / 190, 0)
    back = bend(side, BACK, 600 / 130, 410)
    back *= np.median(palm.reshape(-1, 3), 0) / np.median(back.reshape(-1, 3), 0)
    if arm is not None:                              # the same skin as the forearm it hangs from
        palm, back = palm * arm / np.median(palm.reshape(-1, 3), 0), back * arm / np.median(back.reshape(-1, 3), 0)
    left = np.hstack([back, palm]).clip(0, 255)
    right = left.copy()
    f = HM.FG[0]
    c = np.array([f['x'][3], f['y'][3] - 9]) + [0, 10]
    v, u = np.mgrid[:right.shape[0], :right.shape[1]] / UP
    for k in (0, 1):                                 # it shows on the pad and wraps a little round the side
        d = np.hypot((u - k * SIZE[1] - c[0] - (0 if k else 4.5)) / 3.2, (v - c[1]) / 4.2)
        right[d < 1] = (62, 70, 118)
        right[d < .72] = (80, 92, 146)
        right[np.hypot((u - k * SIZE[1] - c[0] + 1.2 - (0 if k else 4.5)) / 1.1, (v - c[1] + 1.2) / 1.5) < 1] = (98, 114, 160)
    return left.astype(np.uint8), right.astype(np.uint8)


def wear(p, tex):
    """Triangles facing out of the back of her hand take the back, the rest the palm. Points on the border are doubled."""
    P, F = p['P'][:, 0], p['F']
    h = __import__('parts').HAND[p['name'][0]]
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n *= np.sign((n * (P[F].mean(1) - P.mean(0))).sum())
    n = n @ h['U'] / (np.linalg.norm(n, axis=1) + 1e-9)
    away = n < -.05
    uv = HM.uv(MESH_V) / HM.UPS * UP
    key = np.stack([F.ravel(), np.repeat(away, 3)], 1)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    p['P'], p['W'], p['dg'] = p['P'][u[:, 0]], p['W'][u[:, 0]], p['dg'][u[:, 0]]
    p['uv'] = uv[u[:, 0]] + np.stack([u[:, 1] * SIZE[1] * UP, 0 * u[:, 1]], 1)
    p['F'] = inv.reshape(-1, 3).astype(np.int32)
    p['tex'] = tex


MESH_V = __import__('parts').MESH[0]

if __name__ == '__main__':
    cv2.imwrite('/tmp/c/h3.jpg', np.vstack(skins()))
