"""hands.py: her hands, taken straight from the drawings. Shape and palm: her right hand in the full-body picture, outline for outline.
Back: the same hand from behind, drawing 118 of the clip. The left is its mirror.

The drawn outline is blown up round: as thick as a finger is wide, and flat across the palm. Hand space: x toward the thumb, y toward the
fingertips, z out of the back of the hand, in body units. The points were read off by eye. The burn on the tip of her right forefinger,
which "she'd burned again" on the stove latch [ch04], is painted on."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator
from skimage import measure

B = '/home/user/forge/corra/body/'
CROP, BACK = np.s_[840:1010, 275:390], np.s_[565:690, 190:262]
UNIT = .62                                           # units to a pixel of the crop: 96 from wrist to fingertip, as in drawings 64 and 118
WRIST, DOWN = np.array([79.5, 6.]), np.array([55., 161.]) - [79.5, 6.]
DOWN /= np.linalg.norm(DOWN)
ACROSS = np.array([-DOWN[1], DOWN[0]])               # to the thumb
# knuckle, middle joint, end joint, tip: forefinger, middle, ring, little; then the thumb
DIGIT = np.array([[(46, 74), (38, 107), (33, 127), (30, 148)], [(62, 75), (59, 114), (56.5, 136), (55, 161)],
                  [(78, 75), (79, 111), (80, 130), (79, 152)], [(93, 71), (99, 97), (102, 110), (104, 129)],
                  [(54, 20), (35, 40), (23, 62), (8, 79)]], float)
SAME = np.array([((57, 1), (35.5, 6)), ((103, 1), (63, 6)), ((100, 13), (61, 15)), ((48, 10), (32, 15)), ((29, 32), (20, 37)), ((16, 57), (12, 54)), ((5, 79), (5.5, 69)),
                 ((18, 81), (13, 69.5)), ((30, 62), (19, 60)), ((40, 53), (23.5, 55)), ((37.5, 80), (22.5, 62)), ((30, 105), (20.5, 80)), ((30, 148), (22.5, 100)), ((25, 137), (20.5, 94)),
                 ((37, 140), (26.5, 94)), ((52, 90), (30, 61)), ((45, 110), (28.5, 82)), ((52, 112), (30, 82)), ((55, 161), (33, 109)), ((49.5, 150), (30.5, 102)), ((62, 150), (37.5, 102)),
                 ((67, 110), (37.5, 80)), ((70, 93), (39, 62)), ((73, 112), (40.5, 82)), ((79, 152), (43.5, 104.5)), ((74, 140), (41.5, 96)), ((85.5, 140), (47.5, 96)), ((85.5, 110), (47.5, 78)),
                 ((87.5, 87), (49.3, 62)), ((94, 108), (52.5, 77)), ((104, 129), (56.8, 92)), ((99, 121), (54.5, 86)), ((108.5, 120), (60.5, 86)), ((102, 90), (58.5, 66)), ((101, 79), (58.5, 58)),
                 ((103, 40), (62, 38)), ((104, 30), (63.5, 30))], float)          # the same spot from the front and from behind
UP = 4                                               # chart pixels to a crop pixel
sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def to_hand(p):
    d = np.asarray(p, float) - WRIST
    return np.stack([d @ ACROSS, d @ DOWN], -1) * UNIT


def to_crop(q):
    return WRIST + (q[..., :1] * ACROSS + q[..., 1:2] * DOWN) / UNIT


def make(st=1.15):
    """The drawn outline, blown up. Returns points, triangles, weights (hand, fore, finger root/middle/end, thumb/its end) and whose digit each is."""
    al = cv2.imread(B + 'front.png', -1)[CROP][..., 3]
    al = np.pad(al, ((40, 6), (6, 6)), mode='edge')
    z = 4
    big = cv2.GaussianBlur(cv2.resize(al, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC), (0, 0), 2) > 150
    k = UNIT / z
    d = (ndi.distance_transform_edt(big) - ndi.distance_transform_edt(~big)) * k - .35       # half the ink line is hers
    thick = np.zeros(d.shape, np.float32)
    for r in np.arange(1.2, 11, .4):                 # how wide she is there: the largest disc that fits and covers it
        on = ndi.distance_transform_edt(~(d >= r)) * k <= r
        thick[on] = r
    thick = cv2.GaussianBlur(np.where(thick > 0, thick, 0).astype(np.float32), (0, 0), 1.6 / k) / np.maximum(cv2.GaussianBlur((thick > 0).astype(np.float32), (0, 0), 1.6 / k), .05)
    X, Y, Z = np.arange(-34, 56, st), np.arange(-20, 101, st), np.arange(-17, 15, st)
    gx, gy = np.meshgrid(X, Y, indexing='ij')
    c = to_crop(np.stack([gx, gy], -1))
    at = lambda m: cv2.remap(m.astype(np.float32), ((c[..., 0] + 6) * z).astype(np.float32), ((c[..., 1] + 40) * z).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    D, T = at(d), at(thick)
    T = np.minimum(np.maximum(T, 1.5), np.interp(gy, [0, 12, 40, 52], [9.6, 9.8, 8.2, 7.4]))
    wrist = 1 - sm(2, 22, gy)                        # an oval there, like the forearm
    dd = np.minimum(D, T) * (1 - wrist) + wrist * np.minimum(D * T / 14.5, T)
    swell = lambda p, r: np.exp(-((gx - to_hand(p)[0]) ** 2 + (gy - to_hand(p)[1]) ** 2) / (r * UNIT) ** 2)
    F = (T ** 2 - (T - dd) ** 2)[..., None]
    zz = Z[None, None]
    # toward the palm the ball of the thumb and the heel swell out and the middle is hollow
    more = 3.2 * swell((56, 27), 17) + 1.8 * swell((92, 34), 15) - 1.2 * swell((74, 56), 13) + .9 * swell((68, 78), 12)
    depth = np.where(zz < 0, zz / (1 + (more / T)[..., None]), zz * 1.06)
    vol = (F - depth ** 2) / (2 * T[..., None])
    v, f, _, _ = measure.marching_cubes(ndi.gaussian_filter(vol, .45), 0., spacing=(st,) * 3)
    v += [X[0], Y[0], Z[0]]
    lab, n = _whole(len(v), f)
    keep = lab == np.bincount(lab).argmax()
    ix = np.cumsum(keep) - 1
    v, f = v[keep], ix[f[keep[f].all(1)]]
    tuck = 1 - .3 * np.clip((-1 - v[:, 1]) / 9, 0, 1)                                        # up inside the forearm
    v[:, 0] *= tuck
    v[:, 2] *= tuck
    if (np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * (v[f].mean(1) - v.mean(0))).sum() < 0:
        f = f[:, ::-1]
    return v.astype(np.float32), f.astype(np.int32), *weights(v)


def _whole(n, f):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    c, lab = connected_components(coo_matrix((np.ones(len(f) * 2), (f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel())), (n, n)), directed=False)
    return lab, c


def weights(v):
    J = to_hand(DIGIT)
    p = v[:, :2]
    near = np.stack([np.min([np.linalg.norm(p - (j[i] * (1 - t) + j[i + 1] * t), axis=1) for i in range(3) for t in np.linspace(0, 1, 14)], 0) for j in J], 1)
    own = near.argmin(1)
    w = np.zeros((len(v), 7), np.float32)
    w[:, 1] = 1 - sm(-14, 4, v[:, 1])
    w[:, 0] = 1 - w[:, 1]
    dg = np.zeros(len(v), int)
    for i, j in enumerate(J):
        k = own == i
        u = [(j[1] - j[0]), (j[2] - j[0]), (j[3] - j[1])]
        s = [(p - j[q]) @ (u[q] / np.linalg.norm(u[q])) for q in range(3)]
        if i < 4:
            a, b, c = sm(-6, 7, s[0]), sm(-3.5, 3.5, s[1]), sm(-3, 3, s[2])
            w[k, 0] *= (1 - a)[k]
            w[k, 2], w[k, 3], w[k, 4] = (a * (1 - b))[k], (b * (1 - c))[k], (b * c)[k]
            dg[k & (s[0] > 10)] = i + 1
        else:                                        # the thumb swings from its middle joint, the ball of it follows a little
            a, b = sm(-14, 6, s[1]) * k, sm(-4, 4, s[2]) * k
            w[:, 0] *= 1 - a
            w[:, 5], w[:, 6] = a * (1 - b), a * b
            dg[k & (s[1] > 4)] = 5
    return w / w.sum(1, keepdims=True), dg


def gathered(v, w, to=(-1.5, -4.5, -7.5, -11.5), thumb=15):
    """The drawing holds her fingers spread. Hanging, they close up: each turned about its knuckle to the direction given (degrees, hand space)."""
    J, out = to_hand(DIGIT), v.astype(float).copy()
    p = v[:, :2]
    near = np.stack([np.min([np.linalg.norm(p - (j[i] * (1 - t) + j[i + 1] * t), axis=1) for i in range(3) for t in np.linspace(0, 1, 14)], 0) for j in J], 1)
    k = np.exp(-(near - near.min(1, keepdims=True)) / 1.2)            # in the web between two fingers, a bit of both
    k /= k.sum(1, keepdims=True)
    for i, j in enumerate(J):
        a, b = j[0], j[3]
        now = np.degrees(np.arctan2(*(b - a)))
        q = np.radians((to[i] if i < 4 else thumb) - now) * k[:, i] * (w[:, 2:5].sum(1) if i < 4 else sm(-6, 16, (p - j[0]) @ ((j[1] - j[0]) / np.linalg.norm(j[1] - j[0]))))
        d = p - a
        out[:, 0] += d[:, 0] * (np.cos(q) - 1) + d[:, 1] * np.sin(q)
        out[:, 1] += -d[:, 0] * np.sin(q) + d[:, 1] * (np.cos(q) - 1)
    return out


def inside(c, lo, rim):
    """The drawn skin with the outline taken off and the last color inside it carried on outward. The creases stay."""
    z = UP
    big = cv2.resize(c, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    s = cv2.GaussianBlur(big, (0, 0), 2)
    skin = ((s[..., 2] - s[..., 0] > 15) & (s[..., 2] > lo)).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    skin = cv2.erode(cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), np.ones((rim, rim), np.uint8)) > 0
    at = ndi.distance_transform_edt(~skin, return_distances=False, return_indices=True)
    plain = np.median(big[skin], 0)
    out = big[at[0], at[1]]
    soft = cv2.GaussianBlur(out, (0, 0), 3) * .3 + plain * .7 * [.97, .97, .96]
    m = cv2.GaussianBlur(skin.astype(np.float32), (0, 0), 2)[..., None]
    m = np.clip(m * 2 - 1, 0, 1)
    return out * m + soft * (1 - m)


def skins(arm=None):
    """One picture for each hand: back on the left, palm on the right, both laid out like the crop."""
    palm = inside(cv2.imread(B + 'front.jpg')[CROP], 82, 5)
    back = inside(cv2.imread(B + 'up/0118.png')[BACK], 84, 7)
    h, w = palm.shape[:2]
    v, u = np.mgrid[:h, :w].astype(float)
    q = RBFInterpolator(SAME[:, 0], SAME[:, 1], kernel='thin_plate_spline', smoothing=.3)(np.stack([(u.ravel() + .5) / UP, (v.ravel() + .5) / UP], 1)) * UP
    q = q.astype(np.float32).reshape(h, w, 2)
    back = cv2.remap(back, q[..., 0], q[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    mid = lambda a: np.median(a[int(20 * UP):int(70 * UP), int(50 * UP):int(95 * UP)].reshape(-1, 3), 0)
    want = mid(palm) if arm is None else arm
    palm, back = palm * want / mid(palm), back * want / mid(back)
    # at that size the gaps between her fingers ran into the fingers: from the knuckles on, and in the crook of her thumb, plain skin instead
    y, x = np.mgrid[:h, :w].astype(np.float32)
    plain = np.median(back[int(40 * UP):int(70 * UP), int(62 * UP):int(95 * UP)].reshape(-1, 3), 0)
    a = sm(316, 350, y + 10 * np.sin(x / 13))
    a = np.maximum(a, sm(1.25, .9, np.hypot((x - 128) / 40, (y - 268) / 72)))
    a = np.maximum(a, sm(110, 88, x) * sm(120, 150, y))
    a = np.maximum(a, sm(378, 390, x))
    grain = cv2.GaussianBlur(np.random.default_rng(2).normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.6)
    back = back * (1 - a[..., None]) + (plain + (grain / grain.std() * 2.5)[..., None]) * a[..., None]
    # her knuckles and nails, drawn too faintly at that size to survive: a short stroke each, where drawing 64 has them
    ink = np.zeros((h, w), np.uint8)
    for j in DIGIT[:4]:
        t = (j[2] - j[1]) / np.linalg.norm(j[2] - j[1])
        n = np.array([-t[1], t[0]])
        for o, r in ((-1.5, 3.4), (1.2, 2.6)):
            pts = [(j[1] + t * (o + .8 * (1 - s * s)) + n * r * s) * UP * 8 for s in np.linspace(-1, 1, 9)]
            cv2.polylines(ink, [np.int32(pts)], False, 170, 2, cv2.LINE_AA, 3)
    for j, r in zip(DIGIT, (4., 4., 4., 3.2, 4.2)):
        t = (j[3] - j[2]) / np.linalg.norm(j[3] - j[2])
        n = np.array([-t[1], t[0]])
        c = j[3] - t * 7.5
        pts = [(c + n * r * np.sin(a) - t * 5 * np.cos(a)) * UP * 8 for a in np.linspace(-1.9, 1.9, 17)]
        cv2.polylines(ink, [np.int32(pts)], False, 150, 2, cv2.LINE_AA, 3)
    k = cv2.GaussianBlur(ink, (0, 0), .7)[..., None] / 255
    back = back * (1 - .62 * k)
    left = np.hstack([back, palm]).clip(0, 255)
    right = left.copy()
    v, u = np.mgrid[:h, :2 * w] / UP
    for x0, y0 in ((30, 143), (30 + w / UP, 141)):   # on the pad, and a little round the tip
        d = np.hypot((u - x0) / 3.9, (v - y0) / 4.6)
        right[d < 1] = right[d < 1] * [.62, .60, .74]
        right[d < .74] = right[d < .74] * [1.25, 1.22, 1.36]
    return left.astype(np.uint8), right.astype(np.uint8)


def wear(p, tex):
    """Triangles facing out of the back of her hand take the back, the rest the palm. Points on the border are doubled."""
    P, F, q = p['P'][:, 0], p['F'], p['flat']
    h = __import__('parts').HAND[p['name'][0]]
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n *= np.sign((n * (P[F].mean(1) - P.mean(0))).sum())
    palm = n @ h['U'] < 0
    uv = to_crop(q) * UP - .5
    u, inv = np.unique(np.stack([F.ravel(), np.repeat(palm, 3)], 1), axis=0, return_inverse=True)
    for k in ('P', 'W', 'dg', 'flat'):
        p[k] = p[k][u[:, 0]]
    wide = tex.shape[1] // 2
    p['uv'] = np.clip(uv[u[:, 0]], 0, [wide - 1, tex.shape[0] - 1]) + np.stack([u[:, 1] * wide, 0 * u[:, 1]], 1)
    p['F'] = inv.reshape(-1, 3).astype(np.int32)
    p['tex'] = tex


if __name__ == '__main__':
    v, f, w, dg = make()
    print(len(v), 'points', len(f), 'triangles', v.min(0).round(1), v.max(0).round(1))
    cv2.imwrite('/tmp/c/h3.jpg', np.vstack(skins()))
