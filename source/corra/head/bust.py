"""bust.py: her shirt from the collar down to the edge of the close-up drawings, and the skin in its opening -> corra/bust.npz. Run once after depth.py.

Every third drawing of the turn cuts away what lies outside her outline in it; what is left is her shape. Then the skin seen inside the open collar cuts away the air in front of her throat, and the space between collar and neck is hollowed out."""
import cv2
import numba as nb
import numpy as np
from scipy.ndimage import binary_opening, distance_transform_edt, gaussian_filter, label
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from depth import project
from form import CENTER, FACE, HEAD, cameras, step

G, TOP, END = 5., 560., 1166.
XS, YS, ZS = np.arange(-430, 436, G), np.arange(TOP, END + 40, G), np.arange(-340, 330, G)
# her chest under the shirt, down the middle: height, how far forward. Read off the opening in the side drawings
CHEST = np.array([(700, 56), (760, 34), (800, 26), (850, 40), (900, 66), (960, 100), (1040, 140), (1170, 170)], float)


def cloth(f):
    """Three masks of one drawing: what is there at all, its shirt, its skin."""
    art = cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1).astype(np.float32)
    k = (art[..., 3:] / 255)
    soft = cv2.GaussianBlur(art[..., :3] * k, (0, 0), 4) / (cv2.GaussianBlur(k, (0, 0), 4)[..., None] + .02)
    lum, red = soft.mean(-1), soft[..., 2] / (soft[..., 0] + 1)
    there = (art[..., 3] > 128).astype(np.uint8)
    e = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    skin = cv2.morphologyEx((there * (red > 1.24) * (lum > 52)).astype(np.uint8), cv2.MORPH_OPEN, e(9))
    # hair is dark and lies above; it is not her body
    dark = cv2.morphologyEx((there * (lum < 30)).astype(np.uint8), cv2.MORPH_OPEN, e(15))
    dark[760:] = 0
    body = cv2.morphologyEx(there * (1 - dark), cv2.MORPH_OPEN, e(23))
    n, lab, st, _ = cv2.connectedComponentsWithStats(body)
    return cv2.dilate((lab == 1 + st[1:, 4].argmax()).astype(np.uint8), e(3)), skin


LIFT = 62.
# Her collar, traced on the drawings: the fold on top and the outer edge that ends in the point.
SIDE = dict(fold=[(603, 627), (575, 628), (545, 641), (500, 680), (450, 725), (400, 766), (365, 802), (332, 860)],
            edge=[(625, 709), (600, 714), (550, 747), (500, 797), (450, 852), (415, 897), (389, 922)])                       # drawing 85
OTHER = dict(fold=[(217, 655), (245, 660), (300, 690), (350, 715), (400, 747), (450, 790), (490, 830), (530, 868)],
             edge=[(202, 741), (250, 748), (300, 772), (350, 818), (400, 870), (440, 918), (478, 960)])                      # drawing 200
BACK = dict(fold=[(155, 868), (200, 800), (225, 780), (290, 758), (392, 755), (520, 757), (575, 775), (600, 795), (655, 868)],
            edge=[(152, 876), (200, 857), (290, 852), (392, 853), (520, 853), (600, 856), (656, 877)])                       # drawing 150
FRONT = dict(fold=[(640, 128), (700, 154), (760, 162), (830, 160), (900, 170)], edge=[(640, 138), (690, 188), (745, 220), (830, 242), (905, 262)])  # drawing 1: height, and how far out from her middle
NT = 61


def run(line, t):
    """Points a share t of the way along a traced line."""
    q = np.array(line, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return np.stack([np.interp(t * s[-1], s, q[:, k]) for k in range(2)], 1)


def collar():
    """One half of the flap as a sheet that lands on the traced lines from the side and from the front; rows across, columns from back to point. Inside it the stand."""
    from scipy.optimize import least_squares
    cam, dc, yc = cameras()
    t = np.linspace(0, 1, NT)
    lines = []
    for name in ('fold', 'edge'):
        goal, wide = run(SIDE[name], t), np.array(FRONT[name], float)
        P, p = [], np.array([CENTER + 200., 850, 30])
        for g in goal[::-1]:                                         # from the point back up
            def off(q):
                a, b = project(cam[84], q[None], dc, yc)[0], project(cam[0], q[None], dc, yc)[0]
                return np.r_[a - g, b[0] - 392 - np.interp(b[1], *wide.T)]
            p = least_squares(off, p).x
            P.append(p)
        P = np.array(P[::-1])
        # round the back of her neck it closes like the end of an oval
        k = int(np.argmax(goal[:, 1] > (668 if name == 'fold' else 752)))
        r = (P[:k + 1, 2] - P[0, 2]) / (P[k, 2] - P[0, 2] + 1e-9)
        P[:k + 1, 0] = CENTER + (P[k, 0] - CENTER) * np.sqrt(np.clip(1 - (1 - np.clip(r, 0, 1)) ** 2, 0, 1))
        P = gaussian_filter(P, (1.5, 0), mode='nearest')
        P[0, 0] = CENTER
        lines.append(P)
    a, b = lines
    away = lambda q, s: np.c_[CENTER + (q[:, 0] - CENTER) * s, q[:, 1], -60 + (q[:, 2] + 60) * s]
    rows = [away(a, .8) + [0, 130, 0], away(a, .93) + [0, 30, 0], away(a, .975) + [0, 5, 0]]
    ks = np.linspace(0, 1, 16)
    for k in ks:
        q = a * (1 - k) + b * k
        rows.append(away(q, 1 + .05 * np.sin(np.pi * k)))
    return np.stack(rows), ks, t


def sheet_paint(V, ks, t, sx):
    """The flap wears the drawing of its own side, laid between the traced lines, and the drawing from behind where that sees it better."""
    cam, dc, yc = cameras()
    out = []
    f, trace = (85, SIDE) if sx > 0 else (200, OTHER)
    top, low = run(trace['fold'], t), run(trace['edge'], t)
    k = (ks * 1.05 - .02)[:, None, None]
    side = top[None] * (1 - k) + low[None] * k
    x = project(cam[149], V[3:].reshape(-1, 3), dc, yc)[:, 0].reshape(16, NT)
    hi, lo = (np.interp(x, *np.array(BACK[n], float).T) for n in ('fold', 'edge'))
    back = np.stack([x, hi + (lo - hi) * k[..., 0]], -1)
    i = np.arange(16 * NT).reshape(16, NT)
    F = np.stack([np.stack([i[:-1, :-1], i[1:, :-1], i[:-1, 1:]], -1), np.stack([i[:-1, 1:], i[1:, :-1], i[1:, 1:]], -1)], 2)
    at = int(np.argmax(np.abs(V[5, :, 0] - CENTER) > 85))            # where the one gives way to the other
    for ff, uv, G_ in ((150, back, F[:, :at]), (f, side, F[:, at:])):
        art = cv2.imread(str(FACE / f'up/{ff:04d}.png')).astype(np.float32)
        out.append(dict(name='shirt', V=V[3:].reshape(-1, 3), F=G_.reshape(-1, 3), T=np.c_[uv.reshape(-1, 2), np.zeros(16 * NT)], tex=art))
    i = np.arange(4 * NT).reshape(4, NT)
    F = np.r_[np.c_[i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[:-1, 1:].ravel()], np.c_[i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()]]
    dark = np.repeat(np.array([16., 24, 34, 46]), NT)[:, None] * [1.02, 1.03, .95]
    out.append(dict(name='shirt', V=V[:4].reshape(-1, 3), F=F, T=dark))
    return out


def lifted(mask, by):
    """The top of a mask moved up, less and less further down."""
    i, j = np.mgrid[:mask.shape[0], :mask.shape[1]].astype(np.float32)
    return cv2.remap(mask, j, i + np.float32(by) * step(1100, 830, i).astype(np.float32), cv2.INTER_NEAREST)


@nb.njit(parallel=True, fastmath=True)
def carve(full, uv, mask):
    h, w = mask.shape
    for i in nb.prange(len(full)):
        u, v = uv[i, 0], uv[i, 1]
        if 0 <= u < w - 1 and 0 <= v < h - 1 and mask[int(v + .5), int(u + .5)] == 0:
            full[i] += 1


def main():
    cam, dc, yc = cameras()
    X, Y, Z = np.meshgrid(XS, YS, ZS, indexing='ij')
    P = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
    out = np.zeros(len(P), np.int16)
    w, b, fr = HEAD(Y)
    fr = np.where(Y > 690, np.interp(Y, *CHEST.T), fr)
    flesh = (np.abs((X - 2) / np.maximum(w + np.interp(Y, [700, 735, 760, 1000], [0, 14, 16, 130]), 1)) ** 2.2 + np.abs((Z + 45) / np.where(Z < -45, 45 + b, fr + 45)) ** 2.2 < 1)          # throat and chest
    shown = np.zeros(len(P), np.int16)
    for f in range(1, 232, 3):
        body, skin = cloth(f)
        turn = np.degrees(cam[f - 1, 0])
        if 100 < turn < 250:                                         # from behind her collar is drawn up to 100 lower than from the side; it lies halfway
            body = lifted(body, step(100, 130, turn) * step(250, 225, turn) * LIFT)
        uv = project(cam[f - 1].astype(np.float32), P, dc, yc).astype(np.float32)
        carve(out, uv, body)
        if abs((np.degrees(cam[f - 1, 0]) + 180) % 360 - 180) < 52:
            carve(shown, uv, 1 - skin)
    out, shown = out.reshape(X.shape), shown.reshape(X.shape)
    full = out <= 2                                                  # two drawings may be wrong about it
    full &= ~((shown >= 2) & ~flesh & (Z > -20) & (np.abs(X) < 150))
    # between collar and neck there is nothing: keep a wall of cloth, open above
    deep = np.stack([distance_transform_edt(full[:, j]) * G for j in range(len(YS))], 1)
    base = 790 + .2 * (Z + 60)
    full &= ~((deep > 13) & (Y < base))
    full &= ~flesh & (Y > 742 + .25 * np.abs(X) * (Z < 0) + np.where(Z > 0, .5 * Z, 0))          # above that it is the collar, made by itself
    lab, n = label(full)
    full = lab == 1 + np.bincount(lab.ravel())[1:].argmax()
    # room for the collar, which is a sheet of its own lying on it
    Q, _, _ = collar()
    fine, along = (np.array([cv2.resize(q[..., k].astype(np.float32), None, fx=6, fy=8, interpolation=cv2.INTER_LINEAR) for k in range(3)]).reshape(3, -1).T
                   for q in (Q[3:], np.cross(np.gradient(Q[3:], axis=1), np.gradient(Q[3:], axis=0))))
    along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-9
    along *= np.sign((along * (fine - [CENTER, 900, -60])).sum(1).mean())
    # the shirt goes on under it up to a collar's width from her neck
    ed = Q[-1]
    th, rad = np.arctan2(ed[:, 0] - CENTER, -(ed[:, 2] + 60)), np.hypot(ed[:, 0] - CENTER, ed[:, 2] + 60)
    o = np.argsort(th)
    ang, r = np.arctan2(np.abs(X - CENTER), -(Z + 60)), np.hypot(X - CENTER, Z + 60)
    full |= (r < 1. * np.interp(ang, th[o], rad[o])) & (Y > np.interp(ang, th[o], ed[o, 1]) - 22) & (Y < 860) & (Z < 0) & ~flesh
    full |= (r < .84 * np.interp(ang, th[o], rad[o])) & (Y > np.interp(ang, th[o], ed[o, 1]) - 60) & (Y < 860) & (Z < -40) & ~flesh          # and a little up inside
    for sx in (-1, 1):
        at, no = fine * [sx, 1, 1] + [CENTER * (1 - sx), 0, 0], along * [sx, 1, 1]
        d, k = cKDTree(at).query(np.stack([X, Y, Z], -1)[full], distance_upper_bound=70)
        near = np.isfinite(d)
        k = np.where(near, k, 0)
        P_ = np.stack([X, Y, Z], -1)[full]
        out_ = ((P_ - at[k]) * no[k]).sum(1)
        aside = np.sqrt(np.maximum(d ** 2 - out_ ** 2, 0))           # what lies out past its edges stays
        keep = ~(near & (aside < 9) & (out_ > -8))
        full[full] = keep
    lab, n = label(full)
    full = lab == 1 + np.bincount(lab.ravel())[1:].argmax()
    full &= ~flesh
    parts = []
    for q, soft in ((full, 1.7), (flesh & (Y > 715) & (Y < 1130) & (np.abs(X) < 190), 1.4)):
        V, F, _, _ = marching_cubes(gaussian_filter(np.pad(q, 2).astype(np.float32), soft), .5)
        parts += [np.stack([np.interp(V[:, k] - 2, np.arange(len(q)), q) for k, q in enumerate((XS, YS, ZS))], 1), F[:, ::-1]]
    print('shirt', len(parts[1]), 'throat', len(parts[3]))
    np.savez(FACE / 'bust.npz', shirt=parts[0], shirt_f=parts[1], throat=parts[2], throat_f=parts[3])


# ---- paint: each stretch of cloth wears the drawing that looks at it most squarely
VIEWS = (1, 85, 150, 200)
FIRST = (.3, 0, .15, 0)                                                # the front drawing before the others: it shows both points of the collar whole


def flaps(f):
    """The drawn collar in one drawing, as the lines along its fold and its edge."""
    if f == 1:
        return [[np.array([(392 + way * w, y) for y, w in FRONT[n]], np.int32) for n in ('fold', 'edge')] for way in (1, -1)]
    return [[np.array({85: SIDE, 200: OTHER, 150: BACK}[f][n], np.int32) for n in ('fold', 'edge')]]


def dressed():
    z = np.load(FACE / 'bust.npz')
    cam, dc, yc = cameras()
    from look import normals
    parts = []
    for name in ('shirt', 'throat'):
        V, F = z[name], z[name + '_f']
        N = normals(V, F)
        out = np.sign(np.einsum('ij,ij->i', N, V - [CENTER, 900, -40]).mean())
        N = N * out
        for _ in range(25 if name == 'shirt' else 3):                # neighbors agree
            g = (N[F[:, 0]] + N[F[:, 1]] + N[F[:, 2]])
            M = np.zeros_like(N)
            for k in range(3):
                np.add.at(M, F[:, k], g)
            N = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        use = VIEWS if name != 'throat' else (1,)
        t = cam[np.array(use) - 1, 0]
        face = (N[F].mean(1) @ np.stack([np.sin(t), 0 * t, np.cos(t)]))
        mid = V[F].mean(1)
        if name == 'shirt':
            face += np.array(FIRST)
        else:
            face[:] = 1
        # and how near the outside of the picture it lies
        for k, f in enumerate(use):
            uv = project(cam[f - 1], mid, dc, yc)
            face[:, k] -= 2. * ((uv[:, 0] < 6) | (uv[:, 0] > 776) | (uv[:, 1] > 1160))
        best = face.argmax(1)
        for k, f in enumerate(use):
            g = F[best == k]
            if not len(g):
                continue
            ids, g = np.unique(g, return_inverse=True)
            uv = project(cam[f - 1], V[ids], dc, yc)
            turn = np.degrees(cam[f - 1, 0])
            uv[:, 1] += LIFT * step(100, 130, turn) * step(250, 225, turn) * step(1100, 830, uv[:, 1])
            art = cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1)
            ok = cv2.erode((art[..., 3] > 250).astype(np.uint8), np.ones((5, 5) if name == 'throat' else (17, 17)))
            if name == 'shirt':                                      # the drawn collar is on the collar; under it plain cloth runs on
                for a_, b_ in flaps(f):
                    m = cv2.fillPoly(np.zeros(ok.shape, np.uint8), [np.r_[a_, b_[::-1]]], 1)
                    ok &= 1 - cv2.dilate(m, np.ones((17, 17), np.uint8))
                    if f in (1, 150):                                # and the dark right under its edge
                        ok[36:] &= 1 - cv2.dilate(m, np.ones((17, 9), np.uint8))[:-36]
                if f == 85:                                          # the badge is painted from the front
                    ok[960:1140, 225:360] = 0
                hue = cv2.GaussianBlur(art[..., :3].astype(np.float32), (0, 0), 3)
                up = np.arange(len(ok))[:, None] < 830
                ok[:{1: 740, 85: 720, 200: 745, 150: 872}[f]] = 0      # above her shirt
                ok &= ~(up & (hue.mean(-1) < 30))
                badge = np.zeros(ok.shape, bool)
                badge[960:, 530:720] = f == 1
                other = ((hue[..., 2] > 1.12 * hue[..., 0]) | (hue.mean(-1) > 105)) & ~badge          # skin, and the page between strands
                ok &= 1 - cv2.dilate(other.astype(np.uint8), np.ones((5, 5), np.uint8))
            else:
                hue = cv2.GaussianBlur(art[..., :3].astype(np.float32), (0, 0), 3)
                hair = (np.arange(len(ok))[:, None] < 800) & ((hue[..., 2] < 1.2 * hue[..., 0]) | (hue.mean(-1) < 45)) & (np.abs(np.arange(784) - 392) > 70)
                ok &= 1 - cv2.dilate(hair.astype(np.uint8), np.ones((7, 7), np.uint8))
            near = distance_transform_edt(ok == 0, return_indices=True, return_distances=False)
            if name == 'shirt':                                      # what the collar hides is the cloth further down; its folds run that way
                i, j = np.mgrid[:ok.shape[0], :ok.shape[1]]
                down = {1: 170, 85: 190, 200: 190, 150: 135}[f]
                i = np.where((ok == 0) & (i < 960), np.minimum(i + down, 1140), i)
                j = np.where((ok == 0) & (i >= 960) & (f == 85), j + 150, j)
                if f == 1:                                           # not over her badge: from her other side
                    j = np.where((ok == 0) & (j > 392), 784 - j, j)
                near = near[:, i, np.clip(j, 0, 783)]
            tex = art[near[0], near[1]][..., :3].astype(np.float32)
            if name == 'shirt':                                      # the collar throws one hard shadow on it
                for a_, b_ in flaps(f) if f == 1 else []:
                    m = cv2.fillPoly(np.zeros(ok.shape, np.uint8), [np.r_[a_, b_[::-1]] + [0, 5]], 1)
                    tex[m > 0] *= .62
            if name == 'throat':                                     # on her skin plain tone, or the turned lines make rings
                k = ok.astype(np.float32)[..., None]
                far = cv2.GaussianBlur(art[..., :3] * k, (0, 0), 14) / (cv2.GaussianBlur(k, (0, 0), 14)[..., None] + 1e-4)
                k = cv2.GaussianBlur(cv2.erode(k, np.ones((5, 5))), (0, 0), 2)[..., None]
                near_enough = distance_transform_edt(ok == 0)[..., None] < 40
                tex = np.where(near_enough, art[..., :3] * k + far * (1 - k), tex).astype(np.float32)
            parts.append(dict(name=name, N=N[ids], V=V[ids], F=g.reshape(-1, 3), T=np.c_[uv, 0 * uv[:, 0]], tex=tex))
    Q, ks, t = collar()
    for sx in (-1, 1):
        V = Q.copy()
        V[..., 0] = CENTER + sx * (Q[..., 0] - CENTER)
        parts += sheet_paint(V, ks, t, sx)
    return parts


if __name__ == '__main__':
    main()
    np.save(FACE / 'shirt.npy', np.array(dressed(), object), allow_pickle=True)
