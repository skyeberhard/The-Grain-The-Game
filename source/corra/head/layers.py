"""layers.py: Corra's loose hair, cut straight out of the drawings -> corra/layers.npy. Run after paint.py.

Strands built by hand came out as string. So for every 10 degrees round her, whatever hair the drawing shows that the sculpted mass doesn't cover is cut out and stood up where it hangs: on the skin where it lies on her, at the depth of her outline elsewhere. Each piece shows only from about its own direction; from anywhere else it would be a flat sheet. (Herrin's curls and beard edge do the same, see source/smith/head/fringe.py.)"""
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import depth
from depth import project
from form import CENTER, FACE, MID, angles, cameras, step
from look import fill, frame
from sculpt import face_points
from sculpt import line_at

CELL, TALL, WIDE = 10, 940, 784
LOOKS = [0, 9, 17, 25, 34, 43, 51, 59, 68, 77, 86, 96, 106, 118, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 241, 252, 262, 272, 281, 291, 301, 311, 321, 331, 341, 351]          # degrees round her
SOLID = ('hair', 'bun', 'locks')


def cut(look):
    cam, dc, yc = cameras()
    turn = np.degrees(cam[:231, 0])
    flip = look > turn.max() + 4                                     # the turn stops short: the last stretch borrows her other side, mirrored
    f = int(np.argmin(np.abs(turn - (360 - look if flip else look)))) + 1
    c = cam[f - 1]
    parts = list(np.load(FACE / 'parts.npy', allow_pickle=True))
    parts += list(np.load(FACE / 'shirt.npy', allow_pickle=True))
    R = frame(c)
    near_, own, img = np.full((TALL, WIDE), -1e9), np.full((TALL, WIDE), -1), np.zeros((TALL, WIDE, 3))
    for i, q in enumerate(parts):
        uv = project(c, q['V'], dc, yc)
        fill(uv[:, 0], uv[:, 1], (q['V'] @ R.T)[:, 2], q['F'].astype(np.int64), q['V'], TALL, WIDE, near_, img, own, i)
    name = np.array([q['name'] for q in parts] + [''])[own]
    mass, skin, bare = np.isin(name, SOLID), name == 'skin', own < 0
    art = cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1)[:TALL].astype(np.float32)
    rgb = art[..., :3]
    lum = rgb.mean(-1)
    turned = abs(np.sin(c[0]))
    # her collar is gray and even; hair is brown and black
    solid = (art[..., 3] / 255)[..., None]
    soft = cv2.GaussianBlur(rgb * solid, (0, 0), 4) / (cv2.GaussianBlur(solid, (0, 0), 4)[..., None] + .02)
    red = soft[..., 2] / (soft[..., 0] + 1)
    cloth = ((red < 1.08) & (soft.mean(-1) > 28) & (soft.mean(-1) < 82) & (art[..., 3] > 200)).astype(np.uint8)
    cloth[:540] = 0
    cloth = cv2.morphologyEx(cv2.morphologyEx(cloth, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), borderValue=1)
    # cloth hangs together with the bottom of the picture; gray patches in her hair don't
    n, lab = cv2.connectedComponents(cloth)
    cloth = np.isin(lab, np.setdiff1d(np.unique(lab[-30:]), [0])).astype(np.uint8)
    ahead = (np.arange(WIDE)[None] - 392) * np.sin(c[0]) < -40 * (turned > .6) - 999 * (turned <= .6)          # the far half of her collar, in front of her throat
    gone = (cv2.dilate(cloth, np.ones((7, 7))) > 0) & ((distance_transform_edt(name != 'shirt') < 18) | ahead) | (name == 'shirt') | (name == 'throat')
    a, e, _ = angles(img - MID)
    seen = 33 - 11 * step(.4, .8, abs(np.sin(c[0])))                  # from the side the locks over her cheek can be told from her eye
    eye = cv2.dilate(np.isin(name, ('eye', 'lid')).astype(np.uint8), np.ones((31, 31))) > 0
    Q, _ = face_points()
    jaw = Q[[132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361]]
    ja = angles(jaw - MID)[0]
    o = np.argsort(ja)
    off = img[..., 1] - np.interp(a, ja[o], jaw[o, 1])
    under = (img[..., 1] > 596) & (np.abs(a) < 50) & (turned < .9)
    along = step(-10, -4, off) * step(34, 22, off) * step(74, 58, np.abs(a)) * step(515, 560, img[..., 1]) * (np.sin(c[0]) > 0) * (turned < .97)          # the ink along her jaw runs out to nothing
    under = np.maximum(cv2.GaussianBlur(under.astype(np.float32), (0, 0), 6), along * (own >= 0))
    on_skin = skin & (np.abs(a) > seen) & (e > np.where(np.abs(a) < 50, line_at(a) - 2, -5)) & ~eye | (name == 'ear')
    # past the edge of her face the drawing's own outline and skin are not hair
    skinny = (red > 1.22) & (soft.mean(-1) > 50) & (not 138 < look < 222)          # from behind, the rim of an ear may show
    away, near = distance_transform_edt(own < 0, return_indices=True)
    by = lambda q: q[near[0], near[1]]
    rim = bare & by(skin) & (np.abs(by(a)) < 60) & (by(e) > line_at(by(a)) + 3) & (away < 12)
    hairy = (step(110, 80, lum) * ~skinny * (art[..., 3] > 128) * (away > 12)).astype(np.float32)
    rim &= cv2.GaussianBlur(hairy, (0, 0), 14) < .16                 # unless there is hair right beyond it
    dark = np.where(bare, step(150, 90, lum) * ~skinny * ~rim, step(66, 44, lum))
    alpha = np.where(bare | on_skin, dark, 0) * art[..., 3] / 255
    inside = distance_transform_edt(mass)
    alpha = np.where(mass, dark * art[..., 3] / 255 * step(16, 4, inside), alpha)
    alpha = np.where(on_skin & (name == 'skin'), alpha * (1 - under), alpha)
    gone |= bare & (lum > 104) & (away < 70)                            # the gray page showing between locks
    gone |= bare & skinny & (away < 16) & (by(skin) | (by(name) == 'mouth')) & (np.abs(by(a)) < 80)          # nor is the edge of her drawn face hair: the sculpt has its own
    if flip:                                                         # the mirrored drawings bring the thick ink of her other jaw, which ends short on her right cheek. Locks across it are brown, not black
        d = cv2.GaussianBlur(rgb[..., 2] - rgb[..., 0], (0, 0), 1.5)
        ink = (own >= 0) & ~mass & (off > -18) & (off < 40) & (np.abs(a) > 28) & (np.abs(a) < 92) & (img[..., 1] > 545) & (d < 9)
        gone |= cv2.dilate(cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))), np.ones((5, 5))) > 0
    if turned > .5:                                                  # the far eye and brow are drawn a little past the sculpt, and dark as hair
        from sculpt import BROWS, EYES
        rows = project(c, Q[EYES[0]['ring'] + EYES[1]['ring'] + list(BROWS[0]) + list(BROWS[1])], dc, yc)[:, 1]
        row = np.arange(TALL)[:, None]
        far = bare & (by(skin) | np.isin(by(name), ('eye', 'lid'))) & (np.abs(by(a)) < 80) & (away < 34) & (row > rows.min() - 8) & (row < rows.max() + 22)
        i, j = np.mgrid[:TALL, :WIDE]                                # what hangs beyond them carries on up to her face instead
        k = 2 * (35 - away) / np.maximum(away, 1)
        i, j = (i + (i - near[0]) * k).round().astype(int).clip(0, TALL - 1), (j + (j - near[1]) * k).round().astype(int).clip(0, WIDE - 1)
        alpha = np.where(far, (alpha * ~gone)[i, j], alpha)
        rgb = np.where(far[..., None], rgb[i, j], rgb)
        gone &= ~far
    alpha[gone] = 0
    alpha *= np.clip((TALL - 4 - np.arange(TALL)[:, None]) / 30, 0, 1)
    if depth.THIRD:                                                  # tidy hair: what lifts off its outline and a few strands beside her neck. On her face lie the locks of the close-up (cheek)
        alpha = np.where(own < 0, alpha, np.where(mass, alpha * step(15, 6, distance_transform_edt(own >= 0)), 0))
        row = np.arange(TALL)[:, None]
        alpha = alpha * np.where(row < 440, step(34, 20, away), step(60, 44, away)) * step(660, 640, row)
        thin = distance_transform_edt(alpha > .5) - 7 * step(560, 645, row)          # they thin out to points
        alpha = np.where(own < 0, alpha * step(0, 1.2, thin), alpha)
        alpha[(own < 0) & by(np.isin(name, ('skin', 'eye', 'lid', 'mouth'))) & (np.abs(by(a)) < 64)] = 0
        if look < 22 or look > 328:                                  # head on the clip has her bun out beside her neck. It sits in the middle behind, so from there it is hidden
            blob = cv2.morphologyEx(((alpha > .35) & (own < 0) & (row > 440)).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
            alpha = alpha * (1 - cv2.GaussianBlur(cv2.dilate(blob, np.ones((25, 25))).astype(np.float32), (0, 0), 2) * (own < 0))
    # only what hangs together with her hair; short marks on the skin are drawing, not hair
    n, lab, st, _ = cv2.connectedComponentsWithStats((alpha > (.55 if depth.THIRD else .35)).astype(np.uint8), connectivity=8)
    good = (st[:, 4] > 60) & (np.maximum(st[:, 2], st[:, 3]) > 26)
    by_cloth = np.bincount(lab.ravel(), (cv2.dilate(cloth, np.ones((25, 25))) > 0).ravel(), n) > .3 * st[:, 4]
    good &= ~(by_cloth & (np.maximum(st[:, 2], st[:, 3]) < 420))      # ink from the edge of the drawn collar and shoulders: her body has its own, and this would turn with her head
    if depth.THIRD:                                                  # and it starts from her hair: no crumbs in the air
        good &= (np.bincount(lab.ravel(), (cv2.dilate(mass.astype(np.uint8), np.ones((7, 7))) > 0).ravel(), n) > 12) & (st[:, 4] > 220)
    good[0] = False
    alpha *= cv2.dilate(good[lab].astype(np.uint8), np.ones((3, 3)))
    if not 110 < look < 250:                                         # solid black wedges down there are the shade inside the drawn collar
        blob = cv2.morphologyEx((alpha > .35).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        blob[(np.arange(TALL)[:, None] < 670) | (distance_transform_edt(name != 'throat') > 34)] = 0
        alpha *= 1 - cv2.dilate(blob, np.ones((9, 9)))
    # how near: on the sculpt just clear of it, elsewhere as near as the outline it hangs beside
    z = near_[near[0], near[1]]
    out = cv2.GaussianBlur(np.where(own < 0, z, 0).astype(np.float32), (0, 0), 25) / (cv2.GaussianBlur((own < 0).astype(np.float32), (0, 0), 25) + 1e-3)
    z = np.where(own < 0, out, z + 11).astype(np.float32)
    z = cv2.GaussianBlur(cv2.dilate(z, np.ones((9, 9))), (0, 0), 3)
    gy, gx = np.mgrid[0:TALL:CELL, 0:WIDE:CELL]
    h, w = gy.shape
    i = np.arange(h * w).reshape(h, w)
    full = cv2.dilate((alpha > .03).astype(np.uint8), np.ones((3, 3)))
    use = np.array([[full[y:y + CELL + 1, x:x + CELL + 1].any() for x in gx[0, :-1]] for y in gy[:-1, 0]])
    p, q, r, s = (k[use] for k in (i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]))
    F = np.r_[np.c_[p, r, q], np.c_[q, r, s]]
    px = np.c_[gx.ravel(), gy.ravel()].astype(float)
    Z = z[gy, gx].ravel()[:, None]
    P = Z * R[2] + np.array([0, MID[1], 0]) * [0, 1, 0]
    for _ in range(14):
        miss = px - project(c, P, dc, yc)
        P = P + miss[:, :1] / c[4] * R[0] + miss[:, 1:] / c[4] * R[1]
    keep, F = np.unique(F, return_inverse=True)
    P, px = P[keep], px[keep]
    if flip:
        P[:, 0] = 2 * CENTER - P[:, 0]
    paint = np.where((alpha > .03)[..., None], np.minimum(rgb, 105), 0)
    tex = np.dstack([paint, alpha * 255]).astype(np.uint8)
    return dict(name='layer', look=float(look), V=P, F=F.reshape(-1, 3), T=np.c_[px, 0 * px[:, :1]], tex=tex)


def cheek(f):
    """Turned away from the front her face wears the drawing nearest to that direction, whole. The head-on drawing can't show brow, eye and jaw from there."""
    cam, dc, yc = cameras()
    c = cam[f - 1]
    parts = [q for q in np.load(FACE / 'parts.npy', allow_pickle=True) if q['name'] != 'locks'] + list(np.load(FACE / 'shirt.npy', allow_pickle=True))
    R = frame(c)
    up = 2
    h, w = 820 * up, WIDE * up
    near_, own, img = np.full((h, w), -1e9), np.full((h, w), -1), np.zeros((h, w, 3))
    for i, q in enumerate(parts):
        uv = project(c, q['V'], dc, yc) * up
        fill(uv[:, 0], uv[:, 1], (q['V'] @ R.T)[:, 2], q['F'].astype(np.int64), q['V'], h, w, near_, img, own, i)
    near_, own, img = near_[::up, ::up], own[::up, ::up], img[::up, ::up]
    name = np.array([q['name'] for q in parts] + [''])[own]
    a, e, _ = angles(img - MID)
    a = a * np.sign(np.sin(c[0]))
    art = cv2.imread(str(depth.OLD / f'fq/{f:04d}.png'), -1)[:820].astype(np.float32)
    face = np.isin(name, ('skin', 'eye', 'lid', 'mouth', 'hair', 'throat'))
    # how squarely it is seen: from depth alone
    gy, gx = np.gradient(cv2.GaussianBlur(np.where(own < 0, near_[own >= 0].min(), near_).astype(np.float32), (0, 0), 2))
    square = 1 / np.sqrt(1 + gx ** 2 + gy ** 2)
    neck = step(585, 615, img[..., 1])
    alpha = face * step(.02, .1, square) * np.maximum(step(78, 58, a), neck * step(125, 100, a)) * step(-46, -34, e) * step(-70, -50, a)
    hue = cv2.GaussianBlur(art[..., :3], (0, 0), 3)
    cloth = (hue[..., 2] < 1.12 * hue[..., 0]) & (hue.mean(-1) > 34) & (img[..., 1] > 640)
    alpha = alpha * (1 - cv2.GaussianBlur(cv2.dilate(cloth.astype(np.float32), np.ones((13, 13))), (0, 0), 3))
    ok = distance_transform_edt(art[..., 3] > 250)                   # where the sculpt goes past her drawn outline, the skin just inside it goes on
    ni, nj = distance_transform_edt(ok < 6, return_indices=True, return_distances=False)
    art[..., :3] = np.where((ok < 3)[..., None], art[ni, nj][..., :3], art[..., :3])
    alpha = alpha * step(26, 14, distance_transform_edt(ok == 0))
    alpha = alpha * (name != 'ear')
    alpha = np.minimum(cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 3), face)
    alpha = alpha * step(752, 700, img[..., 1])                      # down on her chest it gives way to the front drawing, which her chest wears
    if depth.THIRD:                                                  # her hair was long and loose there: down her neck it stops now
        alpha = alpha * (1 - step(556, 584, img[..., 1]) * step(46, 58, a))
        gray = (name == 'hair') & (art[..., :3].mean(-1) > 78) & (art[..., 2] < 1.15 * art[..., 0])          # the page behind her old outline
        alpha = alpha * (1 - cv2.GaussianBlur(cv2.dilate(gray.astype(np.float32), np.ones((9, 9))), (0, 0), 3)) * np.where(name == 'hair', step(-36, -26, e), 1)
    z = np.where(own >= 0, near_, np.nan)
    ij = np.mgrid[0:820:4, 0:WIDE:4]
    gy, gx = ij
    good = own[gy, gx] >= 0
    i = np.arange(gy.size).reshape(gy.shape)
    Z = z[gy, gx]
    q4 = [np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, :-1], np.s_[1:, 1:]]
    zz = np.stack([Z[k] for k in q4])
    use = np.stack([good[k] for k in q4]).all(0) & (np.nan_to_num(np.ptp(zz, axis=0), nan=999) < 70) & (np.stack([alpha[gy, gx][k] for k in q4]).max(0) > .02)
    p, q, r, s = (i[k][use] for k in q4)
    F = np.r_[np.c_[p, r, q], np.c_[q, r, s]]
    P, px = img[gy, gx].reshape(-1, 3) + R[2] * 3.5, np.c_[gx.ravel(), gy.ravel()].astype(float)
    keep, F = np.unique(F, return_inverse=True)
    tex = np.dstack([art[..., :3], alpha * 255]).clip(0, 255).astype(np.uint8)
    return dict(name='layer', side=True, look=float(np.degrees(c[0]) % 360), V=P[keep], F=F.reshape(-1, 3), T=np.c_[px[keep], 0 * px[keep][:, :1]], tex=tex)


BACKLINE = {59: [(604, 624), (636, 692), (691, 778), (754, 860), (784, 900)], 68: [(598, 621), (632, 715), (692, 794), (770, 923)], 77: [(590, 622), (614, 716), (661, 787), (720, 869), (753, 935)],
            86: [(591, 624), (611, 716), (644, 787), (685, 869), (722, 935)], 96: [(597, 633), (609, 716), (627, 775), (648, 805), (680, 869), (706, 920)]}


def scraps(q):
    """From her left the drawn edge of her back came along with the hanging hair: traced by eye in those five drawings and taken out."""
    line = None if q.get('side') else BACKLINE.get(round(q['look']))
    if line:
        m = np.zeros(q['tex'].shape[:2], np.uint8)
        cv2.polylines(m, [np.array(line)], False, 1, 34)
        cv2.polylines(m, [np.array(line[1:]) - [26, 0]], False, 1, 34)
        gone = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1)
        q['tex'][..., 3] = (q['tex'][..., 3] * (1 - gone)).astype(np.uint8)


if __name__ == '__main__':
    cut(0)
    with Pool(4) as pool:
        out = pool.map(cut, LOOKS, chunksize=2)
    turn = np.degrees(cameras()[0][:231, 0])
    with Pool(4) as pool:
        out += pool.map(cheek, [int(np.argmin(np.abs(turn - t))) + 1 for t in (29, 34, 39, 45, 51, 57, 66, 75, 85, 95, 106, 118, 130, 230, 241, 252, 262, 272, 281, 288, 295, 303, 311)])
    print(len(out), 'pieces,', sum(len(q['F']) for q in out), 'triangles, about', sum(len(q['F']) for q in out) // 24, 'seen at a time')
    for q in out:
        scraps(q)
    np.save(FACE / 'layers.npy', np.array(out, object), allow_pickle=True)
