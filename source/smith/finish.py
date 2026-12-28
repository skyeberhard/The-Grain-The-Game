"""finish.py: the new Herrin from ship.py, with what the drawing doesn't have or a flat picture can't do.

Book: apron mostly burned to holes [ch02], right forearm half as big again as the left [ch02], fingers that don't all bend [ch05],
split thumbnail [ch08], burn on the heel of the right hand [ch09]. The drawing has equal forearms and only some holes.

    python3 finish.py OUTDIR       writes herrin.bin, his pictures and herrin.json"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'refine')]
FORGE = Path('/home/user/forge')
import body as packed                                   # noqa: E402

packed.PACKED = FORGE / 'walk/body'
import herrin as old                                    # noqa: E402
import herrin_hands as hh                               # noqa: E402
from ink import INK, lay, line, noise, shape            # noqa: E402

sys.path[:0] = [str(HERE), str(HERE.parent / 'rig'), str(FORGE / 'walk')]
import expressions                                      # noqa: E402
import body3                                            # noqa: E402

AT = json.loads((packed.PACKED / 'herrin-at.json').read_text())
FREE = 2102                                             # the sheet is empty from this row down
# the torn hem and side edges, traced off the drawing, in pixels of the apron's picture times 1.6
EDGE = [(5, -20), (15, 60), (35, 180), (55, 300), (66, 400), (62, 535), (60, 690), (78, 730), (95, 685), (110, 700), (125, 680), (140, 690), (160, 650), (180, 690), (205, 770),
        (222, 810), (235, 760), (240, 680), (250, 650), (275, 655), (295, 690), (300, 745), (318, 790), (325, 825), (340, 820), (350, 800), (370, 790),
        (385, 750), (390, 730), (405, 715), (420, 770), (440, 815), (445, 780), (480, 785), (520, 800), (560, 800), (590, 830), (615, 875), (625, 820),
        (640, 800), (660, 790), (675, 770), (690, 740), (710, 750), (715, 800), (735, 800), (745, 760), (765, 770), (772, 820), (790, 832), (805, 800),
        (820, 750), (845, 740), (865, 780), (880, 760), (895, 795), (915, 825), (920, 860), (930, 800), (935, 700), (945, 690), (960, 710), (990, 690),
        (1015, 700), (1040, 690), (1070, 735), (1080, 690), (1080, 260), (1112, 180), (1150, 60), (1150, -20)]
# clusters of extra holes: middle, half width, half height, in the apron's own pixels
HOLES = [(345, 400, 66, 60), (262, 420, 40, 60), (590, 330, 40, 70), (410, 60, 70, 40), (255, 40, 60, 38), (345, 235, 40, 46), (500, 385, 46, 56),
         (430, 215, 46, 46), (650, 70, 30, 34), (110, 80, 30, 34)]
RAG = (195, 95, 112, 236)
BIB = (110, 196, 320, 214)                              # flat front of the bib on the trunk's picture
BIB_EDGE = [(120, 206), (160, 200), (215, 208), (272, 213), (330, 208), (385, 202), (418, 208), (422, 300), (424, 404), (112, 404), (116, 300)]
BIB_HOLES = [(230, 262, 62, 34), (306, 306, 48, 50), (170, 366, 46, 36), (262, 372, 50, 30), (380, 262, 30, 44), (380, 372, 34, 32), (140, 262, 22, 34)]


def black(img, least=60):
    """The holes he was drawn with: solid black, with no line work in them."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    d = (cv2.GaussianBlur(img, (0, 0), .7).max(2) < 25).astype(np.uint8)
    core = cv2.morphologyEx(d, cv2.MORPH_OPEN, k)
    lab, n = ndi.label(core)
    size = np.r_[0, ndi.sum(core, lab, range(1, n + 1))]
    return cv2.dilate((size[lab] > least).astype(np.uint8), np.ones((3, 3), np.uint8)) & d > 0


def near(img, d, wide=3):
    """Continue the leather's own colors a little way into the gap, so no other color bleeds in along the cut."""
    out = d > -wide
    i = ndi.distance_transform_edt(out, return_distances=False, return_indices=True)
    soft = d > 0
    img[soft] = img[i[0], i[1]][soft] * .5


def char(img, d, seed):
    """Burned edge the way his drawing has it: a scorched band, then crumbs of pale ash along the lip, not a line all the way round."""
    lay(img, np.clip((d + 9 + 5 * noise(d.shape, 12, seed)) / 1.5, 0, 1), [20, 15, 13], .72)
    speck = noise(d.shape, 1.7, seed + 1) * .8 + noise(d.shape, 9, seed + 2) * .6
    lay(img, ((d > -5.5 - 3 * noise(d.shape, 7, seed + 3)) & (d < -1.4) & (speck > .16)).astype(np.float32), [100, 74, 52], .9)


def sound(d):
    """Leather that could hang there: no pinpricks, no threads, no crumbs held up by nothing. Seen from the side those broke up into dashes."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((d > 0).astype(np.uint8))
    hole = np.isin(lab, 1 + np.where(st[1:, 4] > 260)[0])
    solid = cv2.morphologyEx((~hole).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    solid = cv2.dilate(solid, np.ones((5, 5), np.uint8)) & ~hole                     # points keep their points
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.erode(solid, np.ones((5, 5), np.uint8)))     # what hangs by less than five pixels falls
    held = cv2.dilate((lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8), np.ones((9, 9), np.uint8)) & solid
    return old.tidy(old.distance(held == 0))


def apron(skin, alpha):
    x, y, w, h = AT['apron']
    img = skin[y:y + h, x:x + w]
    leather = shape((h, w), np.array(EDGE) / 1.6) > .5
    drawn = black(img)
    drawn[:, :96] = drawn[:, 590:] = False                     # at his sides the black is a deep fold, not a hole
    drawn |= ~leather
    fresh = old.burn((h, w), [(a, b, c * 1.2, e * 1.2) for a, b, c, e in HOLES], 11, 13)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    rx, ry, rw, rh = RAG
    keep = np.clip(1 - np.maximum(np.abs(xx - rx - rw / 2) / (rw / 2 + 6), np.abs(yy - ry - rh / 2) / (rh / 2 + 6)), -.3, .3) * 80
    fresh = np.minimum(fresh, -keep)
    fresh = np.where(yy < 14, np.minimum(fresh, -14), fresh)
    drawn &= ~(keep > 4)
    drawn[:6] = False
    d = old.tidy(np.maximum(old.distance(drawn), fresh))
    d = sound(d)
    own = old.distance(drawn)
    char(img, np.where(own > fresh - 3, -99, d), 21)      # the drawn holes have their own burned rims
    near(img, d)
    lay(img, ((d > -2.2) & (d < 0)).astype(np.float32), INK, .9)
    alpha[y:y + h, x:x + w] = np.clip(.5 - d * .5, 0, 1) * 255
    print('apron open: %.2f of the leather' % ((d > 0) & leather).sum().__truediv__(leather.sum()))


def bib(body, skin, alpha):
    """The top of the apron becomes a second layer just off his chest, with real holes, and his vest is drawn underneath."""
    x, y, w, h = BIB
    x0, y0 = AT['trunk'][:2]
    X, Y = x + x0, y + y0
    under = skin[Y:Y + h, X:X + w]
    img = under.copy()
    whole = shape((h, w), np.subtract(BIB_EDGE, (x, y)))
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    d = old.burn((h, w), np.subtract(BIB_HOLES, (x, y, 0, 0)), 37, 11)
    own = old.distance(black(img, 30))
    tabs = np.minimum(np.hypot((xx - (152 - x)) / 26, (yy - (216 - y)) / 30), np.hypot((xx - (388 - x)) / 26, (yy - (216 - y)) / 30))
    d = np.where((tabs < 1) | (yy < 24) | (yy > h - 16) | (whole < .5), np.minimum(d, -12), d)
    d = np.where(old.distance(whole < .5) > -10, np.minimum(d, -6), d)
    both = old.tidy(np.maximum(d, own))
    char(img, np.where(own > d - 3, -99, both), 41)
    lay(img, ((both > -2.2) & (both < 0)).astype(np.float32), INK, .9)
    near(img, both)
    solid = np.minimum(whole, np.clip(.5 - both * .5, 0, 1))
    # vest: his own drawn vest from just above, in the leather's shade
    base = np.float32([34, 33, 32])
    vest = np.ones_like(under) * base
    for px, py, bend, k in ((40, 20, 9, 120), (84, 10, -8, 150), (120, 60, 12, 110), (210, 10, -10, 150), (246, 70, 9, 120), (284, 20, -7, 130)):
        fold = [(px, py), (px + bend, py + k * .5), (px + bend * .3, py + k)]
        lay(vest, shape((h, w), [*fold, (px + bend * .3 + 9, py + k * .9), (px + bend + 12, py + k * .5)]), base * .55)
        lay(vest, line((h, w), fold, 1.8), INK)
    lay(vest, line((h, w), [(163, 0), (164, h)], 2.4), INK)
    for by in (30, 82, 134, 186):
        t = np.linspace(0, 2 * np.pi, 16)
        lay(vest, shape((h, w), np.stack([174 + 5 * np.cos(t), by + 5 * np.sin(t)], 1)), INK)
        lay(vest, shape((h, w), np.stack([173.5 + 3.4 * np.cos(t), by - .6 + 3.4 * np.sin(t)], 1)), [84, 72, 58])
    lay(vest, (ndi.shift(solid, (7, 5), order=1, mode='nearest') > .5).astype(np.float32), base * .36)
    m = np.clip(-old.distance(whole < .5) / 3 - 2, 0, 1)[..., None]
    under[...] = under * (1 - m) + vest * m
    tx, ty = 760, FREE + 60
    alpha[ty - 60:ty + h + 60, tx - 60:tx + w + 60] = 0
    skin[ty:ty + h, tx:tx + w] = img
    alpha[ty:ty + h, tx:tx + w] = solid * 255
    start, count = body.meta['range']['trunk']
    faces = body.index[start:start + count].reshape(-1, 3)
    uv = body.uv[faces]
    inside = ((uv > [X, Y]) & (uv < [X + w, Y + h])).all(2).any(1) & (np.ptp(uv, axis=1).max(1) < 60)
    k, faces = np.unique(faces[inside], return_inverse=True)
    lift = np.clip(np.interp(body.uv[k, 1], [Y, Y + 20, Y + h - 24, Y + h - 4], [.8, 4, 4, .8]), 0, np.interp(np.abs(body.uv[k, 0] - X - w / 2), [w / 2 - 40, w / 2 - 6], [4, .8]))
    body.layer('bib', k, faces.reshape(-1, 3), body.pos[k] + body.normal[k] * lift[:, None], body.uv[k] - [X, Y] + [tx, ty], 201)


def shade(skin):
    """Where the apron covers him, trousers and hips are in its shadow; the front of the hips was never drawn."""
    x, y, w, h = AT['trunk']
    img = skin[y:y + h, x:x + w]
    m = np.zeros((h, w), np.float32)
    m[424:, :575] = 1
    m[424:, 1012:] = 1
    old.plain(skin, (x, y, w, h), np.float32([50, 42, 38]), m, 53)
    lay(img, cv2.GaussianBlur(m, (0, 0), 6), [24, 19, 18], .6)
    unseen = np.load(FORGE / 'rig/herrin/unseen.npz')
    for n in ('L leg', 'R leg'):
        x, y, w, h = AT[n]
        img = skin[y:y + h, x:x + w]
        gap = cv2.dilate(unseen[n].astype(np.uint8), np.ones((9, 9), np.uint8))
        tone = cv2.GaussianBlur(img, (0, 0), 45) * .95                # nobody drew the inside of his legs: plain cloth with a few folds
        old.plain(skin, (x, y, w, h), tone, gap, 60 + (n[0] == 'R'))
        th = np.arange(w) / w * 360                                # 90 is straight ahead
        front = np.clip((100 - np.abs(th - 90)) / 10, 0, 1)[None]
        # cloth: the drawn trouser below the hem, turned round and carried up
        k, cut = 165, 392
        sheet = img.copy()
        for r0 in range(cut - k, -k, -k):
            a = img[cut + 8:cut + 8 + k][::-1, ::-1] if (cut - r0) // k % 2 else img[cut + 8:cut + 8 + k]
            lo = max(r0, 0)
            sheet[lo:r0 + k] = a[lo - r0:]
        down = np.clip((cut - np.arange(h)) / 10, 0, 1)[:, None]
        a = (front * down)[..., None]
        img[...] = img * (1 - a) + sheet * a
        # the leather's own torn shape, thrown a little lower as a hard-edged shadow
        P = PLACE[n]
        P = cv2.resize(np.concatenate([P, P[:, :1]], 1).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        ax, ay, aw, ah = AT['apron']
        leather = shape((ah, aw), np.array(EDGE) / 1.6)
        phi = np.degrees(np.arctan2(P[..., 0], P[..., 2] + 10))
        u, v = (phi + 104) / 208 * (aw - 1), (P[..., 1] + 24 - 444) / 408 * (ah - 1)
        dark = cv2.remap(leather, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderValue=0) * (np.abs(phi) < 103)
        lay(img, (dark > .5).astype(np.float32), [19, 15, 14], .5)


def bare_arms(skin):
    """Inside of the arm, and what the rolled cuff hides: nobody drew them, and they show when the hammer goes up. The drawn skin,
    turned round, goes there."""
    unseen = np.load(FORGE / 'rig/herrin/unseen.npz')
    for n in ('L arm', 'R arm'):
        x, y, w, h = AT[n]
        img = skin[y:y + h, x:x + w]
        top, start = int(h * .535), int(h * .715)
        gone = unseen[n].copy()
        gone[top:start] = True
        gone[:top] = False
        k = h - start - 8
        good = img[start:start + k].copy()
        seen = ~unseen[n][start:start + k]
        # best run of columns: the most ink
        detail = cv2.blur((np.abs(good - cv2.GaussianBlur(good, (0, 0), 3)).max(2) * seen).astype(np.float32).mean(0)[None], (121, 1))[0]
        c = int(np.argmax(detail[60:w - 60])) + 60
        strip = good[:, c - 60:c + 60]
        tile = np.concatenate([strip, strip[:, ::-1]], 1)
        wide = np.tile(tile, (1, w // 240 + 2, 1))[:, :w]
        sheet = np.empty_like(img)
        for r0 in range(start, -k, -k):                               # upwards, every other one upside down
            a = wide if (start - r0) // k % 2 == 0 else wide[::-1]
            lo = max(r0, 0)
            sheet[lo:r0 + k] = a[lo - r0:]
        sheet[start + k:] = wide[-1]
        m = cv2.GaussianBlur(cv2.dilate(gone.astype(np.float32), np.ones((7, 7))), (0, 0), 4)
        m[:top] = 0
        around = cv2.GaussianBlur(img, (0, 0), 30) / np.maximum(cv2.GaussianBlur(sheet, (0, 0), 30), 1)
        sheet = sheet * np.clip(around.mean(2, keepdims=True), .72, 1.05)
        img[...] = img * (1 - m[..., None]) + sheet * m[..., None]


def wrists(skin):
    """The last rows of each arm are where drawn hand and drawn arm meet; the modelled hand starts there, so skin from just above carries on."""
    for n in ('L arm', 'R arm'):
        x, y, w, h = AT[n]
        img = skin[y:y + h, x:x + w]
        img[h - 30:] = img[h - 60:h - 30][::-1]


# the backs of his hands as the turning clip draws them from each side: the same spots on the hand's chart and in the clip
CHART = [(64.5, 60), (48.5, 61), (32.5, 61), (18, 60), (67, 90), (49.5, 95), (32.3, 94), (17, 89), (54, 8), (20, 8), (54, -10), (22, -10), (64, 34), (15, 34)]
DRAWN = {'L': (90, 0, [(132, 738), (166, 740), (200, 733), (230, 717), (122, 787), (150, 806), (183, 816), (215, 806), (181, 612), (247, 622), (196, 577), (262, 590), (146, 676), (243, 672)]),
         'R': (270, 500, [(782, 712), (752, 720), (718, 731), (684, 728), (793, 785), (766, 802), (731, 803), (692, 784), (735, 608), (664, 620), (722, 575), (644, 588), (768, 662), (668, 676)])}


def drawn_back(side):
    from scipy.interpolate import RBFInterpolator
    a, x0, pts = DRAWN[side]
    j = int(np.argmin(np.abs((body3.T - a + 180) % 360 - 180)))
    pic = cv2.imread(str(FORGE / f'up8/{int(body3.F[j]):04d}.png'))[..., ::-1].astype(np.float32)
    to = np.array([(260 + (x - x0) * .52, 500 + (y - 500) * .52) for x, y in pts])
    yy, xx = np.mgrid[:460, :346]
    at = np.stack([(xx.ravel() - hh.BACK[0]) / 3, (yy.ravel() - hh.BACK[1]) / 3 - 10], 1)
    q = RBFInterpolator(np.array(CHART, float), to, kernel='thin_plate_spline', smoothing=2.)(at).reshape(460, 346, 2).astype(np.float32)
    img = cv2.remap(pic, q[..., 0], q[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    img = img + 1.1 * (img - cv2.GaussianBlur(img, (0, 0), 3.2))          # the clip is soft here
    skin_ = (img[..., 0] - img[..., 2] > 22) & (img.max(2) > 60)
    good = cv2.erode(cv2.morphologyEx(skin_.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), np.ones((9, 9), np.uint8))
    y = at.reshape(460, 346, 2)[..., 1]
    return img.clip(0, 255), cv2.GaussianBlur(good.astype(np.float32), (0, 0), 3) * np.clip((92 - y) / 7, 0, 1)


def hatch(img, box, seed, count, ink=(34, 22, 18), much=.55):
    """Short strokes the way his arms are shaded."""
    x0, y0, x1, y1 = box
    rng = np.random.default_rng(seed)
    m = np.zeros(img.shape[:2], np.float32)
    for _ in range(count):
        x, y, k, a = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(7, 19), rng.normal(1.45, .28)
        dx, dy = np.cos(a) * k, np.sin(a) * k
        cv2.polylines(m, [np.int32(np.array([(x, y), (x + dx * .5 + 1.2, y + dy * .5), (x + dx, y + dy)]) * 16)], False, float(rng.uniform(.5, 1)), 1 if rng.random() < .7 else 2, cv2.LINE_AA, 4)
    lay(img, m.clip(0, 1), ink, much)


def scar(img):
    """The burn across the heel of his right hand [ch09]. On the palm side only and thinning out at both ends, so it no longer reads as a band round his wrist."""
    s = np.linspace(0, 1, 40)
    mid = np.stack([8 + 50 * s, 25 - 9 * s + 2.2 * np.sin(s * 5)], 1)
    wob = noise((2, 40), 3, 77)
    for grow, color in ((1.7, [92, 42, 32]), (0, [138, 106, 88]), (-1.5, [152, 122, 104])):
        half = (3.4 + grow) * np.sin(np.pi * np.clip(s * .94 + .03, 0, 1)) ** .6 + .8 * wob
        half = np.maximum(half, 0)
        up, dn = mid - np.stack([0 * s, half[0]], 1), mid + np.stack([0 * s, half[1]], 1)
        lay(img, shape(img.shape[:2], hh.on(hh.PALM, np.concatenate([up, dn[::-1]]))), color, .92)


def hands(body, skin):
    x, y = AT['handback'][:2]
    first = packed.Body.__new__(packed.Body)                       # noqa: F841
    tile = (x - 4, y - 4 + OFF, 692, 460)
    hh.TILE, own = tile, (0 - tile[0], FREE - tile[1])
    sheet = skin.copy()
    # herrin_hands puts the right hand's copy beside the left; here it goes into the empty rows instead
    wide = np.zeros((460, 692 * 2, 3), np.float32)
    wide[:, :692] = sheet[tile[1]:tile[1] + 460, tile[0]:tile[0] + 692]
    hh.TILE = (0, 0, 692, 460)
    hh.burn_bar = lambda img: None                                    # scar() draws it instead
    hh.skins(wide)
    arm = AT['L arm']
    bare = skin[arm[1] + int(arm[3] * .72):arm[1] + arm[3] - 20, arm[0]:arm[0] + arm[2]].reshape(-1, 3)
    now = wide[60:440, 30:230].reshape(-1, 3)
    now = now[now.max(1) > 90]
    want = np.percentile(bare[bare.max(1) > 45], 80, 0)
    gain = want / np.median(now, 0)
    print('hands toned by', gain.round(2))
    wide = wide * gain
    mid = want * .8
    wide = np.clip(mid + (wide - mid) * 1.12, 4, 255)
    for k, side in enumerate('LR'):
        half = wide[:, 692 * k:692 * k + 346]
        drawn, m = drawn_back(side)
        drawn = drawn * (want / np.percentile(drawn[(m > .9)], 74, 0))
        half[...] = half * (1 - m[..., None]) + drawn * m[..., None]
        hatch(half, (20, 300, 240, 400), 3 + k, 60, much=.4)
        palm = wide[:, 692 * k + 348:692 * k + 684]
        hatch(palm, (10, 30, 260, 400), 13 + k, 170, much=.42)
        for x, y, r_ in hh.FINGERS:                                   # shaded side of each finger
            pts = [((x[i] - r_[i] * .75) * 3, (y[i] + 10) * 3) for i in range(4)]
            lay(half, cv2.GaussianBlur(line(half.shape[:2], np.add(pts, hh.BACK), 3.), (0, 0), .7), INK, .5)
    scar(wide[:, 692:])
    skin[tile[1]:tile[1] + 440, tile[0] + 2:tile[0] + 684] = wide[:440, 2:684]
    skin[FREE:FREE + 458, 0:692] = wide[:458, 692:]
    hh.thicken(body, 'L', .12, .10, tile)
    hh.thicken(body, 'R', .19, .14, tile)
    body.uv[body.verts('R hand')] += own


def forearms(body):
    """Drawn alike, and close to that here. The book has the hammer arm half as big again [ch02]; Skylar, 2026-12-28: "I don't think it'd be
    noticeable". So the right is only a little fuller. Don't put it back."""
    for n, s, g in (('L', 1, 0.), ('R', -1, .07)):
        el, wr = body3.side('el', s), body3.side('wr', s)
        ln = np.linalg.norm(wr - el)
        bone = (wr - el) / ln
        for name in (n + ' arm', n + ' cuff'):
            k = body.verts(name)
            t = (body.pos[k] - el) @ bone / ln
            if name.endswith('cuff'):
                grow = np.interp(t, [-.45, -.15, .1], [.45, .85, 1.0])
            else:
                grow = np.interp(t, [-.8, -.4, 0, .18, .55, .8, 1.0, 1.1], [0, .30, .85, 1, 1, .75, .35, .15])
            axis = el + np.outer(t * ln, bone)
            body.pos[k] += (body.pos[k] - axis) * (grow * g * np.where(t < 0, .6, 1))[:, None]


def chart_offset():
    """How far the hand's picture sits from where herrin_hands.py expects it, from the first Herrin's own packed hand."""
    a, b = packed.Body('herrin'), None
    packed.PACKED, keep = HERE.parent / 'walk/body', packed.PACKED
    b = packed.Body('herrin')
    packed.PACKED = keep
    m = lambda q: q.uv[q.verts('L hand')].min(0)
    first = m(b) - (648, 1472)
    return m(a) - (AT['handback'][0] - 4, AT['handback'][1] - 4) - first


def places():
    import parts
    return {p['name']: p['P'] for p in parts.build() if 'leg' in p['name']}


def main(out):
    global OFF, PLACE
    PLACE = places()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    off = chart_offset()
    print('hand chart off by', off.round(1))
    OFF = int(round(off[1]))
    body = packed.Body('herrin')
    skin = np.array(Image.open(packed.PACKED / 'herrin-skin.webp').convert('RGB')).astype(np.float32)
    alpha = np.full(skin.shape[:2], 255, np.float32)
    shade(skin)
    apron(skin, alpha)
    bib(body, skin, alpha)
    bare_arms(skin)
    wrists(skin)
    hands(body, skin)
    forearms(body)
    old.stiff(body, 'R', 0, .45, .75)
    old.stiff(body, 'L', 3, .70, .90)
    old.stiff(body, 'L', 2, .25, .60)
    skin = (skin * TONE).clip(0, 255).round().astype(np.uint8)
    heads = np.array(Image.open(FORGE / 'heads.png'))
    heads[..., :3] = (heads[..., :3] * TONE).clip(0, 255)
    Image.fromarray(np.dstack([skin, alpha.astype(np.uint8)])).save(out / 'herrin-skin.webp', quality=90, method=4, exact=True)
    Image.fromarray(heads).save(out / 'herrin-head.webp', quality=88, method=4, exact=True)
    moving = expressions.main(heads, out)
    blob, meta = body.pack()
    (out / 'herrin.bin').write_bytes(blob)
    face = json.loads((FORGE / 'heads.json').read_text())
    meta.update({k: face[k] for k in ('heads', 'cell', 'sheet', 'pane')}, dc=face['lens'][0], yc=face['lens'][1], holes=True, skirt=1e4,
                bin='herrin.bin', skin='herrin-skin.webp', faces='herrin-head.webp', **moving)
    (out / 'herrin.json').write_text(json.dumps(meta))
    print({f.name: f'{f.stat().st_size // 1024} KB' for f in out.glob('herrin*')})


TONE, OFF, PLACE = 1.0, 0, {}
if __name__ == '__main__':
    main(sys.argv[1])
