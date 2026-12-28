"""paint.py: his drawings wrapped onto the sculpt. Writes face/paint.png, one picture of his whole head seen from its middle: every part of the sculpt takes its color from the direction it lies in, so the shape can change and the paint still fits.

The front is the head-on drawing alone. Going round from there, each next drawing is slid into line with what is already painted before it is added, so lines carry on instead of doubling."""
import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter

import sculpt
from depth import project
from flow import TOP, above
from skin import FACE, MID, angles

W, H = 2048, 1024
STEP = 20                                                           # degrees between the drawings used


def grid(w=W, h=H):
    e, a = np.meshgrid((np.arange(h) + .5) * 180 / h - 90, (np.arange(w) + .5) * 360 / w - 180, indexing='ij')
    ra, re = np.radians(a), np.radians(e)
    return a, e, np.stack([np.cos(re) * np.sin(ra), np.sin(re), np.cos(re) * np.cos(ra)], -1)


def surface(m):
    """Where his outside is in every direction: the face as sculpted, his hair and beard as one smooth mass."""
    a, e, U = grid(W // 2, H // 2)
    flat = MID + U.reshape(-1, 3)
    skin = np.load(FACE / 'parts.npy', allow_pickle=True)[0]['V']
    sa, se, sr = angles(skin - MID)
    near = np.abs(sa) < 100
    face = LinearNDInterpolator(np.c_[sa[near], se[near]], sr[near])(np.c_[a.ravel(), e.ravel()]).reshape(a.shape)
    full = m.at(m.R, flat).reshape(a.shape)
    grown = m.at(gaussian_filter((m.hair | m.beard).astype(float), 1.5, mode=('nearest', 'wrap')), flat).reshape(a.shape)
    in_face = sculpt.step(90, 74, np.abs(a)) * sculpt.step(-48, -40, e) * sculpt.step(50, 40, e)
    k = np.where(np.isfinite(face), in_face * (1 - sculpt.step(.3, .7, grown)), 0)
    R = np.where(k > 0, np.nan_to_num(face), 0) * k + full * (1 - k)
    R = cv2.resize(R.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return R


def spread(q, known, s):
    """Carry a measured slide out past where it was measured, dying away."""
    k = gaussian_filter(known, s, mode=('nearest', 'wrap'))
    return np.stack([gaussian_filter(q[..., i] * known, s, mode=('nearest', 'wrap')) / (k + .02) for i in range(2)], -1)


def reflect(color, bad, soft=1.5):
    """Fill a patch with what lies across its edge, turned over like a reflection, so the brushwork carries on into it."""
    pad = W // 4
    wide = lambda q: np.concatenate([q[:, -pad:], q, q[:, :pad]], 1)
    b = wide(bad).astype(np.uint8)
    far, near = distance_transform_edt(b, return_indices=True)
    i, j = np.mgrid[:b.shape[0], :b.shape[1]]
    ni, nj = 2 * near[0] - i, 2 * near[1] - j
    for _ in range(4):                                               # a deep patch can land in another bad spot
        ni, nj = np.clip(ni, 0, b.shape[0] - 1), np.clip(nj, 0, b.shape[1] - 1)
        still = b[ni, nj] > 0
        ti, tj = near[0][ni, nj], near[1][ni, nj]
        ni, nj = np.where(still, 2 * ti - ni, ni), np.where(still, 2 * tj - nj, nj)
    ni, nj = np.clip(ni, 0, b.shape[0] - 1), np.clip(nj, 0, b.shape[1] - 1)
    c = wide(color)
    got = c[ni, nj]
    miss = b[ni, nj] > 0
    got[miss] = c[near[0], near[1]][miss]
    t = gaussian_filter(b.astype(float), soft)[..., None]
    return (c * (1 - t) + got * t)[:, pad:-pad]


def split(color, m, a, e):
    """Two pictures that agree wherever his hair meets his skin, so the drawn hairline is the only edge there. The one for hair has no ear or collar in it, the one for skin no collar."""
    q = gaussian_filter(color, (3, 3, 0), mode=('nearest', 'wrap', 'nearest'))
    red = q[..., 2] / (q[..., 0] + 8)
    U = grid()[2]
    look = lambda k, s: m.at(gaussian_filter(k.astype(float), s, mode=('nearest', 'wrap')), MID + U.reshape(-1, 3)).reshape(a.shape)
    R = m.at(m.R, MID + U.reshape(-1, 3)).reshape(a.shape)
    y, z = MID[1] + U[..., 1] * R, MID[2] + U[..., 2] * R
    hole = np.zeros(a.shape, np.uint8)                               # where his ears are drawn; they have paint of their own
    flat = MID + U * R[..., None]
    for sx, (frame, line) in sculpt.EARS.items():
        at = sculpt.seen(frame, flat.reshape(-1, 3))
        hole |= (sculpt.inside(np.array(line, float), at).reshape(a.shape) & (a * sx > 40) & (a * sx < 140)).astype(np.uint8)
    hole = cv2.dilate(hole, np.ones((9, 9), np.uint8)) > 0
    even = lambda k, s, t: gaussian_filter(k.astype(float), s, mode=('nearest', 'wrap')) > t
    deep = look(m.hair, 1.5) > .93                                    # well inside his hair
    bald = even(deep & (red > 1.2) & (e < -24), 5, .22)              # the drawing from above shows a little brow there
    bald |= even((red > 1.15) & (e < -40) & (np.abs(a) < 62), 4, .12)
    hem = np.interp(np.abs(a), [0, 88, 98, 180], [57, 57, 38, 36.5])
    lum = gaussian_filter(color.mean(-1), 7, mode=('nearest', 'wrap'))
    dark = even((lum < 30) & (np.abs(a) < 95) & (e > 26), 5, .4)      # the shadow under his jaw and his coat
    neck = even((red > 1.2) & (((np.abs(a) > 60) & (e > 12)) | ((np.abs(a) > 18) & (e > 36))), 3, .2) | even((red > 1.12) & (np.abs(a) > 26) & (e > 34), 4, .1)
    # behind and below his ears the drawings show neck or shadow where hair hangs: the hair further back, turned over, goes there
    i, j = np.mgrid[:H, :W]
    back = np.sign(a) * (208 - np.abs(a))
    turned = color[i, np.clip(((back + 180) / 360 * W - .5).round().astype(int), 0, W - 1)]
    k = gaussian_filter(((neck | dark | hole) & (np.abs(a) > 82) & (np.abs(a) < 104) & (e > 8)).astype(float), 2)[..., None]
    drawn, color = color, color * (1 - k) + turned * k
    neck, dark = neck & (k[..., 0] < .5), dark & (k[..., 0] < .5)
    fur = reflect(color, bald | hole | neck | dark | (e > hem))
    skin = fur.copy()
    side = (red > 1.22) & (e > 22) & (e < 38) & (np.abs(a) > 78) & (np.abs(a) < 112)
    tone = np.median(drawn[side], 0) * 1.25
    t = np.maximum(sculpt.step(22, 30, e) * sculpt.step(62, 74, np.abs(a)), sculpt.step(50, 58, e))
    t = np.maximum(t, sculpt.step(96, 104, np.abs(a)) * (e > 0))
    keep = np.clip(gaussian_filter(side.astype(float), 6, mode=('nearest', 'wrap')) * 1.6, 0, 1) * ~hole
    t = (np.clip(t, 0, 1) * (1 - np.clip(keep, 0, 1)))[..., None]
    skin = np.where((keep > .02)[..., None], drawn, skin)
    return fur, skin * (1 - t) + tone * t


HEM = (84., 276., 0., 50.)                                           # the part of the map where his hair hangs: from ear to ear round the back, and down to his collar


def hem(color, a, e):
    """The drawn ends of his hair, cut out along their own edge: neck and collar are brown or tan, hair is gray or black."""
    q = gaussian_filter(color, (1, 1, 0), mode=('nearest', 'wrap', 'nearest'))
    skin = (q[..., 2] > 1.14 * q[..., 0] + 6) & (q.max(-1) > 34)
    skin = cv2.morphologyEx(np.roll(skin, W // 2, 1).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    around = np.roll(a, W // 2, 1) % 360
    e = np.roll(e, W // 2, 1)
    from_ear = np.minimum(around, 360 - around)
    low = np.interp(from_ear, [84, 100, 115, 130, 150, 180], [46, 46, 45, 44, 42.5, 42])          # below this it is his collar's own shadow
    ear = (from_ear < np.interp(e, [0, 10, 20, 30, 36], [104, 104, 102, 97, 95])).astype(np.uint8)
    # between the lowest curls the drawing is plain black shadow. Left out, the curls end one by one, as drawn
    shade = np.roll(gaussian_filter(color.max(-1), 1, mode=('nearest', 'wrap')), W // 2, 1) < 24
    shade = cv2.morphologyEx(shade.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    skin = np.maximum(skin, shade * (e > low - 11 + 2 * np.sin(around * .21) + 1.5 * np.sin(around * .53)).astype(np.uint8))
    n, lab = cv2.connectedComponents(1 - np.maximum(np.maximum(skin, (e > low).astype(np.uint8)), ear))
    lab[cv2.morphologyEx((lab > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) == 0] = 0
    lab = cv2.connectedComponents((lab > 0).astype(np.uint8))[1]
    keep = lab == np.bincount(lab[(e > 0) & (e < 25) & (from_ear > 110)]).argmax()          # one piece with the hair above it
    keep = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), .8)
    c0, c1 = int(HEM[0] / 360 * W), int(HEM[1] / 360 * W)
    r0, r1 = int((HEM[2] / 180 + .5) * H), int((HEM[3] / 180 + .5) * H)
    out = np.dstack([np.roll(color, W // 2, 1), keep * 255])
    return np.clip(np.round(out[r0:r1, c0:c1]), 0, 255).astype(np.uint8)


def main():
    m = sculpt.Map()
    a, e, U = grid()
    R = surface(m)
    P = MID + U * R[..., None]
    small = R[::4, ::4]
    du, dv = np.gradient(np.concatenate([P[::4, -8::4], P[::4, ::4], P[::4, :8:4]], 1), axis=1)[:, 2:-2], np.gradient(P[::4, ::4], axis=0)
    n = np.cross(dv, du)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    n *= np.sign((n * U[::4, ::4]).sum(-1))[..., None]
    n = cv2.resize(gaussian_filter(n, (2, 2, 0)).astype(np.float32), (W, H))
    c = np.load(FACE / 'cameras.npz')
    cam, dc, yc = c['cam'], float(c['dc']), float(c['yc'])
    turn = np.degrees(cam[:, 0])
    i, j = np.mgrid[:H, :W].astype(np.float32)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gray = lambda q: cv2.cvtColor(q.astype(np.uint8), cv2.COLOR_BGR2GRAY)

    def view(f):
        im = cv2.imread(str(FACE / f'fq/{f:04d}.png'), -1)
        cm = cam[f - 1]
        uv = project(cm, P, dc, yc).astype(np.float32)
        tex = cv2.remap(im, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
        see = (n[..., 0] * np.sin(cm[0]) + n[..., 2] * np.cos(cm[0]))
        see = np.minimum(see, U[..., 0] * np.sin(cm[0]) + U[..., 2] * np.cos(cm[0]) + .1)
        solid = cv2.remap(cv2.erode((im[..., 3] > 250).astype(np.uint8), np.ones((5, 5))), uv[..., 0], uv[..., 1], cv2.INTER_NEAREST)
        return tex[..., :3], np.where(solid > 0, see, 0)

    def add(color, have, tex, see, lead):
        """lead: how strongly this drawing takes over, by direction."""
        both = (have > .5) & (see > .35)
        if both.sum() > 4000:
            fl = dis.calc(gray(color), gray(np.where((see > .2)[..., None], tex, color)), None)
            fl = np.clip(fl, -40, 40)
            fl = spread(fl, both.astype(np.float32), 14).astype(np.float32)
            tex = cv2.remap(tex, (j + fl[..., 0]) % W, i + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        t = np.where(have > .02, lead, see > .12)[..., None].astype(np.float32)
        color = color * (1 - t) + tex * t
        return color, np.maximum(have, (see > .12) * 1.)

    out = {}
    for way in (1, -1):
        tex, see = view(1)
        color, have = tex.copy(), (see > .25) * 1.
        for s in range(STEP, 181, STEP):
            goal = way * s % 360
            f = int(np.argmin(np.abs(turn - goal))) + 1
            tex, see = view(f)
            # each drawing takes over half way round to it from the last; the head-on one keeps his whole face
            edge = way * (max(s - STEP / 2, 46) if s <= 60 else s - STEP / 2)
            d = way * a - abs(edge)
            lead = sculpt.step(-4, 4, d)
            lead = np.where(see > .1, lead, 0) if s < 180 else np.where(see > .3, lead, 0)
            color, have = add(color, have, tex, see, lead)
        out[way] = color
    # the two ways round meet at the back of his head
    k = sculpt.step(-3, 3, a)[..., None]
    seam = sculpt.step(180, 172, np.abs(a))[..., None]
    color = out[1] * k + out[-1] * (1 - k)
    color = color * (.5 + .5 * seam) + color[:, ::-1] * 0 + (out[-1] * k + out[1] * (1 - k)) * (.5 - .5 * seam)
    his_beard = m.at(gaussian_filter(sculpt.step(.3, .7, gaussian_filter(m.beard.astype(float), 1)), 1.5), MID + U.reshape(-1, 3)).reshape(a.shape)
    # His ears stand out from his head, so the slides carry them and the hair behind them too far forward. The two side drawings take over there, unmoved
    for way in (1, -1):
        f = sculpt.EARS[way][0]
        tex, see = view(f)
        fl = dis.calc(gray(np.where((see > .1)[..., None], tex, color)), gray(color), None)
        d = way * a
        start = 60 - 24 * his_beard * sculpt.step(20, 30, e)                      # sooner on his beard, where only the side drawings show the strokes properly
        fl = spread(np.clip(fl, -30, 30), (see > .4).astype(np.float32), 24) * (sculpt.step(-14, -1, d - start) * sculpt.step(150, 124, d) * (1 - his_beard))[..., None]          # beard strokes needn't meet end to end, and sliding them smears them
        color = cv2.remap(color.astype(np.float32), (j + fl[..., 0].astype(np.float32)) % W, i + fl[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # the front drawing is lit from one side; toward each side the light becomes the side drawing's own
        on = ((see > .3) & (d > 25) & (d < 90) & (e > -36) & (e < 24) & (gaussian_filter(color[..., 2] / (color[..., 0] + 8), 3) > 1.2)).astype(float)
        lvl = lambda q: gaussian_filter(q.mean(-1) * on, (45, 45), mode=('nearest', 'wrap')) / (gaussian_filter(on, (45, 45), mode=('nearest', 'wrap')) + 1e-3)
        gain = np.clip((lvl(tex) + 2) / (lvl(color) + 2), .8, 1.7)
        flesh = gaussian_filter(sculpt.step(1.15, 1.25, gaussian_filter(color[..., 2] / (color[..., 0] + 8), 2)), 2)          # skin only: his hair already agrees
        color = np.clip(color * (1 + (gain - 1) * flesh * sculpt.step(16, 40, d) * sculpt.step(100, 80, d))[..., None], 0, 255)
        t = (sculpt.step(-3, 3, d - start) * sculpt.step(126, 120, d) * sculpt.step(-44, -38, e) * (see > .1))[..., None]
        color = color * (1 - t) + tex * t
    # the crown, from the picture that looks down on it, brought to the same tone
    im = cv2.imread(str(FACE / f'up/{TOP:04d}.png')).astype(np.float32)
    uv = above(P)
    top = cv2.remap(im, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC)
    wrap = ('nearest', 'wrap', 'nearest')
    ring = ((e > -50) & (e < -34))[..., None]
    lvl = lambda q: gaussian_filter(q * ring, (40, 60, 0), mode=wrap) / (gaussian_filter(ring * 1., (40, 60, 0), mode=wrap) + 1e-4)
    top = np.clip(top * np.clip(lvl(color).mean(-1, keepdims=True) / (lvl(top).mean(-1, keepdims=True) + 1), .6, 1.5), 0, 255)
    w = sculpt.step(0, -7, e + 40 + 13 * sculpt.step(78, 52, np.abs(a)) + 5 * np.sin(np.radians(a) * 7))[..., None]
    color = color * (1 - w) + top * w
    color = np.clip(color, 0, 255)
    # the last drawing and the first don't meet straight behind him, and a smear was left there: lay the hair next to it over it
    back = np.roll(color, W // 2, 1)
    x = np.arange(W) - W // 2
    k = (sculpt.step(-44, -34, x) * sculpt.step(16, 6, x))[None, :, None] * (np.arange(H) > H * .3)[:, None, None]
    color = np.roll(back * (1 - k) + np.roll(back, 62, 1) * k, -(W // 2), 1)
    cv2.imwrite(str(FACE / 'hem.png'), hem(color, a, e))
    fur, skin = split(color, m, a, e)
    # where one drawing hands over to the next in front of his ears a dark upright band was left in his sideburns: bring it to the tone on either side
    tone = lambda s: gaussian_filter(fur.mean(-1), (14, s), mode=('nearest', 'wrap'))
    gain = np.clip((tone(60) + 6) / (tone(9) + 6), .8, 1.7)
    k = sculpt.step(34, 42, np.abs(a)) * sculpt.step(82, 74, np.abs(a)) * sculpt.step(-38, -28, e) * sculpt.step(22, 12, e)
    fur = np.clip(fur * (1 + (gain - 1) * k)[..., None], 0, 255)
    # no drawing shows the underside of his chin; what was carried there came out black and speckled. The strokes just above run on instead, a little darker
    k = (sculpt.step(0, 5, e - np.interp(np.abs(a), [0, 14, 30], [48, 46, 41])) * sculpt.step(46, 38, np.abs(a)))[..., None]
    fur = fur * (1 - k) + np.roll(fur, int(17 / 180 * H), 0) * .82 * k
    # skin showing between the hairs leaves rusty streaks: his beard is gray
    gray_ = fur.mean(-1, keepdims=True) * np.array([.96, .99, 1.05])
    k = np.maximum(sculpt.step(8, 13, e) * sculpt.step(24, 31, np.abs(a)), sculpt.step(38, 43, e))[..., None] * sculpt.step(14, 26, gaussian_filter(fur[..., 2] - fur[..., 0], 1))[..., None]
    fur = fur * (1 - .85 * k) + gray_ * .85 * k
    cv2.imwrite(str(FACE / 'paint.png'), color.astype(np.uint8))
    cv2.imwrite(str(FACE / 'fur.png'), fur.astype(np.uint8))
    cv2.imwrite(str(FACE / 'skin.png'), skin.astype(np.uint8))


if __name__ == '__main__':
    main()
