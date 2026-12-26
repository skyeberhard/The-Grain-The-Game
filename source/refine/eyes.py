"""eyes.py: where the eyes are in each of the 60 head drawings, the closed lids for a blink, and Corra's gray irises.

Openings were read by eye off the drawings at every third angle or so, and are filled in between.
Each is (left x, left y, right x, right y, top y, bottom y) in pixels of that head's cell. 'far' is the eye past the nose.
"""
import cv2
import numpy as np

HERRIN = {
    'left': {0: (129, 118, 147, 118, 114.5, 121), 3: (120, 117, 137, 118, 114, 121), 6: (93, 117, 113, 118, 114, 120.5),
             9: (92, 117.5, 109, 118, 115, 121.5), 12: (79, 118.5, 95, 119, 116, 122.5), 14: (72.5, 121, 86.5, 121, 118, 125),
             15: (67.5, 122, 81.5, 122, 119, 126), 16: (66, 124.5, 74, 124, 121.5, 128)},
    'left_far': {51: (168, 122, 173, 123, 119.5, 127), 54: (163.5, 121, 173, 122, 118.5, 127), 57: (150, 119, 166, 121, 116.5, 124),
                 60: (129, 118, 147, 118, 114.5, 121)},
    'right_far': {0: (90, 117.5, 108, 118, 114.5, 121), 3: (80, 117.5, 97, 118, 114.5, 121), 6: (65.5, 121.5, 78, 122, 119, 126),
                  9: (65.5, 122.5, 75, 123, 119.5, 127.5)},
    'right': {45: (168, 124.5, 177, 125.5, 121.5, 129), 46: (162.5, 122.5, 175, 124, 119.5, 128), 48: (150, 120.5, 167.5, 121, 117.5, 125),
              51: (136, 118, 154, 119, 115, 122.5), 54: (130, 117.5, 148, 118, 114.5, 121), 57: (113, 118, 132, 118, 114.5, 121),
              60: (90, 117.5, 108, 118, 114.5, 121)},
}
THOMAS = {
    'left': {0: (130, 143, 151, 142, 138, 146.5), 3: (121, 143, 142, 141, 137.5, 146.5), 6: (117.5, 142, 139.5, 141, 137, 146),
             9: (110, 142.5, 130, 141, 137, 147), 12: (86, 143, 107, 142, 138, 148), 14: (83.5, 144, 100, 142.5, 140, 149),
             15: (81, 145, 95, 143, 141, 150), 16: (75, 147, 85, 145, 142.5, 151)},
    'left_far': {51: (166, 146, 175, 145, 141, 150), 54: (155, 146, 168.5, 144, 141, 150), 57: (152.5, 145, 166, 143, 140, 149),
                 60: (130, 143, 151, 142, 138, 146.5)},
    'right_far': {0: (92.5, 142, 111, 143, 138, 146.5), 3: (82, 142, 99, 143, 138.5, 147), 6: (83.5, 143, 97.5, 144, 139, 148),
                  9: (78.5, 145, 89.5, 146, 142, 150)},
    'right': {46: (163.5, 144, 177.5, 146, 142, 150), 48: (152.5, 143, 170, 145, 140, 149), 51: (130, 141, 150, 143, 138, 147),
              54: (118.5, 141, 139, 143, 138, 147), 57: (114, 142, 134, 143, 138, 147), 60: (92.5, 142, 111, 143, 138, 146.5)},
}
CORRA = {
    'left': {0: (148, 142, 173, 138, 132.5, 145), 3: (141.5, 142, 165, 138, 132.5, 145), 6: (133, 142, 157.5, 137.5, 132, 144.5),
             9: (127.5, 140.5, 151.5, 136.5, 132, 144.5), 12: (104, 139, 125.5, 136, 131.5, 143), 14: (94.5, 137.5, 113, 135, 131, 142),
             15: (83, 135.5, 103, 134, 130.5, 142), 16: (65.5, 133, 77.5, 133, 130, 138)},
    'left_far': {48: (196.5, 134, 208, 133, 130, 139), 51: (180, 136.5, 197.5, 134.5, 130.5, 142), 54: (171.5, 141, 191.5, 136.5, 131, 142.5),
                 57: (163, 141.5, 185, 137, 132, 143.5), 60: (148, 142, 173, 138, 132.5, 145)},
    'right_far': {0: (103.5, 139, 127.5, 142.5, 132.5, 145), 3: (96.5, 139, 120, 142.5, 132.5, 145), 6: (87.5, 139, 111.5, 142.5, 132.5, 145),
                  9: (84.5, 138, 105, 142, 132.5, 144.5), 12: (70.5, 138, 84.5, 140, 132.5, 143), 14: (68, 137, 77.5, 139.5, 132, 142)},
    'right': {45: (201.5, 133, 213, 133, 131, 139), 46: (180.5, 133, 196.5, 133, 129.5, 140), 48: (161.5, 133.5, 181, 135, 129, 139.5),
              51: (135, 135.5, 160, 139.5, 131, 142.5), 54: (128, 137.5, 150, 141, 131.5, 143), 57: (116.5, 138, 142.5, 142, 133, 144.5),
              60: (103.5, 139, 127.5, 142.5, 132.5, 145)},
}
EYES = dict(herrin=HERRIN, thomas=THOMAS, corra=CORRA)
BAND = dict(herrin=(104, 32), thomas=(128, 32), corra=(122, 32))       # rows of the cell the lids live in: first, count
UP = 6


def openings(who, frame):
    out = []
    for keys in EYES[who].values():
        at = sorted(keys)
        f = frame + 60 if frame == 0 and at[-1] == 60 and at[0] > 0 else frame
        if f == 60 or not at[0] <= f <= at[-1]:
            continue                                    # 60 is only there to blend toward the front view
        out.append(np.array([np.interp(f, at, [keys[k][i] for k in at]) for i in range(6)]))
    return out


def curve(eye, y, n=24):
    """From corner to corner, passing y half way along."""
    x0, y0, x1, y1 = eye[:4]
    t = np.linspace(0, 1, n)
    bulge = y - (y0 + y1) / 2
    return np.stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t + bulge * np.sin(np.pi * t) ** .8], 1)


def paint_poly(mask, pts):
    cv2.fillPoly(mask, [np.int32(np.round(pts * UP * 16))], 1.0, cv2.LINE_AA, 4)


def lid(rgb, alpha, eye, shut, who):
    """One eye with its lid down by `shut` (0 to 1): colors and coverage, drawn large and shrunk so the ink stays clean."""
    h, w = alpha.shape
    top, bottom = curve(eye, eye[4]), curve(eye, eye[5])
    edge = top + (bottom - top) * shut
    over = dict(herrin=.6, thomas=.6, corra=2.4)[who]         # her upper lashes are thick and have to go down with the lid
    skin_mask = np.zeros((h * UP, w * UP), np.float32)
    paint_poly(skin_mask, np.concatenate([top - [0, over], edge[::-1] + [0, .3]]))
    # the skin tone is the drawing's own, from just under this eye
    x0, x1, y0 = int(eye[0]), int(eye[2]) + 1, int(eye[5]) + 2
    under = rgb[y0:y0 + 7, x0:x1][alpha[y0:y0 + 7, x0:x1] > 250]
    lum = under @ np.float32([.3, .59, .11])
    tone = np.median(under[lum >= np.percentile(lum, 45)], 0)
    color = np.ones((h * UP, w * UP, 3), np.float32) * tone * .90
    shade = np.zeros_like(skin_mask)                    # hard-edged shadow under the brow
    paint_poly(shade, np.concatenate([top - [0, 1], (top + (edge - top) * .42)[::-1]]))
    color *= 1 - .20 * shade[..., None]
    ink = np.zeros_like(skin_mask)
    thick = dict(herrin=1.3, thomas=1.3, corra=1.7)[who]
    for a, b, k in zip(edge[:-1], edge[1:], np.sin(np.linspace(.35, np.pi - .35, len(edge) - 1))):
        cv2.line(ink, *(tuple(int(v) for v in np.round(p * UP * 16)) for p in (a, b)), 1.0,
                 max(1, int(round(thick * UP * k))), cv2.LINE_AA, 4)
    color = color * (1 - ink[..., None]) + np.float32([26, 17, 15]) * ink[..., None]
    cover = np.maximum(skin_mask, ink)
    small = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    a = small(cover)
    return small(color * cover[..., None]), a


def lid_sheet(who, sheet, cell):
    """Two drawings of every blink, half shut then shut, on one see-through sheet the page lays over the face."""
    cw, ch = cell
    first, rows = BAND[who]
    out = np.zeros((rows * 12, cw * 10, 4), np.float32)
    for frame in range(60):
        r, c = divmod(frame, 10)
        q = sheet[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
        for state, shut in enumerate((.55, 1.0)):
            color, cover = np.zeros((ch, cw, 3), np.float32), np.zeros((ch, cw), np.float32)
            for eye in openings(who, frame):
                col, a = lid(q[..., :3].astype(np.float32), q[..., 3], eye, shut, who)
                color = color * (1 - a[..., None]) + col
                cover = cover * (1 - a) + a
            y = (state * 6 + r) * rows
            block = out[y:y + rows, c * cw:(c + 1) * cw]
            block[..., :3] = (color / np.maximum(cover, 1e-3)[..., None])[first:first + rows]
            block[..., 3] = (cover * 255 * (q[..., 3] > 200))[first:first + rows]
    return out.clip(0, 255).round().astype(np.uint8)


def gray_eyes(sheet, cell):
    """Corra's irises, brown to gray. Ink, whites and the catchlight stay as drawn, and nothing outside the eye is touched."""
    cw, ch = cell
    out = sheet.copy()
    for frame in range(60):
        r, c = divmod(frame, 10)
        q = out[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
        rgb = q[..., :3].astype(np.float32)
        lum = rgb @ np.float32([.3, .59, .11])
        for eye in openings('corra', frame):
            inside = np.zeros((ch * UP, cw * UP), np.float32)
            paint_poly(inside, np.concatenate([curve(eye, eye[4] + .5), curve(eye, eye[5] - .5)[::-1]]))
            inside = cv2.resize(inside, (cw, ch), interpolation=cv2.INTER_AREA)
            # the iris is the biggest dark patch away from the lash line
            yy, xx = np.mgrid[:ch, :cw]
            mid = (eye[4] + eye[5]) / 2 + .6
            wide = eye[2] - eye[0]
            rad = min(5.6, wide * .27)
            best, spot = -1, None
            for x in np.arange(eye[0] + wide * .25, eye[2] - wide * .25 + .1, .5):
                disc = np.hypot((xx - x) / rad, (yy - mid) / 5.2) < 1
                dark = ((130 - lum).clip(0) * disc).sum() / disc.sum()
                if dark > best:
                    best, spot = dark, x
            d = np.hypot((xx - spot) / rad, (yy - mid) / 5.6)
            iris = np.clip((1.18 - d) / .25, 0, 1) * inside
            warm = np.clip((rgb[..., 0] - rgb[..., 2] - 6) / 14, 0, 1)
            lit = np.clip((lum - 30) / 22, 0, 1) * np.clip((165 - lum) / 30, 0, 1)
            m = (iris * np.maximum(warm, .0) * np.clip((lum - 14) / 12, 0, 1))[..., None]
            gray = (lum * (1 + .55 * lit))[..., None] * np.float32([1.0, 1.0, .98])
            rgb = rgb * (1 - m) + gray * m
        q[..., :3] = rgb.clip(0, 255).round()
    return out
