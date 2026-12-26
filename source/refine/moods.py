"""moods.py: a few expressions for each of them, made by bending their own drawings, so it is always the drawn face.

Every head drawing that shows the face (35 of the 60) is redrawn once per mood: brows, lids and mouth are pushed a few pixels,
then a few ink lines are added. The page lays the result over the plain head and fades between them.
Herrin's follow Skylar's expression sheet: a squint at hot metal, dry amusement, hard under pressure.
The sheet's roar [ch05] is left out: an open mouth drawn by script looked pasted on. It needs a drawing.
Thomas's and Corra's are guesses from how the book has them: he is wary, dry and out of his depth; she is cheerful and gives orders."""
import cv2
import numpy as np

from eyes import EYES, curve, lid
from ink import INK, lay, line

MOODS = dict(herrin=['squint', 'amused', 'hard'], thomas=['wary', 'dry', 'worried'], corra=['smile', 'bossy', 'worried'])
BAND = dict(herrin=(96, 112), thomas=(112, 90), corra=(108, 94))      # rows of the head's cell that a mood may change: first, count
FRAMES = [*range(18), *range(43, 60)]     # the drawings that show the face, in the order they are packed
# the line of the mouth in the drawings: left end, middle, right end
MOUTH = dict(herrin={0: (92, 165, 117, 156, 142, 164), 3: (83, 165, 107, 156, 132.5, 164), 6: (71, 167, 87, 157.5, 111.5, 164), 9: (71, 167, 83, 158.5, 108, 165),
         12: (65, 164, 73, 161, 96, 165.5), 15: (61, 164.5, 70, 165.5, 82, 168.5), 17: (59, 165, 66, 166, 76, 169),
         43: (164, 169, 174, 166, 181, 165), 45: (160, 168.5, 171, 165.5, 180, 164.5), 48: (150, 164.5, 167, 162, 177, 164),
         51: (133.5, 164.5, 150.5, 158, 165, 163), 54: (130.5, 164, 147, 157.5, 163, 163), 57: (115.5, 164, 139, 156.5, 157, 165), 60: (92, 165, 117, 156, 142, 164)},
    thomas={0: (101, 183, 121, 177.5, 140, 182), 3: (93, 185, 112, 178, 130, 185), 6: (92, 184, 109, 178, 129, 184), 9: (89, 186, 102, 179.8, 120, 184),
            12: (77, 184, 89, 181, 101, 185), 15: (74, 186, 82, 183.5, 91, 185.5), 17: (73, 187.6, 77, 186, 81, 187.6), 43: (166, 189, 169, 188, 172, 189),
            45: (169, 189.6, 173, 188, 177, 188.6), 48: (154, 185, 164, 183, 175, 185), 51: (136, 185.4, 151, 180.8, 166, 187.4), 54: (124, 185.4, 142, 179.8, 160, 186.4),
            57: (120, 183.6, 138, 178.8, 156, 184), 59: (112.6, 184, 132, 178.8, 152, 184), 60: (101, 183, 121, 177.5, 140, 182)},
    corra={0: (123, 183, 138.7, 182, 154, 182.7), 3: (115, 183, 130, 181.6, 146, 182.5), 6: (108.5, 182.7, 121.8, 181.6, 138.6, 182.5), 9: (102.5, 182.2, 115, 181.2, 131, 182),
           12: (85, 179.7, 94.8, 179.7, 108, 180), 15: (66, 177.5, 77.7, 177.8, 86.3, 178), 48: (180.3, 175.6, 190.7, 175, 200.6, 174.6), 51: (157.2, 178.8, 170.4, 177.5, 183.5, 178.4),
           54: (147.4, 180.4, 160, 179.2, 176, 179.2), 57: (139.3, 181, 153, 180.4, 169.3, 180.6), 59: (133, 182, 146.3, 181, 163.7, 181.7), 60: (123, 183, 138.7, 182, 154, 182.7)})
HIDDEN = dict(corra=range(16, 48))         # her mouth is behind her cheek or a hair's width from the edge here, so it is left alone


def eyes_in(frame, who='herrin'):
    """Each visible eye with the side its inner corner is on: -1 when that is the left end."""
    for name, keys in EYES[who].items():
        at = sorted(keys)
        f = frame + 60 if frame == 0 and at[-1] == 60 and at[0] > 0 else frame
        if f != 60 and at[0] <= f <= at[-1]:
            yield np.array([np.interp(f, at, [keys[k][i] for k in at]) for i in range(6)]), (-1 if name.startswith('left') else 1), name


def bend(rgba, pushes):
    """Moves patches of the drawing. Each push: middle x, y, spread x, y, then how far."""
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    dx, dy = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for x, y, sx, sy, mx, my in pushes:
        g = np.exp(-(((xx - x) / sx) ** 2 + ((yy - y) / sy) ** 2) / 2)
        dx += g * mx
        dy += g * my
    return cv2.remap(rgba, xx - dx, yy - dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def express(cell, frame, mood):
    h, w = cell.shape[:2]
    size = (h, w)
    mouth = [np.interp(frame, sorted(MOUTH['herrin']), [MOUTH['herrin'][k][i] for k in sorted(MOUTH['herrin'])]) for i in range(6)]
    lx, ly, mx, my, rx, ry = mouth
    wide = rx - lx
    push, inks, lids = [], [], []
    for eye, inner, name in eyes_in(frame):
        x0, y0, x1, y1, top, low = eye
        span = x1 - x0
        k = span / 18
        a = np.array([x0, y0]) if inner < 0 else np.array([x1, y1])                 # inner corner
        b = np.array([x1, y1]) if inner < 0 else np.array([x0, y0])
        out = np.sign(b[0] - a[0])
        mid = (a + b) / 2
        near = 'far' not in name
        crow = [[b + [out * 3 * k, -1], b + [out * 6 * k, -3]], [b + [out * 3.4 * k, 1], b + [out * 6.6 * k, 1.4]], [b + [out * 2.6 * k, 3], b + [out * 5.6 * k, 5]]]
        if mood == 'squint':
            push += [(a[0], top - 3, 6 * k + 1, 4, 0, 2.2), (mid[0], top - 6, 9 * k, 4.5, 0, 2.6), (mid[0], low + 5, 9 * k, 4, 0, -2.2)]
            lids.append((eye, .50))
            inks += [(c, .8, .65) for c in crow[:3 if near else 0]]
            inks.append((curve(eye, low + 3.4)[4:20], .9, .7))
        elif mood == 'amused':
            up = 4.2 if name.startswith('left') else 1.6                                # one brow goes up, the other barely
            push += [(a[0], top - 3, 6 * k + 1, 4.5, 0, -1.6), (mid[0] + out * 3 * k, top - 7, 9 * k, 5.5, 0, -up), (mid[0], low + 5, 9 * k, 4, 0, -1.8)]
            lids.append((eye, .20))
            inks += [(c, .8, .6) for c in crow[1:3 if near else 1]]
            inks.append((curve(eye, low + 3.2)[4:20], .9, .6))
        else:
            push += [(a[0], top - 3, 7 * k + 1, 4.5, -out * -1.2, 2.6), (mid[0], top - 6, 9 * k, 4.5, 0, 1.4)]
            lids.append((eye, .28))
            inks.append(([a + [-out * 2.6 * k, -2.5], a + [-out * 1.8 * k, -6], a + [-out * 2.4 * k, -10]], 1.0, .75))
    s = np.clip(wide / 50, .3, 1)
    if mood == 'amused':
        push += [(lx, ly, 9 * s + 2, 7, 0, -4.4), (rx, ry, 9 * s + 2, 7.5, 0, -7.6), (mx, my, 11 * s + 1, 6, 0, 2.2)]
        if frame < 18:                                                 # on the other side that corner is round the edge of his face
            inks.append(([(rx - .5 * s, ry - 7.2), (rx + 2.4 * s, ry - 9), (rx + 3.4 * s, ry - 11)], 1.0, .65))
    elif mood == 'hard':
        push += [(lx, ly, 8 * s + 2, 6, 0, 1.6), (rx, ry, 8 * s + 2, 6, 0, 1.6), (mx, my + 6, 14 * s, 4, 0, -2.2)]
    return finish(cell, push, lids, inks, 'herrin')


def finish(cell, push, lids, inks, who):
    """Bends, lowers the lids, inks, and keeps only what changed."""
    h, w = size = cell.shape[:2]
    first, tall = BAND[who]
    out = bend(cell.astype(np.float32), push)
    rgb, cover = out[..., :3].clip(0, 255), out[..., 3]
    base = cell[..., :3].astype(np.float32)
    rgb = np.where((cover > 200)[..., None], rgb, base)
    for eye, shut in lids:
        color, a = lid(rgb, cell[..., 3], eye, shut, who)
        rgb = rgb * (1 - a[..., None]) + color
    for pts, thick, strong in inks:
        lay(rgb, line(size, pts, thick), INK, strong)
    diff = (np.abs(rgb - base).max(-1) > 5).astype(np.float32)
    diff = cv2.GaussianBlur(cv2.dilate(diff, np.ones((5, 5))), (0, 0), 1.2)
    rows = np.arange(h)[:, None]
    edge = np.clip((rows - first - 1) / 5, 0, 1) * np.clip((first + tall - 2 - rows) / 8, 0, 1)
    return np.dstack([rgb, 255 * diff.clip(0, 1) * edge * (cell[..., 3] > 200)])


def express_other(cell, frame, mood, who):
    """The same for Thomas and Corra. His mouth turns down so far at rest that amusement only levels it."""
    h, w = cell.shape[:2]
    size = (h, w)
    at = MOUTH[who]
    lx, ly, mx, my, rx, ry = (np.interp(frame, sorted(at), [at[k][i] for k in sorted(at)]) for i in range(6))
    s = 0 if frame in HIDDEN.get(who, ()) else np.clip((rx - lx) / (38 if who == 'thomas' else 31), .3, 1)
    push, inks, lids = [], [], []
    for eye, inner, name in eyes_in(frame, who):
        x0, y0, x1, y1, top, low = eye
        k = (x1 - x0) / 18
        a = np.array([x0, y0]) if inner < 0 else np.array([x1, y1])
        b = np.array([x1, y1]) if inner < 0 else np.array([x0, y0])
        out, mid, near = np.sign(b[0] - a[0]), (a + b) / 2, 'far' not in name
        brow = top - (6 if who == 'thomas' else 8)
        crow = [[b + [out * 3 * k, -1], b + [out * 6 * k, -3]], [b + [out * 3.4 * k, 1.4], b + [out * 6.4 * k, 2]]]
        if mood == 'wary':                                          # weighing you up: one eye narrower than the other
            more = name.startswith('left')
            push += [(a[0], brow + 2, 6 * k + 1, 4, 0, 1.6), (mid[0], brow, 9 * k, 4.5, 0, 2.6 if more else .8), (mid[0], low + 5, 9 * k, 4, 0, -2.2 if more else -1)]
            lids.append((eye, .46 if more else .22))
            inks += [(c, .9, .6) for c in crow if near and more]
        elif mood == 'dry':
            up = 4.6 if name.startswith('right') else .8
            push += [(mid[0] + out * 2 * k, brow - 1, 9 * k, 5.5, 0, -up), (mid[0], low + 5, 9 * k, 4, 0, -1.7)]
            lids.append((eye, .24))
            inks += [(c, .9, .55) for c in crow if near]
        elif mood == 'worried':
            much = 3.4 if who == 'thomas' else 3.6
            push += [(a[0] + out * 1.5 * k, brow, 5.5 * k + 1, 5, 0, -much), (b[0], brow, 6 * k, 5, 0, 1.6)]
        elif mood == 'smile':
            push += [(mid[0], brow, 10 * k, 6, 0, -1.8), (mid[0], low + 5, 9 * k, 4.5, 0, -2.6)]
            lids.append((eye, .14))
            inks.append((curve(eye, low + 3.6)[5:19], .8, .38))
        else:                                                       # bossy
            push += [(a[0] + out * k, brow, 6 * k, 5, 0, 3.2), (b[0], brow, 6 * k, 5, 0, -1.0)]
            lids.append((eye, .20))
    if s:
        end = 8 * s + 2
        if mood == 'dry':
            push += [(lx, ly, end, 6, 0, -6.6), (rx, ry, end, 6, 0, -3.6), (mx, my, 10 * s, 5, 0, .8)]
            inks.append(([(lx + .5 * s, ly - 6), (lx - 2.2 * s, ly - 8), (lx - 3 * s, ly - 10)], 1.0, .6))
        elif mood == 'wary':
            push += [(lx, ly, end, 5, 0, -1.4), (mx, my + 6, 13 * s, 4, 0, -1.4)]
        elif mood == 'worried':
            push += [(mx, my, 9 * s, 5, 0, -1.2), (lx, ly, end, 5, 0, 1.3), (rx, ry, end, 5, 0, 1.3)]
        elif mood == 'smile':
            push += [(lx, ly, 7 * s + 1, 6, -3 * s, -5.6), (rx, ry, 7 * s + 1, 6, 3 * s, -5.6), (mx, my, 9 * s, 6, 0, 1.0)]
            for x, y, d in ((lx, ly, -1), (rx, ry, 1)):
                inks.append(([(x + d * 3.2 * s, y - 6.4), (x + d * 5.2 * s, y - 5), (x + d * 5.6 * s, y - 2.6)], .9, .42))
        elif mood == 'bossy':
            push += [(lx, ly, 6 * s + 1, 5, 1.6 * s, .8), (rx, ry, 6 * s + 1, 5, -1.6 * s, .8), (mx, my + 4.5, 10 * s, 4, 0, -1.8)]
    return finish(cell, push, lids, inks, who)


def mood_sheet(sheet, cell, who='herrin'):
    cw, ch = cell
    first, tall = BAND[who]
    rows = -(-len(FRAMES) // 10)
    out = np.zeros((rows * tall * len(MOODS[who]), cw * 10, 4), np.float32)
    for m, mood in enumerate(MOODS[who]):
        for i, f in enumerate(FRAMES):
            r, c = divmod(f, 10)
            q = sheet[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
            face = express(q, f, mood) if who == 'herrin' else express_other(q, f, mood, who)
            y, x = (m * rows + i // 10) * tall, i % 10 * cw
            out[y:y + tall, x:x + cw] = face[first:first + tall]
    out[..., :3] *= out[..., 3:] > 0
    return out.clip(0, 255).round().astype(np.uint8)
