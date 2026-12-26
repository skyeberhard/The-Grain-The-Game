"""Thomas: the coat back to near black [he can't stand Society green, ch18], the right little finger short and healed smooth
[ch01, ch15], nails rimmed black [ch01], the scar over the left ear [ch10, ch35]."""
import cv2
import numpy as np

from ink import lay, line

LUM = np.float32([.3, .59, .11])
KEEP = [(1105, 1505, 640, 442), (1790, 1505, 90, 250), (1058, 2002, 110, 110)]          # hands, spade handle, blade
HAND = (1105, 1505)
NAILS = [(209, 394, 9.5, 12), (153.5, 416, 10.5, 12), (103.5, 399, 8.5, 9), (60, 361, 7, 7), (263, 312, 7, 9)]
# top of his left ear in the drawings that show it
EAR = {3: 170, 4: 168, 6: 166, 8: 164, 10: 162, 12: 152, 14: 146, 15: 141, 16: 127, 17: 120, 18: 113, 20: 103, 22: 97}


def charcoal(rgb, dark, floor=40):
    """Takes the olive out. Grok drew this coat a warm near-black; brightening it for the game had turned it green."""
    lum = rgb @ LUM
    warm = np.clip((rgb[..., 0] / (rgb[..., 2] + 4) - 1.36) / .12, 0, 1) * np.clip((lum - floor) / 25, 0, 1)      # skin stays
    gray = (lum * dark)[..., None] * np.float32([1.01, .985, 1.02])
    return rgb * warm[..., None] + gray * (1 - warm[..., None])


def coat(skin):
    saved = [(b, skin[b[1]:b[1] + b[3], b[0]:b[0] + b[2]].copy()) for b in KEEP]
    boots = skin[2000:2175, :1056].copy()
    skin[...] = charcoal(skin, .80)
    skin[2000:2175, :1056] = boots * .85
    for (x, y, w, h), was in saved:
        skin[y:y + h, x:x + w] = was


def collar(heads, cell):
    """The same coat where it shows on the head drawings. The face and hair above it aren't touched."""
    cw, ch = cell
    for f in range(60):
        r, c = divmod(f, 10)
        q = heads[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
        rgb = q[..., :3].astype(np.float32)
        olive = np.clip((rgb[..., 1] - rgb[..., 2] - 2) / 5, 0, 1) * np.clip((rgb[..., 1] - rgb[..., 0] + 11) / 5, 0, 1)
        olive = cv2.GaussianBlur(cv2.morphologyEx(olive, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), (0, 0), 1)
        olive *= np.clip((np.arange(ch)[:, None] - 158) / 8, 0, 1)
        m = olive[..., None]
        q[..., :3] = (rgb * (1 - m) + charcoal(rgb, .80, 25) * m).clip(0, 255).round()


def nails(skin):
    x0, y0 = HAND
    img = skin[y0:y0 + 442, x0:x0 + 320]
    for x, y, a, b in NAILS:
        t = np.linspace(0, 2 * np.pi, 40)
        ring = np.stack([x + a * np.cos(t), y + b * np.sin(t)], 1)
        lay(img, line(img.shape[:2], ring, 3.2), [22, 17, 15], .92)
        lay(img, line(img.shape[:2], ring[2:19] + [0, 1], 4.0), [18, 14, 12], .95)       # packed under the free edge


def finger(body):
    """Ends the right little finger a little past its last joint and rounds it off."""
    k = np.where(body.part == 218)[0]
    p = body.pos[k]
    mid = p.mean(0)
    axis = np.linalg.svd(p - mid, full_matrices=False)[2][0]
    axis *= np.sign(axis[1])                             # toward the tip, y runs down
    s = (p - mid) @ axis
    top = s.max()
    cut = top - 15.                                      # about 14 mm shorter
    beyond = np.clip((s - cut) / (top - cut), 0, 1)
    core = mid + np.outer(s, axis)
    ring = p - core
    centre = ring[(s > cut - 6) & (s < cut)].mean(0)
    dome = np.sqrt(np.clip(1 - beyond ** 2, 0, 1))
    p2 = mid + np.outer(np.minimum(s, cut) + 4.0 * np.sin(beyond * np.pi / 2), axis) + centre + (ring - centre) * np.where(s > cut, dome, 1)[:, None]
    body.pos[k] = np.where((s > cut)[:, None], p2, p)
    # smooth skin at the end: every point there borrows its color from just before the cut, so no nail
    row = body.uv[k][(s > cut - 3) & (s < cut)][:, 1]
    body.uv[k, 1] = np.where(s > cut - 1, np.minimum(body.uv[k, 1], row.min()), body.uv[k, 1])


def scar(heads, cell):
    """A pale parting through the hair over his left ear, wrapped round the head so it holds as you walk past."""
    cw, ch = cell
    at = sorted(EAR)
    for f in range(at[0], at[-1] + 1):
        r, c = divmod(f, 10)
        q = heads[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
        turn = np.arcsin(np.clip((np.interp(f, at, [EAR[k] for k in at]) - 141) / 48, -1, 1))
        az = turn + np.linspace(-.42, .50, 26)
        t = np.linspace(0, 1, 26)
        pts = np.stack([141 + 48 * np.sin(az), 119.5 - 5 * t + 1.6 * np.sin(t * np.pi)], 1)[np.abs(az) < 1.25]
        if len(pts) < 5:
            continue
        rgb = q[..., :3].astype(np.float32)
        solid = (q[..., 3] > 200).astype(np.float32)
        lay(rgb, line((ch, cw), pts, 3.4) * solid, [22, 15, 17], .85)
        for i in range(0, len(pts) - 1, 5):                # hair falls across it
            lay(rgb, line((ch, cw), pts[i:i + 5], 1.5) * solid, [146, 108, 97], .9)
        q[..., :3] = rgb.clip(0, 255).round()


def refine(body, skin, heads):
    cell = body.meta['cell']
    coat(skin)
    nails(skin)
    finger(body)
    collar(heads, cell)
    scar(heads, cell)
    return None, heads
