"""head.py: cuts Herrin's painted head out of Skylar's circle clip and packs 60 views of it for the page.

    python3 source/painted/head.py

Reads 'reference/Herrin painted head circle.mp4', writes page/herrin-painted.webp and its numbers in page/forge.json.
The head lands where the drawn one sits: same eye line, same size, same turning axis. Needs ffmpeg, numpy, scipy, opencv, pillow."""
import json
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[2]
CLIP = REPO / 'reference/Herrin painted head circle.mp4'
PAGE = REPO / 'page'
TURN = {1: 0, 82: 90, 139: 180, 196: 270, 289: 360}      # frame: which way he faces. Read by eye off the profiles and the mirror-image views
ZOOM, AXIS, EYES = 4, 385, 409                           # clip pixels to one unit of the drawn head; the turning axis and eye line in the clip
OLD_AXIS, OLD_EYES = 120, 118                            # the same two in the drawn head's cell
PANE = (12, 36, 216, 192)                                # the part of the drawn head's cell that is kept: x, y, width, height
SHARP, COLS = 2, 9                                       # pixels to a unit; views to a row (keeps the sheet under 4096)
FADE = (203, 222)                                        # he fades into the drawn collar between these rows


def angles(folder, count):
    """Grok's turn speeds up and slows down. The hair's own movement says by how much, between the frames in TURN."""
    small = [cv2.resize(cv2.imread(f'{folder}/{i:04d}.png', 0), (384, 576), interpolation=cv2.INTER_AREA) for i in range(1, count + 1)]
    flow = cv2.DISOpticalFlow_create(1)
    speed = np.array([np.median(flow.calc(a, b, None)[90:300, 172:212, 0]) for a, b in zip(small[:-1], small[1:])])
    out = np.zeros(count + 1)
    known = sorted(TURN)
    for a, b in zip(known[:-1], known[1:]):
        step = np.maximum(-speed[a - 1:b - 1], .02)
        out[a:b + 1] = TURN[a] + np.r_[0, np.cumsum(step)] / step.sum() * (TURN[b] - TURN[a])
    return out


def cut(path):
    """One frame, cut off its gray wall. His hair is nearly the wall's gray, so the wall is modelled as a smooth wash first."""
    im = cv2.imread(path).astype(np.float32)
    h, w = im.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    u, t = xx / w - .5, yy / h - .5
    terms = np.stack([np.ones_like(u), u, t, u * u, t * t, u * t, u ** 3, t ** 3, u * u * t, u * t * t, u ** 4, t ** 4], -1)
    corner = (yy < 70) | ((yy < 560) & ((xx < 50) | (xx > w - 50)))
    wall = corner.copy()
    for _ in range(4):
        bg = np.stack([terms @ np.linalg.lstsq(terms[wall][::7], im[..., c][wall][::7], rcond=None)[0] for c in range(3)], -1)
        near = cv2.GaussianBlur(np.abs(im - bg).max(-1), (0, 0), 2.5) < 6
        lab, _n = ndi.label(near)
        wall = (lab == lab[5, 5]) | (lab == lab[5, w - 5])
        wall = ndi.binary_erosion(wall, iterations=8) & (yy < 760) | corner
    d = np.linalg.norm(im - bg, axis=-1)
    core = cv2.GaussianBlur(d, (0, 0), 1.6) > 11
    core = ndi.binary_closing(np.pad(core, 40), iterations=9)[40:-40, 40:-40]
    core[-1] = True
    core = ndi.binary_opening(ndi.binary_fill_holes(core), iterations=3)
    lab, n = ndi.label(core)
    core = lab == 1 + np.argmax(ndi.sum(core, lab, range(1, n + 1)))
    inn, out = ndi.distance_transform_edt(core), ndi.distance_transform_edt(~core)
    strand = np.clip((d - 12) / 26, 0, 1)
    alpha = np.where(inn > 12, 1, np.where(out > 14, 0, np.maximum(strand * np.clip(1 - (out - 4) / 10, 0, 1), np.clip((inn - 3) / 9, 0, 1))))
    a = alpha[..., None]
    clean = np.where(a > .02, (im - bg * (1 - a)) / np.maximum(a, .25), im).clip(0, 255)          # takes the gray back out of the wisps
    sheet = np.dstack([clean * a, alpha * 255]).astype(np.float32)
    k = SHARP / ZOOM
    sheet = cv2.resize(sheet, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    x, y, cw, ch = PANE
    move = np.float32([[1, 0, (OLD_AXIS - x) * SHARP - AXIS * k], [0, 1, (OLD_EYES - y) * SHARP - EYES * k]])
    q = cv2.warpAffine(sheet, move, (cw * SHARP, ch * SHARP))
    a = q[..., 3:] / 255
    rows = y + np.arange(ch * SHARP) / SHARP
    q[..., 3] *= np.clip((FADE[1] - rows) / (FADE[1] - FADE[0]), 0, 1)[:, None]
    return np.dstack([(q[..., 2::-1] / np.maximum(a, .02)).clip(0, 255), q[..., 3]]).round().astype(np.uint8)


def main():
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', str(CLIP), '-fps_mode', 'passthrough', f'{folder}/%04d.png'], check=True)
        turn = angles(folder, len(list(Path(folder).glob('*.png'))))
        pick = [1 + int(np.argmin(np.abs(turn[1:] - 6 * i))) for i in range(60)]
        with ProcessPoolExecutor() as pool:
            views = list(pool.map(cut, [f'{folder}/{f:04d}.png' for f in pick]))
    h, w = views[0].shape[:2]
    sheet = np.zeros((h * -(-60 // COLS), w * COLS, 4), np.uint8)
    for i, v in enumerate(views):
        sheet[i // COLS * h:i // COLS * h + h, i % COLS * w:i % COLS * w + w] = v
    name = 'herrin-painted.webp'
    Image.fromarray(sheet).save(PAGE / name, quality=88, method=4)
    book = json.loads((PAGE / 'forge.json').read_text())
    book['bodies']['herrin']['painted'] = dict(f=name, pane=[*PANE[:2], SHARP, COLS], cell=[w, h], sheet=[sheet.shape[1], sheet.shape[0]], axis=OLD_AXIS)
    (PAGE / 'forge.json').write_text(json.dumps(book, separators=(',', ':')))
    print(name, sheet.shape, (PAGE / name).stat().st_size // 1024, 'KB; frames', pick)


if __name__ == '__main__':
    main()
