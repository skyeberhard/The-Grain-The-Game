"""refine.py: takes the packed people from rig/ship.py (source/walk/body) and writes the finished ones into page/.

    python3 source/refine/refine.py              all three
    python3 source/refine/refine.py thomas       one

It always starts from source/walk/body, so running it twice changes nothing. Needs numpy, scipy, opencv, pillow.
"""
import importlib
import json
import os
import sys

import numpy as np
from PIL import Image

from body import PACKED, PAGE, Body
from eyes import BAND, lid_sheet
from moods import FIRST, MOODS, ROWS, mood_sheet

CLIPS = dict(herrin=('strike', 'rest', 'walk', 'step'), thomas=('rest',), corra=('rest',))
REST_FRAMES = dict(thomas=24, corra=24)      # the page blends between frames, so half of them is plenty


def run(who):
    body = Body(who)
    skin = np.array(Image.open(PACKED / f'{who}-skin.webp').convert('RGB')).astype(np.float32)
    heads = np.array(Image.open(PACKED / f'{who}-head.webp').convert('RGBA'))
    alpha, heads = importlib.import_module(who).refine(body, skin, heads)
    body.clips = {k: body.clips[k] for k in CLIPS[who]}
    if who in REST_FRAMES:
        step = len(body.clips['rest'][0]) // REST_FRAMES[who]
        body.clips['rest'] = tuple(a[::step] for a in body.clips['rest'])
    lids = lid_sheet(who, heads, body.meta['cell'])

    skin = skin.clip(0, 255).round().astype(np.uint8)
    if alpha is not None:
        skin = np.dstack([skin, alpha.astype(np.uint8)])
    Image.fromarray(skin).save(PAGE / f'{who}-skin.webp', quality=90, method=6, exact=True)
    Image.fromarray(heads).save(PAGE / f'{who}-head.webp', quality=92, method=6, exact=True)
    Image.fromarray(lids).save(PAGE / f'{who}-lids.webp', quality=90, method=6)
    if who == 'herrin':
        Image.fromarray(mood_sheet(heads, body.meta['cell'])).save(PAGE / f'{who}-moods.webp', quality=90, method=6)
    blob, meta = body.pack()
    (PAGE / f'{who}.bin').write_bytes(blob)
    meta.update(bin=f'{who}.bin', skin=f'{who}-skin.webp', faces=f'{who}-head.webp', lids=f'{who}-lids.webp', band=BAND[who])
    if alpha is not None:
        meta['holes'] = True

    if who == 'herrin':
        meta.update(moods=f'{who}-moods.webp', mood=[FIRST, ROWS, len(MOODS)])
    files = [meta[k] for k in ('bin', 'skin', 'faces', 'lids', 'moods') if k in meta]
    book = json.loads((PAGE / 'forge.json').read_text())
    if 'painted' in book['bodies'][who]:
        meta['painted'] = book['bodies'][who]['painted']                # made by source/painted/head.py
    book['bodies'][who] = meta
    for f in files:
        book['size'][f] = os.path.getsize(PAGE / f)
    (PAGE / 'forge.json').write_text(json.dumps(book, separators=(',', ':')))
    print(who, {f: f"{book['size'][f] // 1024} KB" for f in files})


if __name__ == '__main__':
    for name in sys.argv[1:] or ('herrin', 'thomas', 'corra'):
        run(name)
