"""try_on.py OUTDIR: a copy of the page with the new Herrin in it, for looking at only. The real page is not touched. Run finish.py OUTDIR after or before."""
import json
import shutil
import sys
from pathlib import Path

import finish

PAGE = Path(__file__).resolve().parents[2] / 'page'


def main(out):
    out = Path(out)
    shutil.copytree(PAGE, out, dirs_exist_ok=True)
    finish.main(out)
    app = (out / 'app.js').read_text()
    was = 'oil ? o.pane : [0, 0, 1, 10]'
    assert app.count(was) == 1
    (out / 'app.js').write_text(app.replace(was, 'o.pane || [0, 0, 1, 10]'))
    book = json.loads((out / 'forge.json').read_text())
    meta = json.loads((out / 'herrin.json').read_text())
    book['bodies']['herrin'] = meta
    for k in ('bin', 'skin', 'faces', 'lids'):
        book['size'][meta[k]] = (out / meta[k]).stat().st_size
    (out / 'forge.json').write_text(json.dumps(book, separators=(',', ':')))


if __name__ == '__main__':
    main(sys.argv[1])
