"""anim.py: rig/anim.py with the new Herrin's scale, and elbows allowed straighter: at rest his are already a little bent in the drawing."""
from pathlib import Path

_src = (Path(__file__).parents[1] / 'rig/anim.py').read_text()
for _a, _b in (('PX = 1035 / 1.83', 'from body3 import PPM as PX'), ('[-40, -40, -14, 8,', '[-40, -40, -14, -10,'), ('[-40, -40, -10, 12,', '[-40, -40, -10, -14,')):
    assert _src.count(_a) == 1, _a
    _src = _src.replace(_a, _b)
exec(_src)
