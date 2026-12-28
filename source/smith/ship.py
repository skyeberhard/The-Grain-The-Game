"""ship.py: rig/ship.py for the new Herrin. Arms hang straighter (his drawn elbows are bent already), and it writes down where each
part's picture sits on the sheet, for finish.py. His head drawings come from paint.py, so none are packed here."""
from pathlib import Path

_src = (Path(__file__).parents[1] / 'rig/ship.py').read_text()
_stop = '    # head drawings\n'
for _a, _b in (("ID = {'trunk': 200,", "ID = {'trunk': 200, 'neck': 200,"),
               ("'Rfore': (30 + 1.2 * s", "'Rfore': (17 + 1.2 * s"), ("'Lfore': (18 + s", "'Lfore': (5 + s"), ("'Rfore': (26, 0, 3)", "'Rfore': (13, 0, 3)"),
               (_stop, "    json.dump(m, open(OUT + WHO + '.json', 'w')); json.dump(AT, open(OUT + WHO + '-at.json', 'w')); raise SystemExit\n")):
    assert _src.count(_a) == 1, _a
    _src = _src.replace(_a, _b)
exec(_src)
