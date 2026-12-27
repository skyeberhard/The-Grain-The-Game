"""Save the parts the hair has to fit (skin, ears, today's cap) for make_hair.py. Runs in normal Python with scipy, not in Blender."""
import sys, numpy as np
from pathlib import Path
sys.dont_write_bytecode = True; HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parent))
import sculpt as S
parts, _ = S.build(); o = {}
for name in ('skin', 'ear', 'cap'):
    V, F, n = [], [], 0
    for p in parts:
        if p['name'] == name: V.append(p['V']); F.append(p['F'] + n); n += len(p['V'])
    o[name + '_V'] = np.concatenate(V).astype('f4'); o[name + '_F'] = np.concatenate(F).astype('i4')
np.savez_compressed(HERE / 'base.npz', **o)
