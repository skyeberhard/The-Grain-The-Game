"""go.py SCRIPT [ARGS]: run one of these scripts, or one from rig/, with this folder's versions of body3, parts, hand and anim in front."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'rig'), '/home/user/forge/walk']
name = sys.argv[1]
sys.argv = sys.argv[1:]
where = HERE / f'{name}.py'
runpy.run_path(str(where if where.exists() else HERE.parent / 'rig' / f'{name}.py'), run_name='__main__')
