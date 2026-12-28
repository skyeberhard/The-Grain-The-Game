"""hand.py: rig/hand.py, with the one drawing it looks at taken from the first Herrin clip (frame 217), where the hand is open."""
from pathlib import Path

_src = (Path(__file__).parents[1] / 'rig/hand.py').read_text()
exec(_src.replace('/home/user/forge/up8/0217.png', '/home/user/forge/open-hand.png'))
