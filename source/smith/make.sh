#!/bin/sh
# make.sh OUTDIR: everything after the cut-outs and the two solids, in order. About a minute and a half.
set -e
S=$(cd "$(dirname "$0")" && pwd)
cd /home/user/forge/rig
python3 "$S/go.py" paint body & python3 "$S/go.py" paint heads & wait
python3 "$S/go.py" ship
python3 "$S/try_on.py" "$1"
# the sculpted head on top: needs head/rig.py's result
cd "$S/head"
python3 collar.py "$1"
python3 pack.py "$1"
python3 wear.py "$1"
# the shared way of moving, and his work at the anvil
python3 ../move.py "$1"
