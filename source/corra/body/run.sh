#!/bin/sh
# run.sh [FOLDER]: paint her body from the four drawings; with a FOLDER, the pictures and the turning clip too. Head first (head/run.sh). About half a minute.
cd "$(dirname "$0")" && python3 paint.py && { [ -z "$1" ] || python3 sheets.py "$1"; }
