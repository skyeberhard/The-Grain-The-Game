#!/bin/sh
# run.sh: shape, paint, shape again with the painted strands standing up, dress, cut the loose hair out of the drawings. A little over a minute.
cd "$(dirname "$0")" && python3 sculpt.py && python3 paint.py && python3 sculpt.py && python3 paint.py dress && python3 layers.py
