#!/bin/sh
# run.sh: shape, paint, shape again with the painted strands standing up, dress. About a minute.
cd "$(dirname "$0")" && python3 sculpt.py && python3 paint.py && python3 sculpt.py && python3 paint.py dress
