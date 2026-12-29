#!/bin/sh
# setup.sh MODELS: from the drawings in reference/ to measured cameras and depths, in /home/user/forge/corra. Once per machine, about five minutes. Then head/run.sh and body/run.sh, and page/ for the light copy.
# Needs ffmpeg, libegl1, and python3 with numpy scipy opencv-python-headless numba mediapipe fast_simplification. MODELS holds face_landmarker.task and canonical_face_model.obj (Google's, Apache 2.0).
set -e
S=$(cd "$(dirname "$0")" && pwd); F=/home/user/forge/corra
mkdir -p $F/up $F/fq
ffmpeg -y -loglevel error -i "$S/../../reference/Corra new style head circle.mp4" -map 0:0 $F/up/%04d.png
cd $S/head
python3 cut.py; python3 marks.py "$1"; python3 solid.py; python3 depth.py
B=$F/body; mkdir -p $B/up $B/fq
ffmpeg -y -loglevel error -i "$S/../../reference/Corra new style full circle.mp4" -map 0:0 $B/up/%04d.png
cp "$S/../../reference/Corra new style full body.jpg" $B/front.jpg
T=$F/turn2; mkdir -p $T/raw $T/fq
ffmpeg -y -loglevel error -i "$S/../../reference/Corra second style full body circle.mp4" -map 0:0 $T/raw/%04d.png
cp "$S/../../reference/Corra second style full body clean.jpg" $T/front.jpg
cd $S/body; python3 cut.py
