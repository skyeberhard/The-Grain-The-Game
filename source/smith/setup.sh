#!/bin/sh
# setup.sh: from the drawings in reference/ to cut-outs and the two solids, in /home/user/forge. Once per machine; the solids take several minutes.
# Needs ffmpeg and python3 with numpy scipy opencv-python-headless scikit-image numba pillow.
set -e
S=$(cd "$(dirname "$0")" && pwd); R=$S/../../reference; F=/home/user/forge
mkdir -p $F/up8 $F/face/up $F/face/fq $F/walk/fq $F/rig/herrin
ffmpeg -y -loglevel error -i "$R/Herrin new style full circle.mp4" $F/up8/%04d.png
ffmpeg -y -loglevel error -i "$R/Herrin new style head circle.mp4" $F/face/up/%04d.png
ffmpeg -y -loglevel error -i "$R/Herrin full body circle.mp4" -vf "select=eq(n\,216)" -vsync 0 -frames:v 1 $F/open-hand.png
cp "$R/Herrin new style full body.jpg" $F/front.jpg
cp $S/../walk/cards.py $S/../walk/look.py $F/walk/
cp $S/../rig/*.py $S/../rig/rig.npz $F/rig/
# he fills more of the frame than the first Herrin, so the grid is taller
sed -i 's/np.arange(40, 1112, S)/np.arange(10, 1150, S)/' $F/rig/hull2.py
python3 $S/cut.py body
python3 $S/cut.py face
cd $F/rig && python3 solid.py herrin
python3 $S/go.py face_solid
cp $S/points.npz $F/face/          # his face in 3D; made by face_points.py, which needs two model files
