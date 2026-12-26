cd /home/user/forge; P=venv/bin/python
$P walk/prep.py > walk/bake/prep.log 2>&1
$P walk/bake.py Yard 96 > walk/bake/b0.log 2>&1
$P walk/bake.py Things 16 .5 > walk/bake/b1.log 2>&1
$P walk/bake.py Shell 8 .5 > walk/bake/b2.log 2>&1
echo ok > walk/bake/test.done
