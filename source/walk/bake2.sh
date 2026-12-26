cd /home/user/forge; P=venv/bin/python; rm -f walk/bake/*.done
$P walk/prep.py > walk/bake/prep.log 2>&1; touch walk/bake/prep.done
$P walk/bake.py Yard 96 > walk/bake/c0.log 2>&1
$P walk/bake.py Things 8 .5 > walk/bake/c3.log 2>&1; cp walk/bake/Things.npy walk/q/
$P walk/bake.py Shell 6 .5 > walk/bake/c4.log 2>&1; cp walk/bake/Shell.npy walk/q/; touch walk/bake/q.done
$P walk/bake.py Things 40 > walk/bake/c1.log 2>&1; touch walk/bake/things.done
$P walk/bake.py Shell 28 > walk/bake/c2.log 2>&1; touch walk/bake/shell.done
