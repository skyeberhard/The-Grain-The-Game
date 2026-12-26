"""join.py: puts the jointed people into pub/ and takes their cards out."""
import json, os, shutil, glob; W = '/home/user/forge/walk/'; P = W + 'pub/'; m = json.load(open(P + 'forge.json')); m['bodies'] = {}
for w in ('herrin', 'thomas', 'corra'):
    if not os.path.exists(W + f'body/{w}.json'): continue
    for f in glob.glob(P + f'{w}-*.webp'): os.remove(f)
    m['cards'].pop(w, None); b = json.load(open(W + f'body/{w}.json')); b.update(bin=w + '.bin', skin=w + '-skin.webp', faces=w + '-head.webp'); m['bodies'][w] = b
    for f in (w + '.bin', w + '-skin.webp', w + '-head.webp'): shutil.copyfile(W + 'body/' + f, P + f)
for f in ('app.js', 'index.html'): shutil.copyfile(W + 'site/' + f, P + f)
m['size'] = {f: os.path.getsize(P + f) for f in os.listdir(P) if f not in ('index.html', 'app.js', 'forge.json')}; json.dump(m, open(P + 'forge.json', 'w'), separators=(',', ':')); print(len(os.listdir(P)), 'files', round(sum(m['size'].values()) / 1e6, 1), 'MB')
