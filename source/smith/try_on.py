"""try_on.py OUTDIR: a copy of the page with the new Herrin in it, for looking at only. The real page is not touched. Run finish.py OUTDIR after or before."""
import json
import shutil
import sys
from pathlib import Path

import finish

BEND = ('float slot = d.w < 17.5 ? d.w : d.w - 25.; bool face = d.w < 17.5 || d.w > 42.5; if (bend.x > 0. && face && mood.y > 0.) { vec2 w = floor(cell * bend.x), '
        'at = vec2(mod(slot, 10.), mood.x * 4. + floor(slot / 10. + .01)) * w + clamp(pu * w / cell, vec2(.5), w - .5); '
        'pu += (texture(moods, at / (vec2(10., 4. * mrow.z) * w)).rg * 255. - 128.) * bend.y * mood.y; } ')
PAGE = Path(__file__).resolve().parents[2] / 'page'


def main(out):
    out = Path(out)
    shutil.copytree(PAGE, out, dirs_exist_ok=True)
    finish.main(out)
    app = (out / 'app.js').read_text()
    for was, now in (('oil ? o.pane : [0, 0, 1, 10]', 'o.pane || [0, 0, 1, 10]'),
                     ('clamp((f - .44) / .12, 0, 1)', '(m.pane ? clamp((f - .485) / .03, 0, 1) : clamp((f - .44) / .12, 0, 1))'),        # two drawings at once show as a pale double edge on his hair
                     # his expressions bend the drawing itself, and his lids come from the clip: see expressions.py
                     ('uniform vec4 pane; uniform vec3 mrow;', 'uniform vec4 pane; uniform vec2 bend; uniform vec3 mrow;'),
                     ('float row = floor(d.w / pane.w + .01);', BEND + 'float row = floor(d.w / pane.w + .01);'),
                     ('if (mood.y > 0. && (d.w', 'if (bend.x > 0. && face && shut > .5 && pu.y > band.x + .5 && pu.y < band.x + band.y - 1.5) { vec4 e = texture(lids, (vec2(mod(slot, 10.) * cell.x + pu.x, (floor(slot / 10. + .01) + (shut - 1.) * 4.) * band.y + pu.y - band.x) + .5 * pane.z) / vec2(10. * cell.x, 8. * band.y)); q.rgb = mix(q.rgb, e.rgb, e.a); } if (bend.x <= 0. && mood.y > 0. && (d.w'),
                     ('if (shut > .5 && u.y', 'if (bend.x <= 0. && shut > .5 && u.y'),
                     ('gl.uniform2fv(P.u.band, m.band);', 'gl.uniform2fv(P.u.band, m.band); gl.uniform2fv(P.u.bend, oil ? [0, 0] : m.bend || [0, 0]);'),
                     # torn leather seen exactly edge on broke up into a row of dashes: leave those slivers out
                     ('uniform float t, dusk, oil; ${LIT}', 'uniform float t, dusk, oil, thin; ${LIT}'),
                     ('if (c.a < .5) discard;          /* burned through */', 'if (c.a < .5 || thin > .5 && abs(dot(normalize(nn), normalize(eye - ww))) < .2) discard;'),
                     ('gl.uniform1f(P.u.unit, 1); gl.bindVertexArray(G.cvao); gl.drawElements(gl.TRIANGLES, G.clothIx.length, gl.UNSIGNED_SHORT, 0);\n}',
                      'gl.uniform1f(P.u.unit, 1); gl.uniform1f(P.u.thin, G.m.bend ? 1 : 0); gl.bindVertexArray(G.cvao); gl.drawElements(gl.TRIANGLES, G.clothIx.length, gl.UNSIGNED_SHORT, 0); gl.uniform1f(P.u.thin, 0);\n}')):
        assert app.count(was) == 1, was
        app = app.replace(was, now)
    (out / 'app.js').write_text(app)
    book = json.loads((out / 'forge.json').read_text())
    meta = json.loads((out / 'herrin.json').read_text())
    book['bodies']['herrin'] = meta
    for k in ('bin', 'skin', 'faces', 'lids', 'moods'):
        book['size'][meta[k]] = (out / meta[k]).stat().st_size
    (out / 'forge.json').write_text(json.dumps(book, separators=(',', ':')))


if __name__ == '__main__':
    main(sys.argv[1])
