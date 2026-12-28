"""wear.py PAGE_COPY: puts the sculpted head (pack.py's files) on Herrin in a copy of the page. Works on Thomas's trial copy too, so both can stand in one room."""
import sys
from pathlib import Path

HERE = Path(__file__).parent


def main(out):
    page = Path(out) / 'app.js'
    s = page.read_text()

    def swap(was, now):
        nonlocal s
        assert s.count(was) == 1, (s.count(was), was)
        s = s.replace(was, now)
    swap('/* ---- drawing a frame ---- */', (HERE / 'bust.js').read_text() + '/* ---- drawing a frame ---- */')
    swap('await load();', "await load(); await sit(PEOPLE.find((p) => p.id === 'herrin'));")
    swap('function drawHead(p, vp, eye, t) {', 'function drawHead(p, vp, eye, t) {\n  if (worn_(p)) return;')
    swap('const G = p.g, R = G.m.range, P = prog.body; feed(G);', 'const G = p.g, R = without(p, G.m.range), P = prog.body; feed(G); if (worn_(p)) drawBust(vp, eye, t);')
    swap('const G = p.g, r = G.m.range; feed(G);', 'const G = p.g, r = without(p, G.m.range); feed(G);')
    swap('gl.uniform4fv(P.u.J, G.J);', 'gl.uniform4fv(P.u.J, worn_(p) && bust.turn ? facing(p) : G.J);')
    swap('take(dark, sun);', 'take(dark, sun); if (bust.on) drawBust(sun, [0, 0, 0], t, prog.bustShadow);')
    # where his sculpted skin lies on the body's neck there is no line, unless one stands clear of the other
    swap('float parts(float a, float b, float gap){ if (a == b) return 0.; float lo = min(a, b), hi = max(a, b);', 'float parts(float a, float b, float gap){ if (a == b) return 0.; float lo = min(a, b), hi = max(a, b); if (hi == 230.) return lo == 200. ? smoothstep(.02, .035, gap) : 1.;')
    page.write_text(s)


if __name__ == '__main__':
    main(sys.argv[1])
