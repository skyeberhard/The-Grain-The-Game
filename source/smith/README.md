# Herrin in Thomas's style (on trial)

A second Herrin, built from Skylar's December 2026 drawings (`reference/Herrin new style *`). **Not on the live page.** `page/` and the first Herrin are untouched until Skylar says yes.

- Body: solid carved from the full-body turn, painted from the full-body picture (front) and the turn (the rest), on the same 33 bones and poses as before.
- Head: a 3D shell carved from the close-up turn, wearing 60 of its drawings, one for each direction you look from. Not a sculpted head that can blink or change expression, like Thomas's.

## Run it
```
sh source/smith/setup.sh          # once per machine: cut-outs and solids, slow
sh source/smith/make.sh OUTDIR    # under a minute: paint, pack, copy of the page with him in it
cd OUTDIR && python3 -m http.server 8000
node source/smith/look.js OUTDIR /tmp/him plain      # also face, room, clip
```
`setup.sh` was written down after the fact and has not been run start to finish. `out/` holds the finished files from the last `make.sh`.

| File | Does |
|---|---|
| `cut.py`, `face_solid.py` | cut-outs, head solid |
| `body3.py`, `parts.py` | joints, and every part's shape |
| `paint.py` | a picture for each part, and the 60 head drawings |
| `anim.py`, `hand.py`, `ship.py`, `go.py` | the scripts in `../rig` with his numbers |
| `finish.py` | what the book asks for and the drawing lacks: burned apron, forearms, hands |
| `try_on.py` | the trial copy of the page |

## Guesses
Where the extra holes are; which three fingers are stiff (right first; left little and ring); inside of the arms; throat behind the beard; trousers under the apron; the vest under the bib; burn and split thumbnail drawn as on the first Herrin.

## Still wrong
- Throat under the beard is a plain dark patch, and from the side the collar ends abruptly.
- Collar and the tops of the sleeves are smeared close up.
- Back of the right forearm is nearly plain when the hammer is up.
- Hands are the first Herrin's, toned to match: smoother than the new forearms.
- No blinking, no expressions.
- About a third of the hanging apron is open. The book says mostly holes.
- Never tried on a real phone.
