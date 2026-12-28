# Herrin in Thomas's style (on trial)

A second Herrin, built from Skylar's December 2026 drawings (`reference/Herrin new style *`). **Not on the live page.** `page/` and the first Herrin are untouched until Skylar says yes.

- Body: solid carved from the full-body turn, painted from the full-body picture (front) and the turn (the rest), on the same 33 bones and poses as before.
- Head: a 3D shell carved from the close-up turn, wearing 60 of its drawings, one for each direction you look from. His face is also measured in 3D (478 points followed through that clip). That face moves, and each drawing bends with it. At rest nothing bends, so he is exactly as drawn. Thomas's head is painted geometry instead; this keeps Herrin's face closer to the art.

## Run it
```
sh source/smith/setup.sh          # once per machine: cut-outs and solids, slow
sh source/smith/make.sh OUTDIR    # under a minute: paint, pack, copy of the page with him in it
cd OUTDIR && python3 -m http.server 8000
node source/smith/look.js OUTDIR /tmp/him plain      # also face, moods, room, clip, faces
```
`setup.sh` was written down after the fact and has not been run start to finish. `out/` holds the finished files from the last `make.sh`.

| File | Does |
|---|---|
| `cut.py`, `face_solid.py` | cut-outs, head solid |
| `body3.py`, `parts.py` | joints, and every part's shape |
| `paint.py` | a picture for each part, and the 60 head drawings |
| `anim.py`, `hand.py`, `ship.py`, `go.py` | the scripts in `../rig` with his numbers |
| `finish.py` | what the book asks for and the drawing lacks: burned apron, forearms, hands |
| `face_points.py` | his face in 3D, from the clip; needs mediapipe and two model files, run once |
| `expressions.py` | the blink and the three expressions |
| `try_on.py` | the trial copy of the page |

## His face
The blink is drawn: he shuts his eyes once in the close-up clip (drawings 8 to 12), and those lids are carried to every other drawing. The page picks the expression as it does for the first Herrin: reading hot metal at the anvil, amused at Corra's desk, hard when he stops.

## Guesses
The three expressions, made by moving the drawn face; his left corner lifts more when he is amused. Where the extra holes are; which three fingers are stiff (right first; left little and ring); inside of the arms; throat behind the beard; skin under the cuffs; trousers under the apron (the drawn cloth from below the hem, carried up); the vest under the bib; burn and split thumbnail drawn as on the first Herrin.

## Still wrong
- The beard's shadow on his throat is a plain dark patch.
- Palm side of the raised right hand is smoother than the forearm, so the wrist shows as a change of finish.
- His mouth stays shut: no drawing shows it open, so he can't talk or shout yet.
- Past about 50 degrees the far eye doesn't blink; it is nearly hidden there.
- About a third of the hanging apron is open. The book says mostly holes. Left alone until Skylar has seen it.
- Never tried on a real phone.

## The sculpted head (`head/`, started 28 December 2026)
Skylar: "I think we need to sculpt Herrin fully. Just like Thomas." It is on his body in the trial page, and it moves. Skylar gave a thumbs-up to the face, nose and jaw on 28 December 2026, so keep those proportions.
Run in order, after `setup.sh`: `depth.py` (2 min), `skin.py` (1 min), `flow.py`, `sculpt.py`, `paint.py`, `relief.py`, then `sculpt.py` again (the first pass gives the paint a face to land on; the second lines the locks up with the paint), `fringe.py`, `rig.py`. Everything lands in /home/user/forge/face.

| File | What it does |
|---|---|
| `depth.py` | follows marks and then every fourth pixel through the whole turn, and works out one camera per drawing and how deep everything lies |
| `skin.py` | settles those points into one skin, stretched to his drawn outline |
| `flow.py` | which color each part of the skin is, and which way its strands lie |
| `paint.py` | every drawing slid into line with the last and laid on the head; one picture for hair, one for skin. The front is the head-on drawing alone |
| `relief.py` | the painted locks as height: bright backs up, black lines in, drawn out along the strands |
| `sculpt.py` | the head: face from the 478 measured points, skull, ears, eyes; hair and beard as one mass each with the drawn locks standing on it, and loose locks only at the edges |
| `fringe.py` | loose curls and beard hairs past the sculpted outline, cut from six directions of drawing (12 edges); the page shows only the set cut for about the direction you look from |

The turn is one full circle, and the marks have to be followed on from the last drawing to the first. Without that every depth comes out wrong.
Building hair from many small separate locks looked like feathers; one mass with the drawn relief doesn't.
Guesses: the three locks over his forehead are placed by eye; The crown comes from the end of the close-up clip, which looks down on him.

### How the sculpted head moves
`head/rig.py` runs last and writes `face/rig.npy`: for every part, how far each point goes for `jaw`, `blink`, `browUp`, `browDown`, `smile`, `frown`, `wide` and `snarl`.
- The jaw is one hinge turned 23 degrees, read off Skylar's open-mouth drawing (`reference/Herrin new style open mouth.jpg`): lower lip down about 120, beard tip about 65. The lips open to the traced outline; the teeth and tongue are painted from it. From about half open, the paint round his mouth fades to that drawing's own (`at2`, `ease`).
- Full `jaw` is the widest shout. Talking sits at .1 to .35.
- Guessed, because no drawing shows them: how far brows, lids and mouth corners go, the half smile, and the brow tightening in a shout.
- The inside of his mouth is real: two curved rows of teeth laid on the open drawing, gums, tongue, and a dark bag behind his lips. Shut, the lower row and tongue draw back behind his lip.

### Onto his body
Run these three on a page copy that `try_on.py` made (`make.sh` does it all); each takes the page's folder:

| script | what it does |
|---|---|
| `collar.py` | open shirt, vest and straps from the full-body drawing; the sides of his neck and collar from the two side drawings (frames 60 and 151) |
| `lapel.py` | used by `pack.py`: the open shirt collar as cloth standing off his chest |
| `pack.py` | one sheet and one points file (`bust.*`): leaves out triangles nobody can see, lays his skin over the body's own neck so there is one neck surface, adds the side drawings' faces |
| `wear.py` | puts `bust.js` into the page's `app.js` by exact swaps. It also fits Thomas's trial page (his `app.js` needs `bare` allowed for in `try_on.py`'s swaps) |

- Seen from past about 70 degrees his face wears that side's own drawing (`from_side` in `pack.py`, `us` in `bust.js`). That is how his brow hangs over the eye in profile while the front stays the front drawing. Lips stay the front drawing's.
- `window.bust`: `turn` turns his head, `look` his eyes, `w` holds each move, `held` stops the page moving his face itself.
- About 59,000 points and 107,000 triangles, 2.3 MB of points and a 1.1 MB sheet (357 KB on phones). Reshaping his face took 0.8 ms on the build machine. Never tried on a real phone.
- `reference/Herrin new style open mouth, turned.jpg` checks the shout from his right.

Guesses: how far the shirt collar stands off his chest; the vest between strap and armhole, stretched from the strip beside the strap; the underside of his beard, which no drawing shows; how deep his teeth and tongue sit, how far the jaw slides forward when wide open, how strong each expression is in the page, and where he glances.

Still wrong: his hair is lower on top than drawn from the front, and the nape hangs straighter than drawn; from the side the collar has no upright point under his chin; dark patches on his cheeks at three-quarter come from the front drawing's shadow. The curl sets switch as you walk round him, about every 30 degrees.

To reuse this for someone else, the measured numbers are his own: `EARS`, `CORNER`, `BEARD`, `THROAT`, `ROWS`, `GAPE`, `HEM`, `SIDE` and the crown frame.
