# The sculpted head, on trial

Thomas's head as real geometry with a rig, made from the drawings in `reference/`. **Not on the live page.** Skylar asked to see it beside the current head first.

    python3 try_on.py OUTDIR [PAGE]   a copy of the page where Thomas wears it; serve OUTDIR and open it
                                  window.sculpt.on = false puts the drawn head back
                                  window.sculpt.w = { jaw: 1, browDown: .8 } moves it; window.sculpt.look = [.4, 0] turns the eyes

- `measure.py` solves his face in 3D from the drawings (results are saved here, no need to rerun). `cameras.npz` holds the five solved cameras
- `outline.py` reads his hair's outline off 43 frames of the turning clip: how full the mass is and every spike that breaks it (saved in `spikes.npz`, no need to rerun)
- `sculpt.py`: `fuller` brings brow, cheeks and beard out to the drawn outline before painting; `settle` lowers the brow, broadens the nose and drops the lids after it, taking the paint along. The rest builds the skin, ears, eyes, teeth, neck, shirt collar and hair, and the moves: jaw, blink, browUp, browDown, smile, frown, wide, snarl
- `paint.py` paints it from five frames of `Thomas turning clip.mp4`, and from `Thomas full body.jpg` below the chin, and packs it
- `try_on.py` patches a copy of `page/`, and paints the drawing's throat inside that copy's open shirt. The full-body drawing has a necktie; it is left out, because the book gives him a shirt and a collar and no tie. It fails loudly if `app.js` has changed under it

Hair: the mass is his drawn hair laid on a solid. The big front clumps in `CLUMPS` were marked by hand in two or three drawings and solved into 3D (they agree to about 2.5 units). The spikes come from `outline.py`; how deep each sits is worked out, not seen.
Light on him falls in flat steps with hard edges (in `try_on.py`'s shader), and skin that turns away gets a bold dark edge.
`blender/` is another go at the hair, made in Blender. It is not used: its outline was further from the drawings in both profiles and from behind.

Pushed past the drawing on purpose, from Skylar's notes: brow a little lower, nose about 13% wider at the wings with a bent bridge, cheeks and jaw wider than the front drawing, lids lower and uneven, spikes up to 75% longer behind, crown spikes leaning back.
His two drawn profiles disagree by about 5 units at the brow and nose. The sculpt follows his right one (frame 196), the heavier, and so sticks out 3 to 5 units past his left one there. Skylar asked for more mass three times.
The page's camera stands about a step from his face, and that shrinks whatever lies further back. `closeup` gives back the crown's height and about half the width. Measured on the front drawing through that camera, his jaw is now about 5% wider than drawn, on purpose. `U` in each part is the shape before this, which is what the paint and `outline.py` line up with; `V` is what is shown.
Shout and Talking open about a third less than before and get a hard shadow under the lower lip from the shader (`gape`). Talking is jaw .19. Shout (jaw .5) is out of the set until a drawing shows his mouth open; the move is still in the head.
Brow and nose tip sit 2 to 4 units past his right drawn profile on purpose, from Skylar's notes on rounds 9 and 10. Also from those: `spread` moves the eyes 1.3 units apart each side (an early landmark check called them 3% wider than drawn; laid over the drawing they now line up), and `topheavy` makes the hair higher and about 5% wider than the outline read off the clip. `FLICKS` are six hand-placed spikes that break the outline from the back and the pure side.
Brow and nose sit on his right drawn profile (within about 1 unit from brow to nose bridge, 3 at the tip), with a straight nose, narrower wings and a thinner brow (`trim` in `sculpt.py`). Skylar chose this over a heavier version, which `THOMAS=heavy python3 try_on.py OUTDIR` still builds. Everything else is the same in both.
Round 15: the forehead opens outward to the temples (`flare`): drawn, it is about 1.28 times as wide as his eyes, and it measured 1.15 before. The chin dips under the lip and rounds under. The hair keeps a low floor of light, so its strands show a little where the fire doesn't reach.
Checked against the drawings for round 14: seen through the game's camera, his eyes already sit where they are drawn, and his hair already stands 4 to 20 units higher than drawn, depending on the side.
Round 16: several rounds of "heavier" and "taller" had added up, and from across a street his head no longer fit his body. Judge every change at standing distance too, beside `Thomas full body.jpg`. The crown, jaw and hair are back near the drawn proportions; the ears stand clear of the head; short bristles break the edge of the beard (`bristles`); the right brow is as solid as the left; the painted second ear, a gray blade in front of his right ear and a leaf-like spike on top are gone.
His face is toned to his own hands, Skylar's choice; `SKIN=bright python3 try_on.py OUTDIR` still builds the paler one.
Round 17: his hair leaned to his right, about 1.6 times as far out as on his left; the front drawing has 1.1. `topheavy` brings it to about 1.3.
Round 18, head on: his front is now painted straight from the one front drawing (`head_on` in `paint.py`). Averaged with the other four, then patched, its brows, nose shadow and folds had gone soft. The old pull that dragged his brows into a scowl is almost gone, his eyes are narrower, the nose is nearly straight, and the hair no longer stands a third too wide.
To compare fairly, look through a long lens at the drawing's own tilt, turned about 5 degrees: his idle pose turns his head that much.
The eye in profile: `seat` brings the front of each eyeball up to just behind the lids, checked against the lids shut, smiling and with the brows raised. The ball stands still and a glance slides its paint. The shelf of the brow arches over the eye and stops above the lids, and `paint.py`'s `brow` shades the skin under it instead of leaving it black. The shader keeps the eye lighter than the shadow round it. In the page a camera angle of 85 on his left and -75 on his right are the true profiles; at -85 you look from slightly behind and the eye is nearly hidden, as it should be.
Guessed: teeth, mouth lining, eye color, the shape under his hair and collar, how the front locks lie on the crown, the right ear and right temple (the left ones mirrored).
`paint.py`'s `flat` steps the soft falloff in the clip's paint into hard edges on the cheek, under the eye and round the mouth, and thickens the sideburn into the beard.
The page's coat collar stands 12 to 16 units higher beside his jaw than the drawing's and hid half of it. `lapels` in `try_on.py` brings it down in the copy only; the page's own body needs the same change if this head goes live.
Fitted to Thomas's body and collar on `skylar/project-thread-md0ye8` (PR 3, 9f6bc30). Pass that branch's `page/` as PAGE to see it.
Weight: about 45,000 triangles, 765 KB to download (680 KB on phones) against 900 KB for the drawings, lids and moods it would replace. Never tried on a real phone. At phone size without a graphics chip, a frame takes 10 to 31% longer than with the drawn head, depending on the run.
Wrong or unfinished: a front curl still reads a little like a horn from his right; the back of his hair is plain and the forge leaves it nearly black; close up the camera makes his face narrower than the drawing does.
