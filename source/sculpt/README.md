# The sculpted head, on trial

Thomas's head as real geometry with a rig, made from the drawings in `reference/`. **Not on the live page.** Skylar asked to see it beside the current head first.

    python3 try_on.py OUTDIR [PAGE]   a copy of the page where Thomas wears it; serve OUTDIR and open it
                                  window.sculpt.on = false puts the drawn head back
                                  window.sculpt.w = { jaw: 1, browDown: .8 } moves it; window.sculpt.look = [.4, 0] turns the eyes

- `measure.py` solves his face in 3D from the drawings (results are saved here, no need to rerun). `outline.npz` is how far the hair stands out, from the outlines of all 60 drawings
- `sculpt.py` builds the skin, ears, eyes, teeth, neck, shirt band and hair, and the moves: jaw, blink, browUp, browDown, smile, frown, wide, snarl
- `paint.py` paints it from five frames of `Thomas turning clip.mp4` and packs it
- `try_on.py` patches a copy of `page/`. It fails loudly if `app.js` has changed under it

Guessed: teeth, mouth lining, eye color, the shape under his hair and collar, and the right ear, which is the left one mirrored.
Fitted to Thomas's body and collar on `skylar/project-thread-md0ye8` (PR 3). Pass that branch's `page/` as PAGE to see it.
Weight: about 38,000 triangles, 700 KB to download against 900 KB for the drawings, lids and moods it would replace. Phones get a half-size picture. Moving the face takes about 1.6 ms a frame on a processor slowed four times. Never tried on a real phone.
Wrong or unfinished: fringe points still too alike; a thin seam where the throat meets the chest; some specks at the ear's front edge.
