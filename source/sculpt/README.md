# The sculpted head, on trial

Thomas's head as real geometry with a rig, made from the drawings in `reference/`. **Not on the live page.** Skylar asked to see it beside the current head first.

    python3 try_on.py OUTDIR [PAGE]   a copy of the page where Thomas wears it; serve OUTDIR and open it
                                  window.sculpt.on = false puts the drawn head back
                                  window.sculpt.w = { jaw: 1, browDown: .8 } moves it; window.sculpt.look = [.4, 0] turns the eyes

- `measure.py` solves his face in 3D from the drawings (results are saved here, no need to rerun). `outline.npz` is how far the hair stands out, from the outlines of all 60 drawings
- `sculpt.py` builds the skin, ears, eyes, teeth, neck, shirt collar and hair, and the moves: jaw, blink, browUp, browDown, smile, frown, wide, snarl
- `paint.py` paints it from five frames of `Thomas turning clip.mp4`, and from `Thomas full body.jpg` below the chin, and packs it
- `try_on.py` patches a copy of `page/`, and paints the drawing's throat inside that copy's open shirt. The full-body drawing has a necktie; it is left out, because the book gives him a shirt and a collar and no tie. It fails loudly if `app.js` has changed under it

Hair: the mass is his drawn hair laid on a solid. The loose clumps in `CLUMPS` were marked by hand in two or three drawings and solved into 3D (they agree to about 2.5 units).

Guessed: teeth, mouth lining, eye color, the shape under his hair and collar, how the front locks lie on the crown, the right ear and right temple (the left ones mirrored).
Fitted to Thomas's body and collar on `skylar/project-thread-md0ye8` (PR 3, 9f6bc30). Pass that branch's `page/` as PAGE to see it.
Weight: about 37,000 triangles, 700 KB to download (610 KB on phones) against 900 KB for the drawings, lids and moods it would replace. Never tried on a real phone. At phone size without a graphics chip, a frame takes about 12% longer than with the drawn head, and about 50% longer while the face moves.
Wrong or unfinished: the front tuft is still busier than the drawing's; the back of his hair is rounder and plainer; his half smile looks smug; seams show inside the mouth corners when he shouts.
