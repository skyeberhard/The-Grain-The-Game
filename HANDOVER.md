# The Grain: Game, handover

Written Dec 25, 2026 (Central), from the task that built Herrin's forge. For someone who never saw that task.
Everything below was made in a cloud workspace. Nothing is installed on Skylar's PC.

> **Update, 29 December 2026:** The game is PC only, with mouse and keyboard, on Skylar's word; ignore what's said below about phones. The page now wears the sculpted, repainted Thomas from `source/sculpt/`. His older files are in `source/sculpt/before/`.

> **Update, 26 December 2026:** `source/refine/` now finishes all three people after step 10. It adds the book details that were missing, blinks, and fixes for the smears on Herrin's hips, the cut line at his neck, Corra's hair slicing across her ear and the bare patches by her neck. Sections 5, 7 and 8 below describe the page before that. It has now run in desktop Chromium on a software renderer; still not on a real phone.
>
> **Herrin, round 2, same day:** his chest apron is now a second layer (`bib`) with real holes and the vest drawn behind it. The right hand has its own skin on the sheet. He has three expressions (`herrin-moods.webp`, laid over the head drawings like the blinks): a squint at the anvil, hard when he stops, dry amusement at Corra's desk. The roar was tried and cut, because an open mouth drawn by script looks pasted on. It needs a drawing.
>
> **The look is firelit** (Skylar, 2026-12-26: "Lets stick with firelit"). Same drawings, relit in the page's shaders (`LIT` in `app.js`), with real cast shadows. The "Light" button steps through forge, day, moon and rain. Out of doors Herrin stands alone in Tanner's Row or his own yard, two simple backdrops built in `source/walk/site/outside.js`. How he takes the light is `person()` in `app.js`: leather, skin, hair and cloth are told apart by body part and by color in the drawing, and shine differently. Skylar's four reference pictures set the levels (`reference/Light *.jpg`): color stays his own by moonlight, only dimmer, with a thin cool edge; wet leather shines in broken glints; every scene has a dark patch under the feet (`under()`, from a depth picture taken from below the floor). Those pictures are for light only: their whole apron, even forearms, second anvil, thatch and shop sign go against the book or aren't in it. The older drawn look and the painted head (`source/painted/head.py`) are off the button but kept: `forge.wear(0)` and `forge.wear(2)` in the browser console.
>
> **Thomas and Corra, hands and expressions, 2026-12-26:** both had Herrin's hand skin. Now each has their own, left and right (`source/refine/their_hands.py`). Thomas: thick fingers, black-rimmed nails, dirt. Corra: slimmer, no hair, clean short nails, a small burn on the right forefinger. Three expressions each (`moods.py`): Thomas wary, dry, worried; Corra smiling, giving orders, worried. `mind()` in `app.js` picks them: Thomas is wary and Corra smiles when you are near, or when Herrin greets her; alone, each has a passing thought. Guessed: which finger is burned, his small scars, the choice of expressions and when they show. Still wrong: Corra's burn is mostly hidden by her curled fingers, and her mouth does not change in full profile.
>
> **Corra's jaw and collar, same day:** the 3D shell her head is drawn on was smaller than the drawings, which cut off her chin from the side and the loose curls by her neck. `source/refine/collars.py` grows the shell (`fit`), takes the smeared slice of collar out of the head drawings (`undress`, `tuck`) and builds a turned-down collar as its own piece (`collar`), after her reference pictures. Her face area is left alone on purpose: growing it stretched the eyes. Guessed: how wide the collar is and its stitching. Still wrong: a faint step in skin tone at the base of her neck.
>
> **Herrin and Thomas, same check, same day:** both lost the tip of the nose, and Thomas his hair spikes; fixed with the same `fit`. Their collar seams had another cause: the head drawings end in a slice of clothing that never met the clothing on the body. Thomas now has a real coat collar (`collars.py`) and a throat drawn to a point (`throat` in `thomas.py`). Herrin's vest and straps are taken out of the head drawings (`vest`) and carried up over his shoulders on the body (`shoulders`, both in `herrin.py`). Guessed: the stitching on Thomas's collar. Still wrong: Thomas's collar is rounder and lies more open from the front than the drawing, his throat is flat, and Herrin's shirt collar still ends in a straight line at the bottom.
>
> **Second look by a fresh pair of eyes, same day.** What read as "off" was mostly the bodies, not the faces. Fixed: sleeves no longer look pinned on (a sleeve gets a full ink line only where it stands clear of the body, `parts()` in `app.js`; the shoulder slopes into it, `slope()` in `stance.py`); the dark patch under the feet no longer paints a band across everyone's shoes; Thomas and Corra let their arms hang (`hang()`, `curl()`); Thomas's hand used to float a hand's width in front of the spade and now grips a crossbar on it (`spade()`, `hold()`); both collars are rebuilt between two lines read off the drawings (`fold` and `hem` in `collars.py`), Thomas's turned up with points; Corra has the drawing's slip-ons, a shorter pen, and no stray line on her shin; Herrin's right forearm is exactly half as big again [ch02] and lost the leftover marks at the elbow. Guessed: the crossbar on the spade, the arm angles, how far the hands curl. The drawing's necktie is left off Thomas on purpose: the book gives him none. Still wrong: a step where coat top and coat skirt meet at his hip; Corra's hair has one double-image moment as you pass behind her right shoulder; close up, faces are still flat drawings. This replaces the "still wrong" notes on Thomas's collar above.
>
> In the firelit look `lap:herrin` reports 1 or 2 jumps of 138, and did before the shadows went in. It counts frames that change 1.6 times more than usual, and the usual is lower in the dark. The drawn look still reports 0. Speed on a real phone is not measured; shadows draw everyone two more times.

## 1. What exists today

A private web page, **Herrin's Forge**: https://claude.ai/artifact/7hvyhDoxoSGPimAqSGR1VB
You walk around the forge (WASD or arrows, and drag with the mouse), and Herrin, Thomas and Corra are in it as jointed 3D bodies wearing Skylar's Grok art.

- **Herrin** hammers a hot bar, stops, walks to Corra, stands, walks back.
- **Thomas** stands by the door with a hand on a spade, breathing and glancing around.
- **Corra** stands at the back bench, breathing and glancing around.
- Buttons circle each of them once. The **fps** button (top right) shows the frame rate.

It is plain WebGL2 in one `app.js`, with no libraries and no engine. About 16 MB to load.

**Speed never measured on a real PC by us.** It has only run on a software WebGL2 harness (section 6). Skylar saw stutter on phone and computer with the *flat-card* version. The 3D version should fix the cause (nothing is unpacked while you circle), but Skylar's own fps numbers are the only real proof.

## 2. The art rules (Skylar's words and choices)

- Target: "Replicate the drawn version exactly." The Grok art is the look. Ink outlines, flat tones, hard shadows, painted room.
- "I'd opt for building skeletons and applying the art. then ironing out full range of movement for each character."
- One real body per person, never a stack of flat cards. The face and hair are the exception: they always come straight from a Grok drawing (section 3, step 6).
- Forge layout 2 is the one Skylar kept (16 by 26 ft, hearth on the long side wall, door at the end). Hammering timing: "Timing's good", so keep it.
- "Leave Jory for now." Turning to face the visitor is on hold.
- Original world only. No known characters or places.
- Canva: free allowance only. Unreal: not installed; Skylar's PC has 16 GB RAM, half of what Epic recommends.

## 3. From a Grok set to a moving body, in order

What Skylar supplies per person: one full-body circle clip, arms out in an A shape, empty hands, plain grey background, one steady turn, head to shoes in frame. (Second clip, from above and below, is not used yet.)

Paths in the scripts assume the work folder is `/home/user/forge`, with `rig/` and `walk/` inside it. Python 3.13 with numpy, scipy, scikit-image, numba, opencv-python-headless, pillow (bpy 5.2 only for the room). Pick the person with the environment variable `WHO` (`herrin`, `thomas`, `corra`).

| Step | Script | What it does | Makes |
|---|---|---|---|
| 1 | ffmpeg, then `walk/full.py` | Split the clip into frames, cut the person off the grey | `walk/fq/<clip>_<frame>.png` |
| 2 | `walk/cards.py` (edit by hand) | Says which way each frame faces, the turning axis, and per-person fixes (Thomas lighter and no necktie, Herrin's crossed straps, Corra's hair kept to one style) | used by all later steps |
| 3 | `rig/solid.py <who>` | Carves one solid shape from every outline. Uses `hull2.py`, `hull3.py` | `rig/<who>/h3.npz` |
| 4 | `rig/body3.py` (edit by hand) | Joint positions `J` per person, read off the solid | used by all later steps |
| 5 | `rig/parts.py` (Herrin) or `rig/cast.py` (Thomas, Corra) | Builds the body as tubes, a hanging sheet and modelled hands (`hand.py`), with skeleton weights. A new person = a new entry in `CF` at the top of `cast.py` | geometry, in memory |
| 6 | `rig/tex.py` | Peels a flat picture for each part off the drawings that face it. `draw.py heads()` cuts the 60 head drawings | `rig/<who>/tex.npz`, `heads.npz` |
| 7 | `rig/show.py` | Poses, hangs the cloth, inks and paints a still. Every other script draws through it | pictures |
| 8 | `rig/move.py`, `gait.py`, `anim.py` (Herrin's strike), `act.py` (Thomas, Corra) | Poses, the walk with planted boots, the loops | poses |
| 9 | `rig/film.py <start> <step>`, then `film_join.py` | Test film of the whole range of movement (latest: `drawn model/9 All three going through their moves.mp4`) | frames in `/tmp/film` |
| 10 | `rig/ship.py` | Packs mesh, loops, cloth, skin sheet and head sheet for the page | `walk/body/<who>.bin/.json/-skin.webp/-head.webp` |
| 11 | `walk/join.py` | Copies those and the site into `walk/pub/` and writes `forge.json` | `walk/pub/` |

Herrin also needs `rig/views.npz` (228 MB, not kept): run `draw.py`'s `prep()` once to make it from the cut-outs.

Things that cost time to learn:
- **Check the angle labels by the hands, not the face.** Grok turns the head ahead of the chest, so in-between drawings disagree with each other. For the trunk, `tex.py` trusts only the front, both sides and the back; the others only fill holes.
- **The head is drawn from the nearest two Grok drawings**, picked by where you stand. That keeps the face exact, and it is why there is no lip or eye movement yet.
- **Corra's tail of hair** is its own mesh, hidden when you are within 52 degrees of her front, or the front drawing leaks onto it.
- Hanging cloth is a sheet laid row by row over the legs (`cast.py hang()`, Herrin's apron in `show.py hang()`), worked out beforehand for every frame of every loop. The page adds the trailing with springs.
- Pixels per meter differ per person (each clip is framed differently): Herrin 565.6, Thomas 524.6, Corra 635.7. Get this wrong and someone is 5 ft 2.

## 4. How the page is built and updated

- **Room:** `walk/prep.py` (from `ready.blend`) > `bake.py` (light, Cycles) > `paint.py` and `mesh.py`. Makes `forge.bin`, `forge.json`, `shell.webp`, `shell-half.webp`, `things.webp`. No need to rerun it unless the room changes.
- **Code:** `walk/site/app.js` and `index.html`. People are listed in `PEOPLE`; Herrin's round is `ROUND` and `live_()`; Thomas and Corra only play `rest`.
- **Updating:** run `join.py`, run the tests, then publish only the changed files to the same artifact (slug `364dd8f9-af66-4c44-b6cb-b9ebaa03bb32`) with the live version as the base. It stays private to Skylar.
- The page still holds about 180 old flat-card pictures nobody loads. Removing them needs Skylar's OK.
- `.bin` files are not served to people on a public link, so a public version needs them in another format or on another host.

## 5. Book or guess

Text used: "Book one v36", Dec 24, 2026.

**From the book:** Thomas in Herrin's doorway with coals behind Herrin (ch 2); hammer rack within a step of the anvil (ch 5); bench as far from the door as you can get (ch 23); Herrin's spark-spot scars (ch 2) and fingers that don't all bend (ch 5); Corra's plait with a bit of bandage at its end (ch 36, 38, 42); Thomas's one scar above the ear (ch 1) and missing right little fingertip (ch 1, 15).

**Guessed:** the room's exact size and everything the book leaves open (each object in the Blender file carries a `source` note, chapter or guess); heights (Herrin 6 ft, Thomas 6 ft 3, Corra 5 ft 6); the look of Thomas's spade; Corra's loose tail instead of a plait; soles, palms, inner sleeves, the lining of the coat, and hands (one modelled hand, resized, with each person's own skin drawn on it).

**Does not match the book yet:** Thomas has all ten fingertips; Herrin's fingers all bend; Corra has no plait.

**Open question for Skylar:** ch 17 says nobody had stood on the far side of the anvil in thirty years, but Thomas was Herrin's striker for seven weeks (ch 5, 8), and a striker stands there.

## 6. Tests

`walk/test/` runs the real page code on a software WebGL2 (`npm install` there, then `xvfb-run -a node run.js W H out <what>`):
`walk` (wander, never inside anything), `lap:<who>` (jumps while circling), `round` (Herrin's whole trip), `clip:<k>/<n>` (film), or a JSON list of camera spots.

Last run, Dec 25: 0 errors; 0 times inside something; 0 jumps of 138 frames circling Herrin, 2 small ones circling Corra (her hair switching in and out).

## 7. Known faults, worst first

1. Speed not proven on a real PC.
2. Faces don't move: no blink, no scowl, no speech in 3D. (Blinks and scowls exist for Herrin's head only, in the older `drawn-acting` work.)
3. The collar and hair turn with the head, so a big head turn shows a step at the neck.
4. A faint smudge beside Corra's badge, and a repeated crease where two drawings meet on Thomas's coat front.
5. Sleeves don't trail. Skin-colored specks on Herrin's hip.
6. Thomas and Corra have a finished walk, but the page doesn't use it.
7. Thomas's spade is fixed to the floor by his boot; he can't pick it up or dig yet.

## 8. Next steps

1. Get Skylar's fps numbers from a PC (the fps button, top right).
2. Give Thomas and Corra something to do in the forge (their walks are ready).
3. Blinks for all three, from Grok's drawings.
4. Fix the book mismatches: Thomas's fingertip, Herrin's stiff fingers, Corra's plait (needs a new Grok clip).
5. On hold until Skylar says: turning to face the visitor, Jory.

## 9. What the repo needs, and what can stay behind

All paths are under `grain-forge/`. GitHub refuses single files over 100 MB.

**Needed (about 155 MB)**

| What | Path | Size |
|---|---|---|
| The page, ready to run | `walk-around/page files.tar` | 16 MB |
| Page code, room scripts, tests | `source/walk/` (without the old `*_v1.py`) | 21 MB |
| Character scripts | `source/rig/*.py` | 0.2 MB |
| Herrin's older rig, still loaded by `draw.py` | `source/rig/rig.npz` | 20 MB |
| Each person's solid and skins | `h3.npz` and `tex.npz` in `source/rig/herrin/`, `thomas/`, `corra/` | 70 MB |
| Forge layout 2 in Blender | `blender/herrins-forge-layout-2.blend` | 27 MB |

**Needed to redo the art, too big or too heavy for plain git (use Git LFS, or leave here)**

| What | Path | Size |
|---|---|---|
| Skylar's Grok art and clips | `reference/` | 87 MB |
| The 819 cut-out drawings | `source/full-body/cutouts.tar` | 386 MB |

**Can stay behind (about 1.6 GB):** `heads.npz` in `source/rig/thomas/` and `corra/` (84 MB, `draw.py` makes them again), the loose `h3.npz` and `tex.npz` in `source/rig/` (copies of Herrin's), `source/drawn-acting` (410 MB; keep if blinks are wanted soon), `source/drawn-model` (310 MB), `source/turning-cards` (228 MB), `source/turntable` (57 MB), `source/moving-face`, `source/grok-test`, the loose scripts in `source/`, every other file in `blender/` (425 MB), and `turntable/`, `drawn model/`, `video/`, `pictures/` (about 100 MB of test renders).

Nothing has been deleted, and no repo has been made.
