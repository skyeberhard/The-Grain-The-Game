# Corra in Thomas's style (on trial)

A sculpted Corra from Skylar's drawings of 28 December 2026 (`reference/Corra new style *`). **Not on the live page.** `page/` and the first Corra are untouched until Skylar says yes. So far: her head, how her face moves, and her whole body in dress, belt, stockings and boots, painted from the drawings, and a light copy of her that walks in a trial copy of the page.

    sh source/corra/setup.sh MODELS      # once per machine
    sh source/corra/head/run.sh          # shape and paint, about a minute and a half
    sh source/corra/body/run.sh FOLDER   # body, joined to the head; pictures go in FOLDER
    cp -r page COPY; cd source/corra/page        # then the light copy, into a copy of the page folder (COPY as a full path)
    python3 body.py COPY && python3 head.py COPY && python3 try_on.py COPY
    node look.js COPY OUT plain|face|faces|turned|room|walk|stride
    python3 source/corra/head/look.py OUT.jpg [paint] [drawing numbers]

`setup.sh` was written down after the fact: each step has run, the whole file has not been run start to finish.

The small tools (cut-outs, camera solving, subdivision, ears, eyes) are Herrin's, loaded from `source/smith/`, which is not changed.

| File in `head/` | Does |
|---|---|
| `marks.py`, `solid.py`, `depth.py` | 478 marks on her face, which way each drawing looks, one camera per drawing |
| `shell.py`, `form.py` | the middle of her head; her measurements read off the drawings |
| `chart.py` | what color lies in every direction; used by eye to place the hairline (`LINE`) |
| `sculpt.py`, `sculpt_tools.py`, `strands.py` | face and head, hair, bun, ears; locks lying on the hair |
| `paint.py` | the drawings laid on it |
| `bust.py` | her shirt, collar and throat, shape and paint |
| `layers.py` | her loose hair, cut out of the drawings |
| `rig.py` | blink, brows, worry, frown, small smile; `rig.py OUT.mp4 STILLS.jpg` shows them |
| `fill.py` | the triangle filler the pictures use |
| `look.py`, `over.py`, `sheets.py`, `turntable.py` | pictures, next to the drawings; no graphics card needed |

## The clips
- Close-up: drawings 1 to 231 are used. After that Grok shuts her eyes, tips her head, turns her collar into a cowl and jumps behind her. 260 to 289 are steady and look down on crown and bun; they paint those.
- The turn stops about 40 degrees short of the front, so it can't be closed the way Herrin's is. The face marks on both ends tie it together (`ties`).
- The left side drawing is 12 higher than the right one, and ear and nose came out 27 deeper on one side. `cameras()` in `form.py` puts them in the middle.
- The drawing square behind her shows no bun, only a twist. Skylar chose the bun (she works in the ward), so it is there from all sides.
- Full body: drawings 178 to 188 face the wrong way. Drop them. Its ponytail is ignored.

## Round 2 (Skylar: "I prefer the hairdo along the top of the pictures")
- Her outline from the side is laid on both side drawings; `over.py OUT.jpg` draws it over them in red.
- Round her face the drawings stay as they are, on hair and skin alike, skin between the locks included. Locks that lie on the mass wear the paint under them.
- What hangs loose is cut out of the drawings (`layers.py`), one piece for about every 9 degrees round her, and shows only from about its own direction. Strands modeled one by one looked like string. The idea is Herrin's (`source/smith/head/fringe.py`).
- The bun is painted from the side drawings, and from behind from the back drawing, so the drawn twist and the bun both hold.

## Collar and shoulders
- The shirt is what is left when every third drawing has cut away all that lies outside her outline in it. The collar is a sheet of its own, laid on lines traced on the front, side and back drawings (`SIDE`, `OTHER`, `BACK`, `FRONT` in `bust.py`), and wears the drawn collar between those lines. Where the drawn collar covers the shirt, the shirt carries on the cloth next to it.
- From behind her collar is drawn about 100 lower than from the side. It sits where the side drawings have it.
- One piece of loose hair shows at a time, so it no longer doubles.

## From the side
Her face wears the side drawings there (`cheek` in `layers.py`), because the front drawing can't show brow, eye and temple from the side. Eye, nose and mouth change over between 20 and 29 degrees off the side view, temple and cheek more slowly.

## Body
Four drawings carry it: 1 (front), 64 (her left), 118 (back), 169 (her right).

| File in `body/` | Does |
|---|---|
| `cut.py` | the clip and the front picture cut off the gray page |
| `body3.py` | sizes, joints and bones; how the head sits on the body (`to_head`) |
| `parts.py` | trunk, skirt, belt, sleeves, forearms, hands, legs, boots: rings measured at each height on the front and side drawings, with weights for the shared 33 bones |
| `paint.py` | the drawings laid on it |
| `hands.py` | the hands, made straight from the drawn palm's outline and painted with that palm and the back of the hand from drawing 118; the burn on her right forefinger |
| `see.py`, `whole.py`, `sheets.py` | body alone (`line` draws the drawn outline over it), body with head, the sheets and the turning clip |

- Carving her shape out of all the outlines at once came out lumpy. Four drawings and rings fit the drawn outline within a few units.
- The front drawing looks down on her a little and the side ones don't, so the head tips 4.7 degrees with the turn (`NOD`).
- The hanging hands face her thighs; the drawing holds the palms forward.

## Neck, collar and anatomy (Skylar: "I see a neck seam. Does she seem like anatomically correct?")
- Throat and chest are one skin set back inside the open collar. It twists between jaw and collar (`held` in `whole.py`), and where they meet both wear the front drawing. The collar is cloth of its own, laid on the shoulders (`collars`).
- No ink from the drawn shoulders or collar is left among the loose hair; it turned with her head.
- Changed against the drawings: jaw narrower and black only under the chin, shoulders back on the drawn line, a slight chest curve from the side, calves that taper, no smudges between the fingers. Height (about seven heads), arms and hand size already fitted.

## An ordinary woman dressed for ward work (Skylar: "she just doesn't look normal")
Three tries, each easy to leave out: put `WITHOUT=shift`, `shape` or `stance` (or several, with commas) in front of the build commands.
- `shift`: a plain undyed undershirt up to just under her collarbones. **A guess**: no drawing shows one, and book version 39 never says what is under the gray smock. It does say boots and "thick brown stocking" [ch21], and gives no age, height or build beyond "a young woman" [ch03].
- `shape`: measured against the four drawings, her waist was 9% too wide, the small of her back 5 to 7 units too full, shoulders and cuffs 3 to 10 too wide, with a square corner from three-quarter views. All are back on the drawn line. Not from the drawing: boots a tenth narrower (length kept; drawn, they are as wide for her height as a man's) and a slight hollow in the cloth at the middle of her chest.
- `stance`: feet about a quarter nearer than drawn, one a little ahead, and her hips rest over one leg, changing now and then.
- Head to height, hand size, dress length and boot length already matched.

## From the second turning clip (29 December, on trial beside the others)
Put `LOOK=third` in front of every command. After `setup.sh`: in head/ `third.py`, `sculpt.py`, `paint.py`, `sculpt.py`, `paint.py dress`, `layers.py`; in body/ `paint.py`; then the page commands. Without it, or with `LOOK=second`, the earlier rounds build as before.

- `head/third.py` brings the clip's drawings to where the close-up's cameras would see them, so hair, bun and loose hair are painted and cut with the same scripts. Her face is still the close-up's.
- `LIFT` in `body/body3.py` is the longer neck, 7 units (about 1 cm). The page gets it from `her.json`.
- Back, collar behind, her right side and boots come from drawings 121 and 172 of the clip.
- Chest: the finished model sat 3 to 4 units inside the side drawing's line; `parts.py` puts it on it. No more than drawn.
- Picks: the bun sits in the middle behind (the front drawing has it out to her right); the hands stay as they were (the clip changes them from drawing to drawing).
- Guessed: the crown, which no new drawing looks down on, and the skin on the back of her neck.
- Round 14, in `body/throat.py`: the black under her chin starts at her jaw and thins along it, as drawn; one tone round her neck; the side drawings' cheek locks are painted on her own skin too, so they stay as she turns; loose hairs at her nape. `form.py` narrows her neck behind the jaw to the clip's width.
- Faults: her hair was enlarged four times, so its strokes are thick and soft next to her face (waiting on a close-up turn); a faint step in tone is left on the side of her neck; the cheek locks thin out a little between side and front; loose bits at the outline can look cut off close up. Never tried on a phone.

## From the second drawings (29 December, on trial beside round 10)
Put `LOOK=second` in front of the body and page commands. Without it everything builds as in round 10. `reference/Corra second style *`: a front and her left side; `body/cut.py` cuts them out.
- From the new front: dress, collar, V, undershirt, badge, belt, sleeves, boots. From the new side: depth, side outline, side paint. Her right side is the left one turned over, without the knot and sash.
- Same skeleton. `drop` in `body3.py` moves each height to where the new drawings have it: belt 14 higher, boot tops 18 lower. Tables under `if SECOND` in `parts.py` hold the new widths.
- Her face, hands and hair shape are unchanged. Her hair is lightened to the new brown when the page copy is packed (`brown` in `page/head.py`), not her brows.
- Choices, all easy to change: the face from the first close-up (the new front has streaks and dark marks under the eyes); the bun stays low and centered as in the side drawing (the front one sits to her right); the folded collar and badge from the front (the side drawing has neither like it); the hem halfway between the two.
- Collar (`lay` and `flap` in `body/whole.py`): each flap follows the drawn fold and edge and wears one picture, so it has no join. Behind her shoulders the drawing stops; the same cloth is carried on round.
- Neck (`body/throat.py`): from the new front down to the undershirt. The underside of her jaw faces no drawing: one flat shade with a darker one under the chin, by eye.
- Boots: outline read off the side drawing, toe a seventh narrower than round 11, brown soles.
- Not drawn: her back, carried over from the first set on the new shape; her head and neck, so the longer neck and fuller, tidier bun of the side drawing are not in yet.

## In the page
`page/` makes the light copy: about 106,000 triangles on show, from about 700,000. She moves by the shared `motion.js`, with Herrin's turn and arm limits and a lighter, quicker step (`JOINTS` in `page/body.py`). Hidden thighs are slimmed so they stay inside the dress. Her hanging fingers are closed up and curled (`gathered` in `body/hands.py`; the drawing holds them spread). The dress's swing is evened out from waist to hem so its folds never bend into an S (`straight_` in `try_on.py`). Her outline is the sculpt's own; skin cut from the edge of the drawings left specks. The page tests in the main README pass on the copy. `SCALE=2` before `look.js` gives pictures at double size.

## Face
The blink is drawn: drawing 42 of the close-up clip has her eyes shut, and those lids come in as her own come down. Her right lid is the left one mirrored. Worry, brows up, frown and smile are made up and kept small. Her mouth can't open: no drawing shows it.

## Guesses
The cloth under her arms and on the inside of the legs, which no drawing shows (whole cloth from the back of her skirt; stockings and boots take the outer side's paint); the soles; the ink strokes on her knuckles and nails. From about 330 degrees on the clip has no drawings; the loose hair there is the other side's, mirrored. The sides and back of her neck; how the bun joins her head; how strong the shadow under her jaw is. How her arms hang at rest, all the step numbers, how far her head tips (2.4 degrees on the page), the slimmed thighs, the plain skin between her fingers, the shaded inside of her collar.

## Still wrong
- Small jagged joins where the collar's own cloth meets the front of the dress. The tops of her shoulders are plain and faintly rippled: no drawing looks down on them.
- Crumbs of skin among the curls below her right ear, and short bits of loose hair beside her far eye, from her right three-quarter. Her cheek jumps from the side drawing to the front one at about 318 degrees. Gray patches on that cheek, where the clip has no drawings. A small dark mark under the jaw from behind.
- A darker stripe down the inside of her right forearm stops halfway. Soft joins at the back of the boots.
- Loose hair changes from one piece to the next about every 9 degrees.
- Her hair is darker and heavier than drawn at full length.
- Never on a phone.
