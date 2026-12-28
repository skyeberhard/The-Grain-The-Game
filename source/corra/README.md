# Corra in Thomas's style (on trial)

A sculpted Corra from Skylar's drawings of 28 December 2026 (`reference/Corra new style *`). **Not on the live page.** `page/` and the first Corra are untouched until Skylar says yes. So far: her head, bare and painted, and her shirt from the collar down to where the close-up drawings end, and how her face moves. No body, not in a trial page yet.

    sh source/corra/setup.sh MODELS      # once per machine
    sh source/corra/head/run.sh          # shape and paint, about a minute and a half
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
- What hangs loose is cut out of the drawings (`layers.py`), one piece for every 10 degrees round her, and shows only from about its own direction. Strands modeled one by one looked like string. The idea is Herrin's (`source/smith/head/fringe.py`).
- The bun is painted from the side drawings, and from behind from the back drawing, so the drawn twist and the bun both hold.

## Collar and shoulders
- The shirt is what is left when every third drawing has cut away all that lies outside her outline in it. The collar is a sheet of its own, laid on lines traced on the front, side and back drawings (`SIDE`, `OTHER`, `BACK`, `FRONT` in `bust.py`), and wears the drawn collar between those lines. Where the drawn collar covers the shirt, the shirt carries on the cloth next to it.
- From behind her collar is drawn about 100 lower than from the side. It sits where the side drawings have it.
- One piece of loose hair shows at a time, so it no longer doubles.

## From the side
Her face wears the side drawings there (`cheek` in `layers.py`), because the front drawing can't show brow, eye and temple from the side. Eye, nose and mouth change over between 20 and 29 degrees off the side view, temple and cheek more slowly.

## Face
The blink is drawn: drawing 42 of the close-up clip has her eyes shut, and those lids come in as her own come down. Her right lid is the left one mirrored. Worry, brows up, frown and smile are made up and kept small. Her mouth can't open: no drawing shows it.

## Guesses
From about 330 degrees on the clip has no drawings; the loose hair there is the other side's, mirrored. The sides and back of her neck; how the bun joins her head; how strong the shadow under her jaw is.

## Still wrong
- Faint breaks in the folds of the shirt on her left shoulder, where the front and side drawings meet, and a blocky shadow under both collar points.
- Scraps of black ink and a thin pale gap are left between her hair and the collar at some angles.
- As she turns, her loose hair jumps from one piece to the next every 10 degrees, and her eye and nose change over quickly between three-quarter and side.
- The black shadow under her chin is heavier than drawn from three-quarters.
- The small smile hardly reads from the front.
- Never on a phone. The 36 pieces of hair and 4 of her face are 40 pictures to load, and there are about 700,000 triangles, half of them shirt and throat; far too many until they are thinned out.
