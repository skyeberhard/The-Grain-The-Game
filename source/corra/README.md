# Corra in Thomas's style (on trial)

A sculpted Corra from Skylar's drawings of 28 December 2026 (`reference/Corra new style *`). **Not on the live page.** `page/` and the first Corra are untouched until Skylar says yes. So far: her head, bare and with a first coat of paint. No rig, no body, not in a trial page yet.

    sh source/corra/setup.sh MODELS      # once per machine
    sh source/corra/head/run.sh          # shape and paint, about a minute
    python3 source/corra/head/look.py OUT.jpg [paint] [drawing numbers]

`setup.sh` was written down after the fact: each step has run, the whole file has not been run start to finish.

The small tools (cut-outs, camera solving, subdivision, ears, eyes) are Herrin's, loaded from `source/smith/`, which is not changed.

| File in `head/` | Does |
|---|---|
| `marks.py`, `solid.py`, `depth.py` | 478 marks on her face, which way each drawing looks, one camera per drawing |
| `shell.py`, `form.py` | the middle of her head; her measurements read off the drawings |
| `chart.py` | what color lies in every direction; used by eye to place the hairline (`LINE`) |
| `sculpt.py`, `sculpt_tools.py`, `strands.py` | face and head, hair, bun, ears; the loose curls |
| `paint.py` | the drawings laid on it |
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
- Bundles of loose hair hang from behind her ears, her nape and the bun. The bun is painted from the side and back drawings.

## Guesses
How deep each curl hangs; every loose hair not traced in `strands.py`; the sides and back of her neck; how the bun joins her head; how strong the shadow under her jaw is.

## Still wrong
- A muddled dark patch on top, where the front drawing and the one from above meet.
- The bun is smaller and rounder than drawn, and from behind its edge shows as a ring.
- The top of her ears is covered; the drawings show the whole ear. The hair's edge there is still too straight.
- Her outline has short stubs where the drawings have long loose loops, and the hanging hair is stringier than the drawn curls.
- Freckles stop too soon on her right cheek, where the shade from the front drawing also ends in a line.
- Far too many triangles for a phone (about 510,000).
