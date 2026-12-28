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
| `look.py`, `sheets.py`, `turntable.py` | pictures, next to the drawings; no graphics card needed |

## The clips
- Close-up: drawings 1 to 231 are used. After that Grok shuts her eyes, tips her head, turns her collar into a cowl and jumps behind her. 260 to 289 are steady and look down on crown and bun; they paint those.
- The turn stops about 40 degrees short of the front, so it can't be closed the way Herrin's is. The face marks on both ends tie it together (`ties`).
- The left side drawing is 12 higher than the right one, and ear and nose came out 27 deeper on one side. `cameras()` in `form.py` puts them in the middle.
- The drawing square behind her shows no bun, only a twist. Skylar chose the bun (she works in the ward), so it is there from all sides.
- Full body: drawings 178 to 188 face the wrong way. Drop them. Its ponytail is ignored.

## Guesses
How deep each curl hangs; the fine hairs at her outline; the sides and back of her neck; how the bun joins her head; how strong the shadow under her jaw is.

## Still wrong
- A muddled patch on top, where the front drawing and the one from above meet.
- The edge of the hair at temples and nape is too even: a fringe, not strands growing out of the hair.
- Freckles stop too soon toward the ears, and a few short marks are left on her left cheek.
- The bun is a smoother ball than drawn, and her outline has fewer loose loops.
- Far too many triangles for a phone (about 360,000).
