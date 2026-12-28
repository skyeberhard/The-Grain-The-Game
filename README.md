# The Grain: Game

A walk-around game set in The Grain, starting in Herrin's forge. Hand-drawn 2D that holds up in 3D, running live in a web browser on phone and computer.

## Where things are

| Folder | What it holds |
|---|---|
| `page/` | The game, ready to run. Matched the private live page on 26 December 2026. |
| `source/rig/` | Scripts that turn the drawn art into jointed characters |
| `source/painted/` | Tried and set aside: cuts Herrin's painted head out of the circle clip in `reference/` |
| `source/refine/` | The finishing step: book details, clean-ups and blinks, from the packed people to `page/` |
| `source/walk/` | Room scripts, page code (`site/`), and the tests (`test/`) |
| `blender/` | The forge, layout 2 (16 by 26 ft) |
| `reference/` | Skylar's Grok art and clips. The faces here are the standard. |
| `lore/` | What the book says about people and places, with chapters |
| `tools/` | Setup and checks |
| `HANDOVER.md`, `START-HERE.md` | How it was built, known faults, what was tried. `docs/HANDOVER.md` is the same file. |

## Run it

```
cd page && python3 -m http.server 8000
```
Then open http://localhost:8000.

## Test it

Run from the repo root. Needs Node and `xvfb`.
```
(cd source/walk/test && npm install)
mkdir -p tmp
export PUB="$PWD/page"
xvfb-run -a node source/walk/test/run.js 640 400 tmp/walk walk        # never walks through anything
xvfb-run -a node source/walk/test/run.js 480 300 tmp/lap lap:herrin   # also thomas, corra
xvfb-run -a node source/walk/test/run.js 480 300 tmp/round round      # Herrin's whole trip
python3 tools/check_files.py
python3 tools/check_lore.py /path/to/Worldbuilding
```
These run on a software renderer. They say nothing about speed on a real phone.

## Change a detail on someone

```
pip install numpy scipy opencv-python-headless pillow
python3 source/refine/refine.py thomas     # or herrin, corra, or no name for all three
```
Each person's details are in `source/refine/<who>.py`; the eyes and blinks are in `eyes.py`, Herrin's hands in `herrin_hands.py`, the other two's in `their_hands.py`, how they stand and hold things in `stance.py`, collars in `collars.py`, and everyone's expressions in `moods.py`. It reads `source/walk/body/` and writes `page/`, so running it twice is safe. No cut-out drawings needed.

## Rebuild it

Run `sh tools/setup.sh` once, then follow HANDOVER.md section 3. Known gaps:

- The 819 cut-out drawings (386 MB) aren't here. You need them only to redo the art.
- `source/walk/body/` holds bigger people than `page/` does: Thomas and Corra have their walks and twice the standing frames. `join.py` would put those in the page without the finishing step. Run `source/refine/refine.py` instead, or after it.
- The baked room files in `source/walk/pub/` aren't here. `join.py` needs them first; start from a copy of `page/`.
