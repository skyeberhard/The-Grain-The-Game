# Working on The Grain: Game

Read README.md, then HANDOVER.md. For anything about a person or a place, read `lore/`, starting with `lore/art-vs-book.md`.

## Rules
- Build on what's here. Don't redo the page, the skeletons or the characters from scratch.
- Faces stay exact to the drawn art in `reference/`. Skylar: "Replicate the drawn version exactly".
- The look: ink outlines, flat color, hard-edged shadows, painted rooms lit by fire.
- The book decides facts. When the art and the book disagree, add it to `lore/art-vs-book.md`. Say what was guessed.
- The novel lives in `skyeberhard/Worldbuilding`. Read it there, never edit it from here, and don't copy chapters in.
- When a newer draft arrives, change `DRAFT_REF` and `CHAPTERS` in `tools/check_lore.py` and `lore/README.md`, then rerun the check.
- The live page is private. Don't make it public or publish to a new address without Skylar's go-ahead.
- On hold until Skylar says: Jory, and people turning to face the visitor.

## Showing work
Pictures and clips, not long text. Be blunt about what looks wrong. The game is PC only, mouse and keyboard; don't plan for phones. Speed counts only when it's measured on a real PC.

## Before a pull request
Run the tests in README.md that cover what changed. Page code lives in `source/walk/site/`; keep `page/app.js` and `page/index.html` the same as it.

Plain git, no LFS: uploads to LFS are blocked from Claude's cloud sessions. Keep files under 50 MB.
