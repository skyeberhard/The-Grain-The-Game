# The Grain: Game, start here

Written Dec 25, 2026 from Skylar's main Claude Duet channel; file list updated Dec 26 to match this branch. Read HANDOVER.md, beside this file, next.

## Files in this branch

134 files: the 104 packed game files, the 28 art files, this file and HANDOVER.md. None is over 50 MB, so there is no Git LFS.

| Folder or file | Files | Size | What it holds |
|---|---|---|---|
| `page/` | 16 | 16.3 MB | The page, ready to run |
| `source/walk/` | 59 | 21.3 MB | Page code, room scripts, tests |
| `source/rig/` | 27 | 90.6 MB | Character scripts, solids, skins |
| `blender/` | 1 | 27.2 MB | Forge layout 2 |
| `reference/` | 28 | 90.3 MB | Skylar's Grok art and clips |
| `docs/HANDOVER.md` | 1 | 10 KB | Same file as HANDOVER.md at the root |

HANDOVER.md was written before this branch existed. Its section 9 lists paths in the main channel's `grain-forge/` folder and says no repo has been made; the table above is the current list.

**Not in this branch:** `source/full-body/cutouts.tar` (385,832,960 bytes, the 819 cut-out drawings, only needed to redo the art). It is over GitHub's 100 MB file limit and stays in the main channel's files, at `/mnt/project-files/grain-forge/source/full-body/cutouts.tar`.

## Where things stand (from the helper that built it, plus stills checked)
- Live page, private: https://claude.ai/artifact/7hvyhDoxoSGPimAqSGR1VB
- Herrin, Thomas and Corra have skeletons with the drawn art applied. Herrin hammers and walks in the page. Thomas and Corra only stand and look around there; their walks are built.
- Never tested by us on a real phone or in a real browser. Skylar reported stutter on phone and computer with the earlier version and hasn't said whether the fix worked.
- No blinking or talking. Book mismatches: Thomas has all ten fingertips, Herrin's fingers all bend, Corra has a loose tail instead of a plait.

## Skylar's words
- "Replicate the drawn version exactly"
- "I'd opt for building skeletons and applying the art. then ironing out full range of movement for each character."
