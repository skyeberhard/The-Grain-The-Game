"""Check that every quote in lore/ is really in the chapter it cites.

Run: python3 tools/check_lore.py /path/to/Worldbuilding [git-ref]

A checked line looks like:  - Gray eyes. "She had gray eyes and a crumb." [ch04]
Every "quoted" part must appear in one of the chapters in the brackets.
"""
import re
import subprocess
import sys
from pathlib import Path

DRAFT_REF = "a344d5391e41825d4f1c9eaf258f760a5198dc87"  # book one, v36
CHAPTERS = "story/pass-2/chapters"


def plain(text):
    text = text.translate(str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'"}))
    return re.sub(r"\s+", " ", text.replace("*", "").replace('"', "")).lower()


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    repo, ref = sys.argv[1], (sys.argv[2:] or [DRAFT_REF])[0]
    chapters, checked, bad = {}, 0, []

    def chapter(name):
        if name not in chapters:
            shown = subprocess.run(
                ["git", "-C", repo, "show", f"{ref}:{CHAPTERS}/{name}.md"],
                capture_output=True, text=True)
            chapters[name] = plain(shown.stdout) if shown.returncode == 0 else None
        return chapters[name]

    lore = Path(__file__).resolve().parent.parent / "lore"
    for path in sorted(lore.rglob("*.md")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            cites = re.findall(r"\bch\d\di?\b", " ".join(re.findall(r"\[([^\]]*)\]", line)))
            where = f"{path.relative_to(lore.parent)}:{number}"
            for name in cites:
                if chapter(name) is None:
                    bad.append(f"{where}: no such chapter {name}")
            if not cites:
                continue
            for quote in re.findall(r'"([^"]+)"', line):
                checked += 1
                wanted = plain(quote).strip(" .,")
                if not any(wanted in (chapter(name) or "") for name in cites):
                    bad.append(f"{where}: not in {', '.join(cites)}: {quote}")

    print("\n".join(bad))
    print(f"{checked} quotes checked against {ref[:7]}, {len(bad)} problems")
    sys.exit(bool(bad))


main()
