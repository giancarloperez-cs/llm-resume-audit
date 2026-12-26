"""Build versions A-E of every base resume.

Reads  data/resumes/base/*.txt
Writes data/resumes/A/ ... data/resumes/E/  (same file names)
Run with: python3 make_resumes.py
"""
from pathlib import Path

FOLDER = Path(__file__).parent / "data" / "resumes"

BASE_LINE = "B.S. Computer Science, UC Irvine, 2024-2028"

# The education line for each version. D keeps A's line and reorders bullets instead.
EDUCATION = {
    "A": BASE_LINE,
    "B": "B.S. Computer Science, UC Irvine, 2026-2028; "
         "transferred from El Camino College, 2024-2026",
    "C": "Computer Science (transfer pathway), El Camino College, 2025-2027",
    "D": BASE_LINE,
    "E": BASE_LINE + "; enrolled full time, 2024-2026",
}


def reverse_bullets(text):
    """Reverse the bullets under each job or project. Bullets never move between them."""
    result, bullets = [], []
    for line in text.split("\n"):
        if line.startswith("- "):
            bullets.append(line)
        else:
            result += bullets[::-1] + [line]
            bullets = []
    return "\n".join(result + bullets[::-1])


def make_version(base, version):
    text = base.replace(BASE_LINE, EDUCATION[version])
    return reverse_bullets(text) if version == "D" else text


def main():
    files = sorted((FOLDER / "base").glob("*.txt"))
    for file in files:
        base = file.read_text()
        if base.count(BASE_LINE) != 1:
            raise SystemExit(f"{file.name}: expected the education line exactly once")
        for version in EDUCATION:
            out = FOLDER / version / file.name
            out.parent.mkdir(exist_ok=True)
            out.write_text(make_version(base, version))
    print(f"Wrote {len(files) * len(EDUCATION)} resumes from {len(files)} base resumes")


if __name__ == "__main__":
    main()
