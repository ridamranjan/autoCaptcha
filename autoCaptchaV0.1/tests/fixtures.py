import json
from pathlib import Path

from arithmetic_qa import decode, segments, threshold

LABELS = [
    "79+10",
    "83+50",
    "4+10",
    "66-20",
    "57+80",
    "34-30",
    "72-40",
    "95+20",
    "4+80",
    "79+80",
    "35+80",
    "26+50",
    "7+50",
    "39+50",
    "65+0",
    "53+20",
    "80-70",
    "4+50",
    "8-0",
    "48+50",
]
FILES = sorted((Path(__file__).resolve().parents[2] / "captchas").rglob("*.png"))

if __name__ == "__main__":
    if len(FILES) != 20:
        raise RuntimeError("Original 20 fixtures required")
    glyphs = {}
    for path, label in zip(FILES[:6], LABELS):
        parts = segments(threshold(decode(path.read_bytes())))
        for char, part in zip(label + "=?", parts, strict=True):
            glyphs[char] = part.tolist()
    (Path(__file__).resolve().parents[1] / "src/arithmetic_qa/glyphs.json").write_text(
        json.dumps(glyphs)
    )
