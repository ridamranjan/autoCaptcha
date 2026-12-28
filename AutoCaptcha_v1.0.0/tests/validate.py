"""Independent generated glyph check using intermediate rotations and a new seed."""

import random
import sys

from PIL import Image, ImageFont
from train import FONTS

from arithmetic_qa import predict, template_digit

rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 1730)
raw_errors = hybrid_errors = fallbacks = 0
fonts = [
    ImageFont.truetype(name + ".ttf", size) for name in FONTS for size in (24, 27, 30)
]
for i in range(5100):
    label = str(i % 10)
    raw = rng.choice(fonts).getmask(label, mode="L")
    base = Image.frombytes("L", raw.size, bytes(raw))
    cut = rng.randrange(80, 180)
    image = base.rotate(
        rng.randrange(-11, 12, 2), Image.Resampling.BILINEAR, expand=True
    ).point([0] * cut + [255] * (256 - cut))
    glyph = image.crop(image.getbbox())
    scores = predict([glyph])[0]
    digit = str(scores.argmax())
    raw_errors += digit != label
    a, b = sorted(scores)[-2:]
    if digit not in "17" and b - a < 6:
        fallbacks += 1
        try:
            digit = template_digit(glyph)
        except ValueError:
            digit = "?"
    hybrid_errors += digit != label
print(
    f"glyphs=5100 raw_errors={raw_errors} hybrid_errors={hybrid_errors} fallbacks={fallbacks}"
)
