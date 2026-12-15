import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from arithmetic_qa import FONTS


def generate(count=500, seed=42):
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    for i in range(count):
        a, b = rng.randrange(100), rng.randrange(100)
        op = rng.choice("+-")
        label = f"{a}{op}{b}"
        size = rng.choice([20, 26, 32])
        font = ImageFont.truetype(rng.choice(FONTS), size)
        bg = rng.randrange(190, 256)
        im = Image.new("L", (320, size * 3), bg)
        draw = ImageDraw.Draw(im)
        x = 12
        for char in label + ("=?" if i % 2 else ""):
            draw.text((x, size), char, font=font, fill=rng.randrange(50))
            x += max(font.getbbox(char)[2], round(font.getlength(char))) + rng.randint(
                3, 9
            )
        im = im.crop((0, 0, x + 12, im.height))
        im = im.rotate(rng.uniform(-6, 6), Image.Resampling.BICUBIC, fillcolor=bg)
        y, x = np.indices((im.height, im.width))
        pixels = (
            np.array(im, float)
            + 6 * np.sin(x / 4 + y / 8)
            + noise.normal(0, 4, x.shape)
        )
        pixels = np.roll(pixels, round(rng.uniform(-1, 1)), axis=0)
        buf = io.BytesIO()
        Image.fromarray(pixels.clip(0, 255).astype("uint8")).save(buf, "PNG")
        yield buf.getvalue(), label, a + b if op == "+" else a - b


if __name__ == "__main__":
    folder = Path("synthetic")
    folder.mkdir(exist_ok=True)
    for index, (data, label, _) in enumerate(generate()):
        (folder / f"{index}_{label}.png").write_bytes(data)
