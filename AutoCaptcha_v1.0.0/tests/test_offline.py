import shutil
import subprocess
import sys
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from arithmetic_qa import calculate, solve, templates, weights


class TestOffline(unittest.TestCase):
    def test_parser(self):
        for text in ("1+2+3", "4*2", "2--3", "x", "1+2\n"):
            with self.assertRaises(ValueError):
                calculate(text)

    def test_model(self):
        self.assertEqual(sum(x.size for x in weights()), 6178)

    def test_synthetic(self):
        try:
            font = ImageFont.truetype("arialbd.ttf", 26)
        except OSError:
            self.skipTest("Arial Bold is required for the original font fixture")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.png"
            for equation, answer in (("18-90", -72), ("43+7", 50), ("25+61", 86)):
                image = Image.new("L", (180, 60), 255)
                draw = ImageDraw.Draw(image)
                for i, char in enumerate(equation + "=?"):
                    draw.text((8 + 23 * i, 12), char, font=font, fill=0)
                image.save(path)
                self.assertEqual(solve(path), answer)

    def test_packaged_templates(self):
        import runpy

        script = Path(__file__).resolve().parents[1] / "examples" / "solve.py"
        standalone = runpy.run_path(str(script))
        self.assertEqual(len(templates()), 400)
        self.assertEqual(templates(), standalone["templates"]())

    def test_transparent_bitmap(self):
        from arithmetic_qa import BITMAP

        glyphs = {symbol: key for key, symbol in BITMAP.items()}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.png"
            for equation, expected in (("3+48", 51), ("2-8", -6), ("56-19", 37)):
                image = Image.new("RGBA", (150, 30))
                x = 8
                for symbol in equation + "=?":
                    w, h, bits = glyphs[symbol]
                    for i in range(w * h):
                        if bits & (1 << (w * h - i - 1)):
                            image.putpixel((x + i % w, 9 + i // w), (0, 0, 0, 255))
                    x += w + 4
                image.save(path)
                self.assertEqual(solve(path), expected)

    def test_standalone_handler(self):
        from arithmetic_qa import BITMAP

        glyphs = {symbol: key for key, symbol in BITMAP.items()}
        image = Image.new("L", (80, 30), 255)
        x = 8
        for symbol in "2-8=?":
            width, height, bits = glyphs[symbol]
            for i in range(width * height):
                if bits & (1 << (width * height - i - 1)):
                    image.putpixel((x + i % width, 9 + i // width), 0)
            x += width + 4
        png = BytesIO()
        image.save(png, format="PNG")

        source = Path(__file__).resolve().parents[1] / "handler.py"
        with TemporaryDirectory() as folder:
            script = shutil.copyfile(source, Path(folder) / source.name)
            for payload, expected in (
                (png.getvalue(), b"-6\n"),
                (b"", None),
                (b"\x89PNG\r\n\x1a\n", None),
                (png.getvalue()[:40], None),
                (png.getvalue().ljust(1_048_577, b"\0"), None),
            ):
                with self.subTest(input_size=len(payload)):
                    result = subprocess.run(
                        [sys.executable, "-I", str(script)],
                        input=payload,
                        capture_output=True,
                        check=False,
                        cwd=folder,
                        timeout=10,
                    )
                    if expected is None:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertEqual(result.stdout, b"")
                        self.assertTrue(result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(result.stdout, expected)
                        self.assertEqual(result.stderr, b"")

            missing_pillow = subprocess.run(
                [sys.executable, "-I", "-S", str(script)],
                input=png.getvalue(),
                capture_output=True,
                check=False,
                cwd=folder,
                timeout=10,
            )
            self.assertNotEqual(missing_pillow.returncode, 0)
            self.assertEqual(missing_pillow.stdout, b"")
            self.assertIn(b"Pillow", missing_pillow.stderr)
