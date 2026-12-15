import io
import unittest

from PIL import Image

from arithmetic_qa import parse, solve
from arithmetic_qa.browser import authorize
from benchmark import form, run
from fixtures import FILES, LABELS
from synthetic import generate

SAMPLE, LABEL, ANSWER = next(generate(1))


class Tests(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(parse(" 5 − 12 = ?"), ("5-12", -7))
        self.assertEqual(parse("123+456")[1], 579)
        for bad in ["1+2+3", "2**3", "1 2+3", "1+2=5", "print(1)", ""]:
            with self.assertRaises(ValueError):
                parse(bad)

    def test_origins(self):
        for url in ["https://qa.evil", "https://qa@evil", "http://qa", "https://qa:12"]:
            with self.assertRaises(PermissionError):
                authorize(url, {"https://qa"})

    @unittest.skipUnless(FILES, "Private samples unavailable")
    def test_samples(self):
        self.assertEqual(len(FILES), 20)
        for path, label in zip(FILES, LABELS, strict=True):
            self.assertEqual(solve(path.read_bytes()).equation, label)

    def test_formats(self):
        from arithmetic_qa import decode

        for fmt in ["GIF", "JPEG", "PNG", "WEBP"]:
            buf = io.BytesIO()
            Image.fromarray(decode(SAMPLE)).save(buf, fmt)
            self.assertEqual(solve(buf.getvalue()).answer, ANSWER)

    def test_browser(self):
        with form() as page:
            self.assertEqual(run(page, SAMPLE, ANSWER).equation, LABEL)

    def test_base64(self):
        import base64

        raw = base64.b64encode(SAMPLE).decode()
        self.assertEqual(solve("data:image/png;base64," + raw).answer, ANSWER)

    def test_retry_limit(self):
        from unittest.mock import Mock

        from arithmetic_qa.browser import validate

        page = Mock(url="https://qa/")
        image = page.locator.return_value
        image.screenshot.return_value = SAMPLE
        with self.assertRaises(ValueError):
            validate(
                page,
                {"https://qa"},
                "img",
                "input",
                "button",
                "output",
                attempts=2,
                pipeline=lambda gray: [],
            )
        self.assertEqual(image.screenshot.call_count, 2)
        image.click.assert_not_called()

    def test_equals_geometry(self):
        import numpy as np

        from arithmetic_qa import equals_score

        bars = np.zeros((6, 12), dtype=np.uint8)
        bars[1, :] = 255
        self.assertEqual(equals_score(bars), 0)
        bars[5, 1:] = 255
        bars[0, 4:6] = 255
        self.assertAlmostEqual(equals_score(bars), 11 / 12)
        bars[:, 6] = 255
        self.assertEqual(equals_score(bars), 0)

    def test_previous_rejections(self):
        from synthetic import generate

        for index, (data, label, answer) in enumerate(generate(306, 2026), 1):
            if index in {54, 114, 176, 306}:
                with self.subTest(index=index):
                    result = solve(data, engines=("templates",))
                    self.assertEqual((result.equation, result.answer), (label, answer))

    def test_screenshot_path(self):
        with form() as page:
            result = run(page, SAMPLE, ANSWER, inline=False)
            self.assertEqual(result.equation, LABEL)

    def test_capture_fallback(self):
        from unittest.mock import Mock

        from arithmetic_qa.browser import capture

        locator = Mock()
        locator.evaluate_all.return_value = None
        locator.screenshot.return_value = b"rendered"
        self.assertEqual(capture(locator, True), b"rendered")
        locator.screenshot.assert_called_once_with(timeout=3000)

    def test_inline_source(self):
        from base64 import b64encode

        from arithmetic_qa.browser import capture

        with form() as page:
            src = "data:image/png;base64," + b64encode(SAMPLE).decode()
            page.evaluate(
                "src => {const img = document.querySelector('img'); img.src = src; return img.decode()}",
                src,
            )
            self.assertEqual(capture(page.locator("img"), True), src)
