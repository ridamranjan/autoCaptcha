"""Offline arithmetic OCR for QA fixtures."""

import base64
import io
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LIMIT = 2_000_000
FONTS = ("arial.ttf", "consola.ttf", "times.ttf")
SYMBOLS = "0123456789+-=?"


def configure_worker():
    """Limit OpenCV parallelism once at startup in a dedicated QA process."""
    cv.setNumThreads(1)


@dataclass(frozen=True)
class Result:
    equation: str
    answer: int
    confidence: float
    engine: str


def parse(text):
    clean = text.translate(str.maketrans("−–＋", "--+"))
    match = re.fullmatch(
        r"\s*([0-9]{1,9})\s*([+-])\s*([0-9]{1,9})\s*(?:=\s*\?)?\s*", clean
    )
    if not match:
        raise ValueError("Invalid equation")
    a, op, b = match.groups()
    return a + op + b, int(a) + (int(b) if op == "+" else -int(b))


def decode(data):
    if isinstance(data, str):
        if len(data) > LIMIT * 2:
            raise ValueError("Oversized Base64")
        data = base64.b64decode(data.split(",", 1)[-1], validate=True)
    if len(data) > LIMIT:
        raise ValueError("Oversized input")
    with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "GIF", "WEBP"]) as im:
        if im.width * im.height > LIMIT:
            raise ValueError("Oversized image")
        rgba = im.convert("RGBA")
        white = Image.new("RGBA", im.size, "white")
        return np.array(Image.alpha_composite(white, rgba).convert("L"))


def threshold(gray):
    return cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]


def variants(gray):
    mask = threshold(gray)
    if cv.countNonZero(cv.inRange(gray, 1, 254)):
        _, _, boxes, _ = cv.connectedComponentsWithStats(mask)
        tall = boxes[1:]
        if len(tall):
            tall = tall[tall[:, 3] >= max(tall[:, 3]) * 0.85]
        if len(tall) >= 2:
            centers = tall[:, :2] + tall[:, 2:4] / 2
            if np.ptp(centers[:, 0]) > max(tall[:, 3]):
                angle = np.degrees(np.arctan(np.polyfit(*centers.T, 1)[0]))
                h, w = gray.shape
                matrix = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
                yield threshold(cv.warpAffine(gray, matrix, (w, h), borderValue=255))
    yield mask
    big = cv.resize(gray, None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)
    big = cv.medianBlur(cv.equalizeHist(big), 3)
    sharp = cv.addWeighted(big, 1.5, cv.GaussianBlur(big, (0, 0), 2), -0.5, 0)
    yield threshold(sharp)
    yield cv.adaptiveThreshold(
        sharp, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 51, 15
    )


def segments(mask):
    _, _, stats, _ = cv.connectedComponentsWithStats(mask)
    boxes = stats[1:]
    if not len(boxes) or len(boxes) > 500:
        return []
    height = max(boxes[:, 3])
    tall = boxes[boxes[:, 3] >= height * 0.85]
    if len(tall) >= 2:
        centers = tall[:, :2] + tall[:, 2:4] / 2
        if np.ptp(centers[:, 0]) > height:
            slope = np.polyfit(*centers.T, 1)[0]
            angle = np.degrees(np.arctan(slope))
            if 1 < abs(angle) < 20:
                h, w = mask.shape
                matrix = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
                mask = cv.warpAffine(mask, matrix, (w, h), flags=cv.INTER_NEAREST)
    columns = np.flatnonzero(mask.any(axis=0))
    parts = np.split(columns, np.where(np.diff(columns) > 1)[0] + 1)
    glyphs = []
    for part in parts:
        if part.size:
            strip = mask[:, part[0] : part[-1] + 1]
            x, y, w, h = cv.boundingRect(strip)
            glyphs.append(strip[y : y + h, x : x + w])
    return glyphs


def feature(glyph):
    return (
        cv.resize(glyph, (20, 24), interpolation=cv.INTER_AREA).astype(np.float32) / 255
    )


@lru_cache
def bank(fonts):
    samples = json.loads(Path(__file__).with_name("glyphs.json").read_text())
    pairs = [(c, np.array(rows, np.uint8)) for c, rows in samples.items()]
    for name in fonts:
        for size in (20, 26, 32):
            try:
                font = ImageFont.truetype(name, size)
            except OSError:
                break
            for char in SYMBOLS:
                im = Image.new("L", (64, 64), 255)
                ImageDraw.Draw(im).text((5, 5), char, font=font, fill=0)
                parts = segments(threshold(np.array(im)))
                if len(parts) == 1:
                    pairs.append((char, parts[0]))
    return [c for c, _ in pairs], np.stack([feature(g) for _, g in pairs])


def equals_score(glyph):
    """Measure two separated, aligned bars despite uneven stroke thickness."""
    height, width = glyph.shape
    if width <= height:
        return 0.0
    rows = np.flatnonzero(glyph.any(axis=1))
    bands = np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)
    if len(bands) != 2:
        return 0.0
    top, bottom = (glyph[band].any(axis=0) for band in bands)
    return float(np.mean(top & bottom))


def recognize(mask, fonts):
    parts = segments(mask)
    if not 3 <= len(parts) <= 21:
        raise ValueError("Unexpected glyph count")
    labels, templates = bank(fonts)
    chars, scores = [], []
    height = max(g.shape[0] for g in parts)
    for glyph in parts:
        diff = np.abs(templates - feature(glyph)).mean(axis=(1, 2))
        if (
            glyph.shape[0] < 0.35 * height
            and len(chars) < len(parts) - 1
            and not any(c in "+-" for c in chars)
        ):
            idx = labels.index("-")
            # A short horizontal stroke is scored by its column coverage.
            diff[idx] = 1 - np.count_nonzero(glyph.any(axis=0)) / glyph.shape[1]
        else:
            idx = diff.argmin()
        if (
            len(chars) == len(parts) - 2
            and glyph.shape[0] < 0.7 * height
            and any(c in "+-" for c in chars[:-1])
        ):
            idx = min(
                (i for i, c in enumerate(labels) if c == "="), key=diff.__getitem__
            )
            diff[idx] = min(diff[idx], 1 - equals_score(glyph))
        chars.append(labels[idx])
        scores.append(1 - float(diff[idx]))
    return Result(*parse("".join(chars)), min(scores), "templates")


def tesseract(mask):
    cmd = [
        "tesseract",
        "stdin",
        "stdout",
        "--psm",
        "7",
        "-c",
        "tessedit_char_whitelist=" + SYMBOLS,
        "tsv",
    ]
    out = subprocess.run(
        cmd,
        input=cv.imencode(".png", 255 - mask)[1].tobytes(),
        capture_output=True,
        timeout=5,
        check=True,
    )
    rows = [line.split("\t") for line in out.stdout.decode().splitlines()[1:]]
    words = [row for row in rows if len(row) == 12 and row[0] == "5"]
    equation, answer = parse(" ".join(row[-1] for row in words))
    return Result(
        equation, answer, min(float(row[-2]) for row in words) / 100, "tesseract"
    )


def solve(
    data,
    *,
    fonts=FONTS,
    pipeline=variants,
    engines=("templates", "tesseract"),
    minimum=0.68,
):
    gray = decode(data)
    best = None
    for engine in engines:
        if engine == "tesseract" and not shutil.which(engine):
            continue
        if engine not in ("templates", "tesseract"):
            raise ValueError("Unknown OCR engine")
        for mask in pipeline(gray):
            try:
                result = (
                    recognize(mask, tuple(fonts))
                    if engine == "templates"
                    else tesseract(mask)
                )
            except (ValueError, subprocess.SubprocessError):
                continue
            if best is None or result.confidence > best.confidence:
                best = result
            if best.confidence >= max(0.83, minimum):
                return best
        if best and best.confidence >= minimum:
            return best
    raise ValueError("OCR failed, inspect fixture manually")
