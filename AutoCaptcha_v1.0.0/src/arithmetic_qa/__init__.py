"""Offline OCR for the local arithmetic PNG set. Uses bundled model weights and templates."""

import re
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image


def signature(mask):
    crop = mask.crop(mask.getbbox()).resize((16, 24), Image.Resampling.BOX)
    return int.from_bytes(crop.convert("1", dither=Image.Dither.NONE).tobytes(), "big")


@cache
def templates():
    raw = Path(__file__).with_name("templates.bin").read_bytes()
    return [
        (int.from_bytes(raw[i : i + 48], "big"), chr(raw[i + 48]))
        for i in range(0, len(raw), 49)
    ]


def loops(glyph):
    """Flood the background from a white margin using packed rows."""
    if glyph.width > 30:
        raise ValueError("Digit too wide")
    frame = Image.new("1", (32, glyph.height + 2))
    frame.paste(glyph, (1, 1))
    background = ~int.from_bytes(frame.tobytes(), "big") & (
        (1 << (32 * frame.height)) - 1
    )
    count = -1  # Exclude the exterior component.
    outside = (1 << 32) - 1
    while True:
        grown = (
            outside | outside << 1 | outside >> 1 | outside << 32 | outside >> 32
        ) & background
        if grown == outside:
            count += outside.bit_count() >= 4
            background ^= outside
            if not background:
                return count
            outside = background & -background
            continue
        outside = grown


def split_columns(mask):
    parts = []
    for match in re.finditer(b"\x01+", bytes(mask.getprojection()[0])):
        strip = mask.crop((match.start(), 0, match.end(), mask.height))
        parts.append(strip.crop(strip.getbbox()))
    return parts


# Exact glyphs from the original release, packed row-major as (width, height, bits).
BITMAP = {
    (9, 12, 324517332671738671733775647400048): "7",
    (9, 12, 78909873519906398946790613843064): "9",
    (10, 10, 59479207049930702509100286000): "+",
    (8, 12, 37439035257444158042810155007): "1",
    (9, 12, 78909254549885535939810255567996): "0",
    (10, 6, 1152920405096267775): "=",
    (7, 12, 9519728423946929563896856): "?",
    (9, 12, 161625151127547502094207000902780): "8",
    (9, 12, 160357189227737808672932621188348): "3",
    (9, 12, 323883182751346904370666358701308): "5",
    (10, 12, 77960645897108215923402974212141068): "4",
    (9, 12, 38344425658126784906286816164988): "6",
    (5, 2, 1023): "-",
    (8, 12, 38683845951062482576800284671): "2",
}


def bitmap_symbol(glyph):
    bits = 0
    for pixel in glyph.tobytes():
        bits = (bits << 1) | (pixel != 0)
    return BITMAP.get((*glyph.size, bits))


def segment(path):
    with Image.open(path) as image:
        gray = image.convert("L")
        mask = gray.point([255] * 128 + [0] * 128)
        parts = split_columns(mask)
        if len(parts) not in (5, 6, 7):
            # Transparent pixels can have black RGB values. Try their opacity
            # separately, then try light lettering on a dark background.
            if "A" in image.getbands() or "transparency" in image.info:
                alpha = image.convert("RGBA").getchannel("A")
                parts = split_columns(alpha.point([0] * 128 + [255] * 128))
            if len(parts) not in (5, 6, 7):
                parts = split_columns(gray.point([0] * 128 + [255] * 128))
            if len(parts) not in (5, 6, 7):
                raise ValueError(
                    f"Could not separate characters in {image.width}x{image.height} PNG. "
                    "Expected 5 to 7 symbols separated by blank columns."
                )
    if max(g.height for g in parts) <= 12:
        symbols = [bitmap_symbol(g) for g in parts]
        if all(symbols) and symbols[-2:] == ["=", "?"]:
            return "".join(symbols[:-2])
    if len(parts) == 5:
        raise ValueError("Unknown short equation layout")
    # Require the two bars of the equals sign and a trailing question mark.
    equals, question = parts[-2:]
    column = equals.crop((equals.width // 2, 0, equals.width // 2 + 1, equals.height))
    if len(re.findall(b"\xff+", column.tobytes())) != 2 or question.height < 10:
        raise ValueError("Invalid equation suffix")
    return parts[:-2]


def template_digit(glyph):
    bits = signature(glyph)
    distance = 385
    for ref, label in templates():
        d = (bits ^ ref).bit_count()
        if d < distance:
            distance, digit = d, label
            # The slanted strokes of 1 and 7 need the full bank.
            if d < 45 and label not in "17":
                break
    if distance > 110:
        raise ValueError("Unrecognized digit")
    if digit in "5689" and distance > 45:
        holes = loops(glyph)
        if holes == 2:
            digit = "8"
        elif digit in "56":
            digit = "6" if holes else "5"
    return digit


def calculate(text):
    match = re.fullmatch(r"([0-9]{1,2})([+-])([0-9]{1,2})", text)
    if not match:
        raise ValueError(text)
    a, op, b = match.groups()
    return int(a) + (int(b) if op == "+" else -int(b))


def patches(data):
    """Non-overlapping 4x4 receptive fields, ordered by row and column."""
    return data.reshape(-1, 6, 4, 4, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 24, 16)


@cache
def weights():
    with np.load(Path(__file__).with_name("tiny.npz"), allow_pickle=False) as model:
        return tuple(model[key] for key in ("kernel", "bias", "head", "offset"))


def predict(glyphs):
    kernel, bias, head, offset = weights()
    raw = b"".join(g.resize((16, 24), Image.Resampling.BOX).tobytes() for g in glyphs)
    x = np.frombuffer(raw, np.uint8).astype(np.float32) / 255
    hidden = np.maximum(patches(x) @ kernel + bias, 0)
    return hidden.reshape(len(glyphs), -1) @ head + offset


def recognize(path):
    parts = segment(path)
    if isinstance(parts, str):
        return parts
    op = parts[2]
    if op.height < 9:
        sign = "-"
    elif op.width >= op.height * 0.9:
        sign = "+"
    else:
        raise ValueError("Invalid operator")
    glyphs = parts[:2] + parts[3:]
    scores = predict(glyphs)
    digits = scores.argmax(axis=1)
    top = np.partition(scores, -2, axis=1)
    text = []
    for g, d, row in zip(glyphs, digits, top, strict=True):
        text.append(
            template_digit(g) if d not in (1, 7) and row[-1] - row[-2] < 6 else str(d)
        )
    return "".join(text[:2]) + sign + "".join(text[2:])


def solve(path):
    return calculate(recognize(path))
