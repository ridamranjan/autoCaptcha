"""Local QA OCR. Run python solve.py beside captcha.png using Python 3.11+."""

import base64
import hashlib
import os
import re
import struct
import subprocess
import sys
import zlib
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def dependencies():
    try:
        import PIL
        from PIL import Image as pillow_image

        if int(PIL.__version__.split(".")[0]) >= 10:
            return pillow_image
    except (ImportError, OSError, ValueError):
        pass
    if "--repaired" in sys.argv:
        raise RuntimeError("Pillow failed to import after repair.")
    env = ROOT / ".ocr-env"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if Path(sys.prefix).resolve() != env.resolve():
        if not python.is_file():
            subprocess.run([sys.executable, "-I", "-m", "venv", str(env)], check=True)
        raise SystemExit(
            subprocess.call(
                [str(python), "-I", str(Path(__file__).resolve()), "--isolated"]
            )
        )
    print("Restoring Pillow in the private OCR environment...", file=sys.stderr)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "pip",
            "install",
            "--only-binary=:all:",
            "--force-reinstall",
            "--disable-pip-version-check",
            "--retries",
            "2",
            "Pillow>=10,<14",
        ],
        check=True,
    )
    raise SystemExit(
        subprocess.call(
            [sys.executable, "-I", str(Path(__file__).resolve()), "--repaired"]
        )
    )


@cache
def resources():
    data = zlib.decompress(base64.b64decode(PAYLOAD))
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Damaged embedded model. Restore the original solve.py.")
    return data


@cache
def templates():
    raw = resources()[MODEL_SIZE:]
    return [
        (int.from_bytes(raw[i : i + 48], "big"), chr(raw[i + 48]))
        for i in range(0, len(raw), 49)
    ]


def signature(mask):
    crop = mask.crop(mask.getbbox()).resize((16, 24), Image.Resampling.BOX)
    return int.from_bytes(crop.convert("1", dither=Image.Dither.NONE).tobytes(), "big")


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


try:
    from math import sumprod
except ImportError:  # Python 3.11
    from operator import mul

    def sumprod(a, b):
        return sum(map(mul, a, b))


@cache
def weights():
    # Little-endian float32, transposed once at packaging time.
    raw = resources()
    kernel = tuple(struct.iter_unpack("<16f", raw[:1536]))
    bias = struct.unpack_from("<24f", raw, 1536)
    head = tuple(struct.iter_unpack("<576f", raw[1632 : MODEL_SIZE - 40]))
    offset = struct.unpack_from("<10f", raw, MODEL_SIZE - 40)
    return kernel, bias, head, offset


def predict(glyph):
    kernel, bias, head, offset = weights()
    pixels = glyph.resize((16, 24), Image.Resampling.BOX).tobytes()
    hidden = []
    for y in range(0, 384, 64):
        for start in range(y, y + 16, 4):
            patch = tuple(
                v / 255
                for row in range(start, start + 64, 16)
                for v in pixels[row : row + 4]
            )
            hidden.extend(max(0.0, sumprod(patch, k) + b) for k, b in zip(kernel, bias))
    return [sumprod(hidden, w) + b for w, b in zip(head, offset)]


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
    text = []
    for g in glyphs:
        scores = predict(g)
        d, second = sorted(range(10), key=scores.__getitem__, reverse=True)[:2]
        text.append(
            template_digit(g)
            if d not in (1, 7) and scores[d] - scores[second] < 6
            else str(d)
        )
    return "".join(text[:2]) + sign + "".join(text[2:])


def solve(path):
    return calculate(recognize(path))


MODEL_SIZE = 24712
DIGEST = "0d59f43385956a7dd0ad18154fe69534ecf6be2df7c0aaab70fd72f48e3ed856"
PAYLOAD = (
    b"eNoMl2lUzV0UhxXNaFI0K4WSkkrDPftcJEQkIanMQxFFhog0ipRKJY1SUqkoU8P973NThBSpTBUliVBUUujl9fV8"
    b"2Guvs3577+cB1V0AuX3MQ7UUi3LN+fdXf4eRPbnsKW+DMNellohknKGRyyby+5R+suTvJZR/vpo+b4+gFz+qCO9U"
    b"3WRSoUJq5iTDl/eKpOu1n+P1ag5jDC6B/fcyMFmxmFooVcDbkwdoUP03Kh5UW/5n3Cz+i1UG/NnNdtTtswq/NuMS"
    b"zJXW49c/jaGtf5Wpe3koNkU/ordz+2lYFo/f+XEflbB15VMfJ9r1tgOmmMtTj/wS6r4qlO6a95ULn2RHRdyKaM+y"
    b"A5SNvkZ3B85lXR41LGH5Fv7ou5fQRMWCJv/S5Mud7oE6pQa6N62cf5FuZX9eGTAnP3u+S+B3wW8fX0r21ELOVUd2"
    b"aMwk/tUPYnwTo3a65sU1qnFyFv/s71RqvDKZjmj78Zs0jrALOnn01UUh3fLyK34dowbVbXa00dgFD7nr0QNf2tkr"
    b"6VHU4ZclbW5yYQtUTfgOGp30zTEtPtvzh0S4EPh8/xbOK1vED+3Pot2jTvGDag/S3O1u/HtGimy+ojrfvXgQ6CJT"
    b"Gp15iiVWFEDG23CwCF3A1xVzZ+u9o2m0VircNJDlN2w3xGsJo6lZtgZ/hJ3Bm8SGP/NlI/VOD+dbTNpIw24H8f9u"
    b"rAfBTxm2I3Yjv9fwL21Vuk+XFu/i7/JvoPYtRTRlmgubFl0rzPCYwFIfr2KXFjXRw38HQPVMIs1YO54/6vEv9tGD"
    b"sM4NNfRSdDjd+qKRaD3SFRqk7eRvMIigy/5MpEFhxsIiAxMaFVdM9f86wRT/2fzXxdLUwzwDh700hcL5jvQ7bxR/"
    b"dbs7C9YQp3v/9tEVgm9gc8KRsiFjuunDZRpQu43/d6mo8FelLl/jVDC1k7pOWy9Y0oPDflTl0j28NiWERm2RYcdn"
    b"ubGcrRW0f7EPX7MokZ4Zb0d77pXRaYsqablrIt/b4Q87dG4+33m6Kjv3LJRfFnCJBG7cCv2y5fiy0oTO/PKC1eyZ"
    b"iRc++/Pmz/KnVgb+MDkqn5+QJcoOyYjxPU9oWDtXDoGuUwyOeWpDs0oTWIn2AxDsPMzCTi/kd077bZXx4zEreuks"
    b"nDzPC3bsOw0x5r/oGMEWvrfxTjoq/wGtnmMleJMuwV5eLv9X+xutStcRzrjeAsPdj6hTy2aqlqgjzJLaIvRLa2G5"
    b"N7YLnbRbYN9wFtNZ1Es/L7tCT3rH08rsQUrstGhctCE9ohRCs7xS6ZJRwL/e/gYKE9/TnZf1+C5vZekyVUeBhVcG"
    b"q3o3SFc80GWZGS5CsUEZ/tNnlvxT+Wo0dVsn9a7+Ru3W2tC8tiDq4GsqvJLyk7pY5FCX0HoueIwmlV+3RRj28Atb"
    b"6ZGAIrqfWej2ZULltcvY1pvNnEqtNf/QanFW5ZJOngaL0H5vLb7qQC/tfr2JP3/+NZjh4sK0Jw1SG8e9fCXRfArP"
    b"XrGtsdZs5ss48C5rpdIDLminm8u0P99g/lKj+Ds9XzOdJG1ho8Yn+lx+Fd/Fw5PGrrbgPwrJYh0xqXT0Mxt+wvZ4"
    b"fmpzLU2SNhb6L9/MV66cgR39hXRTsY3QRNUDw4rUqcmX76g9BYTuZdJ83k9J/oPuqXyDzCwq2JFHByMp9UpPYesk"
    b"R/GXJ5XB7q8NNKduFrt2SEX4LHA68w0ppQ/7NwnZ+H1CzYWr+Yqv9fnvhi6zjgFF4ecuQldvr6Ctu+Ow/qEu/5J0"
    b"PJQEzeOfNtLm93eogsuyXFb3wBbzxDcz+4KH8FWvj+Nm7hBaK07m1zwz59enGgh7CpcKn9pt5H9dLMaPPEWE2pKy"
    b"/E0SJbTi02W63ugl5HlMEm6/24cnnbxZ4J8SiD3jyN8Sa8aX79bjX6k2o3WVMVTVIoT+nLqa9tTdh/Qzk4RGH4ro"
    b"8ZUhfNeo1ViV+plXm2lAa+NLmclJEeEdByNh7u0GpiwRzi4cnMQ+7pcURpX0soCwInZQ3wz1/2RS3ywX1hQ9lYW1"
    b"XoHL80YJZ7gc5xv1K1LF+kp6QiLRKkCxjzc9bnNJHnHmifpK8vy/G1trZWXOUSnaR4PlLhC3BnVrUjmRLo/YAal5"
    b"cnRpkQzMcCTwON6cjhNNorM/JBPbHwa0JbXS+t64Z7RTJR4W7p3D33f8JfKHRjN6ZiseEM/Any4deHhDNupvvoWm"
    b"k9sIlXrOU46cylKxm7vw6j8ckzYVI9h51F+uhCmbxqBg7nPsaE+DwH2qGC4TwkyLS7DZMIwd1zmM09+cIbvvGfI2"
    b"T7Yl64c1oLH8pWWupyZsiErDVR3jSPDPEIgbJKwlSoFUV7nw1qU9wN4nn7hnt2fi5hA9oj0xEo/PFMHTTfex8MJz"
    b"gWvVWmbb5oxqevLMrKyNyy39iHAkiytyOkyMT0fhW54ymPgmY3XPaaJqNEBouAL3Lu0nCr7m4BnzNjjk3cVNKDWH"
    b"86LLsDNnPHO/FVJO1b+iyJZS1L8hyniCfqLjsxF+rqVMoUsMlCJuMnd/A9RbE4JLglLR1ixTsOmHBnm1kU9O2x3E"
    b"eUFeOP5xK7bq18IZueOo8voufveSZcPfyb96XuimuR77LE7DwJq57JV4IZib52NsoB4nE0Iht9WEibysYgEV01ht"
    b"ZznExV6Hxev/43arbIOLhj3cgxtV0CN3GiTvlsOxV5Gw8S7BcdnzQHrRLeyL68M7h/qJ48h38GBaEOYXh/9pOKNg"
    b"9nrmU9KHSmVLqFR4DLls/JJdXnMFm9qLON+93sCpWcBeGTHWeGU6ko5RZNmYMyiZHUTWzSbQu24qxBxewt4vKyW7"
    b"npyFPT9/4J3y8eC0exQLdpNlzzyeQ8tqBdhWvRb0jtTiN8ktODltAtNq8edM7B9wcTvXwcQvdugZ8ZoLt7/EzUnW"
    b"Z731Y1Aq8iLcdVKDTtlQ4rB6KhxyNkGPwhCu0oOHA3IZkNVUjpf9esFgpQJbYafF2E4Nrj9W8t8enikAo0XsbVIX"
    b"tA6qgI7GC/h7uAsm+0+kdzTewf4flWB/3Qg1jYaxt6Eeik9HQ0ibFK6f9RTtqpO4YssjZMrci+BhMA1f67rAXYXA"
    b"sh3i49mpHd+g0LUX5TaUWv9olBbm+3Tivdl7Icdcl96+3ALLTtyBm0wCrlmK0cKJPBga58+myZ2HAGMdmOG6EkLM"
    b"Z+B/PZfw47M44D9OJt9DF7ED4XpMzGYKNX+xnxr0GYGjr4ANOtnAktXqwtUqgbj5/QDWH8xi3RXqzOnHS6yVnMJc"
    b"o+fjwZNjWZ2JMn3maoYfxaYwMSGwox6FmH3xC5mups1C9rfi/rfBuGKuLowzLeMimxPB5bQYGwzqZ/3aTizw8Esw"
    b"XjOJunq3oB/fjdxxfsrTDpzK8iQ9sCnHlh2NisFc0bU4V06f+Ytm4hqRVWCHu4hrwmUwi32Oo5eegVMeBah/eDQM"
    b"Ok1kx0XN2f5qCzbnRRvglgNYIKfG4ppEhEWW2tB0sRi+zd4AMfZVZINrMmcjvZ23554ovb1JBqrcA+Hsf/nwbsN1"
    b"qL8rh2NjVHijIifSAq1SWDp+P+6/101/5xmi3+vxbEN8GZf+0oVeeA3Ul8UIY61PsoR0RbrgeDwNKLYBl6hJ1EFb"
    b"ij78l39ZfcpbIFKIqztOQF7eBGoe8ADH8w3ZDOPjbNM8NXp3bx2Yjxxlu55asqBCZbqpYDS7qrOWml2UFsYMhcOS"
    b"C5uFfAXCJkx1Bd3NCVB++jNnqlBjfVj8JkaUzEC5u7I4QF2ZxsA28Nl/A2fteoGdfo9xxWI/8uVTHCdhVc4pR6qD"
    b"yyaNf3/+A9ILefi45BrOOinKZvsX4TbZ24I5r9fgwI/72Fq1hZ3UXs7eKaqzgfjx7Pyi0RgVIUT9b0JYMNqNpRh9"
    b"wOO/LqG4dDfeEK3DxuJKvPq8FSvqEsisbWU4pVmRnZp0A37VJ+PTlTfZcuKBi/QM6Pyj/UzlvQN5UnEZzv0Jhqb0"
    b"Tq5e8ivRa5wGRwca4fxKMRp4TQS4PAX86zeBJgu1uFlDUziRxxOpYkomxCj8xKmiM/9lW5TlH+7EnVULUKo6igpn"
    b"TwOFJQ/YonWSwoSktwRfa9MPi8vg87o8zqpUF5rvVJN7sqYgM6zELr9dByYnamDnqXT4zp3mZriFwPU4C1LufAmu"
    b"q4qwqs+a9MqnYNIokgPbLDLKHebegarnavQ/pWfs/My3gtnSiURZ+QAcSVCmhaHHoGNlMnfOuQ98tDSh8GU8mveb"
    b"48T12bDiTj6Ki23C5J+WUKLqj+qv8rD9ukzZovHR+OGmDhTYDcGoohbyn4oWW1P3CPP8DrAjG17CdMt53Kgpfpiw"
    b"fSLs4XVyxsVG+Eb+JHp3uZLY5rGk77Y0OLBs66P8OC6yaw6rdH/PFe/0AzPVcBL770Y92VrOixrIw55D+twdLxW0"
    b"OSfJJrdo4V7eKfgRdh22Fj8RdPn0k9stmSAtP50M5O2D+WUh4BJURV6UnmLLxP7DroNiOPDlNiapXcaw0UOw8ss0"
    b"3L7bBoNRjK1vUBBKtN0H48EcEBH7d99LLv+b3+vY3/kQ/R0XE1JYzb2qqSY2/dX48aUA43OU2ds/Kqw+RQddjuVg"
    b"rK4lpxOkjK9+lYLW7C9E+rMuMQmaRmpdrFncKEsmZ5YMvOPKzO68GJ31qQbTPn3jAo/ZwOXTQaif84GdlX/Bs7v8"
    b"mpR2lHANx9bDsSkivPGL+NyLrlLuPt8SobEMr73bAzs+b4SoagEmKTTgifQE3iZXU9gmX4cXLP/g2pBwPLfehxVf"
    b"nAFBze/YesW55U2BY4S39BN58pd/CejrQ9D64yKsmXYGnFYGg2RLEidvspcXwpayfe17YF9WDXGIPYNOXSLY8aec"
    b"26DVyyWkx2Lwx2IcSdvCpKf+Ipb7qsD77V4M+zsZr7+z5mq8NYQfXcPRPj8Tu6arMw/lIewXuYoe0be5yk+iAvX7"
    b"pdgTMobKXFJmnQ5hOCpGkuntMMMj3j+JYrsCWwqT2W5XZzAfEGEfJNq4339mcZXPY8mtC+NprJscjjpkwIIvhtKQ"
    b"nHSM9g5lO8wfofPr+azlqDT70IzszTJVNpJ+kD5XMWGG5tK4+sxJNm/BExb9XFposPIX7u59iYfy/xIx+1Silv2J"
    b"GTtaCL/lx7OpR0Owv2IQ89T30mKrEGqfvgteTQfmev8Tz+TiL2zNL4XZV1bj5WgDNkt2Es5/cASWvy0gunYVbMIl"
    b"J1aolMNmDZ8kXll6bPfoefR67yscHT8aRwLNhDu+zWH1Hj7sinsh29bxj3/baukeX1M0rvzAafaWg8tzRWw1quBm"
    b"BnxFi0Q7NBzPBG7pklQ7YAJrjxxLYz1a2TItK/box2fe3ojtcF5iP1R736APE0pQ+mUKObY5kFUVK/C/L1iKr/u6"
    b"6ILBNvB+2iVYvHoW3ZmWCK/S9oPfawuMv8W4MRqRBB98x7MZMth0Pxg9i6/TSfVZNKejgi5dHIvO3alYZM9nsHCA"
    b"yrunEsHwSno/4SRcWO9Pv2RoUGf/dq75SSXdXtODXQbm7PDAG+5dhz2em3ESU+g8ECwbyw69eUjd93qwgGuz2ML3"
    b"STjHMR531p6hU+dnEp3d+9hblSTqOu8vqnyeSFaKzYNrU6zYKPaFK5eP5kRmFIH4LhW2/MJZwaFKHYG1qwnYGV6B"
    b"yoizwOY2kZGa1+A+fiW9MmEzlN2X4aU93gbfDhly2vUN3OeMafRhZxHsDU3C4/96rGi4yqqyl7IUzUmcZtVqvDB4"
    b"BmY0vCaF52tpR2kFiMiZUp3sRNi8PQKOJdrD4IHd4D46Gqx/l2BKzDdYmllF7JrNsE1iB87ZqIzRohvpF+tfECTV"
    b"CZm35+Mq29nQUjqBznI4h8PLnoKG0ybBn1lGQv0+af6jyeNxnX2MwEpKgkx12A9nj5jgFbHpzNt+Gre6xBGfDIez"
    b"2Y1L2axVX6D6ZyHtjRhLwnWOgmueKTO7fwOixQ/RaJFN7PYfTaIV1YP3tU7CobAkzBb2UrsdQ3DXrwS3xliwlwZf"
    b"OUPReBzZ68rZDj/E987BOLz2K467EYLja3ai0cRxLNtQjS36wsO7W19hc2Ei0XgSigWRNkx111sSK9HJ7f6Xbd8v"
    b"rQLXFwooSNene0dfpkVukeh1ZDJN26SGIV90eFEh2hg1uBs/6CfDsEoLZAxGAi/iJBSlLqBT5Pj0/PeXQO8Z0Ne6"
    b"XtT3sx7Lto2mxaeKuMMbbkHoNnmiPquT3n6sRQssKes+Zsj3NFSkj2k9x+3uFizN8QXPYj2o/KtLz54cRSUW72dc"
    b"7Q6UNEMQJK3nFI8pURsFF1Ty0WTWfcPcpsdPMGwwBtZPfApzHl+HOhtdqvDImGnsL4O8+97CaQPB9PqFWyiypgFD"
    b"gs8LNK+cwiItDVxzWJwFVEfhi/N8dmhLDytcMJM5XueosUI/NMiuwT+vLuLjyXeZl+kbcn9wJ/9Pxm18pxUBd+48"
    b"hqzj21lwiQfM+aRPLddrw6UsLRZ8/QzrmncKI9b4cYH2Y5havR5b6vqPl4x3s2Olqsw+PoiF3vLB3kAhKswtRtUy"
    b"eWa4VI/5K8Sz5lg3lrPuPeaafkRL0UR2Yv16NqN8PNv2dRNdmd1U7n7RGDPka7F7VwgnvAK4apEaHLA/geo7QrmX"
    b"D8RA9cxhlIoYR/fuXgvf91ugvlUt/rz7gXc1wwk2XryBlZo6xLtEjOVe0mdXc1TYpOO/SNXKbGj1mkNVkg2p6fYh"
    b"stGpjHcvLRDeF8YI+B+VoNbNhvTc1aVNR8cSLqEIg2c7k6UNq8qbJgDu0nNn3HgVOttuhLRsO0t3aYuAU2wcxDZO"
    b"YfEbNOCunSjtfzAVfqjNhk/zTaim6AGc6ahINXYPkDnGZzhHTV1u1mAq3jk/Hw/pKbH4/PG448FMXN29kCa6jcOj"
    b"/FVMJyaJ3PjVgXojokw1aixtXHCTLNi0mk5vaYSeocmsNe8CqWuWoI0rc+HExmnsTcwUdkI2Cm3fGTBnQS7pEH7A"
    b"q+s2YETlVCY2U4e1SJTissWmLODMeBbaF4feKSM4dZE4+7lfF8JXhrKai2vx7vkNzDauBfPGnoeGD+GoO6JIlt8e"
    b"gWk5GjjZ5Tns3fsGP04LIs17FeHW+HzUTNgKh7J+g88HJcA1PVyOojjdqVOOtgbb2JQ3HSDi0Qfb6iXobRUFOjN0"
    b"iDswxow1tQkgST0WRolIcWmFQih0+kAFGQh7NgTC9IePoP+VJxi/mQupY37D7NWKNGygD49WSjCB7S6wCJkI9xyF"
    b"YDX3MB3Yr8TUZ2VBQXwA+yJ6lYsPnUO/HSimAdIl4H7InAXpW3O+gv+YvOpYwc9J5+CF1louWOqf9/8yEnw8+ZXE"
    b"alNQ//mb93bhOyK7bQ3WivqBuGYIqCyyoabZ+7g6xRI4JixFLvY2NzEulaY0HkeNI6VY1fQHsqbbserrO8rUt82n"
    b"ZtP68eGdOogQj8IO+cOcc1E3dynVAKUnBkNMqC22iZnTsoWMt2ygB+oSj+MBq2C0PG5MIjqNscwxEX/ffQ6B80+A"
    b"iM0lgda9RTRA0RjuTSf46Pp03O9gQvU6F7MFUg956r+fgGt1DdnZ+oELSo4FnwUj3JPXJSDXZc5sYrpBzWYtbP1+"
    b"hYy+fQ+2PdelRkX+8OvKelxdNwN8sRDzMvywpaiVc28N5JQ6M9ikm+2w6nEeJcfXUI/kn7D4hzzjGvJI1+rJqL18"
    b"D5yfeQ5r27aTauswEHtF6YCoP8jOPgdqnYqsoziZhfVOw1ORqRjlfYqcLZ9AqwwyBTJTF7FT1jNZYO1pdltmOTYc"
    b"dadSQ0rM981WmtGcTw/rhNBj9i70bMxpGPRTp59s5Wli7Uw6sWoDjTw9ANsS4qh333NOecgLIw6uowVnfWls0x6o"
    b"TU2jf3cqsJcDE9jrH88xfJEIrRFRpXmeb6D063y2um4fLJ+kRT8l+YOEwRVerX8cjBHKc8cXd3Ne6adwtfx42iwa"
    b"jLuf/0TnsGPsyioBpqw7ApZNl2DBgVfc0xxHlhvRxB0emPVvruS4aUSBib8yYqsfJfN2B32ACze70NhOjTgb3eH2"
    b"9UYKupaL4edkY8FiWkL6OWM22mAZkztQhor50lT5djRoVKpRvpsIWnhcsq5ql0Zjy4l04fZH4NS2kI7Y2rP5Lufo"
    b"b3wC8qcUhabv5gqDzCfDO50yzmrcQtI5ZgzKZ58kq47GkML0Ho7bIYXXj0oT4xoJeu6EI3gkXAO/Yhm4LzvAowZD"
    b"mFUpwz4ZLKFjqxNI4sV8fN4bCAf39eHbiiM4q2WicIFuOakXz8ak2dJMJ3UYn5cuxDl6M0hx6DT2n+4AJ7RcxgWd"
    b"sAD7G49w5+JEtlZxHFPdmMJJxSYIEmwns3e3HGDDbFGy2cEHHUQrWfJfCZiQnUn7unazMwWdQJ/9h8nb9KmTZgpk"
    b"NFwEp4bp5ccH5oN0+lYw0ncCTY+VKP7Vlj4cboa1nYGw4OQ6slRNFJp0Czmj+nG0084Xz/ZLsxlny6BN1pgWWnwC"
    b"vkWT9bWFSWRqI2OihiPQpVGDkQWpOOqDKdc5sAP1lUTZ833v8dnxR7j5mAnaWFqwqIIunJ8/hPHNEtDeLmntvUGF"
    b"Yem/PXQ2nBO+nMD6v1zm3fD2h5TzS/HIhsvQPPUnt/72R8wY+YKLOFc8430aThw2Aqtlorio55+jJcZg3WhNrKsN"
    b"xm28g7Ca3eNE48QE++wLECuWoly2KN3b0AB9B/PZo6Rv3Cibx6h2KhZvvP9W/rvFmd058pqMHJyChwpGYM/PWN43"
    b"ST/c/WQTr3RPPgQOXIWSRQu59fXGuM5vHE1q7EChzHe88qICkzatQsdxFuzYZlGcdNYXeqaL0x9Hg+mdv1ZY0ObF"
    b"4iwvYEljKtyZLAWWfoNQP2yP1rx5LClmD25Z34shx27gyV45FNOexl1PPoAloyMY77Eto156rPucPke2dsKofZXk"
    b"sNAHR6f8RcdtHPMxScQxZ3PwZ8V7gtfV2df6TiZ6SIFVTApl3VfWoJnQgDUn3WbzZxuylnUP0TJCiX1b0IN3/Dqw"
    b"bR9lvxv3sdFz57AFR6zZO/HV7NbmLlz6x5Mdvr2UcQWPsClSm82IWMxqm8LwXuYadmzZMTZW05QVvD1J+4YmCmd1"
    b"h6DaJEfcscQDx7ScLC9V68XpYhNRfvYv66K1E2ldXjIx2DwJdcf3Qds5S9DjETYvgEds8u0gjw7i9llH6KYjdmw4"
    b"wZetqOtD0yJCH6xbxtV7vaaq/jfQY85JFLh7UVvF8+BoHyJILC4gXbPvEtmANrje9wC0oixpR68i9s+/B7bGf7hy"
    b"5zmg75UGEhsGoPX8UmY3qp3dMVkB9lK5nPfvqaBk6EMXNzbBBJFXbO1NQzai/hhl/AizKn/OLWpezqzOybP6z9PZ"
    b"/D+fMDygHRzkF7AExRDuaiBlQ99Hs/eggxZbNVjNUwV2e+N0UBk+ieMcZNikD//hU28/1jDvPIt5MAEPbbxBTiV8"
    b"YB7b38GcpK9EK0+RVl0bRyVtJtHQOeZcmsxo+l++GQ2NK4RHAZPpZHk99kj9PZ6yV2Shla+gIOgiZC/7dw8NZ8Lm"
    b"79tR7rAkOxkjFNicqcXv3zWY/TyOikzwgaN3+ki/diicHwgm67OXglH2btI+5wSvKNMe14fpWEnpleLX3BPIH4zH"
    b"L1PyUDg/EsbsscMbhgkgip/gQG0Ie6MXBm2JCyH8xXa85xDCfEPtBQfFU1hr9jeWYBWOi539mNqpKazkaRdmxMqx"
    b"r2GyzDOsHp/7z0WybgT7TmVg75zpzFD3JBVLKIbLUe0ofU2Tne1OQUu9VezMuwyMW1YN+RVycCFdGfJ3T2YWIkKo"
    b"WRvMnBI2AI/nQwaaZ8D0Czq8418u4huPXSi9P9La9ac8PHKt5z5cuIqjAz2h7agh/lfCZzoinZx0ZgxMM+nljuW1"
    b"QkS+LBONPMw2dTaiQYINpJzdSgZbs4j/pLFCSM6G+cW76DWbVfAuIg0eeR8AA/UX0Ot+BCpft7GWuntw0FSEDilL"
    b"0byKArJ7TC2Ay03IGn4MDqmb2cThSFS2CyHnw6Wp5nJF2m3cgE86smAhSxPa7R/CE8Xn4f6mhcyoeBRpEpuDOYFa"
    b"2PvADDaJL2YXfVeTs9re3M8AD5Lg9gIPh9qAZlkt2fz7GMbTeDaz6zqk/DFiXunTmVO1AB3OPuJt7zzNrUh8hG8G"
    b"JOi8qLEY299ctlNBDlO0bnPR4ZNx2V0+iFZsh03vHK0ikqbD26sMNBJVUG/XKdaxbyp75JqP628j5GhLg2qRHp03"
    b"ay77unleuVeEG5sscxdtP3xm4c9ySeHv+XTL2AbSs0IDjcRmsO48O+gpvAZ1NUc5pSlC8neRCJxRkKGl5wvgfUMO"
    b"+LQdguSwXvKyZCJL+9UFvMxKbLlXjTuvegH/4yhO8OwGZsX8m4MlPPjbV09yX0oLT3UY0OpVslTDejVNuSwL+fPn"
    b"0lfH33KT3EwgbYIldIh0Ce5Mvc/F/zLEUvdcSDseCSNicziPU7ok0byUiFSI0CMq35hZvA6XF6aBL7TH0Du56nTP"
    b"NBve6gVf6Pu3p1i1eCkY6ptSVRkbwst+DFceTMIde6tg4do86Cj2pxtjy4nfpWEIlRKltql8GrRel75J8ka5s1Pp"
    b"kU+/ybfCJNgY7koVS2Po4QuK9L2NrLCTiFPdX4uExKmDxgr16Sv+DFyQJk7rLYshY78YFThK09dj5ChPvhyP16Wh"
    b"d/YhbklPMtx/w6O+cUZ0HtlOZswch4eLVtBldc/A/pMW+LlXwu6MvfhIfpSw5NNuGB18nrU7fIZfM6Iw4FANBJX9"
    b"hTuLLaF683XOTssHUuV43JEvnwUfO6+AmJIkTtT/j+TO/ILO+yUEHu/fCQwv74Ay40/cC8Ep8rjlKVkqOo49WGUI"
    b"ji166MTfaj022JF5552GCQJJUK59wmUZbOUui0hhyNhDZGjibCA9OaShMxkrBF9w35o7sKMohfg7fxVsOlEAW7ul"
    b"BCuW/eFuLWlGw21dOHaMNOyQnkBztTPANEGGSYveJcWubfim1lGY37oCfzRlc2E1J7jfy3PBbJQMC44YJifvZXHL"
    b"/XXYk85j5a/kHPCZt6Yg2XED+N13w/iSgzDTtZtEHpBlZiff8VxqX5MfOnvYfv0iSBDNwJGTnty6E0XMR3oxLZex"
    b"IOaiVTh3+xjrBp/PpO3XHWv5NDlYEehO7uecw6fH4uHP37v4KuIKazmTi9ftdpdva1bDpIJS7ohwIS7ttBae9vJG"
    b"181C5HlNYIO+isRivAy7JitJQ5cp0TJdbXbWmYdnQ4IxVLIBrc7sQTdjK8wIZTzJ806scfooVjX0BNe8K8GrhTlE"
    b"KnQYdh5NwK3zV5ChzdvYi7KXeOZHHgaImND1++Qw85Ef15o9EbTiV9Fwe3+yy+AZKi+lrDR5EhfX9RJ1tkVg0srH"
    b"ZcPd93B0+D4yZtFjHDbqQXHLmRA1wQjUn7ngn4naLHF0J5o2fyZ16AdDLw/DZaE82idu5fa4rKNzTYsEQ/Za1HCX"
    b"CR59YkSexKSD6NsorMw/B+fl7wny980iJLqfFJ7oxpSb0uVzA+fCA0NP4uEWBWbFoZjdGAUy4e3cgKUSa7+1jgRs"
    b"u4NrferQtikBXllPZbaXRgh/1U7WeGcD83sFoLdhnUAQFwFXRHXJ4nnBoHAvEIynnIBZX8vBfk5O+dpLsyBdp5bX"
    b"p16G1j26aGceRaoSThJzLhpEHqjit6YszHfK40wxBkp6B6xVx44hT5f1s/tmI2DnO5bRW/Hs6cR0DLrxG+9OuERM"
    b"zOpwcokBC717FpTq4tkE7V1sQfJnPLqjBR99fMelBEoy7bOmzCjnE9nlGc8uRhaXb//shJUWx1jWzLvs1PIpTF5w"
    b"kE7elsdMFMOJadxY1sQGuZUhCZj0tRpil/LRboMjmbLhLE357A4ravIF00YaUCvbDAu4qSzNMxj0pj4GxSRt8L2o"
    b"S48lF2HGJylmHy7GpMedpDdTl+Pg2G4SmuLHHAM/EeMIXdrpIxRcq2vkTtXchW2n9ME5aximf9Rk1acEnHOtIzzV"
    b"NsKONV64ffkXTGwOIXHtk7kG+fvQU+7Nfq25RZZPO8hWLjbHwD9/UW9wEUw17GHZW2rJB4Xt8CzMEp613xaM/W+I"
    b"lFplCvihFnh3fwRO2yvG3h1eD92d93Daht+cQ0A2jP/9AwpOeuKg0RGomn8D/MQ8Oe3+LAiYmgVDl5xwyzIJIirr"
    b"Ad5nlYQCc106RWUpK444wI4ML2UHdxB09JPH1RPi0O9eAe6Mz2S669yZ0qyp7Majk1jpIsFa/iaQv6sWsPuD0kwp"
    b"cTkeD3yLcaH30HexJY7U7GTrXY8KjnRJshLrFLr+9FpqbfqHnAzbyoJX/cHP/8ViQIUG13zOG/fulUCLzLVM/dEO"
    b"skDrIn5Y0MvV3ROhHp/OwZmgcUx9/R2U/ViALw4r0YX/XOZNYw1EHwvHSl9VOqVmkLhVyrJX8Q342dSV1HvdB2m1"
    b"TYLzHrtB1WM8sewvwM97Mrizh67iwbB0nLjYgsu7cZP7ri7J7d4dR37fdsRFgRPKU7MWsdZrKrT4gRRbIe3JRR6s"
    b"gDePuvFT9l/iuNKI1Tzcydof1EPIJU0q6bQOVOQADudehjucBjifrrLu36dFt9//CbGVfVD09gh+v/gQ1617jUJ/"
    b"L4iJsYYpr4CrciuA5de/cdc26TOf3znE7zyw0VffkTc5EkK/23cEvR3viVL0O7TcuJfT0NCE8Jm5aHCxiozJdxcY"
    b"5CnQmzs0uB0NmZg13xZrjpvAtHV7eI8/xGBARAq6/hkD1hsk2DG3AYyfV4s/zVQwr4yxZtHPgiVrIujTuO9cXbcm"
    b"3B9jw458O0liwyKJrFANBhL0UPp7CS4cdwpE/vOEhoA03ButwnhNfRg1fjz7oLxeYCNxmZwa58ltbsnHkRsDSG2n"
    b"sJeWkphRwWPN8p/xq9xs+vVPLYsMi8S43iL88vAJKb3dTu4Yl5CIsgnYUMnHWUb20M2WQrPzmPItpnxoVT+E1/p+"
    b"c6vOzYZkfUZExNLA3fg9+VVPeTT2An7YlodjS41oxY4YPFu5AtdGLWfqjwugpO8RfP3VTNRGUuBYrjQcrf4jqEp5"
    b"B+MTQlndiVI4aZEI7n4poBTxCnGuGZpeFwPCLEA0U5ytYGfZ7isIN93z4WOCBBeQlc87dtECpunECCvvh5OMSK50"
    b"n30RHL20DqLdQrk8y0Vg27+EVB84QH4IWuCjcho5vd2BLNQIgTfWJzAw/Rn8rU0i5y6shXshluxwwBku+fUVGH1k"
    b"IZnjJE6bpG+CyegjsGa3rDAufIBdfzqaq/MvgoN98rBp+ByRPNRIzux8Ba/+C+euXO0g1dZadLxoLYQmvSD2kz+S"
    b"+glrynFXPph1h8PYHHte23AzWbNHE4pm2OCqaxGQ0KvLGiLbQELsF2uRWotj+1o5x4z94PQiFTxv1pHuxcpkF0sg"
    b"hpWb4aFBKFNyYLCh6hjUtHnAnCYXy9xhgA/pMSA/czru3pQEtQ0V7M/zIxjcexZs/nGeu4IjLv65kZuuZies0VUS"
    b"Fj/KwQMtd7Bl3lPU/g3cwJsmzsVKHvuS73JFr21YZmkS1lsp4xOnHHyazRPcal9DB1VWsox3kmzVkvsYr/3FOnOt"
    b"Ib3J/0pWJkbDmW9hrCrxGraM3SnU0bpELcwl2EimFguZvQdti2XZBae/+LjsJpYMf0f3vmks4CSHBXfvYkdlCzon"
    b"2rJfMkpM2TsADwbfwYUildgYO4U9T5iF53oUONsWaUYr3Wh3hw0eemwHQbMDaYylJIuN3ckG0m9i3dB/uMuxEedq"
    b"ZaP+HAv2NqcNFebKsqqBE0zixihWelCBfQoOQ2kjPvb84bM3RS/x0CkjzOkRZSsaAnHF/A1M+fh5zBsnzXSXnqRp"
    b"0fW0yc8V7j65BAmuDvg6KhyfNTiRKwEKOHfPPk6ZtcOFjH0gYv2Ui285CgerpTHzTS3XK7KQu7SPkZvLNnJGyx3o"
    b"8qspZKf0NJpaVci9mknoCq2v3AtLSofFk9if5a+4323VkN2jQ5pmaKDdKF98eckEkqXN0G79FgyuP0EOGNdzkWdq"
    b"iJttKnHVm4RdhmuI3VRpyDtijNlSLjRAGEhuNTwF2frZ0GtkQI++4Qu8bRexsAEpdqLlC96Sd2Q24TrMtH8AVdQE"
    b"XKm9KRtKysGFBRJsmLqzCXaV+OLxL06F9qBExlr89LYdg1seYtlPc+Y0N42b7bwfnxtKc1oX/JldxlmWFaiLV+af"
    b"prXfjcHT4yOvwvVz2ebLYfBhQpJAQ1YNZDziUWxmJNw/E02UI5ph84vf2OY8n3fwxBZOa6MvdjS1QNKfcuj51gNn"
    b"Qt6DiO8/x953ggvNzcKAxCA6TGRwZmEzfZ2WKgg5sBDvoyz96rcUyp2bYV1/G89TPw2SxicQ7qAkXpcaQ/SDFsLk"
    b"6UV4/Lwtd/mqMh7HKjLqiw95WRnO5dofxu8hk2jg0iPcpY3d1hukTuMhvakwQXmNcOvuj2hxczmnfkePU98Yw937"
    b"YYtpi5sx03kSmklexPX3t3B/4k9gU9J1nOttxZxnTcTWBTHcDLUJ+OTxNTK2VoU7t+ETdp9yAyhQhveeEWi/YjWV"
    b"sYrG+6rDVGb/GHrvxij6oEoMn+sLoWqnPvi5yKCxXVb5969unHL+Edhtu5FbaMnI0Nbz4JQ0yH2sjUe90kdgNDMd"
    b"zEkRJDUehLyJJei7z529GyrFp7dm0nPD67CweDnxqbxGJePWwGwVT0hNNyMa4hc5lTF5vKG6V9D+dgnskxPDruX1"
    b"YLkpTBBm9xML1CzgUXIxJLilk2frc7FoniKtXGjOLqdcgeHgRjLq4masGnWA3pM5g1KWPCYxdj/F2XUo8XMsexk0"
    b"gzW+eCTgFWjBCQsjYPNkcf2Rr+TK1r2Y1S5Jbl1yBpk3jVC1oh4KS6u5vnA33taNc6wLrp6ltuEXsfiiHTxyfsIp"
    b"qehQVdUWEty7nQp2TmMedWPZgsOXcdVQNDae2MxtNn2A88cnYEfOF4zbEAG4yIblqU3h/hEhs0mXQKOl5jBXz4IV"
    b"qskiPzIOHUpNobdxM1jMruISlpujsecMrF7WhdrbjtGhAElwMzkAsr5JcKq7DSL9pOnD+duhXe0i6CuOpXt359DB"
    b"4x1EqkaVHmi5AkdD7pAVFz+Ur+5/Q/xHU3CPC6etW76RjRb24NF4hfiu8KJf7/D5wivLac2ao0Kj1Avsa5EKtcg2"
    b"B+1Py+DFXkN4NC2SW/hAFmqXLuPsPo+lVtQYVoqLUrFYObZZMgefxxwlfnN9wOyWBddVFgxH+q/jrKKH6Fx+FMJu"
    b"aNBfk2qhe18kZ7BajmVruFCdLdowevpqSKdLYNviMrgTGA3HVQ6Rdl8v7kYa43JC0mHTUA6plRCjWzPP4r2xBZio"
    b"cRo8myTpkRRJeibtnw/eFKC6SSlOWlSAb3xr8fi3F9yq1Ad0557xTEzRHzbZhoLhcg60PHO4kINvrff5uJLMhlHc"
    b"kOVoqh365h8PJpMfr36Qi48WkJ0uI9Dz1xEcd0RD4bVakG2ZyQISfUhZUjSGxEvSOW1W9HxhBCcSJaTnuhDefs0C"
    b"Uzt3EN+wH/z/vBL0ndWD9lVpMEM4v7xBwo6tG5eGW7TmEdXXYXDg9i5IFpWiCsk74HhMPOIWTa7s0j3S/vkj5D+3"
    b"pv4jYWBtZsaWqAlB8WY9/u37D6cmrUL7az/BJucAiMiPpUV9BthQNULKNR7B71dKVLA6AezmtsOJwYew4o4qjTTx"
    b"BeMHgyTSuQzo1QfIq9lHYPocEM3Rp7dOfuSWOGymO7P6QR9u4cvL1+Hb9kn446wFDe0fFFREiNOOYB4MRFjCugtT"
    b"qIWTHDo3p2LgglBYUDZASpaHQHzxVwjbeomcE738j/VCUe5Pj6Cy/QG3xdqfeh34AYPjZ7PjwYWw30+Lyeobwq9r"
    b"43nnvRZw4lLPYfchDfgQocN92BAHLZ/yse6gIuXm+KPofTHWVmFHpUtF4c5IF3T0r8PDfXGCCtVxMKmujM4rCIWT"
    b"/3p+1ieK/AI3Gn9Vhg7o+0Lrswoc/riJHDcYFDyUB/Q/txzn64WRr/Vx3Lu+arx17SWenriALR57xnpNWSBemrEF"
    b"FBzecpNdMzCtVQKnPrfB/RuH8KujFLU4sYd0+CiBbWcps68dxSwrN9H948zoDs1iFHlBWJ2qKIvIWs7mTafYWbdG"
    b"MOX9Gy5v0g6ckmzGWpetZh/T5ZjrRivUavLiRlapol90ATp2irOa8264WMoSU/vT0HirETtf84TX69OCswJ2Uqdd"
    b"cVbxP59hgJEZ7gt+S1ZoJ+HUpxlE9eZmmDLhMU9HRwIMFeJIyehmLssuAY7MKeVulo9l8Zc+C0Li7/IW868jW5AK"
    b"5/Ii8Oq1MLb8Vxz61FHKU/0O3YIXtHFaEvX6+51z8zaCcdqRUCV2wyq/O5IbjmjmMsWf49LTw5xIegTIvZTHTFMn"
    b"Niu2HGfICND2dAlWrH3HVZ+7DRP2ZGKOyi74mHYGDAfieUHVusxGdxNuu8en7yespFseb4IjzpkwWd2OGOSl8e5X"
    b"f4MvJ5OJ6olJVm6e4kxG6T8s1qjBH511RF3FhL6OPYFeDYFkv3Q7WTtmBFRkTZiZSjAaP3RmV/cow6a+2xgT+gwk"
    b"+6XYHukuttu0HRYYloFn4EXkb6sE3hMeJyqw5KbPVSbrXo+nW6a/F6yONKNGpyawqozTgv1Xg3GffqpgYmJ7ecfK"
    b"RKYQ8oyFuwQJ5HxWkjGpR+nh/QpCg3sX8fqofcKu58hi/Jeggex4GjfQzTscuhm8X/0QzHOKx8yVMmzUgUu0p303"
    b"TZx5Crv49gIFW3loT1mEpofaABX54CeTDjcTLdmRVaPoVsmj9NP8VxhYncDMLP7j1q51EuqHGrHPmuJUZiSea5Pn"
    b"k8X7Kojeh2SS11sEFquyMHBlIsolGrEKm3uk4e8WGHI/BjLG+dy8uybk8mdpbtJZCvP9Xli/edzKbbK6CybS58gB"
    b"KX/WPDoYgsMvw62qFhhX28UNmqgL9lV949aWHiRXJRiR4m2Ha4JcHD/jJGczXYXNyLEA7uhJcJidjNGBo9mcq1vx"
    b"WcQ2DKmOYOmnWuGI6RPua8pkNv7CTtDfmcaWhM8nefYjRH7SGFYCjvTjiD7doNoOvPIJ1D9Qn+4N+QJqz5vA4KY5"
    b"W2l2Cw+p6NOXmUqw7xBi3XwTTnvCRTiZEQOiq85BUJMr+zS3neeWtRs+fSkAL4dQZvYumRu955/bTo7ixd23Zm8c"
    b"j7A52yTZl58DOK/xNWbF/seVSWmyg+MWs9fEg2mVjmXjJ+/C6RuLeaMvu9JQo5Xs0vAeNuNmKPjLb8fF9rZ0UtB+"
    b"quM1zFU/LmEm6VdRxvYGt/JzEdtgZ8w8xrbh7zsfUULUgiUdbEXrW5XYNr0Qb1RMZ9rPP+HcJTLMcvER8rzaDR7W"
    b"HMMoqsRCfyfh3U1hLF/cjif98RFOU3wKIQc1mPx0KWbdLU/I8AL6THQq+B6Uh8fxy2i9vw+3a6ESOCyxJ6838sDt"
    b"hhjdt6IPrCePpncni1Gj8TOpIO0yRlN12HxTCAu3XYfeeVewfOEvwaV1hrwPS9yZefgTcvFHO23/5xtvv2sKw5Qb"
    b"cE3NGi5IvhEWb0kkb/hZMOxSTz6pD0LwgV44o2HNLpwfwOpR6jQ1thcOrDqJOLyUvrCOs1ZePRk8bR+hzY9Advx8"
    b"N2+6ywEatteCts46z5ReV8DaL3aUc5rH5lVsgiIHRWxcNhUkXxyFlRNHuKPxv7nCwlpimrEQlLyHwStuIqwyXMS2"
    b"3Y4uD/Vvt56nMwVzC2JRceMJaDzjzx76zWMqKb+4XkVlKhW2WChp2sdpRZbga4Vt9FNRDLzwnlBeecYBPwynY4gR"
    b"wjsXd+zZuh9nv59H7465AfMWTGHnMyvY5KnTWJfbP369WApn69MxLkeEi961iC1/r49x2svYE7Vx7Od9KaYztwdd"
    b"v7vQ0p4a3qbHFsyuJZjdjPJkG5uVmYrREiacnIpOnVa4728h639ynj0QGcbX4u5QyX2Ha3f9YdjTjEX/YGh2rB+S"
    b"7opRzmIWs1aYTHt2vML9W6XpuEkXBK2OHeDsps+m/zJk4QY/UHvIjnV4GbA5Vmlc0catUNOShVu1VJlN53SmpTuI"
    b"WwwWYpvYBPqpcRts7r6Lz2oMWInLCI5pTgHpVbJcVuhTkmr5mvgmRWHbSmmWNUucRlrIsKChKO7pAmurlHVe+HPZ"
    b"FHRelmitcvwrqu2figvEq/Fa9ko4WqgFUU/arTt2m4PXjmNw3ugK3G8uBlVPdaZrYQsrZS+jtrsAr1S1Y/nfKyC2"
    b"IhoqN6+ig6WHqNvV1TBNchv8eP8W3HzWgZzJWZIVc4vXEeAMnxbYMJ39aqgUXAWvZjyGVddMUD5BDnNpNr4BZ+uK"
    b"bVu4m4ovYLN7OPd1+TOQmz0Z6rseME+RDaC165jQV3Md1Te5Tp66qbJrj/ah66o7uNpHgTl9PIYJuZOx2Ww0qdVs"
    b"IjX3f2CorSxbt7YW3c6UY3LzQ7Ki9A5pPTWLFkQns6e6Z7F1siFapFjg2nMC1mnpi+bTgkBnmRW1C2jC0JiDXO76"
    b"izhVNEnQYG3AqXuYo6tYBe7Mt2J1j9fwSmU9ySWhLPZU+qPg0HIc0QzFpOd7y335meDsmMc8o1eyAvuHJLz/PTl7"
    b"P4uNSKmirVAMX43SZq/H8zBgwxD8NLXlaop4xGRsMtE+fgXvRU8jlV8ieTbWE2GFXB0JvncTSsU5mCBQQJel7iTH"
    b"sw9+BP4ijRukSYDhFTz4L68bbk1nnjvEmb/TfIhrjwTBZ0s6oBSOauM+EtuxkrD41kViV5ABRn3GUNE/F8ZOzEOj"
    b"Xml2ZoUbGK5bBResZ2Pb+yuwdLLQ2ip7ocA+aie75qhCjzcUQ7qXmCDsUjqJcO/Gf+qDvGAv4c6kGmZ58xM3kBUF"
    b"ST0/oS/pGnR8yyXTOjvIw+mi0PinAG8ZXce8uwhhHxPgxc0MCCgVwuSAIPJt5lNYt6eX53D0B5GLEJb56e/H+ls7"
    b"4e7WccxtYiIJ8VCCMs+xQrlIK/AbG4fRbaJgVlMMKoUGEJ/yQeD1YRGYHZBh9y6Fk/Pfc60t3H7Da2tftNgSyLSW"
    b"N5GYl3nwaHE4nEo5RJ3ccjBXPJB9t19NpDPPMX2FmzBlQTIz9VyL/SnxMOe4EKZ93QB2dWNo0MJUkF+QC4MfXkOP"
    b"ZzJem/+ck16vjJIX1pLgOnH8oXAevhVbwpbueAz6MVS+6/s7pq+hjPbLB8ttWCQ0JrqzB2EvwJWThzIulun/dcY3"
    b"g3dRfVQwTm65gs7GlmjRaQg3CkWZm1YzN2cPxTl5l2H9gemsole7vPSNDu5u/A8lpxigzRs//ON0Fd2SwkFf7RUp"
    b"Jecg0mUft6JJFXxdA7iPe6+x1xWJzEzrFFvJrWA33oqx4ldv/7nwLNasUIi/1C6QvbWzWapqEaqrrLFuexeHKqvv"
    b"cj8vaDL71r84EnSanfvvA3wzzsWzxx7C01xHds/1ACv/S9mKA0EwScaX/Ykf4a4THdKRuMXq6oOXvE9nLXCHqi07"
    b"qHmfHN/wledjXA2xmmrsgP4q9P+uic8s5Mrl3qwnv4cXCzRmatLrFdcBHvdg1JduXJLsxBK2NAFv3kV8JmPGn1MX"
    b"Rm1m2QrWeEeBebMiGJXosMzUt2TlyCPiY+2Bu+1nsQXb7Zip6xNedIAbULsUzrP6Ifewq4c3VjKHdA/z2TsfDTj1"
    b"NgLjd5ThUJYEqkYoUbPyj7zLz/nC6Ms+Atv1AKMzzeHdWXu08YwDq1tlXOCk97xWST1I3XKaXtpTCLofy+Aj/zZX"
    b"mLUJMideIou6msCt7wU4ND0VbA6SZKWPPGHufSmqHzkXvGReEjZ6GciZfseC8Er2W38iNeoIB/MXlaSk6gtRj6XQ"
    b"ws1kAlsLfF+9mYbfMqJNRBxCvKKIcjsfFzRPY866PyAoaiNY7SqiL3w0uMdNcqz/Pwd88997lMqfQ3ftmANWVjdw"
    b"QuIKtqSpA7dM0YLAlBZYIh9B3HkBqKKtSN09lP5x8jKA0meQ3ReN6Z0P0ftNEQxIrgaFnU/Q9YsIHuVLs8VDl1mM"
    b"QiZkw0M4XbIM1OfpsUbL23CwnGO7CwPgww0dVvvh35u5KnOS6MH4SDdMiv6LNpckeD7732PknkNsluceFhnwELNv"
    b"zSbEQZ46+7xHs5RFzKFNhtFpJdwp+yBc1zOOPlh8FfeM2NMJg2vw998qfHp7KWu5a8t8lMyYvvZsJlSTY3NSbuKq"
    b"pVJsraEUk1JKR7OXk1nARBlWH7CEO1w/BEs7R9F72brsz2g7NEpyYKK7T+PghUp8pPAFBu17OXh3ChKKO3jjzTSp"
    b"cucsXLVsDHVNPkJXazmAhkod1P7buW8iRlGf/5Rpv2kY8/HyxTMuFrTf9yZ+t7mI4Ttmsan0DvhOsgK9H5GsVWQz"
    b"+5EykbaOn8CUj+rT9Q6SwrTrw4LbnK7Q47YjFQvggIoqQYz7asyNboHrMhfwbcxUcrPkMbhAFRrd3AjhshHsS1AG"
    b"N/Jblr3pPYhHpg6B0Ss12DROleqc2cIy/4gTeYn5LK+8BeQccqjneVNocFQWPnQpRE1+Pae+ZQj5CtJYNKAGB479"
    b"46inteASHU7G7XpMpu4JQ4P/C/kOOCeqLt7JBjKUJVn6AktCk152WZbNsnPvLB2VJiACCoQuCBKKECEkofcivUlH"
    b"unQRdu7dKCACIkWlSAu9CBiaBBiSd8tMNvj53sv5+H2EzJm5955zz/nfc/7jhN7gj/sG3Hd4BdC9YoPMJ18fyRx2"
    b"rkr2rbJ+5VVfEf/VoS0YO7E4/nbyY9B4bN2cGl+/Qd3Ttku/nh0Kt49JzFQbzsb+Dy6gnl8m4OEpM9EPr0rgv3bG"
    b"YbVtS7zxq4qo1fPx+M3IpfjFxQcoXLorXtvyoNRofY8GhXoRrDQ5f86Ptt540bff4BnrXqGPT93EA/+aicXfvoKP"
    b"5gTQZPtA2LfJTHjUkgmdYiK0/N0ZPGu5Agz+KA22kTriDz49otQ4twI+rlQL1LL3VFKr/4r6X1wIdi7+TVk85wVe"
    b"eWIrblS2KnS+65Mm7D4AO1oq5lQs3wdsKjkuJ8/5eeDAgN7KlolVcFPzFWlov+6oShsFXW5rBANyHma3Xm+Xku+T"
    b"WDN4oFSm42X0aspY0GThx2Dq3hLKr7eaopZfNUNtPGlY3g3gg3sFwf7ew8Er028H9rQujfYvqYBvZ1WF8Y++Re2y"
    b"Qsh5dgaa4vSjhl1WgJH5eqGuD8ej7S9Wou8ybzQYvPc3dG/ETFBmIAJt583NvnPpZ9QzezFqeGS3UrPvBqngrSXK"
    b"vXOq9OrZp+iX1eey1xovSNeONslstXkI/rpRN9B16SZpyPR2UsWts6Smv2wF1zuPQiu/uSaN/cGG/eOroW61BmaX"
    b"Pu5Bk0cekqxta6GCE4qjUqV96La5JF64uwA+XnggOFm/sPTpntfAdWs7Nr23Q6q9rkhO3i15c9KeVQNND2fAr8td"
    b"AgbPaLDsaX/wa+k7IOv652B8wnUk3TkJkk9VhCGhO5TOz4bN9tYAf8zfDyxL+oO/J3nxx4XbwTP7C8DlnlJwYP+2"
    b"8Mcn7cBBKS9c+LRATrjJdRT38wWpyPSNypgHxTNKflEOfHI7D+gW/ycwtbmnTCQYO7P9rcybxZaBO+d3oyrxcVKX"
    b"ld9n53cno1ldp6MLwz7KnFu5In4MDXDgXyWVaocKwfz3j0sNe21Rip2egH894ETb999EP0oGLKTeQNNbTkD7tk/L"
    b"HPrHVPSNIwtt/mkluDvvMfh23grQrfxXoFupWeDmABFnHCyDXpZ2ofcLl8Ob684EJQucQZ+dH6H8XWKqMm/1SjCs"
    b"GMh+eAKh1tdkVKRlXtBhxzIwc1119OSDlqDW+iPZN5w3lJprz0iFeyLldkeXMnX18Ox4eYey+5OyaOj+CSinkBN0"
    b"egnBwqRz6IvyhfHD7sOlAskHM7vXzYPjnYdAtXslpCahU+hInY5w27xSeObPJ5X0TstRetx+hDLfoA6J1fHLwTfR"
    b"vrEGcNS/U8kq5kI94seAGkN6I19QAi/HFMZpJWdIm6onSP8Maok2lTHgp7NvgMZbkvHsRDOcubbvgRrXSuGiFSdL"
    b"19o8y5z/MiP704tblR/azACPGnfMXDTjcfapxLNKmZlTlYNvzion9j2XaqXFg4Rrh9HV+Ano5K+b0bVpk0Fy//No"
    b"ccoaVD91nbK2wVh8t+YeqbInERc++LWStSAJ582Thm+dKwS+eLVNQiv+yqw4w6S8nLtNeXhoi/KL5Ac/fD4erS9c"
    b"CHy495FUenIldLjKMKVCEQfu9mpF9juvl2RvvrIZ/JN5VHm//xiUc2cYLjBzLGrb/DHa+nCfMrsDwLXqXAOnqv+u"
    b"XDyfCvp8mwmuVjgsza9qBrt3VZVebyuKNtYZhorXOYFWJlSGW9qPRT+hB+DCgQ/Boxkj0Nfz56PfLQ+RbaqIe1xM"
    b"QcNqD880tJLRaOu7+NCkWeCbOlXgnztH4rlftoY3ineD5XeVgIe+7Q4arVoKmn0MYeUrZrhnSQ08sI0Nju2+BTab"
    b"OQeG/qwO9wa/gKnePoAcsaQlxXYom/0i6Hr0N9Cv5z/w43XdYMO0VvBaQxPMc6o4/qOxLWfUr/lh4QMjoL9fbzi9"
    b"oxUKydNBl/lrQPjBh/C7ztPh6rkVwCj/BFhnYn247NPt4CfHeDCv2AewxPCl4MSLfdmnvywMh34RBv2GroK9F1aH"
    b"1bZ74YDaFeHYCu1yVrWthxpM/ABFBhwApn+eZz+8fR3cGTYD3Mq/EQ3/MhWBgyVhxwFTlfvNq6My8QL+e/YZUGB0"
    b"Cdhz+irw2ZBScFewCQKziuS4jXnglGY2+OqzIqDEsjI5CWMOoHef9cCHDt7E8e1bKbW75AGDTvhBqRJWMKt6YXBk"
    b"cw1Y3xkEM0ouBrXnHATXCk+HV5/sQW8ejMPnTn+MOxdIgsfazAUFOhaHt0svxldOtkc/5emHP8yXjQ5/cgxPntUU"
    b"NOywUCn69B+8dfrzTP/85nBwnn7KHxe7gsBPBcCYgW+kb8vPAAMb5snJAg3hkbll4PXsCrDLrcrwlnEq6vPtaql9"
    b"z9awT+tn2PpLaXgFlkf7Oiog5/Q8+FJ9o6RMXi7lr/0VmJNnZ3b5Xioa/Z4ZWjJ7Sx3udFTqF5uA2n23BJwJ2EGD"
    b"LIDzSU+Uv69+Co5N/RoU7jdbSZxxCMQV6YVm932oeLrWxhMaXUef2+rAfenk2cUfS2f+rKsMq18BtnXuApHUEM4n"
    b"z0B7tz9BLzPzYs9TVRlYCwB1UT3Uv9Rg6c3TgvCMozWa0EUFdY310IC9yQeqzLqJHhWojFauXiYNX+VDVQOJsGX8"
    b"eHTNnog/bPcQyD0/R+GV8WD27KLyLrFpzoR9GFxaXApOmnFFCu9shSbGTQCzSuWB6MRMMD1fJ7z5yir44c9fwIFn"
    b"tyh/7/gC922ySamd1gS8O3UC3J89D5tvVMpZ3qUcnF6qEOxy7TR6OT0Jh+ZfAAULHsy5UWcTmn9notIhvRlq/HA9"
    b"KvT6IJi5Jh4l7T2DNhh7oWqfHEFXZkh48O+F8Zy7hcHpYz40ZNySA73Cq1CLAiWwQOIN7v5Qmnj8WySP/QRN+Psc"
    b"OrpqE6qTlolKDryneD/34eDattjwyyQ8JDMPvvHBDjRoVzK68nod6tn8PJp6oxRw/NkVv6n0Ce50eBm+NqAuLlW6"
    b"PR5+ey9691BZfHtFqlQo7pJSEpVDDZOfozGFbqKr9bfiyYN3oXWlvHBr2We4z7G52TVm+8DQlhDMbzATHLxx7MB1"
    b"kIr6LOiQ3b3dO3DSytpQGF8LD539Oxgyu3f22iEnwZL0AFCtC0HCoktIvnMMvNOyBtjdqyI4dLETfnWhFvzg/U8z"
    b"q7a4A5dYjuFK+6dJ5sxBypZzX6EvH3QDaFCfzNprfgbH3AnYvM4CH06ZDVdOKAa/yzyNy9w6jDLXPs9Y6vKjLs7L"
    b"YMKSXjjP5PI5tsc7UZO688GPM0xw5otq8PGsDaifGcK2RWujIRXbo6XVH6ONVTOlyfaPUOW8j5W/Sm9B18eWRZ22"
    b"rlI6b+2H6vxxDnVPvykN+nIH+iF1W+a+UQ+Vg9+tRPK6Z6jhsEto96KlqPOrvFgZ3gb1/X2XdL1TttIMjc1s83l+"
    b"vHjxcrRgd9/MF5Hl2T1ndpAawjS0Ju9FVLrKBKlX0jhl1ZJt6EWPlrhJp3Ng7qLOqPuzwuDDU8vAtNMlpe+OV8cT"
    b"Lg0Fd0ekofHtESp1tR0Kj3wCRrU6p3zTrBX+OX8hPOHmGTC68n7gT13ZIE+2D5wZGw/eqXcVzFkcj8r+VAxm3J4K"
    b"RpfrR+LGS1S93lWlk3clGOt8Drr1z4umzeiMs19MxsufO9CbQxeAb9tvAC0wkLOEAdsnFwVf+JrjEqtr4Ui3aThh"
    b"/LTs50MuodEd7irbzufHecel4s96FQWDnM/QT3Wmo9vSArw2UhJ3KVELLrVi9NmbTcqX65ZmF+j3Qll26gyKZLhw"
    b"9xs23LBlS+gdZEVfLl8sDfC8L1X/6DpyrDHi9B3Z6OBXCioz9wn6/cse6Pv0yUr1oZXguSsCLjb7e1Rg4TypQ/45"
    b"SgPPddQ4Y7/SftIDpdLT+ejHlVmwa85mdG9Ixey1gxNR/ZTb4M4fc5BYrmdm3PfZ6PJlP2qzdyta9M2vyrIz01HD"
    b"N+3Q+OQN6Ji0VDn8dIBS6+wy1MJaHZtX7AAz3QHl6TYzNM0tK7lGXUdttwzFjZ6PksCQfLD61drw8alHytERO1H9"
    b"ZV+D0S1awLZfLsMZG/6W9nw/HSQNnpe966fZoIVpj7K3cmFQoEkiKv7bOpx/mwjaXWoLVngrgb3Ld2VP+iIdjT78"
    b"EC3d2R0W+7ElbmN8Da6+eZM5t0913LDwUXCoyodw5rLPwZPvK8Mi17aAAfbKuLQ0E1eaXAKbzP1QoRP5cefJK9HA"
    b"bhY8uv04RWkv4XHO+rjXy1r45qCueGDF1crYegk4Z7UJ7zhsQJ1GIlT3r8z9pzt9gYvVScf3Gs2Dg9aE0bzB48C0"
    b"xbPRhbXFlHM/uEFV41OUNHkT+mDiUbC66S/oce2rqNGHAOPxH6NGu7ehTqXXo0Ou86jQ5ksoNcsvuYsXgOv7HEaf"
    b"ffY1/rpmxQbXh/vwhWmPszvt6o8P11fR1U6jgOH8d/B2tWb4kzed8bZKZ9GsWetRYqN30eliSbh7iWWo5fQpsEqb"
    b"fPhYlwF457rVyFjsD/BdcllYY5oDN0zNi8deb4yX7/4GTG9eGRR45zJYKvXDiV/ch9Ye95HvlznKl1WaY9cRH17w"
    b"cKnyVd+JKHCmDN717kL0ZEMI7UAX0IbWP+L16AZ+lbwYVYw7jH7ekwR/WtEBDimdibtdKQ7zbNmB4jZ9BapWLYmG"
    b"r3WAZ9b1mY+cNeRGA/egFT2fQ0ehcvDS9uLYCafiqgOH4TKfYNSl0WU0MHunMuXb8fjbd26iHYd74XFzlyPBNAYP"
    b"T/oW/Tb/GkrZvxTfHTkTb1gxEs881BYHXrdHxUbkw8/3bFIeBhugpu8mYLGcFbqulUcDNgugVLHuqFOXpWjJtpTM"
    b"1Lx10aifD6MlhcPSO5/XkRJ6rwMDOr6SjiYlooWpKhIvj8UbakyUpq9soyz8tbkktC+GCs+5iO7tOY9XDs9Az86W"
    b"Vf65MAW1KVxdcheFMDC+cXbJhn0OVNg9VZHLz0Hhu4dRt13T0Ixa08Cc6yNRysxz2UNm3EB9V56wp35eKrPzmi+k"
    b"V4XronzHPpcWjZ+qrDWOwK56k8Gsmz1QkecYzbnXFEb+9mYPrzACV1hfLOcjQxdl9R9D0bC9Ahre9CDK2peorE6f"
    b"LNUvNBvdnZpHSX3nC5QcF5Ky29cGrVotAQW+7quknNmOjtr3ZI74bAH6+ewRZfDtuuj7jHUo5etvwLcvu+C01H8U"
    b"ExyE33tsQTuAiPvsTEXnHFsy1Z61UOMhfaRmp+YhXG1C9oxvWyNn5n4Quf+7UjlDwsce58e3L10FZ4cvQ5PvdEcH"
    b"3ysPelyciZ/UbCw5C/bG20p1QJMKjkPiL2Xxz6emgEVjLLCDS4QTfwxLTZsUhsaE0uBAtcHK7xcOg1qt10mPyg4G"
    b"jV/H4QMrkuHaPimo9VmH9N2JzWhR43fAqbk/gr+q5cPQ3FfqbPFIx9aqqPH+CaDhgOK4zfs50rRD1pxVnd+DaUXz"
    b"wJOtTejOSgN40PoHpesTM3owIk2aAwah0i1FHO5yGR1/uQBs/GUJ+jHNKLX8cBR6b3IhnHDvKQq+ugN25TuJxhc9"
    b"CBY/bJ596fZG5A2XQkv+eoz2bGuGbq3ahWr/bgK/HLoGTtjOA9OUr9CUzrWlhEMr0eg5+VHhyT8DqcBjsHhqF+mT"
    b"778BPbMqos0fNcHv/XIRrLpfAxzvPxKsG2AAob3X8fjZp3DnuWdQ9Z2/oIvKDtSo2iJwuRuGniWrQbHWLqWKMxkM"
    b"HzwH7B1fEb3f5JJi2jtfuXd0PVi1eCMK3v4Omc51RcdqK9Iq1BeUeb8sODqrSmaBhR9Bw4u+cEDT9WBinxuo5sbd"
    b"aMexQWBW7Z+zfyhVOmf5lsJoyHsn0NcTFqDJhyOoVY1jqOCwAOo5oBLe1m8ccp4oAw3oIaj24Ay6YikF0SkLnJZz"
    b"GYQOT0HPKuxBw0p+Cm2z3oUzW/bHPZ5NAYO3lQebU46DVfu/AOXMZ+DyG/lzKv5YFo59Vg8WrPIn2PXiMahe1wKr"
    b"Jq4EiQWeg29+HILnfmSGBytVgelF5qBiz2Yp6c9VtNJgg8PD88DfrgBqYl2BF/S+C6RTW/DueZXg2NPNc2ZbTfDB"
    b"yH9wuUs/SzWHnJGufnebnCkk8BE+jOqYzoA/x5xQ2lhMQLl3CB2OPwq2r2gqvbk1Wdl80oSr/tQU75ubH06t0wa1"
    b"7y6iBWkj0JiXAq60dga232iCQ3VPZs82Hsvsq77BpY93wcWvzkDXG36D4Ic5Sv4Ge1CxDRDP6t8BfDrgsdQcd0P1"
    b"5qegIxMTkbB7CAhPM8B98UnQ6suLK3/1Jep6phTO2XhX+XHnICl0ry5c8/1aZe7fBmj844a0sNghnDCpOv7ni7XA"
    b"u7w4HDw9L9zUeAo4lLoalL9sxQu3XgS1i22B++JccOnzN+iflvtAjV0BlFbzCfJVuwl+m54Og3u7woQKR5StA3KU"
    b"z4e0wdmBFfjKe6PhL/0nA9+IvDjDNk+J29RJGu6dBfr3mgBqdh8KCtTYis5YL0vd36sBKk+Oxwc/O4X6340HmSfJ"
    b"ub1SLbB1rARn/F4PD20/DzX8wIyXjxiEW6Q+AgUrlYSfCgfA5+fz5tTvvVV5NLtsTuUOi8D89ffQnIHT0XdXHGie"
    b"YwTaNdghdTqekOlPLtkgsGQXGnDqGEgY1wJ0n3IFqOsnSTfzdZM+vzEbPcjTHX38/jRU9V6yUiKYiSILJqG2+8qj"
    b"ninvoObNBXjm+ljc6sPzYE+RZGWEUBKXPToI9W01+sCbidsUu0VA1ZY8zz5+pSnonyPDYvv7Kb33V8Av8k5AFb3p"
    b"uJF5FqrcojVKObkTVNt6Ha8asUJa88dk9HfOCWVp723YVu4Q+vAWxLbHpVD6hg+UwJNasGXpieD19uPg9wQTvPbD"
    b"CRAul4VybtmUlzvuoxYkGv7Q4QXAZUYhuVwaenfda+mnKh2kwY2uotPzyqOv1ibClOZfKaOK5weJO3rDKn+dAPZ5"
    b"p7Cyrh0yTu2IRi+vjZ5/nyi1tZVBX5xtLLW79ovkn1sb9OrdEYf+OIi2P+qE7tsK4t5LH6IzPU6BY/0r41EfFMff"
    b"zO4Ari+6hX51Vpd+/HM0Klfka7D7IgJHC05HbSsl4jqva8PdT/Lg6mWa4j/HrUPP6zRFz8uVxSMmz0dHW1xAr7qV"
    b"QC3eBcqM4QLOl9keSRML4gN149DOXaOUVc5MPLVFSWQo7UG9LO1QowqblLgfMOrx3nt40NhZqNWwp+D1jCm4+ONe"
    b"qM/yoaDJ5WxwUVZB0b8mSk2vjAKd764H7mpFJcOzEaBFgdOgTyszetZlG2rYx4yXTv8EmNs1Ao+sFfDCo/ngol75"
    b"sxPXXUOj1zzMLN64AKh96wNwvkbenHGz+2DvwdnooPEn8H5gPvqn5HXUb18yClQ8gozK/cysg3FKyZr9EXq5CQ0X"
    b"vwa/VW+UvfKDIHivqgPBUQE0/WVNXLNuC7Aq4Th6tqkgepGcjEb3egU2T6sNF/1ZKefWkPfw0Xc6KnvzTlWaXCmf"
    b"3aDDbrR01GWwNnl8xrIHg1DW4hPK7eKzpMdrNmWPGboI9Zg6VLIZvgDHHBPQN09FMGlPWfTrc1POly1rSjUSDoGW"
    b"db7JTHsQLw1ILCotTmqcU3ZWX1R0zzVpTrEjqMB7x/b/Oue2tOHAYenxIUFpOeNPSR2ZAs7lOwnE5SF09WMTftDs"
    b"Gip/Z0LmjDWPwZmir5SntX+Ufm7aAB+/0RbV89xRrK8Gonef1QCPWm4AQ8vUzim06jSaJO5WWryzBn2Rb4ty58/W"
    b"DRKPBxUwaByQ87ZGT69NQg1WO5RJk/aCe6bhoPiaP4Cr9GGly8PByL68LKq8OC82tBNQsdD3klirL1roK6I8nJmB"
    b"Rw8rfuDhfZjTddcTvCLfJPCwfI5SZ+5FtOHKSqn9lrnZ97pBNPtbH7j+0Xzw1+ZE5ef+08Ewow8lVshG9x/lwd3S"
    b"v1U+878Ehx99oBRfUhDcbybg9qW+xn+dWgKOmRDo/g8EhsbT0bLBldHN2uezyxXsDL4/vl35eOrhjJ6ov/J69D3p"
    b"n5QJ2XdqQTyuqwWfejAItLblgMRTB8DZwhCU7nxemU5S55EaKdh9oZ5yuWMcaPTBU7Dy9Wj0S8vF2DV5D/j92kS8"
    b"7HNrztzzE5X1dxaj1b8dQaVqLlUcHaqinqVWK3cvfKTsmlUODUhoklmvTTNJLtAFlTzaEsSdGYTyrS6LtpyvhrKa"
    b"2HHnogI+rpAcSDBXj8MF4cmcndjZeAG6NK595lkxHzxTpii4cHQhKr9zH9ocyULrgrVR8zfLUbPBExA41xPsXfk7"
    b"Ghgen7239Rt0s4GEOk6oB1yVl0qvDs5BZfcUgUebv8afjJ+IituPoNZ/V1Fa3S6NiuzzoTktp4ENN0pK/3RJyuw4"
    b"tRJ43v0+OFSzp7SqaBro/OK4ZNz5O1CVaej2YxfKOHqOnCl9ytU1F5B3WRs0ZbANBP9uCPr0icMbZhbDxz6dBPb9"
    b"1RYNDjfOFPtNVmqfB9JZ5y2cvqUlXpXuArsKnZQuzCsgOY/fUyYn5sXHD01EE4YszP500YvMbaXSwHvLlkinboxE"
    b"5c4MAVV2pqF5ZZ4ro56ritORJmGHH2/ZVww9n/A0W21bGNguNsMb7qxCV17ewhuSToK/ttdAqfh9cCStPGq8KVEa"
    b"+ssU5WyD8ejlh35kO5CBfi47HoxMXouaESz4oGEQTEoaofReXgifzsiHLqLjKH+ddSBY7gga8NdpZWZiW1TUtR3U"
    b"+iIBXfWNwxv3y7jM/gKwk7cQ7Lxgo/Tpq8vgoyw/+GBwR6lrxpMGZ998I+WvfwJMfN0MNhuZX9r9eSHc4SMn2nh3"
    b"pnJ6RiXQX86Lps8W4PFRpcCjP1rh2tXHSi5cFw2ruR08Nk/L6ds7f86Ty83AsZwjoPG+AuDTy+ck+w6TdDvTBOPs"
    b"98Bn8+xoRKA6eKdXBnB3/0Vas386+HPXvcy0AhCk9pZhPU8crtHqgfT8q/WSaUkRZDh9GuCbSXDs1WbAvjQ1p86h"
    b"reDSR79Lw1fPUyovrKLMf90EZHdIUH6rM1LC23zSqV9H4c+aNJQSn3fOvG4fiy4M3oym2eujhYtr4CLrHqDP7r1s"
    b"kOwBuGPxprDXjqGoITy/v3eXJWh5/dMIDBuPb80rjrPFhqjQsjwkhrhQUsd9qPWfyahi2d9R/AcJYKOnB7i89agy"
    b"HdbEquMMapP6AhVploXXwK/Q2mXT0JSdC8DswptB7ap/I6e9Gl6mxOGW+66B/U9S8RlJhAU2Nsups6UmHBaXH9Ya"
    b"dwJYlqwFFZcng967IPi+ZTV44U0xlHVgGfiwaiq82SQemv9qhN6cq4mLD24FV82pD6o/HonUwG644bvvUf8N5XBg"
    b"zATU5Vw+WGlhBbimpytnwILtAFxvj78cNwcNnmRE6FVl3PThQfTudw9RauPf0K/m0ehKibZ4SJmR+NPnl8FC4yhQ"
    b"e0JeeGfj7wjWM+EaRfPgl60PgOY3LFi8sxQUqNoOd5hzBmZcygfLVpuL+iX9gd+fVRZWnNICNm9wChQbUgkO61dF"
    b"qVhWVqZYf5J6ffAw0zZjGWg1uDjsllIbnr9wSeq+RMAn5E4oQbkMGqUeQfUvBFDNKgOkAq0l7Fn4CHz5zknQ5K4I"
    b"Mg/VzhmydRraI4xUWi4tBbst/FGpKVWC1V7ZweW99kzzullg+oTCWNlwS9qcxw+WlKyHhg2rBTb/1SL79oym4GmB"
    b"qWDSr8dQ25o56Nr5veCQz4KvvvcI2I+Ox7t/+FlKyTMFr51ePqdx2XLofrPLIP/cguDHjCJgf49s5dnsnuDNbz3B"
    b"Tztr4rEb+4NzNeqBy10h/Kxh2wbVdtcFn3zxQFqcrwdq+lUGeOfDVGguY8INai1Q0o/vzZ560wzX/foQ3B23POeb"
    b"EimZ+//8Fi3+pgY2NdqE2p3dgdas+Ao9f7gPrMu/CY17fRw4qh1UQt9kIl8dEx5ftS/qVHk8jvyZDAo9uokmZ/UH"
    b"iyc+UU6lfI9aF/gKJxV/iir0i8vJhDVw6vrasLDTr3SSf88uFb8J2f2NUfDiz2jj4qfZlRs5cPyRm+jNsXlS3iV1"
    b"QKuedfCbPNnIgVPQjhIIjV2yCIye+3kmbjQaDJuJJXffHzPvP6iMJ03LRq3j30f5x1xBmzq+D79Ou48W/bVS6l35"
    b"T1Dxt2fSxuIYlb09VdlyfhQ69eFKsL9gPBhdaxYYNdOqnLn2ODNnOsEY1S+g9+83Q5uKLM2sljM58/NSV5Vve0xB"
    b"8w4cQJ/bjyLXoauoxfJj0soP7eiHDn58cUpXNMX5p/TN4D1o98YySpHRcxTTsv3AtL8XKvVLEioi3ZXcM74CZxt+"
    b"hPJvKIbaHvkZHIpripZvMqABtTLxqnor8ctFpeDD7zaAV9W3K9PPbkHd/J+gb1P34fN1mit3kwei9JcmUG/BDhID"
    b"7qE/shIOmMtPa/ByYxfpzYnlUotJx5UlgWGgZYoV9b1+RtodPJBd9+vx2aFsET36ZRK4dnUHcmyYA1YML42cdwuC"
    b"Am0/RWfzLbN3n3AUH4ibiP/oUxC5Lylg6K2byqW2Z8Dl05sb9P8umPnPZBFdq1oPSe+1Q+Yy01HinRpAnJ0Prd8e"
    b"UVYe2wzKLKsPvHfyIGCuhn59dSMzvFfENZoOkBobyuD0qT2QYdlWvGlmP2XIxNVKs3LL0K8le6IhqevQ6c83KI26"
    b"mMDZRr+jluWeI9yuNHrUGOB91e9lrzMkgidyP4A3udCofQn4eY/n6JO5Ih40Jh7e6jNDsokblLzNmoMVLR4rRVdt"
    b"RT+mpGJU7GO0uLIBV6+0HXW/+zIzo+J0tC3ZjLxxVtTn2mz0xLwAuF+2Q6XyvotGdl6PCsQp6P7+Q6hEg9nS/JE3"
    b"lDELjHjVWoS+y3yG9hmKocPyczC06yY0okJjpad1qnK65kTQzVFOslZD2S9GbpImznUqVUsZlXC1DHBiZkE0fP5K"
    b"xRgQQ1bJKklWu8llcokBKiYqfpPfSiTJLwUkh8sVcoXkgOhLNgYtKrRCq2RxWZxGpzEYKxZNrC6rW3JLctDiTxYD"
    b"FlWCEnRZnWYn/dH4L7E4ibis9BqLKgaSLX45aJfsktPqtEbvGKNAn+qySBY6CotqDCaLPjlAx+dwBSS/REZMx23i"
    b"s3CIDtElukx2k2Sl8xRDxkCyYBEiQsQSiURUSeCiEglSYY/wc7FwEVIEo2ATvIJXJCphr6CLO1YMalQCUQVDRI6E"
    b"bX6b8P+RFCFZUI1ELKqsqmpQHxYVOSqWXEkR/MYAFTFgC0iBUMhPRLAToSpJmtB7i0zypBiDomoxx5uIiNo/mskl"
    b"9PKgMWDxWYmuSwgT8QaM5FZ1jaoYJmsmEjEKVKiKlU02ZCCuYCOaLrZwZIphIa6uGJRVt9VtdVGLGrWRWgVI1ibI"
    b"huo3MxUqZCEjdW1+OeRyk+FLAWI0cmkS+z1EJGDwG330cWR8ZATeiFd1CHWJawSGBAP2gN1v9yf66XSTBafgEByG"
    b"gNEv+kxsSklykixH5IAk1DWERNVmtVmtYhKfAVkRQ9igkttaBZNAHcTkIN5KnNVtCxn9qdS9iZtY7cS9yejNZPSQ"
    b"2oVcbuYz8nMHl1ySrFoCqWJAznVvMx8w8SCqwBeAubjLQhdGJu6daqPeSj4OO504W3QXWR2VPIkNiS4z2YlkS0qS"
    b"LUQUmHsTIf+j03YJAYEYiD2Bm5HMyy7arZB8bPQJzPlsxF+8wh3DT4afjJNEK3N+qyspnCSrhoghQn61a6Zw1eOj"
    b"JuIWVINiVKjJ6fPtdoc9RITYN0J+c+UqSJrXU29XjMxHTFISUXFJDiLUujEeLNUjRnIagga2u8QdpuR4JonJifZk"
    b"uxM6oZdsRUeioEtSPYOfCt2EoraVkxxJDruLClk7b69IL6KiRp29XpwgBsWI2Wa2xXPXD8ghO//RTCVgdpgdSU4i"
    b"dpctKPrTLGFLJN4Yb6S3sAveoFf1qi5uZebufmMw19JBSyCNuFSEX0xXbjRTcFudFl1Bs7TZDd2QWjrNq0aCLKYI"
    b"fiIvApFgJBiSglFPEixZlqA55gmCQwxF/HRHOZj0CpAnEM9yWR1RS7uoaYitibcG0sg2ZO4tmezkB4dwx3/HHwmE"
    b"XHxDseidFEgKSFr09tcnASZM14hEbyMxifA08DRAltEaMkcjLRmSFr2Je9fX9wPb02QmT4NPg0whJiiT6G2h19Do"
    b"XV/020J0NxFHoI4qHAwcDNwhhgpZQ9yONCCTYEy2jETnQBSi+4Gt08HQwdARVYVEQaTiMrropE3Eha2iShTcgtcv"
    b"RsQIcW8eggIsWmjxwqo5M3dVOoZ0vxBRvRG2J+hv1BUDPMCLPtFHvSPXrFTSmfvy4CUxBRZguDsafeQ5PhpqTNyx"
    b"iKQLBppMXDRmWLWYGo1LVFH3ZV3SBYshQnx+tmAWrFEVrqQLdwH+96x0EsjCok20WUWr0Wo0GUX6CZN4K7msAT3X"
    b"RaOGMWDPzdN2JvHWeCtNLi4pyGzt1wMZdEFqaXtuIHOZqTCLkpvQeJ6bfKOBLGi36Yaj8Ztsevp3OUCsT4bkoHFV"
    b"ZMmXJXYSl0J2PU/TQEaEJOyQwxuwqUlW6r0uamlqaxMdNg1kdiO5G/UT4n4Emmj3Y3e0hY0rjCsEDk9cNDrKflHI"
    b"ELVJu6h7x3qnzRIRD4oH2Y6zkkm7XW4KTjLopFnKMsdgDBqtbfJTpkDSGInr2hYVAxkUnNAv5C5mbQmZuGX5qeWg"
    b"5SALBBa7WdsPwQySJ4M0aDlp/IoPmAMsEjmtdii/sByxHCG7mrhSojmJfCwhokARmU21qXIYQg9026iEYIy4Q25V"
    b"jYS8RKKITA4TiXhkdvH/ClQ93jCNV1FERhW8YRKq/uty+kzopbcMRxEZ1faGVQ8ZwH9dbvPQlMsUNETmZSNUVTre"
    b"2PHzGXlIspLDdJ4ckSWShEQwmU2NEFFVPxGS46LCcSnBOn4uKSy/EQWRBGWKmEJEhH9LzA2ogpcmPqpAQRwdnT8X"
    b"yv2PpOjaYkgO0UHRJwTevn8sNpNTDNoYqT94aagnHyfxcYZnPDHCMV9iioEiMpKFLBGbzRyDlgheIhO2+GTyxRug"
    b"z/aGOCILWVQbMwu0SbZ8Zi3YUQBBfNPip1+8bLARsrBCHobIiOHD3ohbpobSYmAMIrP4yDMi+ochMmZplVkaskTP"
    b"EBkHWEQ/juZBORKDyMhkQ5HQy1CQ7kMaQJ006tG7iz6Lz2y1RbhKLiIjeNFGJq3BFJkiMkNIgDQWhaxu6CHeKpNY"
    b"xRCZqLk3nUM+qsARWZAhJvKdzkuV2SzDUUTGv9LcSS/XFMLkWbkKzFujiIz5A/UjBm+Z7TkmI5Joc8seOTokjsio"
    b"QoRYmE2ZKpDL9ScIxDpkPzBL2UjKStXQmFeIGMLGsBi2QRvxf7cUklQ3M1fESHxZ4K4SEMrVYxlBO1YQHK5aFItC"
    b"Yjs5Frk4IiMqBHN7tIzlrKfB5pBB81mby+aiUcvtYtHRxe0bC+EChpAhenmuAgnjbpfXxX0i7HDnQjia+PxcyBYM"
    b"yEykgJsEcvoJ8Eew/U4GLtXLI1gC1LmJe9NzBN0tfgKzWFigFwSkoBRyU9ehgcziTyOOEeEC4yDzfS9dZmLMRA+3"
    b"BAtkzD2JO/vT+F5g+4ENckxgTMCrcstzO4R4ICOGk8mWShPiqS5b8SBf7Nd0f4WphJjpkolr0G9USQymCeTEGuFC"
    b"jlcUypG/cYUICabsGW7iS0SYL3FEFmYDkz02t0hijD/CtiTfUFRUtzYHisgM5JRF14hEb5vb4hbeBN/wJ0RUmUdX"
    b"lT4hGozr06RIJ+QNk+wAXcLLwEsWIyJhFao0oNrcVg/M9VaGyJiC6nar9pCuQOZArqGX8+gdZruSRF2qoO8HN12j"
    b"l2Rv8yGF2cVu0WOTSbinCiI57TJExtaAojIPPx9ycEUjBuQxTdB2Fgn1DJFxd5EjPBpp8cJPIxKJGQKMHjGopEcj"
    b"VIRFPLd2nqAnYM0laajJFQ2R8Y/Tqt3OqasxxbckXbAaSIihhvdIHkmLey62rQL/EjoJXzqNS3QFrNYkc5IlyWK2"
    b"mknGJ0sdIuiASlKQ7CY3CbzEjiQ82/VABvki0ggASfinsTYmp6pQD2R2PZARK7PdyQ8WlqAcdssxyVf2at5qZ9Fb"
    b"T7pkb7npVg5R60uQKtPb0NSrRT6CyPw8kKmhkFvfyF7yVFsYym6bLjyUMUQmRp2P3o/8KGuhkSyE0WP0kJu4QwSc"
    b"RAIRHZHJOtaIjlllG0aOiFfFqwIDJxG+H4IyQ2Q61oC5ChGmYLlqIQouvkZMQUNkbFeHQ54Q2ZJMhSl4NYV8sRuI"
    b"IbIANYo35HIzQ8EgDHnYIoZtJ20naRq2Wm0MnDBERiYdZBtLhVCy0hXh9nBZyRnFSpRJmHWrDI8xSyeLQbpK9I4e"
    b"ugf/V2QNkZFZ2EIWohDQFVSPKv8XIiNrzoeo0ppAsoUoeDUFElL+R4WO1iNHFYL0CUHuHG7VRZyDTJqMnc6BO4Xb"
    b"xg6VLASwOdBwzaJ3mIqB5BqWpVWajzhM1uJihCUvWwr9SVa9msj/U+YTg0cCRwJ835Ndb0xhWCkQiYr4n5K781Po"
    b"mcVG46mfK7T598VB4wvjCw1thMoJKRYOMHyRqFj0aKFvfDJ2BiHDNn+SkGKgKStkIeAkQUvkDNtR0EYACjErQYwk"
    b"UfuJv5I8Lrjr0kWljpXsjYGC7HIju1z20YIaXyVbRDATgBUJ8nwQUH1uFizdFKmyzE3WnWAR8o+RtxAZW+fHoQAR"
    b"LSaRREQBHMV8Nh8tAHCAJAeThboi3Q8kqX4ZcqhU+N2pAot7fnG8RbbINMsS1yCQsS6ZNHVvWuOJ1iPJulArhwQp"
    b"y+qw0gqN20NiI/FNYzDVxvc0WbZkvkrQGNZwtkoGD7PkANlQLEkSBYLISDrRkmzQ46fpwCOSjUj+kNzHVozMOujl"
    b"CpGQjSnwjKMruFkpgCAnMaJDLIeG+YhPBwlI5JMOERAadPnJCpFoG2L3zwW9NO4R57YFTEKqkMAQGcVjV4xXLCts"
    b"Vis5Zzolt0SfK1OXpnjNxYvCQjKtYKm03EWwGBGOlVwu+jRizghDY1SCmiTUE2LglYWFiyR6DCQSdEWTmSsWkSXw"
    b"CpnIxMJ2Z5IrkSp5ORyjG8upF9XIkPhxg0rQFixLpFTQHkwm4vzHGX4RpmiMLAk5cmsQzirYAgx5R6zUaciiyMRZ"
    b"5FCqKjCc55eC7iCL3ySUEWdMS6QIimMy0SZSQ8g0dBLrEzsTw2XJDuiAId3S/jTNJDTcM89mZTX23eHlhiMP9ORa"
    b"miAyG3cNDY8RFR7YIk5vVtQdHV4W8MmgCCITKfImeIyvG30Cx4ASTI7amgEbZmlaVAtbGFYhWc1EfC/AQCit9pFz"
    b"aZAdOkiWZhCRRr76QkikmJVukMl0f74J5kJEPX6rXj22WgL1DRTRcyBqogo6WopEQlEIpwVjmkWD9YUEcpJjaYB3"
    b"EVRdhUZztr4sr3pkLXrXJ5YOUhvLczwcXzmiChqE89A07KH3J27vr0+xNrkNTbJ0w0AewHT/stBzNDteQg2TpTvp"
    b"QtKMGYmNeFRFPyfq4dBDvDzpLUTG7+/WFEIs2FMVquSjz6FK6YKoIzInx4QePfIJ2sCMPIozRQISBZuBndUjBBln"
    b"cRWoBcxoyKSKXNXoS6dJ0cYhliyRIxb5kPWQWWgIqizVSxx782W1W1ieZgqQJUCrjaZrstAMG7AUSbCGpmDTFfSj"
    b"pcvqkajPcI9weQgesNHja9Q1CCLjCgx7hygctHvJcFh6DkseBiOiAI4pCFlikGVqir2loD3kjJDB8ANzEpmVnR4t"
    b"bbLmenGC3cLACXVfMgerm8ETD8sHDJ6TtXLw/ULE6zdRRKbPIRwFJ+TgFdEgVg5d5GsUwlGlgE3I0DAfuaPHQ/yS"
    b"u5uNQzhbxLKSKiSrfAOR8ODLsHA0o3o85EQCuYeGNcxnW8nMSEKlttT+RCHDyMGJ6qHwh+MZWdUgnG2lycbs7slP"
    b"XNtCfNdCFEh4tFCsbJXMktlOwqvT6/QOi3j/9s72zlYtTist9Lu4dYhKMj000UF5IIdt5GRJEMSNSGQl3ehkJFbt"
    b"YBZicN3PEBlVcGuntoDnWuQaUbjDFMJWruB205RIjpb+ZIq96RzcrNgVgIEIU7iqKdhUVmmlAJ7emAAsXYHVx9wB"
    b"z78URGJIKz3JRRUEK616UzRmtmqVJFf0jMIPp0EvrTxFWHXckiLwgz2RxFA0MWli0CVAIxVdaMGQQnuJNrY0j4n0"
    b"CBj+LxJFZCLf4D6v77X/tb+X3+g3/FuownWt/qOm8Po8R2R3iFAsFi2Lk0DDLidJnqwAGUmikGJkWFYMm+SYdqlW"
    b"IzMG9OBCERmFE4LESl7UWyUYm/mZAquR8S80eNItIMTVtfBSDkEaDiJsfHxpWXChdTh6l1xMRhFZgB6bQqrD7XDH"
    b"HG0DGsDy0VaNXieTVV0h+DgYcGYReesUqh1czQR7y9qk69KyO5FoNYkgcYrCSeRmQyNT8BEhEEulu9riT7Vok2Y9"
    b"RCqQ3YDchk2eLwM5qUTYscnrJwCLbfBwQK9Jso1CJMxgj7bQPpqpaX0mkOpl3atILgTlCqGoAsfaXi+vrBKQ6Kfl"
    b"G4rI/FpZi3gXOzDnDojmabLbyKTzEERmj1bIrogrRILIIEFjtCKlSrxCxjCZfiAvV09vuRuZ6S3fW+1JROx2l91J"
    b"hKrQ9Sdz0zoq9fSCF20qiS66H1m5660K2Vs1Mr3DzoPBWwpkcrzcFVGzYmpkWayvQhAZnVRZIhnBjCAdD/t4aEmN"
    b"LqlLa9PXixdY94DsanLkZI2gJAaRCPoKCdH7utw8glt8aRx380akRg+gvsVtr1ufeDB3Da8/jSMXgl0EXdjhidg+"
    b"phZN/JtCMCK+NOYYIb1zqZW8gvQWsa4heGzc0gTCJVuiFTLdOziEs9u0RifxYGOYu2Q8RWTUlsTfsV4a0qtkLBKS"
    b"4BmS6Jmax1abvz45L9DIF5F9emGGxTmVITIKsSx6IYRuAw2REdQXln1urY4zOjg6yIpqNNhbXEzcLI/Sykl9I4d1"
    b"AT4cphAaHdKKarxuEhOMjaH6BFUy6oXs80Qj8GsNJnpYjYyIjfU4QqwKZ2eGInhM36SS4OL9cA1eEeGlLXqrBCHd"
    b"J/DKsDeiQR+3XrXnlTIaNfg/8+enx1TIYG7RjeEjftaN1snMjNeQLhho3Gcqtti4F3te1JoaPpEV1Syi9oywRVPh"
    b"av/KQ1pqEdLZlmedLIngFlZhYAaQA6pec5ICtAjMLR2ws4YIcXE3rYUSA0Erj3wkc5NPtPcEdUvbSbjn1SWbXiNj"
    b"P9A+oAd66L8S5yA30hQohOP1K9ppCDGeEvUlohCGXuiVbLpr8P6AqNr1YlGIRQlaI6OBjYxWtYatYTovViWjh0uK"
    b"BAJ2nrLIYcMGRShK5A/5m41iJRbCNDQzhhxn6E40aTUyNaZCZqF3ZGiM4nEthRnojiYKHoF1LeVohUwredlyC16a"
    b"B9BSOUUEFJExFKyS846VCEOlvEYmX5WvRsOxR2ZomVXhdPjD1ymkV7mJAmPRsOhtYMUokc6BsovM5iQxiVJRjHZG"
    b"0nKKVNhGMTlo0zM+Sr8giCzEy2mS1cUv+beYAtaAlZJJXO4oIqOtZZfVQTve/6niYBUtzptJ5uwiegd6p/9SceSy"
    b"KVRjiNXIaKOWSDwdLycr8FnQ+dB52UU6R7NZpG1OwSRYjLw6xndclFLD2S6a0IJV0MgQGW3VMZvphJjYy2I5AiRT"
    b"U0TGWWgRJsb/j2iIjO5UL5EI+RslK/z7srdQmY7IoBAR7hDhJBMjV/QZfLlATqAhm9fIaOkmSj6iYuG0K1otMTJi"
    b"mJtVS7x+I0Vk9HyRSEkv/GJOm9DjHwllOl+DJBoKJ0wEL9HjV5Y1yyrkihQFWX6jT4OANJlRREb7SkGX306ZQ5pQ"
    b"NgfvEPgpxYPnVjvlkYUcQl3RJ/tfBgIaFotKQKBTJdM26iOVCWChNbI4mqfVfOZcxhWlz9EaGXlOkk4E8ZkDSSEX"
    b"rZykapPOXSOyQrxGlnu5YKaOGaSnFF4jc8G3Ju02BpiCFF1sk8/qswYksk7+VDJpEkH9kl+KUkgYj8z4tm3Ibw5I"
    b"M2kqLQyGggF7ll3gkkwScVCjtuVahgyUDJ4cLVOZmehxP2z41TjDEp9E8JUz0UFEtcsh1uxMjqGrEEQWr/ctCSq7"
    b"JC63JklJrsQgkQARkns57Ux/enI9TrphqOy8uNicGJ+YlGhPdBIJJPoTWWZKjJV6jOuj8TpEJ4koyUnJ9mT6cSYH"
    b"IMVjDvvbCln0YMH3u9kR76A3tzs1BbtfPkLQWEh3mnghvp6JMvzCZjmeftNplD5jgLinKzp2u88ecL6kHQ6CyEgg"
    b"tZtyZ8USfZAFAe2e9P/9dr896CKHf4LIyOft0xgJ66oG33SCp5laOihFqIJgkskoHYIuDGARd2FAWoy1tZ1mP4LI"
    b"XGIo4nNF6UPJAgnqqkSsweyba+skXkRIExKMEfFvs8FsSCKrRudBO680ErIoSLlFZicTO4ut9YlvhsVJUfoBMcsd"
    b"MgcK3YhL8wI7Cccull85hCMQ3ZaH86w4LesGxXv0qBwbjk0uEyMLMeJZUNvGAmeS3SGIj+YixqFhlztNdrPdLCXx"
    b"GpmDom571B0pm+xI6G81ZA6yy7U4LtrNVkq0CbAamZHXn0Xm6knsYQF2jmNsMrOGyPk/064lsbW+q3LnziI3bXbG"
    b"kM9CZAScRxbdhlFaWoAz1gycSxbzc7pgpIWYADeQKbqv7VE1PRz7uCqrkXnvhPXIan2LTaYz2hxa35KoEURmCVmT"
    b"Es2JZuKzJJNZzRarLURPKU5nwB5I4sKqJ4wmaRdDFjXJbBd1STLZZllUEAIhp+S0Osx8ZzHXYN7EupZu6KBZWnMC"
    b"WWJwI+TyEANx12DCaZIUYAWdLvpYTlcMJrqTeR8v2e3QbB0w0Se4kmRaI9PyNDlWBVhgCdo9RIEeL5JgosUuJhMh"
    b"QzXrlqY1shAJXWyUDsZBpPejF9jIMUHPF2ODYynA8uXjAMvNsEaud7poRYbAOPGOttDMmD0CXj8kChRrcJxh9ev+"
    b"L1JISnDfEc2Y3C60RiawGpld0nYYnyLxTa5guZO7QenQLIyp5rcFXQSccAaZn4GTgMVp876w3YnZ0fGCRNIzQ5UB"
    b"i8YjI0DY5ubAO9p+ZOJRaTWAYNuYrqXMFNz/7lvKXMnt0Q5luV1LxkTwuOF/EMNgLJVH61pqVTJeVpPf7lxSpgPr"
    b"TqsxXcsoM0fnT8i5LU5aiGTUBd6qjXYt/6dnyeoEuV3LyH92Lf+3Z0mL5c0DMVwFvWtp+X/2LP+za8n7lm3+42Lj"
    b"P1GGVGzXUu9bWqK0m2jfMizyy/Wupci6lpZwPjmfrBWNtJI/CaPkjMoKK7RrSdEB7VrqFd1kjyBHT4uqpuC3kUMt"
    b"P/IzZr+5ro3zcIilnZ4sKOjiZtUU3lDwvdW1pIiMFxIeh/yqTv0waF1Ldt61MA4ZlWAuj4w2OoOOYFZslZIdXC3j"
    b"LFDrRKl00nV5q5a3dbRmrWwMG1Wtb+n2u4OUJknJc7RrGUiVtSlHu5ZkpcRwbBOS7DCZT9qr2oKpFr13FXHKWRrx"
    b"jFxMu4pap5QpRKIK9KTIyXe0NMgXVAyxRqf2BEFmXUuV97IoUy0U0ciFAbefZA1+cUybU2OR0co67VqWo3iMODVj"
    b"kVEqLuV4hInQgo43YqS/RU8UgoPSwtTcKhnj7lJuttvl0p2aHDDD0dJQqJ7AG/zRyymV204Ugu6Yhk/MWy/1DNGN"
    b"YgnqbciMoCvo1OpOFJMF9Pszppo/t6xGO5dlNRX7K2d4WGQYqy5EVHfuE8zRrqUtwqtkdOFpDCgZIkvszpKc7hDz"
    b"NdpbEQNpCQLFZFxoxy/atSTm5OVTPwyGuaW8lEeW27WM9hQ122d5eE/fBwOeCFcJUYAVL3MWWZRHptPCoo1O2a+1"
    b"OWk1lCMyKn7ej3fRNifzLUnmXctycjmZRb6Q3rXk1LmIfEWO8wge2iBgBaloHKTthGhspV1LFvVsYXkWbZKNCY4J"
    b"enUFmcdvN4nfXIHWyCgiU1nrKE9UQesp0ssZK0SGMPcJ+XjXksVwZpsxZA46F06jCjFWky1sIXGEdi0DrD0VlHew"
    b"vl2W3rWMhMOsleQmR2+Z9ZQsBGvUp5blW9T4dhuSdxQDrKOoMSnDZB3THaxrqYUpdrGgNSCj5Aifdhci9re6lqyX"
    b"yPYGPZaxIGahKrQz6tNbjemCaNMUKLiN1uH0NmdQ1P2YKSZQRGbUimp0dXNDJXtWtD8aVeaIjIUx2Rb9EDMypo7O"
    b"nVZJHtX4fEE7ZwETO8usrmSjZFICfohVPCSvEiGXu3UFrUam9SxV9pNX8lJQTss74dwUHEM8swQ5C5hTFlUp4oq4"
    b"SMCiPcsI7Uy7YlvaqobIvKE3RPgnTGvPnOYblrhraAOiBPQ4Icoj80DesXRrPUXatRQ9IrFYFttrvK4c7VoyBajS"
    b"tqzeU6SsLmzBdIl7sL1GhHUtg7wV7I7l1tl4k9N21UaLXrCcR+a+TktenFJFF1BHMqpmelb0Yq1vHZrYAgm0a2kJ"
    b"8bqkm/KWo8Q29oSTJpYx8vOqN43rXIGzyNgrB1b2FGuQCyTC6Bcv2RwoIZbVyNh+gB6ZAzj1P3hkbrdOiKVtTtaI"
    b"pUNy/wf1jG73qGtQvKRzQ7Vpy//mkHFqgQw1JnMoWdQI4m6KxzyxEE7NRWQ2rkDf1kkWEgy5m07LRYz9o2UMC993"
    b"Gp1Y9qXwtj+XSMTARX1bRF3ITVJI3tcuZidrSqT+fwpj9vPIRyO4/W1OP79IfovZb/RbWHeMA5SnoRtE+F42hKOs"
    b"fhqUuII9Rcv5vFPCGyAknrCRE9+RWWh5i9nPHCOcABNiemPkjM3gFW0y0GgbiWX26+DEJWdF0Qz1UJK32YLSvoT7"
    b"X4gsxF9iyNJHrDE2aA3ORiNenFdHZDqzn072aeiHkI/lxSgbhEVWcgCyym8x+wVG0YrkUrRMXvI9JNIpunkcDHjU"
    b"sMqSolHrWlIQGkOc07qWnO/NEu9jnnbJFuVdSxLsA/qqUxoB7R+GhNzmFFlX3mTzEswX4GzvITSRa+QR5nJhzVhs"
    b"mMlaIKOIzEd7lq+J8K4lbX/ILDwnhXP5fRyRcR6ZTUtTHorJSNxWbArtW9IOFm+xivQYohFVaMkrSWeyMBCniorI"
    b"uf2SiyupjCnoyaWFublnRludbtFNqcD0Q/PDvzFZDCIjQjI2fZsrySWxFyedHtaEpHUyvX9op4gs98zKOpcUydLR"
    b"uEIu1aWGYpn9ZOj1TOxdS87tN1sYIiM2YKVHzc5ZksP9Wn1NmWRB0ZfG33KhJHfIqNjRnqUnt8Xt1yzNamT/RmS8"
    b"+RwJC5GY7rQ3ENYtneYNcdeIhKJ4jPX7HJHY16wZjyzMEZlD5D1wv97x48QzdxSqcyvxcM8QmYERKwgiM7AODkFk"
    b"FC+FPSrUj8f8gExJvSIteRm5wiSZAwCyfkxBo8T8KxjzVwFYYo+DGrwawxVkPbZqiEx7raS+UYdwWjl8jDqGzIC4"
    b"v6zmkrdtssyJ+qxryUA6wSq8EuUUnuo8Mui2uWjLzSJpLxJbaNfSRVuzYY0Yxkj0nKbKaVo0COhEfVeU2R+KnpY1"
    b"hpcht/1I25zREyfdNm8jMp2ORiMrU+EvAPM3CTjZRKuR8bzsgNHnh3IVddGZ/Tb2riX547F6rLGILJZLJoS0BOBL"
    b"N/L3ssK2lVYLFctKIpRJFqIkLvoGL/sPHOjIOGg3RmlntNAicQysUgjncUeLFjBK4GY0ep1QxYj5tFdJ78Uyt8z7"
    b"gGousz9g19/LclNng3z3s6vC0Ptvoj5j9jNWPBnAS0aIDbpCzpCT7CzedLNpbU76KoB2HLAbA1GsYXvrjrRvScnO"
    b"ZMV86mvWs2SILIo1oDsKTtyyx8uY/VjEfJE5k8xLS14UOnBwouq1H/KVK9hWasQwgvs4rUD2ZdhisQbUaWGql9PC"
    b"iIJG7dGoZ6xrGaRGIodiifUtObtOQ2SsTUVUCqoFGZPsrRoZZVtygKox2SDDNx76zoxW8vpXjczDoCgnuMkq1MRD"
    b"p6crxNbIqGU90ctiVNzkTl41t0bmZ5xyyoZT6d3+rUIiBvR6/lUj4woq5Qx6OC7LnQmdl+yJrZElC14j627zo9hr"
    b"7cDPayeizj/mxOKAUC6Fnrj4q5M8JL8h8phVIaISews1hdF4mALfqiwuE7f5vyKy3JqDrOpU8ZdvPSMKsbSXM8vF"
    b"MnNY8A+9VK8R+YGkSbKLw1FhNO4Uo/a2DomuNgtnK8lCmD+TrB85JXr9HF7JKutaUqpnLpk0j1ZQYwoEkdFjJYHp"
    b"2goSRBZPFbT3FD0s/LI0Qs6pFPMxRpCffI3EvmvJ3+EgEma8Rw2P8RoZPemK2nuWVEJOgsj0aqhGcw8ylgan25Kj"
    b"8TgbZ/WzwiBDZNFJR0SW0RiUDpNnqJy+rUZZxjIN9wT+hPQ5QDkPfzGTF1B18BOlPnsp05hWsHLfLZN0BnCQKWgQ"
    b"ToXhmBJwam4JmL6zy0uCdEAGHZGR58bUjNkTtEnTw+VLvj7kcoMO0sm8rLKc+wQhgdH1aNeSV8kUm0QRmVvySPw9"
    b"IZmGs7BW9rLTJqQnF16RFZM4GqOiV8m08gLNmfnqCbklZVYlo8IRWSimSpaLyaLMfqN26rEFrZSdyjCZ06NVyRiX"
    b"LGjnzH6nMeZyfviwBmlTxu6xe+1e7ke8kuiWBGs9M+1PR/TXJym3nzYhWRRiYDr0Nsk9mJYQZfYzFzexty21Gm88"
    b"PX7T7gCvVLL8kCaH5Zi3LfX6EkNMWo3sbUvH1si0KtnrKJFeZbbOR3IBL57SQeXWyKi1fXp9iVfJ6PmXWTqXXB1I"
    b"M+ZGb5I+PbawP6y9XaPqUdDjjomt9aOVk4iXZmpBDarau5a5EMujvRlM3bs+P+Jr4V7iL2e+YYiJoD72Q+4GYk+I"
    b"Cfequ5wq0JLIG+1dSyrs/tGGhTFYPzd6e4I0bjEF7hCMwc1O09rLmaxrGaKFfO4v9KRF3TykV8dyy106rCGILBBF"
    b"ZNrBQs09x0VJ+tpeojs2BpERvO3Wtmjsu5Y+TjLRW9Xpgin6riUxjpNjwSi/WEd/sf/1Cytn9mvWJWcFnTtm+C8R"
    b"0sWgVmAI0xdXGK+fmpHWyBgiC0kuzsXWEZkeyOh/E8FjgywwEgXirQx9y+xnb0R7adxGFGKiN32lkbuATeWv8HHh"
    b"9Sat5GWJWpqm3ejrf6rGkudvcHj1/RCtkbGyGiO/sZds+FspXjpI6hj8LcUYZn8UOkD9jjS4W9i7lsTB1TccLYVo"
    b"XzVDe53hrTEzd47QBCCygK9Gt6gtQGlh2pZXtcFT4SwvCnoFWYoJxpZARjRlaS+qMETm5RUyhshseWSYG4yDGbnu"
    b"zV471NqOdEdzBZJXrRaojZXEpYz/A3QWXZg="
)


def main():
    global Image
    if sys.version_info < (3, 11):  # noqa: UP036
        raise RuntimeError("Python 3.11 or newer is required.")
    path = ROOT / "captcha.png"
    if not path.is_file():
        raise FileNotFoundError("Place captcha.png beside solve.py.")
    Image = dependencies()
    answer = solve(path)
    with TemporaryDirectory(dir=ROOT) as work:
        pending = Path(work) / "temp.txt"
        pending.write_text(f"{answer}\n", encoding="ascii")
        pending.replace(ROOT / "temp.txt")
    print(answer)


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.CalledProcessError,
        zlib.error,
    ) as exc:
        sys.exit(f"OCR failed: {exc}")
