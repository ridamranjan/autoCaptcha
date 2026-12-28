"""Train a shared 4x4 convolution and dense classifier on generated digit images."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

from arithmetic_qa import patches

SEED = 1729
rng = np.random.default_rng(SEED)
FONTS = (
    "arial",
    "arialbd",
    "verdanab",
    "consolab",
    "verdana",
    "tahomabd",
    "segoeuib",
    "ariblk",
    "tahoma",
    "calibrib",
    "consola",
    "segoeui",
)


def generate():
    images = []
    labels = []
    for name in FONTS:
        for size in range(23, 33):
            font = ImageFont.truetype(name + ".ttf", size)
            for digit in range(10):
                raw = font.getmask(str(digit), mode="L")
                base = Image.frombytes("L", raw.size, bytes(raw))
                for _ in range(48 if digit in (1, 7) else 20):
                    angle = rng.uniform(-13, 13)
                    cutoff = int(rng.integers(80, 180))
                    glyph = base.rotate(
                        angle, Image.Resampling.BILINEAR, expand=True
                    ).point([0] * cutoff + [255] * (256 - cutoff))
                    images.append(
                        glyph.crop(glyph.getbbox())
                        .resize((16, 24), Image.Resampling.BOX)
                        .tobytes()
                    )
                    labels.append(digit)
    return patches(
        np.frombuffer(b"".join(images), np.uint8).astype(np.float32) / 255
    ), np.array(labels)


def train():
    x, y = generate()
    print("synthetic", len(y), flush=True)
    kernel = rng.normal(0, 0.35, (16, 24)).astype("f")
    bias = np.zeros(24, "f")
    head = rng.normal(0, 0.05, (576, 10)).astype("f")
    offset = np.zeros(10, "f")
    params = [kernel, bias, head, offset]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(20):
        order = rng.permutation(len(y))
        errors = 0
        for start in range(0, len(y), 128):
            idx = order[start : start + 128]
            batch = x[idx].reshape(-1, 16)
            h = np.maximum(batch @ kernel + bias, 0)
            flat = h.reshape(len(idx), -1)
            z = flat @ head + offset
            errors += (z.argmax(1) != y[idx]).sum()
            dz = np.exp(z - z.max(1, keepdims=True))
            dz /= dz.sum(1, keepdims=True)
            dz[np.arange(len(idx)), y[idx]] -= 1
            dz /= len(idx)
            dh = (dz @ head.T).reshape(h.shape) * (h > 0)
            grads = [batch.T @ dh, dh.sum(0), flat.T @ dz, dz.sum(0)]
            step += 1
            for p, a, b, g in zip(params, m, v, grads, strict=True):
                a *= 0.9
                a += 0.1 * g
                b *= 0.999
                b += 0.001 * g * g
                p -= (
                    0.003
                    * np.sqrt(1 - 0.999**step)
                    / (1 - 0.9**step)
                    * a
                    / (np.sqrt(b) + 1e-8)
                )
        print(epoch + 1, errors, flush=True)
    np.savez(
        Path(__file__).resolve().parents[1] / "src/arithmetic_qa/tiny.npz",
        kernel=kernel,
        bias=bias,
        head=head,
        offset=offset,
    )


if __name__ == "__main__":
    train()
