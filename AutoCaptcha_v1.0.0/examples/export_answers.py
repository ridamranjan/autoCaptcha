"""Stream local numbered PNGs in order to temp.txt."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from arithmetic_qa import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=Path("temp.txt"))
    args = parser.parse_args()
    if args.start < 1 or args.count < 1:
        parser.error("Positive start and count required")
    width = len(str(args.start + args.count - 1))
    with TemporaryDirectory(dir=args.output.parent) as folder:
        pending = Path(folder) / "answers.txt"
        with pending.open("w", encoding="ascii") as stream:
            for n in range(args.start, args.start + args.count):
                path = args.folder / f"captcha-{n:0{width}}.png"
                try:
                    print(solve(path), file=stream)
                except ValueError as exc:
                    raise ValueError(f"{path.name}: {exc}") from exc
        pending.replace(args.output)


if __name__ == "__main__":
    main()
