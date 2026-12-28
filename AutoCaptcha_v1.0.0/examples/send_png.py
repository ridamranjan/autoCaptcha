"""Send a local PNG to the worker handler, including on Windows PowerShell."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("png", type=Path)
    args = parser.parse_args()
    handler = Path(__file__).resolve().parents[1] / "handler.py"
    with args.png.open("rb") as image:
        result = subprocess.run(
            [sys.executable, str(handler)], stdin=image, check=False
        )
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
