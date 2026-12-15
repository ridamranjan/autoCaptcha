import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import LIMIT, configure_worker, solve
from .browser import download

parser = argparse.ArgumentParser()
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument("--file", type=Path)
source.add_argument("--url")
source.add_argument("--base64", action="store_true", help="Read Base64 from stdin")
parser.add_argument("--origin", action="append", default=[])
parser.add_argument("--engine", choices=["templates", "tesseract"])
args = parser.parse_args()
configure_worker()
try:
    if args.file:
        with args.file.open("rb") as stream:
            data = stream.read(LIMIT + 1)
    elif args.url:
        data = download(args.url, args.origin)
    else:
        data = sys.stdin.read(2 * LIMIT + 1).strip()
    options = {"engines": (args.engine,)} if args.engine else {}
    print(json.dumps(asdict(solve(data, **options))))
except (ValueError, OSError) as exc:
    print(
        json.dumps(
            {
                "event": "failure",
                "type": type(exc).__name__,
                "action": "Check source, engine availability and image manually",
            }
        ),
        file=sys.stderr,
    )
    sys.exit(1)
