"""Solve one authorized local fixture using the packaged example settings."""

import json
import sys
from pathlib import Path

from arithmetic_qa import LIMIT, configure_worker, solve

configure_worker()
config = Path(__file__).resolve().parents[1] / "configs" / "templates.json"
with Path(sys.argv[1]).open("rb") as image:
    print(solve(image.read(LIMIT + 1), **json.loads(config.read_text())))
