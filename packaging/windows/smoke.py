"""Exercise the standalone CLI against generated PNG and JSON fixtures."""

import base64
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "autoCaptchaV0.1/src"))
sys.path.insert(0, str(root / "autoCaptchaV0.1/tests"))
from synthetic import generate


def check(command, folder, expected, isolated):
    env = os.environ.copy()
    if isolated:
        env["PATH"] = str(Path(os.environ["SYSTEMROOT"]) / "System32")
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            env.pop(key, None)
    result = subprocess.run(
        [*command, str(folder)],
        cwd=folder.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Exit {result.returncode}: {result.stderr}")
    if result.stdout.splitlines() != [" ".join(expected)]:
        raise RuntimeError(f"Unexpected answers: {result.stdout!r}")


with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp) / "QA sample"
    directory.mkdir()
    answers = []
    for i, (data, _, answer) in enumerate(generate(12, 73129), 1):
        answers.append(str(answer))
        if i != 2:
            (directory / f"{i}.png").write_bytes(data)
        if i in (2, 10):
            payload = {"imagePng": base64.b64encode(data).decode("ascii")}
            (directory / f"{i}.json").write_text(json.dumps(payload))
    if len(sys.argv) == 2:
        check([str(Path(sys.argv[1]).resolve())], directory, answers, True)
    else:
        check(
            [sys.executable, str(root / "solve_folder.py")], directory, answers, False
        )
    print("12 answers verified, including JSON fallback and duplicate pairing.")
