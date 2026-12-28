"""Measure a local numbered PNG set serially, then check its CSV answer key."""

import argparse
import csv
import runpy
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def peak_memory():
    if sys.platform == "linux":
        import resource

        return "peak_rss_bytes", resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss * 1024

    import ctypes as c

    class MemoryInfo(c.Structure):
        _fields_ = [
            ("size", c.c_uint),
            ("faults", c.c_uint),
            ("values", c.c_size_t * 8),
        ]

    info = MemoryInfo()
    if not c.windll.psapi.GetProcessMemoryInfo(
        c.c_void_p(-1), c.byref(info), c.sizeof(info)
    ):
        raise c.WinError()
    return "peak_working_set_bytes", info.values[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--count", type=int, default=10000)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Positive count required")
    if sys.platform not in ("linux", "win32"):
        parser.error("Peak memory measurement supports Linux and Windows")

    with TemporaryDirectory() as directory:
        output = Path(directory) / "answers.txt"
        script = ROOT / "examples" / "export_answers.py"
        sys.argv = [
            str(script),
            str(args.folder),
            "--count",
            str(args.count),
            "--output",
            str(output),
        ]
        start = time.perf_counter()
        runpy.run_path(str(script), run_name="__main__")
        elapsed = time.perf_counter() - start
        metric, peak = peak_memory()
        print(f"seconds={elapsed} {metric}={peak}", flush=True)

        errors = total = 0
        width = len(str(args.count))
        with (
            output.open(encoding="ascii") as predictions,
            (args.key or args.folder / "answers.csv").open(
                encoding="utf-8-sig", newline=""
            ) as key,
        ):
            for total, (line, row) in enumerate(
                zip(predictions, csv.DictReader(key), strict=True), 1
            ):
                if row["filename"] != f"captcha-{total:0{width}}.png":
                    raise ValueError("Key out of order")
                errors += line.strip() != row["answer"]
        print(f"total={total} errors={errors}")
        return int(total != args.count or errors != 0)


if __name__ == "__main__":
    sys.exit(main())
