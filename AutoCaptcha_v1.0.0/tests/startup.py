"""Measure seven serial launches of each standalone script on Linux or Windows."""

import argparse
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryFile


def wait_for_windows(proc):
    import ctypes as c

    memory = (c.c_size_t * 10)()
    peak = 0
    while proc.poll() is None:
        if c.windll.psapi.GetProcessMemoryInfo(
            c.c_void_p(int(proc._handle)), c.byref(memory), c.sizeof(memory)
        ):
            peak = max(peak, memory[1])
        time.sleep(0.002)
    return peak


def measure(script):
    with TemporaryFile() as stdout:
        start = time.perf_counter()
        with subprocess.Popen([sys.executable, str(script)], stdout=stdout) as proc:
            if sys.platform == "linux":
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
                peak = usage.ru_maxrss * 1024
            else:
                peak = wait_for_windows(proc)
            elapsed = time.perf_counter() - start
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, proc.args)
        stdout.seek(0)
        if stdout.read().strip() != script.with_name("temp.txt").read_bytes().strip():
            raise ValueError(f"{script.name} output differs from temp.txt")
    return round(elapsed * 1000, 2), peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scripts", nargs="+", type=Path)
    args = parser.parse_args()
    if sys.platform not in ("linux", "win32"):
        parser.error("Peak memory measurement supports Linux and Windows")
    metric = (
        "peak_rss_bytes" if sys.platform == "linux" else "sampled_working_set_bytes"
    )
    print(f"columns=milliseconds,{metric}", flush=True)
    for script in args.scripts:
        series = [measure(script.resolve()) for _ in range(7)]
        print(script.name, series, "median", *map(statistics.median, zip(*series)))


if __name__ == "__main__":
    main()
