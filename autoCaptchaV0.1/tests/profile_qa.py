"""Sequential OCR and browser profiling on the same pre-generated cases."""

import cProfile
import json
import pstats
import time
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

from playwright.sync_api import Locator, Page

from arithmetic_qa import browser, configure_worker, solve
from benchmark import form, measure
from synthetic import generate


def profile():
    cases = list(generate(500, 73129))
    start = time.perf_counter()
    solve(cases[0][0])
    cold_ms = 1000 * (time.perf_counter() - start)
    start = time.perf_counter()
    correct = 0
    for data, label, answer in cases:
        result = solve(data)
        correct += (result.equation, result.answer) == (label, answer)
    direct_ms = 1000 * (time.perf_counter() - start) / len(cases)
    profiler = cProfile.Profile()
    with profiler:
        for data, _, _ in cases:
            solve(data)
    stats = pstats.Stats(profiler)
    functions = {
        name: round(1000 * value[3] / len(cases), 4)
        for (path, _, name), value in stats.stats.items()
        if "arithmetic_qa" in path and not name.startswith("<")
    }

    timings = Counter()
    calls = Counter()

    def wrap(owner, name):
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                timings[owner.__name__ + "." + name] += time.perf_counter() - start
                calls[owner.__name__ + "." + name] += 1

        return patch.object(owner, name, timed)

    sample = cases[:60]
    with form() as page, ExitStack() as stack:
        for owner, methods in [
            (Page, ["evaluate"]),
            (browser, ["solve"]),
            (
                Locator,
                [
                    "screenshot",
                    "evaluate_all",
                    "fill",
                    "click",
                    "is_visible",
                    "wait_for",
                ],
            ),
        ]:
            for method in methods:
                stack.enter_context(wrap(owner, method))
        summary = measure(page, sample)
    return {
        "direct_correct": correct,
        "direct_count": len(cases),
        "cold_ms": cold_ms,
        "direct_ms": direct_ms,
        "cumulative_ms": functions,
        "browser": summary,
        "stages_ms": {k: 1000 * v / len(sample) for k, v in timings.items()},
        "calls": calls,
    }


if __name__ == "__main__":
    configure_worker()
    print(json.dumps(profile(), indent=2))
