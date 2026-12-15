"""Measure Python process CPU by stage, excluding fixture generation."""

import json
import time
from collections import Counter
from unittest.mock import patch

from arithmetic_qa import browser, configure_worker
from benchmark import form, measure
from synthetic import generate


def profile(cases, inline):
    cpu = Counter()

    def instrument(function):
        def timed(*args, **kwargs):
            start = time.process_time()
            try:
                return function(*args, **kwargs)
            finally:
                cpu[function.__name__] += time.process_time() - start

        return timed

    with (
        form() as page,
        patch.object(browser, "capture", instrument(browser.capture)),
        patch.object(browser, "solve", instrument(browser.solve)),
    ):
        summary = measure(page, cases, inline=inline)
    cpu["other"] = summary["python_cpu_seconds"] - sum(cpu.values())
    return {
        "summary": summary,
        "cpu_ms": {k: 1000 * v / len(cases) for k, v in cpu.items()},
    }


if __name__ == "__main__":
    configure_worker()
    sample = list(generate(120, 73129))
    print(
        json.dumps(
            {"inline": profile(sample, True), "screenshots": profile(sample, False)},
            indent=2,
        )
    )
