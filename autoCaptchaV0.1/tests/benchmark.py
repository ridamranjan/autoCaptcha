import argparse
import base64
import json
import time
from contextlib import contextmanager

from playwright.sync_api import TimeoutError, sync_playwright

from arithmetic_qa import configure_worker
from arithmetic_qa.browser import validate
from fixtures import FILES, LABELS
from synthetic import generate

ORIGIN = "http://127.0.0.1:19874"


@contextmanager
def form():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        page = browser.new_page(service_workers="block")
        page.route(
            "**/*",
            lambda route: route.fulfill(
                content_type="text/html",
                body="""
        <img><input><button onclick="document.querySelector('output').hidden =
        document.querySelector('input').value !== window.expected">Check</button>
        <output hidden>Accepted</output>""",
            ),
        )
        page.goto(ORIGIN)
        yield page
        browser.close()


def run(page, data, expected, *, inline=True):
    page.evaluate(
        """async ([src, answer]) => {
        window.expected = answer
        document.querySelector('output').hidden = true
        document.querySelector('input').value = ''
        const img = document.querySelector('img')
        img.src = 'data:image/png;base64,' + src
        await img.decode()
    }""",
        [base64.b64encode(data).decode(), str(expected)],
    )
    return validate(
        page, {ORIGIN}, "img", "input", "button", "output", attempts=1, inline=inline
    )


def measure(page, cases, *, inline=True):
    failures = []
    exact = solved = accepted = 0
    start, cpu = time.perf_counter(), time.process_time()
    for n, (data, label, answer) in enumerate(cases, 1):
        try:
            result = run(page, data, answer, inline=inline)
            accepted += 1
            exact += result.equation == label
            solved += result.answer == answer
            if result.equation != label:
                failures.append([n, label, result.equation])
        except (ValueError, TimeoutError) as exc:
            failures.append([n, label, type(exc).__name__])
    elapsed = time.perf_counter() - start
    return {
        "count": n,
        "exact": exact,
        "solved": solved,
        "accepted": accepted,
        "failure_rate": 1 - accepted / n,
        "mean_ms": 1000 * elapsed / n,
        "python_cpu_seconds": time.process_time() - cpu,
        "failures": failures,
    }


if __name__ == "__main__":
    configure_worker()
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshots", action="store_true")
    args = parser.parse_args()
    answers = [32, 115, 84, 159, 115, 76, 57, 89, 65, 73, 10, 54, 8, 98]
    held = (
        [
            (path.read_bytes(), label, answer)
            for path, label, answer in zip(FILES[6:], LABELS[6:], answers, strict=True)
        ]
        if FILES
        else []
    )
    groups = {
        "held": held,
        "regression_2026": list(generate(500, 2026)),
        "fresh_73129": list(generate(500, 73129)),
    }
    if not held:
        del groups["held"]
    with form() as page:
        results = {
            key: measure(page, cases, inline=not args.screenshots)
            for key, cases in groups.items()
        }
    print(json.dumps(results, indent=2))
