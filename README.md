# autoCaptcha

A local Python QA toolkit for reading addition and subtraction images in applications you are authorized to test. The [0.1.0 source release](autoCaptchaV0.1/README.md) contains a Python library, JSON CLI, Playwright adapter, synthetic generator and benchmark tools.

## Start on Windows

From the repository root with Python 3.11 or newer, run

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install "./autoCaptchaV0.1[browser]"
python autoCaptchaV0.1/tests/synthetic.py
$fixture = (Get-ChildItem synthetic -Filter '*.png' | Sort-Object Name | Select-Object -First 1).FullName
python -m arithmetic_qa --file $fixture
python -m unittest discover -s autoCaptchaV0.1/tests -v
```

Install without the browser extra for offline OCR alone. Synthetic tests use Windows fonts and browser tests use installed Edge. Original private images are excluded from Git. See [standalone instructions](autoCaptchaV0.1/README.md) for configuration, exact origin allowlists, integration and profiling.

## Architecture

- [OCR library](autoCaptchaV0.1/src/arithmetic_qa/__init__.py) decodes PNG, JPEG, WebP or GIF via Pillow. OpenCV prepares grayscale masks and segments glyphs. Local templates and a strict parser produce an equation, integer answer and heuristic confidence.
- [Browser integration](autoCaptchaV0.1/src/arithmetic_qa/browser.py) uses a caller-owned Playwright page. It checks the origin, captures the challenge, fills the answer, submits once and waits for a visible success indicator. Inline PNG capture is opt-in.
- [Tests](autoCaptchaV0.1/tests) exercise synthetic inputs and an isolated form. [Example settings](autoCaptchaV0.1/configs/templates.json) restrict the [local example](autoCaptchaV0.1/examples/local.py) to templates.

## Measured results and boundaries

Both modes passed 1,014 of 1,014 local form checks (14 held-out PNGs and 1,000 synthetic cases). Mean latency was 55.76 ms for inline PNGs and 125.65 ms for screenshots. Python CPU totaled 7.03 and 5.83 seconds respectively.

The [benchmark report](autoCaptchaV0.1/docs/BENCHMARK.md) describes the sequential measurements. Synthetic samples use known fonts. The small private set covers one style. No live application acceptance rate has been established. Overlapping glyphs, heavy distortion, different fonts and CSS changes can produce errors. Confidence is uncalibrated. The optional external OCR engine remains unverified.

## Windows folder tool

The [standalone workflow](https://github.com/ridamranjan/autoCaptcha/actions/workflows/windows-exe.yml) builds an **unsigned** Windows x64 test artifact from [solve_folder.py](solve_folder.py). It is separate from the v0.1.0 wheel. Extract the ZIP and, where Windows policy permits, run `.\solve_folder.exe "C:\QA\images"` from PowerShell. Keep Windows protections enabled if execution is blocked.

The tool scans nested folders for images and JSON containing imagePng, groups matching basenames and prints space-separated answers. Folders sort by path, then files by natural filename order. A question mark indicates a failed challenge and the program exits with status 1. Use only authorized local fixtures.

[Code signing policy](SIGNING.md) · [Approval and setup instructions](SIGNING.md#before-applying)

## Maintenance

See the [changelog](CHANGELOG.md), [development guide](CONTRIBUTING.md), [agent instructions](AGENTS.md), [security policy](SECURITY.md) and [MIT license](LICENSE). Keep Git at this root. The version directory can be copied independently.
