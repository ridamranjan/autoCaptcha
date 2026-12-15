# Arithmetic QA 0.1.0

Offline OCR for small addition and subtraction images in authorized QA environments. The source release includes the matcher, glyph templates, browser adapter, test generator and benchmark harness. Installation requires Python 3.11 or newer. The tested platform is Windows with Python 3.12.

## Installation and quick start

From this directory in PowerShell, create a virtual environment and generate local test inputs.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install ".[browser]"
python tests/synthetic.py
$fixture = (Get-ChildItem synthetic -Filter '*.png' | Sort-Object Name | Select-Object -First 1).FullName
python -m arithmetic_qa --file $fixture
python examples/local.py $fixture
```

For OCR alone use `python -m pip install .`. Dependency installation may require internet. Recognition runs locally. Browser tests require installed Edge. Synthetic generation requires Arial, Times New Roman and Consolas. Private application samples are optional. A wheel installs the package and glyph data. Keep this directory for tests, examples and documentation.

## Configuration and integration

The [local example](examples/local.py) reads [template settings](configs/templates.json) and passes them to solve. The CLI uses its own defaults. Pass --engine templates to restrict it to the local matcher. The CLI and benchmark scripts call configure_worker() at startup to use one OpenCV thread. For an embedded library, call it only in a dedicated process before starting any workers. It changes the process-wide OpenCV thread count. Importing the library leaves that setting alone.

Use --base64 with stdin for Base64 or a data URI. Use --url with an exact --origin such as http://127.0.0.1:8000 for a public fixture on your own test server. Redirects and proxies are disabled. No cookies are sent. Use trusted URLs only. Keep credentials out of command arguments. CLI output is JSON and failures exit nonzero.

```python
from arithmetic_qa import solve
from arithmetic_qa.browser import validate

result = solve(image_bytes, engines=("templates",))
print(result.answer, result.confidence)

# Caller supplies an authenticated Playwright sync page in an isolated QA context.
result = validate(
    page,
    {"https://qa.example.test"},
    "#challenge",
    "#answer",
    "#check",
    "#accepted",
    attempts=2,
)
```

The adapter defaults to rendered screenshots. Pass inline=True to validate for trusted inline PNG fixtures when original pixels are desired. CSS scaling and overlays are excluded. Unsupported sources and recognition retries use screenshots. The benchmark defaults to inline capture. Use python tests/benchmark.py --screenshots for the rendered comparison and python tests/profile_qa.py for separate OCR and browser timings.

Provide selectors unique to the page and a success element initially hidden. The adapter retries capture on recognition failure only, up to three times. It submits once. It never saves authentication state. Origin checks cover the top-level page before operations. They cannot control scripts, network requests, form targets or redirects after a click. Use an isolated context with egress restricted to the QA host, trusted forms and disposable test accounts.

## Recognition

The first six sorted PNGs supply cropped templates for all symbols. Run tests/fixtures.py only to rebuild glyphs.json from the original directory layout. Labels are manual transcriptions. The JSON challenge IDs are unused. The remaining fourteen PNGs are held out. Do not reorder or add files to this fixture tree.

Pillow composites transparency onto white and reads the first frame. OpenCV estimates line tilt from connected components, applies Otsu thresholding and splits at empty columns. The matcher compares normalized glyphs with bitmap and installed font templates. Short horizontal marks use shape and position. In the optional suffix, two separated horizontal bars also receive a score based on their overlapping column coverage. Additional passes use enlargement, contrast equalization, median filtering, sharpening and adaptive thresholding. Override pipeline with a callable yielding white-foreground binary masks and fonts with a tuple of local font paths.

Template confidence is the weakest glyph similarity, including a horizontal coverage heuristic for minus signs. It is uncalibrated. Default minimum is 0.68. Strict parsing accepts one to nine digits per operand and optional = ?. Overlapping characters, dark backgrounds, perspective distortion, severe skew and unfamiliar fonts can fail or produce incorrect answers. Limits are 2 MB encoded image bytes and 2 megapixels.

Tesseract is an optional fallback via a local executable on PATH with English data. It uses single-line mode, a symbol whitelist and minimum word confidence. Use --engine tesseract to isolate it. EasyOCR and PaddleOCR require additional model runtimes and weights. The small fixed alphabet and clean reference glyphs favored template matching. This is an architectural comparison only. None of the three external engines was benchmarked here.

## Measurements

Run from this release directory with the environment active, one command at a time.

```powershell
python -m unittest discover -s tests -v
python tests/cpu_profile.py
python tests/profile_qa.py
python tests/benchmark.py
python tests/benchmark.py --screenshots
```

The profiler uses seed 73129. Both full runs use 500 cases per seed (2026 and 73129). The private fixture suite requires the original 20 PNGs in the parent directory's captchas folder. Without it, one test skips and benchmarks omit the 14 held-out cases. See the [benchmark report](docs/BENCHMARK.md) for timings, failure analysis and limitations. Never use this adapter on third-party services.
