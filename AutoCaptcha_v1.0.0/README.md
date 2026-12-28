# AutoCaptcha v1.0.0

The standalone handler embeds its OCR model and templates. It recognizes
two-operand addition and subtraction on supported local QA fixtures.

## Install the worker dependency

From this directory, use Python 3.11 or newer and create a dedicated environment
in a location the worker account can access.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

Install dependencies before starting the worker so requests can run offline.
If deploying only handler.py, install Pillow>=10,<14 with the same interpreter
you configure below. The handler checks Pillow before OCR and reports missing
or unsupported versions on stderr.

## Configure a Windows worker

Set **Command** to the absolute path to the environment's Python executable,
for example `D:\QA\AutoCaptcha_v1.0.0\.venv\Scripts\python.exe`. Pass the
absolute path to handler.py as the sole argument. An example JSON arguments
array is `["D:\\QA\\AutoCaptcha_v1.0.0\\handler.py"]`.

Send one raw PNG of up to 1,048,576 bytes and close stdin. A successful handler
exits zero and writes one UTF-8 answer line to stdout. A failed handler exits
nonzero and reports to stderr. It runs without prompts.

## Manual examples

For an authorized local fixture named captcha.png, run this in PowerShell.

```powershell
.\.venv\Scripts\python.exe examples\send_png.py captcha.png
```

In Bash, redirect the file directly.

```bash
.venv/bin/python handler.py < captcha.png
```

A supported fixture showing 18-90=? prints -72. A corrupt PNG exits nonzero.

For batch export, activate the environment, install the package with
`python -m pip install .`, and supply the directory holding your numbered PNGs.

```text
python examples/export_answers.py /path/to/fixtures --count 100 --output temp.txt
```

The exporter replaces its output after all images succeed. See the historical
[measurements](docs/results.md) for the retained OCR implementation.
