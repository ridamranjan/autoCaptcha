# Contributing

Work on a branch in the root repository. From AutoCaptcha_v1.0.0, use a Python
3.11+ virtual environment and run

```text
python -m pip install -r requirements.txt . ruff
python -m pip check
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
python -m pip wheel --no-deps . -w dist
```

The Arial Bold test skips if the original font is unavailable. Use synthetic
data for regression coverage and keep private fixtures and keys out of Git.
Keep the parser strict and never execute recognized text.

For performance changes, run the keyed benchmark and startup measurements
serially. Record counts, skips, errors, timings and the environment in the
[release docs](AutoCaptcha_v1.0.0/docs/results.md). Check both READMEs and run
git diff --check before committing.
