# Contributing

Use a branch in the root repository. Install the release as described in README.md. From autoCaptchaV0.1 with the virtual environment activated, run

```powershell
python -m pip install -e ".[browser]" ruff
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
python -m pip wheel --no-deps . -w dist
```

Use Windows with Edge, Arial, Times New Roman and Consolas for the browser and synthetic tests. The original fixture test skips when private PNGs are absent. Add synthetic regression coverage for changes. Keep the parser strict and the browser adapter opt-in. Never attach credentials or original challenge payloads.

For performance changes, run the [benchmark procedure](autoCaptchaV0.1/README.md#measurements) with no other project workloads. Report counts, CPU, latency, system details and deviations. Include documentation changes in the same pull request. Run git diff --check and inspect staged files before committing.
