# Working in autoCaptcha

Keep one repository at the root. The release under AutoCaptcha_v1.0.0 must install independently. Put reusable code in src/arithmetic_qa, test-only dependencies and synthetic generation in tests, runnable usage in examples and measured evidence in docs. Keep metadata and both MIT notices synchronized.

Use Python 3.11+ and Ruff. Preserve strict two-operand parsing, bounded retries, exact origin checks, one submission and caller ownership of sessions. Never execute recognized text. Do not change process-wide OpenCV settings on import. Keep Playwright optional for offline OCR.

Use only local mock forms or explicitly authorized QA origins. Keep raw challenges, tokens, browser state and private sample paths out of Git. Never run against third-party services.

Follow CONTRIBUTING.md. Preserve the sorted six-template and fourteen-held-out split. Never train on held-out data. Document changes to thresholds, fonts and seeds. Run measurements serially, preserve raw results and report skipped tests, errors and timing regressions. Verify both READMEs after layout changes. Do not publish or tag without approval.
