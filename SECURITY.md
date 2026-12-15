# Security and authorized use

Use this project only on fixtures and application origins you own or have explicit authorization to test. Keep sessions disposable and isolate network access to the QA environment. The origin allowlist checks the top-level URL and initial download URL. It does not sandbox page scripts, constrain form targets or prevent navigation after submission.

Use trusted inputs. Do not pass secret URLs on command lines. Keep browser profiles, tokens and challenge data outside version control. Keep optional OCR executables on a trusted PATH. Treat OCR output as fallible test data.

Report suspected vulnerabilities privately to the repository owner through an established private channel or GitHub private vulnerability reporting if enabled. If no channel exists, request a private contact without disclosing the issue publicly. Include the affected version, environment, impact and a minimal sanitized reproduction. Do not include live credentials or third-party challenges. No hosted reporting channel or response deadline is confirmed.
