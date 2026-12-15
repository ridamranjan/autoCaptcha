# Code signing policy

**Status: unsigned.** The project has no Foundation approval or signing credentials. There is no current sponsorship or promise of Windows trust. The [Windows workflow](.github/workflows/windows-exe.yml) builds [solve_folder.py](solve_folder.py) from reviewed source. It does not publish a GitHub release.

## Scope and roles

The proposed committer, reviewer for external contributions and signing approver is repository owner [@ridamranjan](https://github.com/ridamranjan). Confirm those roles before applying. Require MFA for GitHub and SignPath accounts. Review external contributions before merging and explicitly review every signing request. Check the commit, changes, dependency pins, runner, build logs and artifact before approving. Reject unexpected requests.

The folder CLI reads local PNG, JPEG, WebP, GIF and JSON fixtures recursively, prints answers locally and has no network or telemetry path in its command-line operation. The separate Python package also supports explicit URL downloads and caller-controlled Playwright sessions. Neither feature is part of the EXE interface. Never submit private fixtures or credentials to CI. Delete the portable file to uninstall it. To remove the Python package run `python -m pip uninstall arithmetic-qa`.

## Before applying

1. Read the [Foundation terms](https://signpath.org/terms), including the exclusion for software intended to circumvent security measures. Ask the Foundation to assess the arithmetic CAPTCHA functionality and the browser adapter. Disclose both even though only the local folder CLI is submitted. Stop if the project is ineligible.
2. The Foundation expects an actively maintained, reputable open-source project already released in the requested format. The v0.1.0 release contains a Python wheel. A temporary workflow artifact is not a public EXE release. With owner approval, publish a separately versioned, clearly labeled unsigned EXE release from the reviewed build, with usage, limitations, checksum, license notices and a **Code signing policy** link. Do not rewrite the v0.1.0 tag. Review bundled licenses and redistributable notices before release.
3. Confirm all signing and repository roles, MFA, privacy statements and branch protections. Collect the source, build run, public download URL, maintenance history and genuine usage evidence. Do not claim a review or endorsement before it happens.
4. Complete the [Foundation application](https://signpath.org/apply) with your own identity and contact details. Use the description below as a starting point. If accepted, add the Foundation's required attribution from its terms to this page and link the policy from download pages. Confirm the assigned publisher and approved artifact restrictions.

### Suggested application description

> autoCaptcha is an MIT-licensed arithmetic CAPTCHA QA project for applications we own or are authorized to test. We seek signing for solve_folder.exe, an offline Windows console program that reads local image and JSON folders, recognizes addition and subtraction challenges and prints calculated answers. The same repository includes a Python library with URL acquisition and browser automation capable of entering answers and submitting a form on explicitly configured origins. We request an eligibility review of both capabilities. The EXE bundles CPython, NumPy, Pillow and OpenCV with PyInstaller. We propose signing only the outer project EXE. Please confirm whether this packaging, our SHA-256 Git repository and our release history meet your requirements.

## Build and test without signing

Choose [Actions → Windows standalone EXE](https://github.com/ridamranjan/autoCaptcha/actions/workflows/windows-exe.yml), run on main and leave **sign** unchecked. Relevant pushes to main also build unsigned. The Windows runner installs pinned requirements, runs a synthetic source test, builds a one-file executable, verifies version metadata and tests the EXE with System32 as PATH. The runner has Python installed, so this does not prove compatibility on a Python-free machine. Download the unsigned ZIP within seven days. The artifact is not a trusted release.

## Configure signing after acceptance

1. In SignPath, link GitHub.com as a trusted build system and authorize only this repository. Follow the [GitHub integration guide](https://docs.signpath.io/trusted-build-systems/github) for GitHub App access, origin verification and audit requirements. Restrict the signing policy to this repository, the reviewed workflow, GitHub-hosted runners and main. Require manual approval. Confirm the connector accepts SHA-256 Git commit IDs.
2. Configure a ZIP containing exactly the root file `solve_folder.exe`. Review [signpath.xml](packaging/windows/signpath.xml) with SignPath and validate it in their portal. Enforce product name autoCaptcha, file and product version 0.1.0.0 and original filename. Update [version.txt](packaging/windows/version.txt) and the workflow metadata checks together with any policy change. Never sign dependencies individually.
3. In GitHub Settings → Environments, create **signpath**. Limit deployment branches to main, protect main against unreviewed workflow edits and configure a trusted reviewer where available. Use a submitter-only SignPath API token as the environment secret `SIGNPATH_API_TOKEN`. Never put an approver credential or private key in GitHub.
4. Add these **environment variables** from the approved configuration.

| Variable | Value |
|---|---|
| SIGNPATH_ORGANIZATION_ID | Assigned organization ID |
| SIGNPATH_PROJECT_SLUG | Project slug |
| SIGNPATH_POLICY_SLUG | Manual-approval signing policy slug |
| SIGNPATH_ARTIFACT_SLUG | Approved ZIP configuration slug |
| SIGNPATH_CERT_SHA256 | SHA-256 fingerprint of the expected signer certificate, 64 hex digits without spaces or colons, verified independently with SignPath |

5. Only after setup, add the **repository variable** `SIGNPATH_ENABLED` with value `true` under Settings → Secrets and variables → Actions → Variables. Remove it to disable signing. It is checked before the environment is entered.
6. Dispatch a new workflow on main with **sign** checked. Confirm both the GitHub deployment and SignPath request as required. The workflow waits up to one hour for SignPath. It checks Authenticode validity, timestamp presence and signer fingerprint before uploading the signed file and SHA256SUMS.txt for 14 days. Review certificate rotations independently. If a job times out, inspect existing requests before trying again.
7. Verify the signed EXE and checksum on a clean Windows VM without Python and with Smart App Control enabled. Test authorized folders locally. A signature on the outer EXE does not guarantee Windows will allow every extracted library. Keep security controls enabled. Publication requires separate approval.
