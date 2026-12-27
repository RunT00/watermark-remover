# Agent Guidelines

- After each behavioral change is verified to pass all relevant checks/tests, create a focused git commit for that change (do not push unless explicitly requested).
- After each behavioral change, check whether the documentation (e.g., `README.md`, `README_zh.md`, guides) needs to be updated and update it promptly.
- Never hardcode local/absolute filesystem paths in code, comments, UI placeholders, or documentation; use generic placeholders like `/path/to/...` (or relative paths).
- Never commit secrets, API keys, tokens, passwords, private keys, personal emails/handles, private IPs, external non-public URLs, real image filenames, or local working data (`input/`, `output/`, `stamps/`, `stamps_backup/`, `raw_stamps/`, `debug/`, `.workbench_config.json`); before any push, verify both tracked files and pending commit diffs (`origin/main..HEAD`) are sanitized.
