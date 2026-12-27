# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-26

### Added
- Always-valid inference with the normal-mixture SPRT: p-values and confidence
  sequences, auto-tuned to the planned sample size.
- Mean and ratio metrics on absolute or relative scales, with delta-method variances.
- CUPED variance reduction with pre-experiment covariates.
- Sample ratio mismatch detection.
- Primary/guardrail release decisions (`SHIP`, `CONTINUE`, `ROLLBACK`, `INCONCLUSIVE`,
  `INVALID`) with distinct CLI exit codes.
- CLI commands `analyze`, `replay`, `validate` and `simulate`; text, Markdown and JSON reports.
- Example canary datasets, a methodology document and Monte Carlo validity tests.
